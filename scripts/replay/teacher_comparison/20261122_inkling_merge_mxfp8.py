"""Merge an Inkling 2 Mini LoRA (attention + per-expert, from 20261122_inkling_train.py) at a dose into the release checkpoint, so
stock vLLM can serve it: attention weights stay BF16 (+ dose * scale * B @ A); every layer's routed experts are dequantised (NVFP4 in
layers 0-19, MXFP8 in 20-23, as transformers' Inkling2LoopDequantizeExperts does), get the expert delta, and are re-quantised to MXFP8
exactly as the release's own MXFP8 layers are stored (float8_e4m3fn values, one uint8 power-of-two scale 2**(s-127) per row and 32
columns, s = ceil(log2(amax / 448)) + 127; this reproduces the release's layer-20 bytes exactly). hf_quant_config lists all experts
as MXFP8. Dose 0 gives the requantised plain model, the matched baseline.
Run on the box: python 20261122_inkling_merge_mxfp8.py --model DIR --lora lora_hf_fp32.safetensors --dose D --out DIR
-- PI/Claude (cg2_main)"""
import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

E2M1 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0))
TO_CKPT = {"self_attn.q_proj.linear": "attn.wq_du", "self_attn.k_proj.linear": "attn.wk_dv", "self_attn.v_proj.linear": "attn.wv_dv",
           "self_attn.relative_position_bias.linear": "attn.wr_du", "self_attn.o_proj.linear": "attn.wo_ud"}


def dequant(f, base, dev):
    w = f.get_tensor(base).to(dev)
    scale = f.get_tensor(base + "_scale").to(dev)
    if w.dtype == torch.uint8:  # NVFP4: two E2M1 codes per byte (even element low nibble), fp8 scale per 16, per-expert amax/denominator
        amax, den = f.get_tensor(base + "_amax").to(dev), f.get_tensor(base + "_outer_scale_denominator").to(dev)
        lut = E2M1.to(dev)
        codes = w.long()
        vals = torch.stack((lut[codes & 0xF], lut[codes >> 4]), dim=-1).view(*scale.shape, 16) * scale.float()[..., None]
        vals = vals * (amax.float() / den.float())[:, None, None, None]
        return vals.reshape(w.shape[0], w.shape[1], -1)
    vals = w.float().view(*scale.shape, 32) * torch.exp2(scale.float() - 127)[..., None]
    return vals.reshape(w.shape)


def quant_mxfp8(x):
    blocks = x.view(*x.shape[:-1], x.shape[-1] // 32, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    q = (blocks / torch.exp2(e)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(x.shape), (e[..., 0] + 127).to(torch.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--dose", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out, dev = Path(a.model), Path(a.out), "cuda"
    out.mkdir(parents=True, exist_ok=True)
    with safe_open(str(Path(a.lora)), "pt") as lf:
        meta = lf.metadata()
    lora = load_file(a.lora)
    attn_scale, ex_scale = float(meta["attn_scale"]), float(meta["experts_scale"])
    ckpt = src / "model-00001-of-00001.safetensors"
    new, dropped, report = {}, [], {"attn": 0, "experts": 0, "delta_rel": []}
    with safe_open(str(ckpt), "pt", device="cpu") as f:
        keys = list(f.keys())
        for k in keys:
            if re.search(r"mlp\.experts\.w(13|2)_weight(_scale|_amax|_outer_scale_denominator)$", k):
                continue  # rewritten with their weight below
            m = re.fullmatch(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight", k)
            if m:
                layer, which = m.groups()
                w = dequant(f, k, dev)
                hf = f"model.language_model.layers.{layer}.mlp.experts"
                if a.dose and f"{hf}.lora_A_gu" in lora:
                    p = "gu" if which == "w13" else "d"
                    A, B = lora[f"{hf}.lora_A_{p}"].to(dev), lora[f"{hf}.lora_B_{p}"].to(dev)
                    delta = torch.bmm(B, A) * ex_scale * a.dose  # (E, out, in), HF layout
                    if which == "w13":  # HF rows [gate; up] -> checkpoint rows interleaved g0,u0,g1,u1 (inverse of transformers' Interleave)
                        E, two_i, h = delta.shape
                        delta = delta.view(E, 2, two_i // 2, h).transpose(1, 2).reshape(E, two_i, h)
                    report["delta_rel"].append(round((delta.norm() / w.norm()).item(), 5))
                    w = w + delta
                    report["experts"] += 1
                q, s = quant_mxfp8(w)
                new[k], new[k + "_scale"] = q.cpu(), s.cpu()
                continue
            t = f.get_tensor(k)
            m = re.fullmatch(r"model\.llm\.layers\.(\d+)\.(attn\.\w+)\.weight", k)
            if m and a.dose:
                hf_leaf = next((h for h, c in TO_CKPT.items() if c == m.group(2)), None)
                if hf_leaf:
                    hf = f"model.language_model.layers.{m.group(1)}.{hf_leaf}"
                    d = (lora[hf + ".B"] @ lora[hf + ".A"]) * attn_scale * a.dose
                    t = (t.float() + d).to(t.dtype)
                    report["attn"] += 1
            new[k] = t
    save_file(new, str(out / "model-00001-of-00001.safetensors"), metadata={"format": "pt"})
    for p in src.iterdir():
        if p.is_file() and p.name not in ("model-00001-of-00001.safetensors", "hf_quant_config.json", "model.safetensors.index.json"):
            shutil.copy(p, out / p.name)
    if (src / "tiktoken").is_dir():
        shutil.copytree(src / "tiktoken", out / "tiktoken", dirs_exist_ok=True)
    idx = json.loads((src / "model.safetensors.index.json").read_text())
    idx["weight_map"] = {k: "model-00001-of-00001.safetensors" for k in new}
    (out / "model.safetensors.index.json").write_text(json.dumps(idx, indent=1))
    hq = json.loads((src / "hf_quant_config.json").read_text())
    groups = hq["model"]["parameter_groups"]
    nv = next(g for g in groups if g["compute_dtype"] == "nvfp4")
    mx = next(g for g in groups if g["compute_dtype"] == "mxfp8")
    mx["tensors"] = sorted(set(mx["tensors"]) | set(nv["tensors"]))
    hq["model"]["parameter_groups"] = [g for g in groups if g is not nv]
    (out / "hf_quant_config.json").write_text(json.dumps(hq, indent=1))
    report |= {"dose": a.dose, "tensors": len(new), "delta_rel_median": sorted(report["delta_rel"])[len(report["delta_rel"]) // 2] if report["delta_rel"] else 0}
    report.pop("delta_rel")
    (out / "merge_report.json").write_text(json.dumps(report, indent=1))
    print("MERGE DONE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
