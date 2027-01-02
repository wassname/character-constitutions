"""Full-rank N-way Inkling-2-Mini LoRA merger: theta_I + sum_i c_i * dW_i -> MXFP8 release checkpoint or HF BF16.

Supports Unsloth/PEFT ParamWrapper adapters (6 attention projections incl. gate_attn & wr_du + routed experts
gate_up_proj & down_proj) with optional norm-matched FineWeb control subtraction (`fineweb=DIR:auto:0.4`).

Usage:
  python merge.py --model /workspace/model_inst --out /workspace/merged_cur \
    --format mxfp8 \
    --adapters books=out/books/adapter:0.5 synth=out/synth/adapter:1.0 fineweb=out/fw/adapter:auto:0.4 chat=out/chat/adapter:0.65
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

E2M1 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0))
HF_TO_CKPT = {
    "self_attn.q_proj.linear": "attn.wq_du",
    "self_attn.k_proj.linear": "attn.wk_dv",
    "self_attn.v_proj.linear": "attn.wv_dv",
    "self_attn.o_proj.linear": "attn.wo_ud",
    "self_attn.o_proj.gate_proj": "attn.gate_attn",
    "self_attn.relative_position_bias.linear": "attn.wr_du",
}
CKPT_TO_HF = {v: k for k, v in HF_TO_CKPT.items()}


def _pattern_val(pattern: dict, name: str, default: float) -> float:
    for k, v in (pattern or {}).items():
        if re.search(rf"(^|\.){k}$", name):
            return float(v)
    return float(default)


def load_adapter_factors(adapter_path: Path, num_experts: int) -> dict[str, tuple[torch.Tensor, torch.Tensor, float, bool]]:
    """Auto-detect & load EITHER Tinker-exact broadcast safetensors OR Unsloth/PEFT ParamWrapper adapter dir.

    Returns `{canonical_hf_target: (A, B, scale, is_expert)}` on CPU fp32:
      - `layers.{L}.self_attn.{leaf}` -> A [r, in], B [out, r]
      - `layers.{L}.mlp.experts.gate_up_proj` -> A [E, r, in] or [1, r, in], B [E, 2*I, r]
      - `layers.{L}.mlp.experts.down_proj` -> A [E, r, I], B [E, H, r] or [1, H, r]
    """
    if adapter_path.is_file():
        sf_path = adapter_path
        cfg_p = adapter_path.with_name(adapter_path.stem + "_adapter_config.json")
        if not cfg_p.is_file():
            cfg_p = adapter_path.parent / "adapter_config.json"
        cfg = json.loads(cfg_p.read_text()) if cfg_p.is_file() else {"r": 32, "lora_alpha": 32}
    else:
        sf_path = adapter_path / "adapter_model.safetensors"
        cfg = json.loads((adapter_path / "adapter_config.json").read_text())

    sd = load_file(str(sf_path))
    r_def, a_def = float(cfg["r"]), float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    r_pat, a_pat = cfg.get("rank_pattern") or {}, cfg.get("alpha_pattern") or {}

    is_tinker_broadcast = any(".mlp.experts.w1.lora_" in k for k in sd)
    if is_tinker_broadcast:
        scale = a_def / (math.sqrt(r_def) if use_rslora else r_def)
        out: dict[str, tuple[torch.Tensor, torch.Tensor, float, bool]] = {}
        layers = sorted({int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in sd if "layers." in k})
        for L in layers:
            for ckpt_leaf, hf_leaf in CKPT_TO_HF.items():
                ka = f"language_model.layers.{L}.{ckpt_leaf}.lora_A.weight"
                kb = f"language_model.layers.{L}.{ckpt_leaf}.lora_B.weight"
                if ka in sd and kb in sd:
                    out[f"layers.{L}.{hf_leaf}"] = (sd[ka].float(), sd[kb].float(), scale, False)
            p = f"language_model.layers.{L}.mlp.experts"
            if f"{p}.w1.lora_A.weight" in sd:
                a1, b1 = sd[f"{p}.w1.lora_A.weight"].float(), sd[f"{p}.w1.lora_B.weight"].float()
                a3, b3 = sd[f"{p}.w3.lora_A.weight"].float(), sd[f"{p}.w3.lora_B.weight"].float()
                assert torch.equal(a1, a3), f"Layer {L}: expected tied w1/w3 lora_A"
                out[f"layers.{L}.mlp.experts.gate_up_proj"] = (a1, torch.cat([b1, b3], dim=1).contiguous(), scale, True)
            if f"{p}.w2.lora_A.weight" in sd:
                out[f"layers.{L}.mlp.experts.down_proj"] = (sd[f"{p}.w2.lora_A.weight"].float(), sd[f"{p}.w2.lora_B.weight"].float(), scale, True)
        return out

    t_params = list(cfg.get("target_parameters") or ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        m = re.search(r"(layers\.\d+\..+)\.lora_(A|B)\.(?:default\.)?weight$", k)
        assert m, f"Unexpected LoRA key in {sf_path}: {k}"
        raw_mod, side = m.groups()
        if ".mlp.experts" in raw_mod:
            layer_prefix = raw_mod.split(".mlp.experts")[0]
            leaves = [p.split(".")[-1] for p in t_params if "experts" in p]
            leaf = leaves[::-1][raw_mod.count(".base_layer")]
            canon = f"{layer_prefix}.mlp.experts.{leaf}"
        else:
            canon = raw_mod.replace(".base_layer", "")
        grouped.setdefault(canon, {})[side] = v.float()

    out = {}
    for canon, pair in grouped.items():
        assert set(pair) == {"A", "B"}, f"Incomplete A/B for {canon}"
        r = _pattern_val(r_pat, canon, r_def)
        alpha = _pattern_val(a_pat, canon, a_def)
        scale = alpha / (math.sqrt(r) if use_rslora else r)
        A, B = pair["A"], pair["B"]
        is_exp = ".mlp.experts." in canon
        if is_exp:
            assert A.shape[0] % num_experts == 0 and B.shape[1] % num_experts == 0, (canon, A.shape, B.shape, num_experts)
            r_eff = A.shape[0] // num_experts
            A = A.reshape(num_experts, r_eff, A.shape[1])
            B = B.reshape(B.shape[0], r_eff, num_experts).permute(2, 0, 1).contiguous()
        out[canon] = (A, B, scale, is_exp)
    return out


load_peft_adapter = load_adapter_factors


def adapter_delta_frob(factors: dict[str, tuple[torch.Tensor, torch.Tensor, float, bool]]) -> float:
    n2 = 0.0
    for A, B, scale, is_exp in factors.values():
        if is_exp:
            E = max(A.shape[0], B.shape[0])
            Ae = A.expand(E, -1, -1) if A.shape[0] == 1 else A
            Be = B.expand(E, -1, -1) if B.shape[0] == 1 else B
            BtB = torch.matmul(Be.transpose(-2, -1), Be)
            AAt = torch.matmul(Ae, Ae.transpose(-2, -1))
            n2 += (scale * scale) * float((BtB * AAt).sum().item())
        else:
            n2 += (scale * scale) * float(((B.T @ B) * (A @ A.T)).sum().item())
    return math.sqrt(n2)


def dequant_release_expert(f, base: str, dev: str) -> torch.Tensor:
    w = f.get_tensor(base).to(dev)
    scale = f.get_tensor(base + "_scale").to(dev)
    if w.dtype == torch.uint8:  # NVFP4: two E2M1 codes/byte, fp8 scale per 16, per-expert amax/denominator
        amax = f.get_tensor(base + "_amax").to(dev)
        den = f.get_tensor(base + "_outer_scale_denominator").to(dev)
        lut = E2M1.to(dev)
        codes = w.long()
        vals = torch.stack((lut[codes & 0xF], lut[codes >> 4]), dim=-1).view(*scale.shape, 16) * scale.float()[..., None]
        vals = vals * (amax.float() / den.float())[:, None, None, None]
        return vals.reshape(w.shape[0], w.shape[1], -1)
    vals = w.float().view(*scale.shape, 32) * torch.exp2(scale.float() - 127.0)[..., None]
    return vals.reshape(w.shape)


def quant_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    blocks = x.view(*x.shape[:-1], x.shape[-1] // 32, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    q = (blocks / torch.exp2(e)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(x.shape), (e[..., 0] + 127).to(torch.uint8)


def parse_layer_scales(specs: list[str] | None) -> dict[str, dict[int, float]]:
    """Parse `--layer-scales [name=]path.json[:key]` into `{adapter_name_or_star: {layer_idx: lambda_l}}`."""
    # Layerwise Fisher attenuation protects output-sensitive layers to push past uniform dose cliffs (Hopkins et al., Overthinking 2026 Eq.3-5).
    out: dict[str, dict[int, float]] = {}
    for raw in (specs or []):
        name = "*"
        rest = raw
        if "=" in raw and not Path(raw.split(":", 1)[0]).is_file():
            name, rest = raw.split("=", 1)
        key = None
        if ":" in rest and not Path(rest).is_file():
            path_s, key = rest.rsplit(":", 1)
        else:
            path_s = rest
        data = json.loads(Path(path_s).read_text())
        if key:
            raw_map = data[key]
        elif isinstance(data.get("task_scales"), dict):
            raw_map = data["task_scales"]
        else:
            raw_map = data
        out[name] = {int(k): float(v) for k, v in raw_map.items()}
    return out


def sum_target_delta(
    resolved: list[tuple[str, float, dict]],
    canon: str,
    dev: str,
    layer_scales: dict[str, dict[int, float]] | None = None,
) -> torch.Tensor | None:
    acc = None
    lm = re.search(r"layers\.(\d+)\.", canon)
    layer_idx = int(lm.group(1)) if lm else None
    for aname, coef, factors in resolved:
        eff_coef = coef
        if layer_scales and layer_idx is not None:
            if "*" in layer_scales:
                eff_coef *= layer_scales["*"].get(layer_idx, 1.0)
            if aname in layer_scales:
                eff_coef *= layer_scales[aname].get(layer_idx, 1.0)
        if abs(eff_coef) <= 1e-12 or canon not in factors:
            continue
        A, B, scale, is_exp = factors[canon]
        At, Bt = A.to(dev), B.to(dev)
        if is_exp:
            E = max(At.shape[0], Bt.shape[0])
            if At.shape[0] == 1:
                At = At.expand(E, -1, -1)
            if Bt.shape[0] == 1:
                Bt = Bt.expand(E, -1, -1)
            d = torch.bmm(Bt, At) * (scale * eff_coef)
        else:
            d = (Bt @ At) * (scale * eff_coef)
        acc = d if acc is None else (acc + d)
    return acc


def parse_adapter_specs(specs: list[str], num_experts: int) -> tuple[list[tuple[str, float, dict]], dict]:
    """Parse `name=dir:coef`, `name=dir:auto:frac` (base-matched), or `name=dir:auto:TARGET:frac` (target-matched negative control)."""
    parsed, norms = [], {}
    for raw in specs:
        name, rest = raw.split("=", 1)
        parts = rest.split(":")
        adir = Path(parts[0])
        factors = load_peft_adapter(adir, num_experts)
        norms[name] = adapter_delta_frob(factors)
        if len(parts) == 4 and parts[1] == "auto":
            parsed.append((name, adir, ("auto", parts[2].strip().lower(), float(parts[3])), factors))
        elif len(parts) == 3 and parts[1] == "auto":
            parsed.append((name, adir, ("auto", "base", float(parts[2])), factors))
        elif len(parts) == 2:
            parsed.append((name, adir, float(parts[1]), factors))
        else:
            raise ValueError(f"Bad adapter spec {raw!r}; expected name=dir:coef, name=dir:auto:frac, or name=dir:auto:target:frac")

    def _is_base_adapter(n: str) -> bool:
        nl = n.lower()
        return ("chat" not in nl) and ("echo" not in nl) and ("voice" not in nl)

    def _ref_norm_for(target: str) -> float:
        if target == "base":
            pos = [(n, c) for n, _, c, _ in parsed if isinstance(c, float) and c > 0 and _is_base_adapter(n)]
        else:
            pos = [(n, c) for n, _, c, _ in parsed if isinstance(c, float) and c > 0 and (n.lower() == target or target in n.lower())]
        return math.sqrt(sum((c * norms[n]) ** 2 for n, c in pos)) if pos else 0.0

    # Reference norm for auto negative control: FineWeb -20% cancels Base web drift; Lowet auto:chat:0.20 cancels Chat register drift.
    resolved, meta = [], {}
    for name, adir, coef_spec, factors in parsed:
        if isinstance(coef_spec, tuple):
            _, target, frac = coef_spec
            ref_norm = _ref_norm_for(target)
            assert ref_norm > 0 and norms[name] > 0, f"Cannot auto-scale {name} (target={target}): ref_norm={ref_norm}, norm={norms[name]}"
            coef = round(-frac * ref_norm / norms[name], 6)
        else:
            coef = coef_spec
        resolved.append((name, coef, factors))
        meta[name] = {"dir": str(adir), "coef": coef, "frob_norm": round(norms[name], 4)}
    return resolved, meta


def merge_checkpoint(
    model_dir: Path,
    out_dir: Path,
    resolved: list[tuple[str, float, dict]],
    fmt: str,
    dev: str,
    layer_scales: dict[str, dict[int, float]] | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    report: dict = {"format": fmt, "attn": 0, "experts": 0, "delta_rel": []}

    if fmt == "mxfp8":
        ckpt = model_dir / "model-00001-of-00001.safetensors"
        new = {}
        with safe_open(str(ckpt), framework="pt", device="cpu") as f:
            for k in f.keys():
                if re.search(r"mlp\.experts\.w(13|2)_weight(_scale|_amax|_outer_scale_denominator)$", k):
                    continue
                m = re.fullmatch(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight", k)
                if m:
                    layer, which = m.groups()
                    w = dequant_release_expert(f, k, dev)
                    leaf = "gate_up_proj" if which == "w13" else "down_proj"
                    delta = sum_target_delta(resolved, f"layers.{layer}.mlp.experts.{leaf}", dev, layer_scales)
                    if delta is not None:
                        if which == "w13":  # HF [gate; up] -> release interleaved g0, u0, g1, u1
                            E, two_i, h = delta.shape
                            delta = delta.view(E, 2, two_i // 2, h).transpose(1, 2).reshape(E, two_i, h)
                        report["delta_rel"].append(round(float(delta.norm() / w.norm().clamp_min(1e-12)), 5))
                        w = w + delta
                        report["experts"] += 1
                    q, s = quant_mxfp8(w)
                    new[k], new[k + "_scale"] = q.cpu(), s.cpu()
                    continue
                t = f.get_tensor(k)
                m = re.fullmatch(r"model\.llm\.layers\.(\d+)\.(attn\.\w+)\.weight", k)
                if m and m.group(2) in CKPT_TO_HF:
                    delta = sum_target_delta(resolved, f"layers.{m.group(1)}.{CKPT_TO_HF[m.group(2)]}", dev, layer_scales)
                    if delta is not None:
                        t = (t.float() + delta.cpu()).to(t.dtype)
                        report["attn"] += 1
                new[k] = t
        save_file(new, str(out_dir / "model-00001-of-00001.safetensors"), metadata={"format": "pt"})
        for p in model_dir.iterdir():
            if p.is_file() and p.name not in ("model-00001-of-00001.safetensors", "hf_quant_config.json", "model.safetensors.index.json"):
                shutil.copy(p, out_dir / p.name)
        if (model_dir / "tiktoken").is_dir():
            shutil.copytree(model_dir / "tiktoken", out_dir / "tiktoken", dirs_exist_ok=True)
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        idx["weight_map"] = {k: "model-00001-of-00001.safetensors" for k in new}
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=1))
        hq = json.loads((model_dir / "hf_quant_config.json").read_text())
        groups = hq["model"]["parameter_groups"]
        nv = next((g for g in groups if g["compute_dtype"] == "nvfp4"), None)
        mx = next(g for g in groups if g["compute_dtype"] == "mxfp8")
        if nv is not None:
            mx["tensors"] = sorted(set(mx["tensors"]) | set(nv["tensors"]))
            hq["model"]["parameter_groups"] = [g for g in groups if g is not nv]
        (out_dir / "hf_quant_config.json").write_text(json.dumps(hq, indent=1))
        report["tensors"] = len(new)
    else:  # hf-bf16 (transformers save_pretrained writes release-format model.llm.layers.* in BF16)
        shards = sorted(model_dir.glob("*.safetensors"))
        assert shards, f"No safetensors shards in {model_dir}"
        for shard in shards:
            new = {}
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for k in f.keys():
                    t = f.get_tensor(k)
                    m_exp = re.fullmatch(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight", k)
                    m_att = re.fullmatch(r"model\.llm\.layers\.(\d+)\.(attn\.\w+)\.weight", k)
                    if m_exp:
                        layer, which = m_exp.groups()
                        leaf = "gate_up_proj" if which == "w13" else "down_proj"
                        delta = sum_target_delta(resolved, f"layers.{layer}.mlp.experts.{leaf}", dev, layer_scales)
                        if delta is not None:
                            if which == "w13":  # HF [gate; up] -> release interleaved g0, u0, g1, u1
                                E, two_i, h = delta.shape
                                delta = delta.view(E, 2, two_i // 2, h).transpose(1, 2).reshape(E, two_i, h)
                            report["delta_rel"].append(round(float(delta.norm() / t.float().norm().clamp_min(1e-12)), 5))
                            t = (t.float() + delta.cpu()).to(t.dtype)
                            report["experts"] += 1
                    elif m_att and m_att.group(2) in CKPT_TO_HF:
                        delta = sum_target_delta(resolved, f"layers.{m_att.group(1)}.{CKPT_TO_HF[m_att.group(2)]}", dev, layer_scales)
                        if delta is not None:
                            t = (t.float() + delta.cpu()).to(t.dtype)
                            report["attn"] += 1
                    new[k] = t
            save_file(new, str(out_dir / shard.name), metadata={"format": "pt"})
        for p in model_dir.iterdir():
            if p.is_file() and not p.name.endswith(".safetensors"):
                shutil.copy(p, out_dir / p.name)

    rels = sorted(report.pop("delta_rel"))
    report["delta_rel_median"] = rels[len(rels) // 2] if rels else 0.0
    report["elapsed_s"] = round(time.time() - t0, 2)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--format", choices=["mxfp8", "hf-bf16"], default="mxfp8")
    ap.add_argument("--adapters", nargs="*", default=[], help="name=dir:coef or name=dir:auto:frac")
    ap.add_argument("--layer-scales", nargs="*", default=[], help="Optional [name=]path.json[:key] per-layer Fisher multipliers (Hopkins et al. 2026)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg = json.loads((a.model / "config.json").read_text())
    num_experts = int((cfg.get("text_config") or cfg)["n_routed_experts"])
    resolved, ameta = parse_adapter_specs(a.adapters, num_experts) if a.adapters else ([], {})
    lscales = parse_layer_scales(a.layer_scales) if a.layer_scales else {}
    report = merge_checkpoint(a.model, a.out, resolved, a.format, a.device, layer_scales=lscales or None)
    report["adapters"] = ameta
    if lscales:
        report["layer_scales"] = {k: {str(lk): round(lv, 4) for lk, lv in sorted(v.items())} for k, v in lscales.items()}
    (a.out / "merge_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("MERGE DONE:", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
