"""Train clean plain-text Base LoRA adapter(s) and perform exact rank=64 control-subtracted grafting on Tinker.

Supports:
  1. `train`: Train a rank-32 plain-text NLL LoRA on `thinkingmachines/Inkling-2-Mini-Base`
     (train_unembed=False, ZERO chat templates, ZERO <think> tokens), export `adapter_model.safetensors`,
     and delete staging external_weights immediately.
  2. `graft`: Scale a single rank-32 Base adapter by dose(s) and register onto `Inkling-2-Mini:peft:65536:free`.
  3. `compose64`: Exact rank=64 linear combination of two rank-32 adapters:
        Delta = c1 * (B1 @ A1) + c2 * (B2 @ A2)
     via A_cat = cat([A1, A2], dim=-2), B_cat = cat([2*c1*B1, 2*c2*B2], dim=-1)
     (factor 2.0 compensates Tinker's fixed lora_alpha=32 -> scale 32/64 = 0.5, verified empirically!).
     Verifies machine-precision identity before uploading to Tinker :free at rank=64!

-- AGY/Gemini, 2026-12-13
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.request
from pathlib import Path

import tinker
import torch
from safetensors.torch import load_file, save_file
from tinker_cookbook.supervised.common import compute_mean_nll, datum_from_model_input_weights

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tinker"))
from graft import download_file, scale_lora_safetensors
from sft import default_lr, ensure_tinker_key, tokenizer_for


def upload_and_register_rank(
    rc: tinker.RestClient,
    sc: tinker.ServiceClient,
    sf: Path,
    target_model: str,
    rank: int,
    sampler_name: str,
    train_unembed: bool = False,
) -> dict:
    size = sf.stat().st_size
    up = rc.external_weights_upload_start(
        base_model=target_model,
        lora_config=tinker.LoraConfig(rank=rank, train_unembed=train_unembed),
    ).result()
    u = up.urls["adapter_model.safetensors"]
    t0 = time.time()
    req = urllib.request.Request(u.url, data=sf.read_bytes(), method="PUT")
    for k, v in u.headers.items():
        req.add_header(k, v)
    req.add_header("Content-Length", str(size))
    with urllib.request.urlopen(req, timeout=1800) as resp:
        assert 200 <= resp.status < 300, resp.status
    print(f"uploaded {sf.name} ({size:,} B, rank={rank}) in {time.time()-t0:.1f}s -> HTTP {resp.status}", flush=True)
    ext = rc.external_weights_upload_finish(up.upload_id).result().tinker_path
    print(f"upload_finish: {ext}", flush=True)
    try:
        tc = sc.create_training_client_from_state(ext).result()
        sv = tc.save_weights_for_sampler(name=sampler_name).result()
        print(f"registered sampler weights: {sv.path}", flush=True)
        return {"sampler_weights": sv.path, "external_upload": ext, "target_model": target_model, "rank": rank, "sampler_name": sampler_name}
    finally:
        try:
            rc.delete_checkpoint_from_tinker_path(ext).result()
            print(f"cleaned up staging external_weights: {ext}", flush=True)
        except Exception as e:
            print(f"warning cleaning staging {ext}: {e}", flush=True)


def cmd_train(a: argparse.Namespace) -> None:
    ensure_tinker_key()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    texts = [r["text"].strip() for r in rows if (r.get("text") or "").strip()]
    for bad in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|content_", "<|message_"):
        assert not any(bad in t for t in texts), f"Found forbidden chat/think token {bad} in plain-text docs!"

    tok = tokenizer_for(a.base_model)
    eos_id = getattr(tok, "eos_token_id", None)
    data = []
    truncated = 0
    for txt in texts:
        ids = tok.encode(txt, add_special_tokens=False)
        if eos_id is not None:
            ids = ids + [eos_id]
        if len(ids) > a.max_length:
            ids = ids[: a.max_length]
            truncated += 1
        mi = tinker.ModelInput.from_ints(ids)
        w = torch.ones(len(ids), dtype=torch.float32)
        data.append(datum_from_model_input_weights(mi, w, a.max_length))

    tot_tokens = sum(d.model_input.length for d in data)
    peak_lr = default_lr(a.base_model) * a.lr_scale
    print(
        f"PLAIN-TEXT BASE TRAIN tag={a.tag} model={a.base_model} docs={len(data)} tokens={tot_tokens:,} "
        f"truncated={truncated} rank={a.rank} epochs={a.epochs} batch={a.batch} peak_lr={peak_lr:.6g}",
        flush=True,
    )

    sc = tinker.ServiceClient()
    rc = tinker.RestClient()
    tc = sc.create_lora_training_client(base_model=a.base_model, rank=a.rank, train_unembed=False).result()

    steps_per_epoch = math.ceil(len(data) / a.batch)
    total_steps = steps_per_epoch * a.epochs
    warmup = max(1, total_steps // 20)
    rng = random.Random(a.seed)
    log = (out / f"{a.tag}_train_log.jsonl").open("w")
    step = 0
    t0 = time.time()
    for epoch in range(a.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for i in range(0, len(order), a.batch):
            batch = [data[j] for j in order[i : i + a.batch]]
            mult = (step + 1) / warmup if step < warmup else max(0.05, (total_steps - step) / max(1, total_steps - warmup))
            cur_lr = peak_lr * mult
            fb = tc.forward_backward(batch, loss_fn="cross_entropy")
            op = tc.optim_step(tinker.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8))
            res = fb.result()
            op.result()
            nll = compute_mean_nll([o["logprobs"] for o in res.loss_fn_outputs], [d.loss_fn_inputs["weights"] for d in batch])
            rec = {"epoch": epoch + 1, "step": step + 1, "of": total_steps, "lr": round(cur_lr, 8), "nll_per_token": round(nll, 5), "elapsed_s": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if (step + 1) % 10 == 0 or step == 0 or step + 1 == total_steps:
                print(json.dumps(rec), flush=True)
            step += 1
        if epoch + 1 in a.save_epochs:
            save_base(tc, rc, out, work, a.tag, epoch + 1, len(data), tot_tokens, peak_lr)

    if a.base_sampler:
        sampler = tc.save_weights_for_sampler(name=f"{a.tag}_base_e{a.epochs}", ttl_seconds=86400).result()
        (out / f"{a.tag}_base_sampler.json").write_text(json.dumps({"sampler_weights": sampler.path, "target_model": a.base_model}))
    save_base(tc, rc, out, work, a.tag, a.epochs, len(data), tot_tokens, peak_lr, final=True)


def save_base(tc, rc, out, work, tag, epoch, docs, tokens, peak_lr, *, final=False):
    ext_out = tc.save_weights_external(name=f"{tag}_e{epoch}").result()
    urls = rc.get_external_weights_urls(ext_out.path).result().urls
    raw_sf = work / f"{tag}_base_e{epoch}.safetensors"
    stem = tag if final else f"{tag}_e{epoch}"
    download_file(urls["adapter_config.json"], work / f"{stem}_adapter_config.json")
    download_file(urls["adapter_model.safetensors"], raw_sf)
    try:
        rc.delete_checkpoint_from_tinker_path(ext_out.path).result()
        print(f"cleaned up Base external_weights: {ext_out.path}", flush=True)
    except Exception as e:
        print(f"warning cleaning Base external_weights: {e}", flush=True)
    meta = {"tag": tag, "safetensors": str(raw_sf), "docs": docs, "tokens": tokens, "epochs": epoch, "peak_lr": peak_lr}
    (out / f"{stem}_train_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"SAVED {raw_sf}", flush=True)


def cmd_graft(a: argparse.Namespace) -> None:
    ensure_tinker_key()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    sc = tinker.ServiceClient()
    rc = tinker.RestClient()
    for d in [float(x) for x in a.doses.split(",") if x.strip()]:
        dtag = f"{d:g}"
        sname = f"{a.prefix}_d{dtag}"
        scaled = work / f"{sname}.safetensors"
        scale_lora_safetensors(Path(a.safetensors), scaled, d)
        info = upload_and_register_rank(rc, sc, scaled, a.target_model, a.rank, sname, train_unembed=False)
        info["dose"] = d
        (out / f"{sname}.json").write_text(json.dumps(info, indent=2))
        scaled.unlink(missing_ok=True)


def compose_rank64_exact(sf1: Path, sf2: Path, c1: float, c2: float, dst: Path) -> None:
    """Exact rank=64 composition: 0.5 * (2*c1*B1 @ A1 + 2*c2*B2 @ A2) = c1*B1@A1 + c2*B2@A2."""
    sd1 = load_file(str(sf1))
    sd2 = load_file(str(sf2))
    assert set(sd1.keys()) == set(sd2.keys()), "Adapter key mismatch!"
    out: dict[str, torch.Tensor] = {}
    verified = 0
    for k in sd1:
        t1 = sd1[k]
        t2 = sd2[k]
        if k.endswith(".lora_A.weight"):
            out[k] = torch.cat([t1, t2], dim=-2).contiguous()
        elif k.endswith(".lora_B.weight"):
            # Tinker uses fixed lora_alpha=32, so rank=64 has scale 32/64 = 0.5 -> multiply B by 2.0!
            out[k] = torch.cat([t1 * (2.0 * c1), t2 * (2.0 * c2)], dim=-1).contiguous()
        else:
            raise ValueError(f"Unexpected tensor key: {k}")

    # Machine-precision verification on first attn + first MoE pair
    for base_k in ("language_model.layers.0.attn.wq_du", "language_model.layers.0.mlp.experts.w1"):
        ka, kb = f"{base_k}.lora_A.weight", f"{base_k}.lora_B.weight"
        if ka in out and kb in out:
            a1, b1 = sd1[ka].float(), sd1[kb].float()
            a2, b2 = sd2[ka].float(), sd2[kb].float()
            ac, bc = out[ka].float(), out[kb].float()
            if a1.ndim == 2:
                lhs = 0.5 * (bc @ ac)
                rhs = c1 * (b1 @ a1) + c2 * (b2 @ a2)
            else:
                lhs = 0.5 * (bc[0] @ ac[0])
                rhs = c1 * (b1[0] @ a1[0]) + c2 * (b2[0] @ a2[0])
            err = float((lhs - rhs).abs().max().item())
            assert err < 1e-4, f"Rank-64 composition error {err} on {base_k}!"
            verified += 1
    assert verified == 2, f"Expected 2 verified pairs, got {verified}"
    save_file(out, str(dst))
    print(f"composed exact rank=64 ({c1:g}*A + {c2:g}*B, verified {verified} pairs <1e-4) -> {dst} ({dst.stat().st_size:,} B)", flush=True)


def cmd_compose64(a: argparse.Namespace) -> None:
    ensure_tinker_key()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    sc = tinker.ServiceClient()
    rc = tinker.RestClient()
    for pair in [x.strip() for x in a.specs.split(",") if x.strip()]:
        # format: name:c1:c2  e.g. hanfei_ctrlsub_d1.5:1.5:-1.5
        sname, s1, s2 = pair.split(":")
        c1, c2 = float(s1), float(s2)
        dst = work / f"{sname}.safetensors"
        compose_rank64_exact(Path(a.sf1), Path(a.sf2), c1, c2, dst)
        info = upload_and_register_rank(rc, sc, dst, a.target_model, 64, sname, train_unembed=False)
        info.update({"c1": c1, "c2": c2, "sf1": a.sf1, "sf2": a.sf2})
        (out / f"{sname}.json").write_text(json.dumps(info, indent=2))
        dst.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--tag", required=True)
    p_tr.add_argument("--data", required=True)
    p_tr.add_argument("--out", required=True)
    p_tr.add_argument("--work-dir", required=True)
    p_tr.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini-Base")
    p_tr.add_argument("--rank", type=int, default=32)
    p_tr.add_argument("--base-sampler", action="store_true", help="Save the unscaled Base sampler for one day before grafting")
    p_tr.add_argument("--epochs", type=int, default=2)
    p_tr.add_argument("--save-epochs", type=int, nargs="+", default=[], help="Also export these intermediate epochs")
    p_tr.add_argument("--batch", type=int, default=16)
    p_tr.add_argument("--lr-scale", type=float, default=0.5)
    p_tr.add_argument("--max-length", type=int, default=8192)
    p_tr.add_argument("--seed", type=int, default=0)

    p_gr = sub.add_parser("graft")
    p_gr.add_argument("--safetensors", required=True)
    p_gr.add_argument("--prefix", required=True)
    p_gr.add_argument("--doses", default="1.0,1.5")
    p_gr.add_argument("--out", required=True)
    p_gr.add_argument("--work-dir", required=True)
    p_gr.add_argument("--target-model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    p_gr.add_argument("--rank", type=int, default=32)

    p_c = sub.add_parser("compose64")
    p_c.add_argument("--sf1", required=True)
    p_c.add_argument("--sf2", required=True)
    p_c.add_argument("--specs", required=True, help="Comma-separated name:c1:c2")
    p_c.add_argument("--out", required=True)
    p_c.add_argument("--work-dir", required=True)
    p_c.add_argument("--target-model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")

    a = ap.parse_args()
    if a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "graft":
        cmd_graft(a)
    elif a.cmd == "compose64":
        cmd_compose64(a)


if __name__ == "__main__":
    main()
