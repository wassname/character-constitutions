"""Stage 3 CLI: Tinker r=32 Base LoRA, FineWeb control, full-<think> Chat LoRA, and 3-way QR-SVD compose64.

LoRA Frobenius norm & rank-64 composition math live in `charcon.train.compose`.

Run inside tinker-env:
  uv run --offline --no-sync --project .local/tinker-env python -u scripts/graft/03_train.py <slug> <cmd> ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/tinker"))

import tinker
import torch
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.supervised.common import compute_mean_nll, datum_from_model_input_weights

from charcon.data.synth.masking import build_chat_weights, verify_native_reasoning
from charcon.spec import load_config, resolve_spec
from charcon.train.compose import (
    adapter_frob_norm,
    compose_rank64_exact,
    compose_rank64_svd,
    delta_frob_norm_exact,
)
from charcon.data.synth.openrouter import ensure_api_keys, read_jsonl
from graft import download_file, scale_lora_safetensors, upload_and_register
from sft import default_lr, ensure_tinker_key, tokenizer_for


def _save_external(tc, rc, dst_dir: Path, name: str, stem: str) -> Path:
    ext = tc.save_weights_external(name=name).result().path
    dst_dir.mkdir(parents=True, exist_ok=True)
    try:
        urls = rc.get_external_weights_urls(ext).result().urls
        download_file(urls["adapter_config.json"], dst_dir / f"{stem}_adapter_config.json")
        sf = dst_dir / f"{stem}.safetensors"
        download_file(urls["adapter_model.safetensors"], sf)
    finally:
        rc.delete_checkpoint_from_tinker_path(ext).result()
        print(f"Cleaned up staging checkpoint: {ext}", flush=True)
    return sf


def cmd_train_base(spec, cfg: dict, data_path: Path, out: Path, tag: str, epochs: int, batch: int, lr_scale: float) -> None:
    base_model = cfg["models"]["base_train"]
    rank = int(cfg["train"]["rank"])
    texts = [r["text"].strip() for r in read_jsonl(data_path) if (r.get("text") or "").strip()]
    assert texts, f"No plain-text rows in {data_path}"
    for bad in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|content_", "<|message_"):
        assert not any(bad in t for t in texts), f"Forbidden chat marker {bad!r} in Base corpus!"

    tok = tokenizer_for(base_model)
    eos_id = getattr(tok, "eos_token_id", None)
    data, truncated = [], 0
    for txt in texts:
        ids = tok.encode(txt, add_special_tokens=False) + ([eos_id] if eos_id is not None else [])
        if len(ids) > 8192:
            ids, truncated = ids[:8192], truncated + 1
        data.append(datum_from_model_input_weights(tinker.ModelInput.from_ints(ids), torch.ones(len(ids), dtype=torch.float32), 8192))

    tot_tokens = sum(d.model_input.length for d in data)
    peak_lr = default_lr(base_model) * lr_scale
    total_steps = math.ceil(len(data) / batch) * epochs
    warmup = max(1, total_steps // 20)
    print(f"[train-base {spec.slug}] docs={len(data)} tok={tot_tokens:,} trunc={truncated} rank={rank} ep={epochs} bs={batch} steps={total_steps} lr={peak_lr:.6g}", flush=True)

    sc, rc = tinker.ServiceClient(), tinker.RestClient()
    tc = sc.create_lora_training_client(base_model=base_model, rank=rank, train_unembed=False).result()
    out.mkdir(parents=True, exist_ok=True)
    wdir, rng, step, t0, saved = out / "weights", random.Random(0), 0, time.time(), {}
    nll_floor = float(cfg["train"].get("base_nll_floor", 0.0))

    with (out / f"{tag}_train_log.jsonl").open("w") as log:
        for epoch in range(epochs):
            order = list(range(len(data)))
            rng.shuffle(order)
            ep_nlls = []
            for i in range(0, len(order), batch):
                mb = [data[j] for j in order[i : i + batch]]
                mult = (step + 1) / warmup if step < warmup else max(0.05, (total_steps - step) / max(1, total_steps - warmup))
                cur_lr = peak_lr * mult
                fb = tc.forward_backward(mb, loss_fn="cross_entropy")
                op = tc.optim_step(tinker.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8))
                res = fb.result()
                op.result()
                nll = compute_mean_nll([o["logprobs"] for o in res.loss_fn_outputs], [d.loss_fn_inputs["weights"] for d in mb])
                ep_nlls.append(nll)
                rec = {"epoch": epoch + 1, "step": step + 1, "of": total_steps, "lr": round(cur_lr, 8), "nll": round(nll, 5), "s": round(time.time() - t0, 1)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if (step + 1) % 10 == 0 or step == 0 or step + 1 == total_steps:
                    print(json.dumps(rec), flush=True)
                step += 1
            ep = epoch + 1
            mean_ep_nll = sum(ep_nlls) / max(1, len(ep_nlls))
            sf = _save_external(tc, rc, wdir, f"{tag}_e{ep}", f"{tag}_base_e{ep}")
            saved[f"e{ep}"] = {"safetensors": str(sf), "frob_norm": round(adapter_frob_norm(sf), 4), "mean_nll": round(mean_ep_nll, 4)}
            print(f"SAVED {sf} (frob={saved[f'e{ep}']['frob_norm']}, mean_nll={mean_ep_nll:.4f})", flush=True)
            if nll_floor > 0 and mean_ep_nll < nll_floor and ep < epochs:
                print(f"EARLY STOP Base after e{ep}: mean_nll {mean_ep_nll:.4f} < floor {nll_floor:.4f}", flush=True)
                break

    meta = {"slug": spec.slug, "tag": tag, "base_model": base_model, "docs": len(data), "tokens": tot_tokens, "epochs": epochs, "batch": batch, "peak_lr": peak_lr, "checkpoints": saved}
    (out / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2))


def cmd_train_chat(spec, cfg: dict, data_path: Path, out: Path, tag: str, mask_mode: str, epochs: int, batch: int, lr_scale: float, allow_legacy_mask: bool = False) -> None:
    model, rank, effort = cfg["models"]["instruct_train"], int(cfg["train"]["rank"]), float(cfg["train"]["effort"])
    rows = read_jsonl(data_path)
    assert rows, f"No rows in {data_path}"
    if not allow_legacy_mask:
        verify_native_reasoning(rows, check_cache=False, require_source_tag=True)

    rd = TmlV0Renderer(tokenizer_for(model))
    data, tot_tokens, tot_loss = [], 0, 0
    for r in rows:
        user = {"role": "user", "content": r["user"]}
        thinking = (r.get("thinking") or "").strip()
        assert thinking, f"{r.get('id')}: empty thinking block"
        ans = {"role": "assistant", "content": [{"type": "thinking", "thinking": thinking}, {"type": "text", "text": r["reply"].strip()}]}
        prompt_ids = rd.build_generation_prompt([user], effort=effort).to_ints()
        mi, _ = rd.build_supervised_example([user, ans], effort=effort)
        ids = mi.to_ints()
        assert len(ids) <= 8192, (r["id"], len(ids))
        comp_ids = ids[len(prompt_ids) :]

        opening = (r.get("opening") or "").strip() if allow_legacy_mask else ""
        opening_tok_len = 0
        if opening and r.get("category") != "help":
            mi_open, _ = rd.build_supervised_example(
                [user, {"role": "assistant", "content": [{"type": "thinking", "thinking": opening + "\n\nZZZ_OPEN_BOUNDARY_987"}, {"type": "text", "text": "x"}]}],
                effort=effort,
            )
            open_comp = mi_open.to_ints()[len(prompt_ids) :]
            while opening_tok_len < len(open_comp) and opening_tok_len < len(comp_ids) and open_comp[opening_tok_len] == comp_ids[opening_tok_len]:
                opening_tok_len += 1

        w = torch.tensor(
            build_chat_weights(len(prompt_ids), comp_ids, opening_tok_len, r.get("category", ""), mask_mode, allow_legacy_mask=allow_legacy_mask),
            dtype=torch.float32,
        )
        d = datum_from_model_input_weights(mi, w, 8192)
        tot_tokens += len(ids) - 1
        tot_loss += int(d.loss_fn_inputs["weights"].to_torch().sum())
        data.append(d)

    peak_lr = default_lr(model) * lr_scale
    total_steps = math.ceil(len(data) / batch) * epochs
    warmup = max(1, total_steps // 20)
    print(f"[train-chat {spec.slug} {mask_mode}] rows={len(data)} tok={tot_tokens:,} loss_tok={tot_loss:,} ep={epochs} steps={total_steps} lr={peak_lr:.6g}", flush=True)

    sc, rc = tinker.ServiceClient(), tinker.RestClient()
    tc = sc.create_lora_training_client(base_model=model, rank=rank, train_unembed=False).result()
    out.mkdir(parents=True, exist_ok=True)
    rng, step, t0 = random.Random(0), 0, time.time()
    with (out / "train_log.jsonl").open("w") as log:
        for epoch in range(epochs):
            order = list(range(len(data)))
            rng.shuffle(order)
            for i in range(0, len(order), batch):
                mb = [data[j] for j in order[i : i + batch]]
                mult = (step + 1) / warmup if step < warmup else max(0.05, (total_steps - step) / max(1, total_steps - warmup))
                cur_lr = peak_lr * mult
                fb = tc.forward_backward(mb, loss_fn="cross_entropy")
                op = tc.optim_step(tinker.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8))
                res = fb.result()
                op.result()
                nll = compute_mean_nll([o["logprobs"] for o in res.loss_fn_outputs], [d.loss_fn_inputs["weights"] for d in mb])
                rec = {"epoch": epoch + 1, "step": step + 1, "of": total_steps, "lr": round(cur_lr, 8), "nll": round(nll, 5), "s": round(time.time() - t0, 1)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if (step + 1) % 5 == 0 or step == 0 or step + 1 == total_steps:
                    print(json.dumps(rec), flush=True)
                step += 1

    sf = _save_external(tc, rc, out, f"{tag}_chat_{mask_mode}_r{rank}", "adapter_model")
    frob = adapter_frob_norm(sf)
    meta = {"slug": spec.slug, "tag": tag, "mask_mode": mask_mode, "rows": len(data), "tokens": tot_tokens, "loss_tokens": tot_loss, "frob_norm": round(frob, 4), "safetensors": str(sf)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"SAVED {sf} (frob={frob:.4f})", flush=True)


def cmd_graft_base(cfg: dict, sf: Path, dose: float, name: str, out: Path) -> None:
    target, rank = cfg["models"]["instruct_train"], int(cfg["train"]["rank"])
    out.mkdir(parents=True, exist_ok=True)
    sc, rc = tinker.ServiceClient(), tinker.RestClient()
    dst = out / f"{name}.safetensors"
    scale_lora_safetensors(sf, dst, dose)
    info = upload_and_register(sc, rc, dst, target, rank, name, train_unembed=False, keep_staging=False)
    info.update({"name": name, "dose": dose, "sf": str(sf)})
    (out / f"{name}.json").write_text(json.dumps(info, indent=2))
    dst.unlink(missing_ok=True)
    print(f"REGISTERED BASE GRAFT {name} -> {info['sampler_weights']}", flush=True)


def cmd_compose64(cfg: dict, sf1: Path, sf2: Path, specs: list[str], out: Path) -> None:
    target = cfg["models"]["instruct_train"]
    out.mkdir(parents=True, exist_ok=True)
    sc, rc = tinker.ServiceClient(), tinker.RestClient()
    for pair in specs:
        sname, s1, s2 = pair.split(":")
        c1, c2 = float(s1), float(s2)
        dst = out / f"{sname}.safetensors"
        compose_rank64_exact(sf1, sf2, c1, c2, dst)
        info = upload_and_register(sc, rc, dst, target, 64, sname, train_unembed=False, keep_staging=False)
        info.update({"name": sname, "c1": c1, "c2": c2, "sf1": str(sf1), "sf2": str(sf2)})
        (out / f"{sname}.json").write_text(json.dumps(info, indent=2))
        dst.unlink(missing_ok=True)
        print(f"REGISTERED {sname} -> {info['sampler_weights']}", flush=True)


def cmd_compose64_svd(
    cfg: dict, sf1: Path, sf2: Path | None, sf3: Path | None,
    specs: list[str], out: Path, ctrl_norm_frac: float | None = None,
) -> None:
    """3-way (or 2-way) optimal rank-64 QR-SVD composition: c1*Base + c2*FineWeb + c3*Chat."""
    target = cfg["models"]["instruct_train"]
    out.mkdir(parents=True, exist_ok=True)
    n1 = delta_frob_norm_exact(sf1)
    n2 = delta_frob_norm_exact(sf2) if sf2 is not None else None
    n3 = delta_frob_norm_exact(sf3) if sf3 is not None else None
    print(f"NORMS: ||Base||_F={n1:.2f} | ||FineWeb||_F={n2 or 0:.2f} | ||Chat||_F={n3 or 0:.2f}", flush=True)
    sc, rc = tinker.ServiceClient(), tinker.RestClient()
    for item in specs:
        parts = item.split(":")
        assert len(parts) == 4, f"Expected name:c1:c2:c3 spec, got {item!r}"
        sname, s1, s2, s3 = parts
        c1, c3 = float(s1), float(s3)
        if s2 == "auto":
            assert sf2 is not None and ctrl_norm_frac is not None and n2, "s2='auto' requires --sf2 and --ctrl-norm-frac"
            c2 = round(-ctrl_norm_frac * c1 * (n1 / n2), 4)
        else:
            c2 = float(s2)
        adapters = [(sf1, c1)] + ([(sf2, c2)] if sf2 is not None and abs(c2) > 1e-12 else []) + ([(sf3, c3)] if sf3 is not None and abs(c3) > 1e-12 else [])
        dst = out / f"{sname}.safetensors"
        svd_meta = compose_rank64_svd(adapters, dst, target_rank=64)
        info = upload_and_register(sc, rc, dst, target, 64, sname, train_unembed=False, keep_staging=False)
        info.update({
            "name": sname, "c1": c1, "c2": c2, "c3": c3,
            "sf1": str(sf1), "sf2": str(sf2) if sf2 else None, "sf3": str(sf3) if sf3 else None,
            "norm_sf1": round(n1, 4), "norm_sf2": round(n2, 4) if n2 else None, "norm_sf3": round(n3, 4) if n3 else None,
            **svd_meta,
        })
        (out / f"{sname}.json").write_text(json.dumps(info, indent=2))
        dst.unlink(missing_ok=True)
        print(f"REGISTERED SVD-64 {sname} (c1={c1:g}, c2={c2:g}, c3={c3:g}) -> {info['sampler_weights']}", flush=True)


def main() -> None:
    os.umask(0o077)
    ensure_api_keys()
    ensure_tinker_key()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug")
    ap.add_argument("cmd", choices=["train-base", "train-fineweb", "train-chat", "graft-base", "compose64", "compose64-svd"])
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--mask-mode", default=None, choices=["full", "default", "selective", "reply_only"])
    ap.add_argument("--allow-legacy-mask", action="store_true", help="Explicit opt-in only for reproducing legacy masked runs")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr-scale", type=float, default=None)
    ap.add_argument("--sf1", type=Path, default=None)
    ap.add_argument("--sf2", type=Path, default=None)
    ap.add_argument("--sf3", type=Path, default=None)
    ap.add_argument("--ctrl-norm-frac", type=float, default=None, help="With compose64-svd s2='auto': sets c2 = -frac * c1 * ||sf1||_F / ||sf2||_F")
    ap.add_argument("--dose", type=float, default=1.0)
    ap.add_argument("--specs", default=None, help="Comma-separated name:c1:c2 (compose64) or name:c1:c2:c3 (compose64-svd)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.cmd == "train-fineweb":
        cmd_train_base(
            SimpleNamespace(slug="fineweb_240k"), cfg,
            args.data or (ROOT / ".local/book_pipeline/_shared/fineweb_240k/train.jsonl"),
            args.out or (ROOT / ".local/book_pipeline/_shared/fineweb_240k/train"),
            args.tag or "bp_fineweb240k",
            args.epochs or int(cfg["train"]["base_epochs"]),
            args.batch or int(cfg["train"]["base_batch"]),
            args.lr_scale or float(cfg["train"]["base_lr_scale"]),
        )
        return

    spec = resolve_spec(args.slug)
    pipe_dir = ROOT / ".local/book_pipeline" / spec.slug
    if args.cmd == "train-base":
        cmd_train_base(
            spec, cfg, args.data or (pipe_dir / "base_prose/train.jsonl"),
            args.out or (pipe_dir / "train/base"), args.tag or f"bp_{spec.slug}",
            args.epochs or int(cfg["train"]["base_epochs"]),
            args.batch or int(cfg["train"]["base_batch"]),
            args.lr_scale or float(cfg["train"]["base_lr_scale"]),
        )
    elif args.cmd == "train-chat":
        mode = args.mask_mode or cfg["train"]["chat_mask_mode"]
        cmd_train_chat(
            spec, cfg, args.data or (pipe_dir / "chat_native/chat_native.jsonl"),
            args.out or (pipe_dir / f"train/chat_{mode}"), args.tag or f"bp_{spec.slug}", mode,
            args.epochs or int(cfg["train"]["chat_epochs"]),
            args.batch or int(cfg["train"]["chat_batch"]),
            args.lr_scale or float(cfg["train"]["chat_lr_scale"]),
            allow_legacy_mask=args.allow_legacy_mask,
        )
    elif args.cmd == "graft-base":
        sf1 = args.sf1 or (pipe_dir / f"train/base/weights/bp_{spec.slug}_base_e1.safetensors")
        cmd_graft_base(cfg, sf1, args.dose, args.tag or f"bp_{spec.slug}_base_d{args.dose:g}", args.out or (pipe_dir / "train/samplers"))
    elif args.cmd in ("compose64", "compose64-svd"):
        sf1 = args.sf1 or (pipe_dir / f"train/base/weights/bp_{spec.slug}_base_e2.safetensors")
        mode = args.mask_mode or cfg["train"]["chat_mask_mode"]
        out = args.out or (pipe_dir / "train/samplers")
        specs = [x.strip() for x in args.specs.split(",") if x.strip()] if args.specs else [
            (
                f"bp_{spec.slug}_d{d['base']:g}_fw{int(round(d['ctrl_norm_frac']*100))}_c{d['chat']:g}:{d['base']}:auto:{d['chat']}"
                if "ctrl_norm_frac" in d else
                f"bp_{spec.slug}_d{d['base']:g}_c{d['chat']:g}:{d['base']}:{d['chat']}"
            )
            for d in cfg["train"]["doses"]
        ]
        if args.cmd == "compose64-svd" or args.sf3 is not None or any(len(s.split(":")) == 4 for s in specs):
            sf2 = args.sf2 or (ROOT / cfg["paths"]["fineweb_control_e2"])
            sf3 = args.sf3 or (pipe_dir / f"train/chat_{mode}/adapter_model.safetensors")
            frac = args.ctrl_norm_frac if args.ctrl_norm_frac is not None else float(cfg["train"].get("ctrl_norm_frac", 0.4))
            cmd_compose64_svd(cfg, sf1, sf2, sf3, specs, out, ctrl_norm_frac=frac)
        else:
            cmd_compose64(cfg, sf1, args.sf2 or (pipe_dir / f"train/chat_{mode}/adapter_model.safetensors"), specs, out)


if __name__ == "__main__":
    main()
