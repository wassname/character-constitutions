"""Tinker-native Base -> Instruct LoRA grafting for Inkling 2 Mini.

1. Trains a LoRA on `thinkingmachines/Inkling-2-Mini-Base` (same TMLv0 chat tokens, effort,
   schedule, and data as direct SFT in `scripts/tinker/sft.py`).
2. Exports the Base LoRA via `save_weights_external()` + `get_external_weights_urls()` and
   downloads `adapter_model.safetensors` locally.
3. For each requested graft dose (e.g. 0.5, 1.0, 1.5), scales every `*.lora_B.*` tensor by
   `dose` on CPU (exact linear scaling of delta-W = (alpha/r) * (dose * B) @ A), preserving
   dtypes and safetensors metadata.
4. Uploads each scaled adapter onto `thinkingmachines/Inkling-2-Mini:peft:65536:free` via
   `external_weights_upload_start()` -> PUT -> `external_weights_upload_finish()` ->
   `create_training_client_from_state()` -> `save_weights_for_sampler()`, yielding sampler
   checkpoints ready for `$0` evaluation with `scripts/tinker/eval.py`.

Run:
  .local/tinker-env/.venv/bin/python scripts/tinker/graft.py \\
    --data data/train/musonius-inkling2small-3/chat.jsonl \\
    --out outputs/musonius_inkling2mini_graft_20261212 \\
    --doses 0.5,1.0,1.5

-- AGY/Gemini, 2026-12-12
"""
import argparse
import json
import math
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

import tinker
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.supervised.common import compute_mean_nll, datum_from_model_input_weights

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft import default_lr, ensure_tinker_key, to_messages, tokenizer_for


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as f:
        total = 0
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    tmp.replace(dst)
    print(f"downloaded {dst} ({total:,} bytes)", flush=True)


def scale_lora_safetensors(src: Path, dst: Path, dose: float) -> None:
    if abs(dose - 1.0) < 1e-9:
        if src.resolve() != dst.resolve():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
        return
    tensors = {}
    with safe_open(str(src), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        scaled = 0
        for k in f.keys():
            t = f.get_tensor(k)
            if ".lora_B." in k:
                t = (t.float() * dose).to(t.dtype)
                scaled += 1
            tensors[k] = t
    assert scaled > 0, f"No .lora_B. tensors found in {src}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst), metadata=metadata)
    print(f"scaled {scaled} lora_B tensors by dose={dose} -> {dst}", flush=True)


def upload_and_register(
    sc: tinker.ServiceClient,
    rc: tinker.RestClient,
    safetensors_path: Path,
    target_model: str,
    rank: int,
    sampler_name: str,
    train_unembed: bool = True,
) -> dict:
    size = safetensors_path.stat().st_size
    up = rc.external_weights_upload_start(
        base_model=target_model,
        lora_config=tinker.LoraConfig(rank=rank, train_unembed=train_unembed),
    ).result()
    u = up.urls["adapter_model.safetensors"]
    t0 = time.time()
    with safetensors_path.open("rb") as f:
        data = f.read()
    req = urllib.request.Request(u.url, data=data, method="PUT")
    for k, v in u.headers.items():
        req.add_header(k, v)
    req.add_header("Content-Length", str(size))
    with urllib.request.urlopen(req, timeout=1800) as resp:
        status = resp.status
    assert 200 <= status < 300, f"PUT failed with status {status}"
    print(f"uploaded {safetensors_path.name} ({size:,} B) in {time.time() - t0:.1f}s -> HTTP {status}", flush=True)
    fin = rc.external_weights_upload_finish(up.upload_id).result()
    ext_upload_path = fin.tinker_path
    print(f"upload_finish: {ext_upload_path}", flush=True)
    tc = sc.create_training_client_from_state(ext_upload_path).result()
    sw = tc.save_weights_for_sampler(name=sampler_name).result()
    print(f"registered sampler weights: {sw.path}", flush=True)
    try:
        rc.delete_checkpoint_from_tinker_path(ext_upload_path).result()
        print(f"cleaned up staging external_weights: {ext_upload_path}", flush=True)
    except Exception as e:
        print(f"warning: could not delete staging {ext_upload_path}: {e}", flush=True)
    return {
        "sampler_weights": sw.path,
        "external_upload": ext_upload_path,
        "target_model": target_model,
        "rank": rank,
        "sampler_name": sampler_name,
    }


def main() -> None:
    ensure_tinker_key()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, nargs="+", help="One or more JSONL files (chat.jsonl or plain-text docs rows.jsonl)")
    ap.add_argument("--mode", choices=("chat", "docs"), default="chat", help="chat: TMLv0 supervised chat; docs: plain-text next-token completion on Base")
    ap.add_argument("--extra-text-file", default=None, help="Optional extra plain-text/markdown file (e.g. constitution) split by '## ' headings into docs mode")
    ap.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini-Base")
    ap.add_argument("--target-model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work-dir", default=".local/inkling_graft_tinker")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lr-scale", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--effort", type=float, default=0.7)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--doses", default="0.5,1.0,1.5")
    ap.add_argument("--tag-prefix", default="graft", help="Prefix for sampler_weights names (e.g. graft, graft_docs, graft_docchat)")
    ap.add_argument("--no-train-unembed", action="store_true", help="Freeze unembed/lm_head so Base LoRA trains only mlp+attn and leaves Instruct's delimiter head untouched")
    ap.add_argument("--init-state", default=None, help="Optional Tinker state checkpoint (e.g. Stage 1 Base docs state) to continue training from")
    ap.add_argument("--save-state-name", default=None, help="Optional Tinker state checkpoint name to save after Base training (for Stage 2 continuation)")
    ap.add_argument("--from-local-safetensors", default=None, help="Skip training and graft from an existing local adapter_model.safetensors")
    a = ap.parse_args()
    train_unembed = not a.no_train_unembed

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    sc = tinker.ServiceClient()
    rc = tinker.RestClient()

    raw_adapter = work / "base_epoch_final.safetensors"
    train_meta: dict = {}

    if a.from_local_safetensors:
        raw_adapter = Path(a.from_local_safetensors)
        assert raw_adapter.exists(), raw_adapter
    else:
        peak_lr = a.lr if a.lr is not None else default_lr(a.base_model) * a.lr_scale
        rows = [json.loads(l) for p in a.data for l in open(p) if l.strip()]
        tok = tokenizer_for(a.base_model)
        data = []
        truncated = 0
        if a.mode == "chat":
            renderer = TmlV0Renderer(tok)
            for r in rows:
                mi, w = renderer.build_supervised_example(to_messages(r), effort=a.effort)
                if mi.length > a.max_length:
                    truncated += 1
                data.append(datum_from_model_input_weights(mi, w, a.max_length))
        else:
            texts = [r["text"] for r in rows if r.get("text", "").strip()]
            if a.extra_text_file:
                body = Path(a.extra_text_file).read_text().strip()
                # Split on level-2 headings so long constitutions never truncate at max_length
                parts = [p.strip() for p in body.split("\n## ") if p.strip()]
                texts.extend(parts[0:1] + ["## " + p for p in parts[1:]])
            eos = getattr(tok, "eos_token_id", None)
            for t in texts:
                ids = tok.encode(t)
                if eos is not None and (not ids or ids[-1] != eos):
                    ids = ids + [eos]
                if len(ids) > a.max_length:
                    truncated += 1
                mi = tinker.ModelInput.from_ints(ids)
                w = torch.ones(len(ids), dtype=torch.float32)
                data.append(datum_from_model_input_weights(mi, w, a.max_length))
        tot_tokens = sum(d.model_input.length for d in data)
        print(
            f"BASE TRAIN mode={a.mode} model={a.base_model} init_state={a.init_state} examples={len(data)} tokens={tot_tokens:,} "
            f"truncated={truncated} peak_lr={peak_lr:.6g} epochs={a.epochs} batch={a.batch} effort={a.effort} train_unembed={train_unembed}",
            flush=True,
        )

        if a.init_state:
            tc = sc.create_training_client_from_state(a.init_state).result()
        else:
            tc = sc.create_lora_training_client(base_model=a.base_model, rank=a.rank, train_unembed=train_unembed).result()
        steps_per_epoch = math.ceil(len(data) / a.batch)
        total_steps = steps_per_epoch * a.epochs
        warmup = max(1, total_steps // 20)
        rng = random.Random(a.seed)
        log = (out / "base_train_log.jsonl").open("a")
        step = 0
        t0 = time.time()
        for epoch in range(a.epochs):
            order = list(range(len(data)))
            rng.shuffle(order)
            for i in range(0, len(order), a.batch):
                batch = [data[j] for j in order[i : i + a.batch]]
                if step < warmup:
                    mult = (step + 1) / warmup
                else:
                    mult = max(0.05, (total_steps - step) / max(1, total_steps - warmup))
                cur_lr = peak_lr * mult
                fb = tc.forward_backward(batch, loss_fn="cross_entropy")
                op = tc.optim_step(tinker.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8))
                res = fb.result()
                op.result()
                nll = compute_mean_nll([o["logprobs"] for o in res.loss_fn_outputs], [d.loss_fn_inputs["weights"] for d in batch])
                rec = {"epoch": epoch + 1, "step": step + 1, "of": total_steps, "lr": round(cur_lr, 8), "nll_per_token": round(nll, 5), "elapsed_s": round(time.time() - t0, 1)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
                step += 1

        state_path = None
        if a.save_state_name:
            st = tc.save_state(name=a.save_state_name).result()
            state_path = st.path
            print("SAVED BASE STATE:", state_path, flush=True)

        ext = tc.save_weights_external(name=f"{a.tag_prefix}_base_e{a.epochs}").result()
        print("SAVED EXTERNAL BASE WEIGHTS:", ext.path, flush=True)
        urls = rc.get_external_weights_urls(ext.path).result().urls
        download_file(urls["adapter_config.json"], work / "adapter_config.json")
        download_file(urls["adapter_model.safetensors"], raw_adapter)
        train_meta = {
            "mode": a.mode,
            "base_model": a.base_model,
            "init_state": a.init_state,
            "saved_state": state_path,
            "data": a.data,
            "extra_text_file": a.extra_text_file,
            "examples": len(data),
            "tokens": tot_tokens,
            "truncated": truncated,
            "peak_lr": peak_lr,
            "epochs": a.epochs,
            "batch": a.batch,
            "effort": a.effort,
            "rank": a.rank,
            "train_unembed": train_unembed,
            "seed": a.seed,
            "base_external_weights": ext.path,
            "local_adapter": str(raw_adapter),
        }
        (out / "base_train_summary.json").write_text(json.dumps(train_meta, indent=2) + "\n")

    doses = [float(x.strip()) for x in a.doses.split(",") if x.strip()]
    grafted = {}
    for dose in doses:
        tag = f"{a.tag_prefix}_e{a.epochs}_d{dose:g}"
        scaled_path = work / f"{tag}.safetensors"
        scale_lora_safetensors(raw_adapter, scaled_path, dose)
        info = upload_and_register(sc, rc, scaled_path, a.target_model, a.rank, sampler_name=tag, train_unembed=train_unembed)
        info["dose"] = dose
        info["epoch"] = a.epochs
        info["effort"] = a.effort
        info["train_unembed"] = train_unembed
        grafted[tag] = info
        (out / f"{tag}.json").write_text(json.dumps(info, indent=2) + "\n")
        if scaled_path != raw_adapter and scaled_path.exists():
            scaled_path.unlink()

    summary = {"train": train_meta, "grafted": grafted}
    (out / "graft_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("GRAFT COMPLETE:", json.dumps(grafted, indent=2), flush=True)


if __name__ == "__main__":
    main()
