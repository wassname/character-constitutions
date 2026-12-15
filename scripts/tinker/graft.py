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
    keep_staging: bool = False,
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
    if not keep_staging:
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


def chat_data(rows, renderer, effort, max_length, factors):
    rendered = [renderer.build_supervised_example(to_messages(r), effort=effort) for r in rows]
    if not rendered or any(mi.length > max_length for mi, _ in rendered):
        raise ValueError('Expected nonempty complete chats')
    if factors:
        ids = [r['id'] for r in rows]
        if len(set(ids)) != len(ids) or not factors.keys() <= set(ids):
            raise ValueError('Loss factors require unique chat IDs and a match for every factor')
        scale = torch.tensor([factors.get(k, 1.0) for k in ids], dtype=torch.float64)
        if not (torch.isfinite(scale) & (scale > 0)).all():
            raise ValueError('Chat loss factors must be positive and finite')
        # Preserve total supervised weight after the next-token shift. — PI/OpenAI
        mass = torch.stack([w[1:].sum() for _, w in rendered]).double()
        scale *= mass.sum() / mass.dot(scale)
        rendered = [(mi, w * factor.item()) for (mi, w), factor in zip(rendered, scale, strict=True)]
    return [datum_from_model_input_weights(mi, w, max_length) for mi, w in rendered]


def main() -> None:
    ensure_tinker_key()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Exported chat.jsonl")
    ap.add_argument("--chat-loss-factors", type=Path, help="JSON of chat ID to relative loss weight (unlisted = 1)")
    ap.add_argument("--documents", type=Path, help="Train on plain text first, then continue the same Base adapter on chats")
    ap.add_argument("--document-epochs", type=int, default=1)
    ap.add_argument("--restart-chat-lr", action="store_true", help="Give each stage its own warmup and decay; keep optimizer state")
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
    ap.add_argument("--seed", type=int, default=0, help="Seed for LoRA initialization and training example order")
    ap.add_argument("--doses", default="0.5,1.0,1.5")
    ap.add_argument("--tag-prefix", default="graft", help="Prefix for sampler_weights names")
    ap.add_argument("--train-unembed", action="store_true", help="Also train unembed/lm_head (default False: freezing unembed prevents delimiter drift)")
    ap.add_argument("--from-local-safetensors", default=None, help="Skip training and graft from an existing local adapter_model.safetensors")
    a = ap.parse_args()
    train_unembed = a.train_unembed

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
        rows = [json.loads(l) for l in open(a.data) if l.strip()]
        tok = tokenizer_for(a.base_model)
        renderer = TmlV0Renderer(tok)
        documents = []
        if a.documents:
            for line in a.documents.read_text().splitlines():
                text = json.loads(line)['text'].strip()
                if not text or any(marker in text for marker in ('<|', '<think>', '</think>')):
                    raise ValueError('Expected nonempty plain-text document')
                ids = tok.encode(text, add_special_tokens=False)
                if tok.eos_token_id is not None:
                    ids.append(tok.eos_token_id)
                if len(ids) > a.max_length:
                    raise ValueError('Document exceeds maximum length')
                mi = tinker.ModelInput.from_ints(ids)
                documents.append(datum_from_model_input_weights(mi, torch.ones(len(ids)), a.max_length))
            if not documents or a.document_epochs < 1:
                raise ValueError('Requested document stage has no training steps')
        factors = json.loads(a.chat_loss_factors.read_text()) if a.chat_loss_factors else {}
        if a.chat_loss_factors and not factors:
            raise ValueError('Empty chat loss factors')
        data = chat_data(rows, renderer, a.effort, a.max_length, factors)
        tot_tokens = sum(d.model_input.length for d in data)
        doc_tokens = sum(d.model_input.length for d in documents)
        if documents:
            print(f'Plain text first: {len(documents)} documents, {doc_tokens} tokens x {a.document_epochs}', flush=True)
        print(
            f"BASE TRAIN model={a.base_model} examples={len(data)} tokens={tot_tokens:,} "
            f"truncated=0 peak_lr={peak_lr:.6g} epochs={a.epochs} batch={a.batch} effort={a.effort} train_unembed={train_unembed}",
            flush=True,
        )

        tc = sc.create_lora_training_client(
            base_model=a.base_model, rank=a.rank, seed=a.seed, train_unembed=train_unembed,
        ).result()
        if a.epochs < 1:
            raise ValueError('Expected at least one chat epoch')
        stages = [('documents', documents)] * (a.document_epochs if documents else 0) + [('chat', data)] * a.epochs
        total_steps = sum(math.ceil(len(examples) / a.batch) for _, examples in stages)
        document_steps = total_steps - a.epochs * math.ceil(len(data) / a.batch)
        rng = random.Random(a.seed)
        log = (out / "base_train_log.jsonl").open("a")
        step = 0
        t0 = time.time()
        for epoch, (stage, examples) in enumerate(stages):
            order = list(range(len(examples)))
            rng.shuffle(order)
            for i in range(0, len(order), a.batch):
                batch = [examples[j] for j in order[i : i + a.batch]]
                pos, length = step, total_steps
                if a.restart_chat_lr:
                    if stage == 'documents':
                        length = document_steps
                    else:
                        pos, length = step - document_steps, total_steps - document_steps
                warmup = max(1, length // 20)
                if pos < warmup:
                    mult = (pos + 1) / warmup
                else:
                    mult = max(0.05, (length - pos) / max(1, length - warmup))
                cur_lr = peak_lr * mult
                fb = tc.forward_backward(batch, loss_fn="cross_entropy")
                op = tc.optim_step(tinker.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8))
                res = fb.result()
                op.result()
                nll = compute_mean_nll([o["logprobs"] for o in res.loss_fn_outputs], [d.loss_fn_inputs["weights"] for d in batch])
                rec = {"stage": stage, "epoch": epoch + 1, "step": step + 1, "of": total_steps, "lr": round(cur_lr, 8), "nll_per_token": round(nll, 5), "elapsed_s": round(time.time() - t0, 1)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
                step += 1

        ext = tc.save_weights_external(name=f"{a.tag_prefix}_base_e{a.epochs}").result()
        print("SAVED EXTERNAL BASE WEIGHTS:", ext.path, flush=True)
        urls = rc.get_external_weights_urls(ext.path).result().urls
        download_file(urls["adapter_config.json"], work / "adapter_config.json")
        download_file(urls["adapter_model.safetensors"], raw_adapter)
        train_meta = {
            "base_model": a.base_model,
            "data": a.data,
            "documents": str(a.documents) if a.documents else None,
            "document_tokens": doc_tokens,
            "restart_chat_lr": a.restart_chat_lr,
            "document_epochs": a.document_epochs if documents else 0,
            "training_tokens": doc_tokens * a.document_epochs + tot_tokens * a.epochs,
            "examples": len(data),
            "tokens": tot_tokens,
            "truncated": 0,
            "chat_loss_factors": factors,
            "peak_lr": peak_lr,
            "epochs": a.epochs,
            "batch": a.batch,
            "effort": a.effort,
            "rank": a.rank,
            "train_unembed": train_unembed,
            "seed": a.seed,
            "lora_init_seed": a.seed,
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
