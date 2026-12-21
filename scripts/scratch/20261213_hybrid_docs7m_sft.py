"""Praxis §3.1 / Li MSM+AFT hybrid on Inkling 2 Mini ($0 training on Tinker :free):
Starts from our already-trained 6.84M plain-text Base doc graft adapter
(.local/inkling_large_docs_graft/base_epoch_final.safetensors, rank=32, train_unembed=False),
loads it onto thinkingmachines/Inkling-2-Mini:peft:65536:free via create_training_client_from_state,
and runs 4-epoch direct Instruct SFT on the exact 300 musonius-inkling2small-9 chats.

Equation: theta_I + Delta_docs7m_Base + Delta_sft_300|docs7m (all on Instruct after graft).
Saves ONLY epoch4 sampler weights to keep Tinker checkpoint storage slim.

-- AGY/Gemini, 2026-12-13
"""
import argparse
import json
import math
import random
import sys
import time
import urllib.request
from pathlib import Path

import tinker
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.supervised.common import compute_mean_nll, datum_from_model_input_weights

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tinker"))
from graft import download_file
from sft import default_lr, ensure_tinker_key, to_messages, tokenizer_for


def main() -> None:
    ensure_tinker_key()
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-safetensors", default=".local/inkling_large_docs_graft/base_epoch_final.safetensors")
    ap.add_argument("--data", default="data/train/musonius-inkling2small-9/chat.jsonl")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--out", default="outputs/musonius_inkling2mini_hybrid_docs7m_sft_20261213")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--effort", type=float, default=0.7)
    ap.add_argument("--lr-scale", type=float, default=0.5)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export", action="store_true", help="also download the final adapter (PEFT safetensors + config) into --out")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sf = Path(a.init_safetensors)
    assert sf.exists(), sf

    sc = tinker.ServiceClient()
    rc = tinker.RestClient()

    # 1. Upload Base plain-text docs7m adapter onto Instruct (:free) as initial state
    size = sf.stat().st_size
    up = rc.external_weights_upload_start(
        base_model=a.model,
        lora_config=tinker.LoraConfig(rank=a.rank, train_unembed=False),
    ).result()
    u = up.urls["adapter_model.safetensors"]
    t0 = time.time()
    req = urllib.request.Request(u.url, data=sf.read_bytes(), method="PUT")
    for k, v in u.headers.items():
        req.add_header(k, v)
    req.add_header("Content-Length", str(size))
    with urllib.request.urlopen(req, timeout=1800) as resp:
        assert 200 <= resp.status < 300, resp.status
    print(f"Uploaded init adapter {sf} ({size:,} B) in {time.time()-t0:.1f}s", flush=True)
    ext_path = rc.external_weights_upload_finish(up.upload_id).result().tinker_path
    print(f"Staging external weights: {ext_path}", flush=True)
    tc = sc.create_training_client_from_state(ext_path).result()
    print("Created live Instruct training client initialized at theta_I + Delta_docs7m_Base!", flush=True)
    try:
        rc.delete_checkpoint_from_tinker_path(ext_path).result()
        print(f"Deleted staging external weights: {ext_path}", flush=True)
    except Exception as e:
        print(f"Warning deleting staging {ext_path}: {e}", flush=True)

    # 2. Build exact same supervised chat dataset as sft_m9_e4
    peak_lr = default_lr(a.model) * a.lr_scale
    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    rd = TmlV0Renderer(tokenizer_for(a.model))
    data = []
    truncated = 0
    for r in rows:
        mi, w = rd.build_supervised_example(to_messages(r), effort=a.effort)
        if mi.length > a.max_length:
            truncated += 1
        data.append(datum_from_model_input_weights(mi, w, a.max_length))
    tot_tokens = sum(d.model_input.length for d in data)
    print(
        f"HYBRID SFT model={a.model} init={sf} examples={len(data)} tokens={tot_tokens:,} "
        f"truncated={truncated} peak_lr={peak_lr:.6g} epochs={a.epochs} batch={a.batch} effort={a.effort}",
        flush=True,
    )

    steps_per_epoch = math.ceil(len(data) / a.batch)
    total_steps = steps_per_epoch * a.epochs
    warmup = max(1, total_steps // 20)
    rng = random.Random(a.seed)
    log = (out / "train_log.jsonl").open("w")
    step = 0
    t_train = time.time()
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
            rec = {"epoch": epoch + 1, "step": step + 1, "of": total_steps, "lr": round(cur_lr, 8), "nll_per_token": round(nll, 5), "elapsed_s": round(time.time() - t_train, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if (step + 1) % 10 == 0 or step == 0 or step + 1 == total_steps:
                print(json.dumps(rec), flush=True)
            step += 1

    sw = tc.save_weights_for_sampler(name="hybrid_docs7m_sft_e4").result()
    info = {
        "epoch": a.epochs,
        "step": step,
        "sampler_weights": sw.path,
        "model": a.model,
        "init_safetensors": str(sf),
        "effort": a.effort,
        "peak_lr": peak_lr,
        "rank": a.rank,
        "train_unembed": False,
        "data": a.data,
        "tokens": tot_tokens,
    }
    if a.export:  # only external_weights checkpoints can be downloaded; sampler weights cannot -- PI/DeepSeek
        ext = tc.save_weights_external(name="final_export").result()
        urls = rc.get_external_weights_urls(ext.path).result().urls
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            download_file(urls[name], out / name)
        info["export"] = {"external_weights": ext.path, "files": sorted(urls)}
    (out / "epoch4.json").write_text(json.dumps(info, indent=2) + "\n")
    print("HYBRID COMPLETE:", json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
