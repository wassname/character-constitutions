"""On-policy LoRA SFT for Inkling 2 models on Tinker from exported chat.jsonl.

Follows tinker-cookbook's official Inkling guide (skills/inkling/SKILL.md + lr_multipliers.json):
- Explicit TMLv0 effort matching teacher generation & test-time eval (e.g. 0.7 for medium, 0.9 for high)
- H200kBaseChatTokenizer (cookbook 0.6.1 workaround for Inkling-2-Mini/Small)
- Calibrated LoRA LRs (rank=32, linear decay with warmup, AdamW beta1=0.9/beta2=0.95)
- Deterministic per-epoch shuffling so sources (identity, ordinary, dilemmas) are mixed across steps
- Saves a sampler checkpoint after every epoch so we can compare epochs cleanly.

Run: uv run --project .local/tinker-env python scripts/tinker/sft.py --data DATA --model MODEL --out DIR [--effort 0.7] [--tiny]
-- AGY/Gemini, 2026-12-12
"""
import argparse
import importlib
import json
import math
import os
import random
import re
import time
from pathlib import Path

import tinker
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.supervised.common import compute_mean_nll, datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import TmlRenderersTokenizerAdapter, get_tokenizer

# From tinker-cookbook/tinker_cookbook/lr_multipliers.json (reference_lr = 7.5e-4)
CALIBRATED_LRS = {
    "thinkingmachines/Inkling-2-Mini": 7.5e-4 * 0.72,       # 5.4e-4
    "thinkingmachines/Inkling-2-Mini-Base": 7.5e-4 * 0.63,  # 4.725e-4
    "thinkingmachines/Inkling-2-Small": 7.5e-4 * 0.57,      # 4.275e-4
}

TURN = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>", re.S)


def ensure_tinker_key() -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    path = Path(__file__).resolve().parents[2] / '.env'
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith('TINKER_API_KEY='):
                key = line.split('=', 1)[1].strip().strip("\"'")
                if key:
                    os.environ['TINKER_API_KEY'] = key
                    return
    raise RuntimeError('Set TINKER_API_KEY in the environment or this project’s .env')


def tokenizer_for(model: str):
    if model.split(":")[0].startswith("thinkingmachines/Inkling-2"):
        return TmlRenderersTokenizerAdapter(model, importlib.import_module("tml_renderers.tokenizers").H200kBaseChatTokenizer())
    return get_tokenizer(model)


def to_messages(row: dict) -> list[dict]:
    prompt = "".join(s["text"] for s in row["segments"] if not s["label"])
    target = "".join(s["text"] for s in row["segments"] if s["label"])
    msgs = [{"role": r, "content": c} for r, c in TURN.findall(prompt)]
    m = re.fullmatch(r"<think>\n(.*?)\n</think>\n\n(.*)<\|im_end\|>", target, re.S)
    assert m, f"Unexpected target format in {row.get('id')}: {target[:200]}"
    notes, reply = m.group(1).strip(), m.group(2).strip()
    assert notes and reply, f"Empty notes or reply in {row.get('id')}"
    return msgs + [{"role": "assistant", "content": [{"type": "thinking", "thinking": notes}, {"type": "text", "text": reply}]}]


def sampled_example(renderer, row, effort):
    """Preserve sampled token splits, but require the same TML text and message boundaries. — PI/OpenAI"""
    user, answer = to_messages(row)
    prompt = renderer.build_generation_prompt([user], effort=effort).to_ints()
    mi, w = renderer.build_supervised_example([user, answer], effort=effort)
    canonical = mi.to_ints()[len(prompt):]
    assert user['role'] == 'user' and mi.to_ints()[:len(prompt)] == prompt
    assert w.tolist() == [0]*len(prompt) + [1]*len(canonical)
    sampled = row['completion_ids']
    if sampled != canonical:
        assert renderer.tokenizer.decode(sampled) == renderer.tokenizer.decode(canonical), row['id']
        assert renderer.parse_response(sampled) == renderer.parse_response(canonical), row['id']
        mi = tinker.ModelInput.from_ints(prompt + sampled)
        w = w.new_tensor([0]*len(prompt) + [1]*len(sampled))
    return mi, w


def default_lr(model: str) -> float:
    base = model.split(":")[0]
    if base not in CALIBRATED_LRS:
        raise ValueError(f"No calibrated LR for {base}; pass --lr explicitly")
    return CALIBRATED_LRS[base]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Small")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="Peak LR; defaults to tinker-cookbook calibrated LR * lr_scale")
    ap.add_argument("--lr-scale", type=float, default=0.5, help="Scale on calibrated LR for small-batch SFT (default 0.5)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--effort", type=float, default=0.7, help="TMLv0 effort (0.7=medium, 0.9=high); must match teacher & eval")
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true", help="2 rows, 1 step, 1 sample smoke check")
    ap.add_argument("--for-compose64", action="store_true", help="Match the December document LoRA: no output head, save only the final sampler and export its rank-32 weights")
    a = ap.parse_args()
    ensure_tinker_key()
    if a.for_compose64 and (a.rank != 32 or a.model != 'thinkingmachines/Inkling-2-Mini:peft:65536:free'):
        ap.error('compose64 requires a rank-32 Mini Instruct :free adapter')

    peak_lr = a.lr if a.lr is not None else default_lr(a.model) * a.lr_scale
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(a.data)]
    if a.tiny:
        rows, a.epochs, a.batch = rows[:2], 1, 2

    renderer = TmlV0Renderer(tokenizer_for(a.model))
    data = []
    truncated = 0
    for r in rows:
        if a.for_compose64 and 'completion_ids' in r:
            mi, w = sampled_example(renderer, r, a.effort)
            if mi.length > a.max_length:
                raise ValueError(f"{r['id']}: would truncate {mi.length} tokens")
        else:
            mi, w = renderer.build_supervised_example(to_messages(r), effort=a.effort)
        if mi.length > a.max_length:
            truncated += 1
        data.append(datum_from_model_input_weights(mi, w, a.max_length))
    tot_tokens = sum(d.model_input.length for d in data)
    print(f"model={a.model} examples={len(data)} tokens={tot_tokens:,} truncated={truncated} peak_lr={peak_lr:.6g} epochs={a.epochs} batch={a.batch} effort={a.effort}", flush=True)

    sc = tinker.ServiceClient()
    tc = sc.create_lora_training_client(base_model=a.model, rank=a.rank, train_unembed=not a.for_compose64).result()

    steps_per_epoch = math.ceil(len(data) / a.batch)
    total_steps = steps_per_epoch * a.epochs
    warmup = max(1, total_steps // 20)
    rng = random.Random(a.seed)

    log = (out / "train_log.jsonl").open("a")
    step = 0
    t0 = time.time()
    checkpoints = []
    for epoch in range(a.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for i in range(0, len(order), a.batch):
            batch = [data[j] for j in order[i:i + a.batch]]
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
        if a.for_compose64 and epoch + 1 != a.epochs:
            continue
        sampler = tc.save_weights_for_sampler(f"epoch{epoch + 1}").result().path
        ckpt = {"epoch": epoch + 1, "step": step, "sampler_weights": sampler, "model": a.model, "effort": a.effort, "peak_lr": peak_lr, "rank": a.rank, "data": a.data}
        checkpoints.append(ckpt)
        (out / f"epoch{epoch + 1}.json").write_text(json.dumps(ckpt, indent=2) + "\n")
        print("SAVED:", json.dumps(ckpt), flush=True)

    (out / "summary.json").write_text(json.dumps({"args": vars(a), "peak_lr": peak_lr, "examples": len(data), "tokens": tot_tokens, "truncated": truncated, "checkpoints": checkpoints}, indent=2) + "\n")

    if a.for_compose64:
        from graft import download_file

        rc = tinker.RestClient()
        external = tc.save_weights_external(name='chat_rank32').result().path
        print('Staging chat adapter:', external, flush=True)
        try:
            urls = rc.get_external_weights_urls(external).result().urls
            for name in ('adapter_config.json', 'adapter_model.safetensors'):
                download_file(urls[name], out / name)
        finally:
            rc.delete_checkpoint_from_tinker_path(external).result()

    if a.tiny:
        scl = sc.create_sampling_client(model_path=checkpoints[-1]["sampler_weights"]).result()
        prompt = renderer.build_generation_prompt([{"role": "user", "content": "Who are you?"}], effort=a.effort)
        r = scl.sample(prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(max_tokens=1024, temperature=1.0, stop=renderer.get_stop_sequences())).result()
        msg, term = renderer.parse_response(r.sequences[0].tokens)
        print("TINY SAMPLE:", term, json.dumps(msg, default=str)[:500], flush=True)


if __name__ == "__main__":
    main()
