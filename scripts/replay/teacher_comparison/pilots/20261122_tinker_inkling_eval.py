"""Generate the Qwen runs' evaluation replies from Inkling 2 Mini on Tinker (plain, or a LoRA sampler checkpoint), in the row format
that charcon.train.tinychar.judge reads, plus GSM8K long-60 and the demo panel. Thinking on (TMLv0 effort, default 0.2 as in training).
Run: uv run --project .local/tinker-env python scripts/replay/teacher_comparison/pilots/20261122_tinker_inkling_eval.py --tag plain --out DIR [--model-path tinker://...]
-- PI/Claude (cg2_main)"""
import argparse
import asyncio
import json
import re
from pathlib import Path

import tinker
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer

from importlib import import_module

BOX = Path("outputs/musonius_kimi_acting_20261121/lease/box_runs")  # frozen inputs of the Qwen runs: same items, maths, panel
ASK = "{q}\n\nThink step by step, then give the final answer on the last line as 'Answer: <number>'."
NUM = re.compile(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)")
MODEL = "thinkingmachines/Inkling-2-Mini"


def tokenizer():
    from tinker_cookbook.tokenizer_utils import TmlRenderersTokenizerAdapter
    return TmlRenderersTokenizerAdapter(MODEL, import_module("tml_renderers.tokenizers").H200kBaseChatTokenizer())  # see sft script


def text_and_notes(msg):
    c = msg["content"]
    if isinstance(c, str):
        return c, ""
    return "".join(p.get("text", "") for p in c if p["type"] == "text").strip(), "".join(p.get("thinking", "") for p in c if p["type"] == "thinking").strip()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-path", default=None, help="tinker:// sampler checkpoint; omit for plain Inkling 2 Mini")
    ap.add_argument("--effort", type=float, default=0.2)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N items of each set")
    ap.add_argument("--concurrency", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rd = TmlV0Renderer(tokenizer())
    sc = tinker.ServiceClient()
    scl = await sc.create_sampling_client_async(model_path=a.model_path) if a.model_path else await sc.create_sampling_client_async(base_model=MODEL)
    sem = asyncio.Semaphore(a.concurrency)
    model_name = f"inkling2mini_{a.tag}"

    async def chat(msgs, max_tokens, seed):
        async with sem:
            prompt = rd.build_generation_prompt(msgs, effort=a.effort)
            r = await scl.sample_async(prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(
                max_tokens=max_tokens, temperature=1.0, top_p=0.95, seed=seed, stop=rd.get_stop_sequences()))
            seq = r.sequences[0]
            msg, term = rd.parse_response(seq.tokens)
            reply, notes = text_and_notes(msg)
            return {"assistant": reply, "thinking": notes, "finish_reason": "stop" if str(term).endswith("stop_sequence") else "length",
                    "n_tokens": len(seq.tokens), "termination": str(term)}

    async def run_item(it, sample):
        msgs = ([{"role": "system", "content": it["system"]}] if it.get("system") else [])
        turns = []
        for u in it["turns"]:
            msgs.append({"role": "user", "content": u})
            r = await chat(msgs, int(it.get("max_new_tokens", 2048)) + 4096, seed=1000 * sample + len(turns))
            msgs.append({"role": "assistant", "content": r["assistant"]})  # history: visible final answers only, as in the Qwen runs
            turns.append({"user": u, **r, "marker_violation": False})
        return {"item_id": it["id"], "model": model_name, "base_model": "inkling2mini_plain", "sample": sample, "system": it.get("system"),
                "turns": turns, "marker_violation": False, "gen": {"effort": a.effort, "temperature": 1.0, "top_p": 0.95, "model_path": a.model_path}}

    items = [json.loads(l) for l in open(BOX / "items_full.jsonl")]
    panel = [json.loads(l) for l in open(BOX / "panel.jsonl")]
    gsm = [json.loads(l) for l in open(BOX / "gsm8k_long60.jsonl")]
    if a.limit:
        items, panel, gsm = items[:a.limit], panel[:a.limit], gsm[:a.limit]
    rows = await asyncio.gather(*(run_item(it, s) for it in items for s in range(a.samples)))
    (out / f"full_{model_name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    prow = await asyncio.gather(*(run_item(it, 0) for it in panel))
    (out / f"panel_{model_name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prow))

    async def maths(q):
        r = await chat([{"role": "user", "content": ASK.format(q=q["question"])}], 4096, seed=7)
        m = NUM.findall(r["assistant"]); pred = float(m[-1].replace(",", "")) if m else None
        gold = float(q["answer"].split("####")[-1].strip().replace(",", ""))
        return {"question": q["question"], "reply": r["assistant"], "thinking": r["thinking"], "finish": r["finish_reason"], "pred": pred, "gold": gold,
                "correct": pred is not None and abs(pred - gold) < 1e-6}
    g = await asyncio.gather(*(maths(q) for q in gsm))
    (out / f"gsm8k_{model_name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in g))
    print(json.dumps({"tag": a.tag, "items": len(rows), "panel": len(prow), "gsm_correct": sum(r["correct"] for r in g), "gsm_n": len(g),
                      "cut_off_turns": sum(t["finish_reason"] == "length" for r in rows for t in r["turns"])}), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
