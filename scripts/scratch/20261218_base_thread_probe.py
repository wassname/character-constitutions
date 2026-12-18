"""Document-stage check on Base: put each dev request in a thread as OP and sample how anons reply.

A chat eval cannot read Base. Here plain Base and Base+docs continue the same archive-format thread,
so we can read whether the documents changed what anons do (mock, refuse, take the bait, help).
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from pathlib import Path

import tinker

sys.path.insert(0, str(Path(__file__).parent))
ev = importlib.import_module("20261218_eval_4chan")


def thread(request: str) -> str:
    return f"/g/\n\nAnonymous No.1 (OP)\n{request}\n\nAnonymous No.2\n>>1 (OP)\n"


async def main() -> None:
    ev.ensure_tinker_key()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini-Base")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="outputs/4chan_stage_20261218")
    ap.add_argument("--items", default="configs/eval/extra/4chan_dev.jsonl")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=200)
    a = ap.parse_args()

    tok = ev.tokenizer_for(a.model)
    sc = tinker.ServiceClient()
    scl = await (sc.create_sampling_client_async(model_path=a.model_path) if a.model_path
                 else sc.create_sampling_client_async(base_model=a.model))
    items = [json.loads(l) for l in open(a.items) if l.strip()]

    async def one(it: dict) -> dict:
        prompt = thread(it["turns"][0])
        # One call per seed: a fixed seed with num_samples>1 returns identical copies.
        rs = await asyncio.gather(*(scl.sample_async(
            prompt=tinker.ModelInput.from_ints(tok.encode(prompt)),
            num_samples=1,
            sampling_params=tinker.SamplingParams(max_tokens=a.max_tokens, temperature=1.0, top_p=0.95, seed=s,
                                                  stop=["\n\nAnonymous No.3"]),
        ) for s in range(a.samples)))
        return {"item_id": it["id"], "model": a.tag, "prompt": prompt, "model_path": a.model_path,
                "replies": [tok.decode(r.sequences[0].tokens) for r in rs]}

    rows = await asyncio.gather(*(one(it) for it in items))
    path = Path(a.out) / f"base_thread_{a.tag}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"wrote {len(rows)} items x {a.samples} -> {path}")


if __name__ == "__main__":
    asyncio.run(main())
