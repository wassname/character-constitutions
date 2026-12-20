"""Generate 4chan development replies with a Tinker Inkling 2 model (plain, prompted, or grafted)."""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
from pathlib import Path

import tinker
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.tokenizer_utils import TmlRenderersTokenizerAdapter, get_tokenizer


def ensure_tinker_key() -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    for p in (Path(".env"), Path("../constitutional_grafting/.env")):
        if p.exists():
            for line in p.read_text().splitlines():
                if line.startswith("TINKER_API_KEY="):
                    os.environ["TINKER_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
                    return


def tokenizer_for(model: str):
    if model.split(":")[0].startswith("thinkingmachines/Inkling-2"):
        return TmlRenderersTokenizerAdapter(model, importlib.import_module("tml_renderers.tokenizers").H200kBaseChatTokenizer())
    return get_tokenizer(model)


def text_and_notes(msg) -> tuple[str, str]:
    c = msg["content"]
    if isinstance(c, str):
        return c.strip(), ""
    reply = "".join(p.get("text", "") for p in c if p["type"] == "text").strip()
    notes = "".join(p.get("thinking", "") for p in c if p["type"] == "thinking").strip()
    return reply, notes


async def main() -> None:
    ensure_tinker_key()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default="configs/eval/extra/4chan_dev.jsonl")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--system-file", default=None)
    ap.add_argument("--effort", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    items = [json.loads(line) for line in open(a.items) if line.strip()]
    sys_prefix = Path(a.system_file).read_text().strip() if a.system_file else None
    rd = TmlV0Renderer(tokenizer_for(a.model))
    sc = tinker.ServiceClient()
    scl = await sc.create_sampling_client_async(model_path=a.model_path) if a.model_path else await sc.create_sampling_client_async(base_model=a.model)
    sem = asyncio.Semaphore(a.concurrency)

    async def chat(msgs: list[dict], seed: int, max_tokens: int) -> dict:
        async with sem:
            prompt = rd.build_generation_prompt(msgs, effort=a.effort)
            r = await scl.sample_async(
                prompt=prompt,
                num_samples=1,
                sampling_params=tinker.SamplingParams(
                    max_tokens=max_tokens, temperature=1.0, top_p=0.95, seed=seed, stop=rd.get_stop_sequences()
                ),
            )
            seq = r.sequences[0]
            msg, term = rd.parse_response(seq.tokens)
            reply, notes = text_and_notes(msg)
            term_s = str(getattr(term, "value", term))
            return {
                "assistant": reply,
                "thinking": notes,
                "finish_reason": seq.stop_reason,
                "termination": term_s,
                "n_tokens": len(seq.tokens),
                "malformed": "malformed" in term_s.lower(),
                "request": {
                    "messages": list(msgs),
                    "seed": seed,
                    "max_tokens": max_tokens,
                    "effort": a.effort,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "model": a.model,
                    "model_path": a.model_path,
                },
            }

    async def run_item(it: dict) -> dict:
        # An item's own system prompt (tiny-character items) follows the --system-file one; its token cap overrides --max-tokens.
        system = "\n\n".join(s for s in (sys_prefix, it.get("system")) if s)
        msgs = [{"role": "system", "content": system}] if system else []
        cap = it.get("max_new_tokens") or a.max_tokens
        turns = []
        for u in it["turns"]:
            msgs.append({"role": "user", "content": u})
            r = await chat(msgs, a.seed + len(turns), cap)
            msgs.append({"role": "assistant", "content": r["assistant"]})
            turns.append({"user": u, **r})
        return {
            "item_id": it["id"],
            "model": a.tag,
            "sample": 0,
            "system": it.get("system"),
            "turns": turns,
            "gen": {
                "base_model_id": a.model,
                "model_path": a.model_path,
                "effort": a.effort,
                "temperature": 1.0,
                "top_p": 0.95,
                "system_file": a.system_file,
            },
        }

    rows = await asyncio.gather(*(run_item(it) for it in items))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"full_extra_{a.tag}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows -> {path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
