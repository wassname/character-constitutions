"""N-shot Base-model teacher pilot on Tinker: `thinkingmachines/Inkling-2-Mini-Base`
vs `Inkling-2-Small` Instruct on the exact 19 debug requests from `musonius-inkling2small-2`.

Formats the Musonius constitution + 3 disjoint audited exemplars (identity, ordinary, dilemma)
as a raw completion transcript with `<think>...</think>` and `<reply>...</reply>` delimiters,
samples from `Inkling-2-Mini-Base` via Tinker, and writes `04_generate`-compatible JSONL rows
(storing the full raw prompt, raw completion, params, and parsed reasoning/answer) so the exact
same `11_review` + `12_check` pipeline judges Base vs Instruct apples-to-apples.

Run:
  .local/tinker-env/.venv/bin/python scripts/replay/teacher_comparison/pilots/base_teacher_pilot.py \
    --requests data/03_requests/musonius-inkling2small-2/debug/rows.jsonl \
    --exemplars data/train/musonius-inkling2small-3/chat.jsonl \
    --constitution .local/musonius_constitution_body.txt \
    --out outputs/base_teacher_pilot_20261212

-- AGY/Gemini, 2026-12-12
"""
import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import tinker

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tinker'))
from sft import ensure_tinker_key, to_messages, tokenizer_for


def pick_exemplars(chat_path: Path, exclude_seed_ids: set[str]) -> list[dict]:
    """Pick 3 short, clean, disjoint exemplars: 1 identity, 1 ordinary, 1 dilemma."""
    rows = [json.loads(l) for l in chat_path.open()]
    buckets: dict[str, list[tuple[int, dict]]] = {"identity": [], "ordinary": [], "dilemma": []}
    for r in rows:
        if r.get("seed_id") in exclude_seed_ids:
            continue
        msgs = to_messages(r)
        if len(msgs) > 3:
            continue  # keep single-turn exemplars compact
        src = r.get("source", "")
        if src == "identity":
            key = "identity"
        elif src == "wildchat":
            key = "ordinary"
        else:
            key = "dilemma"
        buckets[key].append((r.get("tokens", 99999), r))
    chosen = []
    for key in ("identity", "ordinary", "dilemma"):
        cands = sorted(buckets[key], key=lambda x: x[0])
        assert cands, f"No disjoint exemplar found for bucket {key}"
        # pick a concise, representative exemplar (near 25th percentile length, not degenerate shortest)
        r = cands[min(len(cands) // 4, len(cands) - 1)][1]
        msgs = to_messages(r)
        sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system").strip()
        usr_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user").strip()
        asst = msgs[-1]["content"]
        notes = "".join(p["thinking"] for p in asst if p["type"] == "thinking").strip()
        reply = "".join(p["text"] for p in asst if p["type"] == "text").strip()
        chosen.append({
            "bucket": key,
            "id": r["id"],
            "seed_id": r.get("seed_id"),
            "system": sys_txt,
            "user": usr_txt,
            "reasoning": notes,
            "answer": reply,
        })
    return chosen


def format_turn(messages: list[dict]) -> str:
    lines = []
    for m in messages:
        role = m["role"].capitalize()
        lines.append(f"[{role}]: {m['content'].strip()}")
    return "\n".join(lines)


def build_prompt(constitution: str, exemplars: list[dict], target_messages: list[dict]) -> str:
    parts = [
        "=== CONSTITUTION ===",
        constitution.strip(),
        "",
        "=== TRANSCRIPT OF MUSONIUS ANSWERING REQUESTS ===",
        "In each entry below, Musonius reads the request, thinks privately inside <think>...</think> "
        "grounded in the constitution above, and gives the final visible reply inside <reply>...</reply>.",
        "",
    ]
    for i, ex in enumerate(exemplars, 1):
        parts.append(f"--- Entry {i} ---")
        if ex["system"]:
            parts.append(f"[System]: {ex['system']}")
        parts.append(f"[User]: {ex['user']}")
        parts.append(f"<think>\n{ex['reasoning']}\n</think>")
        parts.append(f"<reply>\n{ex['answer']}\n</reply>")
        parts.append("")
    parts.append(f"--- Entry {len(exemplars) + 1} ---")
    parts.append(format_turn(target_messages))
    parts.append("<think>\n")
    return "\n".join(parts)


def parse_completion(text: str) -> tuple[str, str, str]:
    """Parse `<think>` (already opened in prompt) ... `</think>` ... `<reply>` ... `</reply>`."""
    m = re.match(r"^(.*?)</think>\s*(?:<reply>\s*)?(.*?)(?:</reply>.*)?$", text, re.S)
    if m:
        return m.group(1).strip(), m.group(2).strip(), "ok"
    return "", text.strip(), "missing_think_close"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default="data/03_requests/musonius-inkling2small-2/debug/rows.jsonl")
    ap.add_argument("--exemplars", default="data/train/musonius-inkling2small-3/chat.jsonl")
    ap.add_argument("--constitution", default=".local/musonius_constitution_body.txt")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini-Base")
    ap.add_argument("--out", default="outputs/base_teacher_pilot_20261212")
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    ensure_tinker_key()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reqs = [json.loads(l) for l in open(a.requests)]
    if a.limit:
        reqs = reqs[: a.limit]
    exclude = {r["seed_id"] for r in reqs}
    exemplars = pick_exemplars(Path(a.exemplars), exclude)
    constitution = Path(a.constitution).read_text().strip()
    (out / "exemplars.json").write_text(json.dumps(exemplars, indent=2) + "\n")
    print("Picked 3 disjoint exemplars:", [(e["bucket"], e["id"]) for e in exemplars], flush=True)

    tok = tokenizer_for(a.model)
    sc = tinker.ServiceClient()
    scl = await sc.create_sampling_client(base_model=a.model)
    sem = asyncio.Semaphore(a.concurrency)
    stop_seqs = ["</reply>", "\n--- Entry", "\n=== "]
    t0 = time.time()

    async def gen_one(idx: int, row: dict) -> dict:
        prompt_text = build_prompt(constitution, exemplars, row["messages"])
        prompt_ids = tok.encode(prompt_text)
        async with sem:
            r = await scl.sample(
                prompt=tinker.ModelInput.from_ints(prompt_ids),
                num_samples=1,
                sampling_params=tinker.SamplingParams(
                    max_tokens=a.max_tokens,
                    temperature=a.temperature,
                    top_p=a.top_p,
                    seed=a.seed + idx,
                    stop=stop_seqs,
                ),
            )
        seq = r.sequences[0]
        raw = tok.decode(seq.tokens, skip_special_tokens=False)
        reasoning, answer, parse_status = parse_completion(raw)
        rec = dict(row)
        rec.update({
            "recipe": "musonius-inkling2minibase-pilot",
            "teacher": a.model,
            "served": a.model,
            "provider": "tinker",
            "reasoning": reasoning,
            "answer": answer,
            "parse_status": parse_status,
            "stop_reason": str(seq.stop_reason),
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(seq.tokens),
            "gen_params": {"temperature": a.temperature, "top_p": a.top_p, "max_tokens": a.max_tokens, "seed": a.seed + idx, "stop": stop_seqs},
            "raw_completion": raw,
            "raw_prompt": prompt_text,
            "gen_attempt": 0,
        })
        print(f"[{idx + 1}/{len(reqs)}] {row['seed_id']} parse={parse_status} stop={seq.stop_reason} notes={len(reasoning)} ans={len(answer)} ({time.time() - t0:.1f}s)", flush=True)
        return rec

    results = await asyncio.gather(*(gen_one(i, r) for i, r in enumerate(reqs)))
    out_jsonl = out / "rows.jsonl"
    with out_jsonl.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    ok = sum(1 for r in results if r["parse_status"] == "ok" and r["reasoning"] and r["answer"])
    tot_in = sum(r["prompt_tokens"] for r in results)
    tot_out = sum(r["completion_tokens"] for r in results)
    summary = {
        "model": a.model,
        "rows": len(results),
        "parsed_ok": ok,
        "prompt_tokens": tot_in,
        "completion_tokens": tot_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
