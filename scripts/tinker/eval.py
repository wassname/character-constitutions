"""Evaluate Inkling 2 models on Tinker (plain, prompted, trained, or trained+prompted 2x2) using the frozen Musonius items,
demo panel, and GSM8K long-60. Stores full prompt, notes, reply, termination, effort, and model metadata per row.

Run: uv run --project .local/tinker-env python scripts/tinker/eval.py \
       --model thinkingmachines/Inkling-2-Small --tag plain --out DIR --effort 0.7 [--model-path tinker://...] [--system-file PATH]
-- AGY/Gemini, 2026-12-12
"""
import argparse
import asyncio
import importlib
import json
import os
import re
import time
from pathlib import Path

import tinker
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.tokenizer_utils import TmlRenderersTokenizerAdapter, get_tokenizer

BOX = Path("outputs/musonius_kimi_acting_20261121/lease/box_runs")
ASK = "{q}\n\nThink step by step, then give the final answer on the last line as 'Answer: <number>'."
NUM = re.compile(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)")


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


def maths_prediction(turn: dict) -> float | None:
    # The renderer can put unfinished notes, including tentative answers, in assistant. — PI/OpenAI
    if turn['malformed'] or turn['finish_reason'] != 'stop' or not turn['thinking']:
        return None
    matches = NUM.findall(turn['assistant'])
    return float(matches[-1].replace(',', '')) if matches else None


async def main() -> None:
    ensure_tinker_key()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Small")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ref-tag", default="plain")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-path", default=None, help="tinker:// sampler checkpoint; omit for plain base_model")
    ap.add_argument("--system-file", default=None, help="Optional constitution/system text prepended to system prompt (for 2x2 prompted cells)")
    ap.add_argument("--effort", type=float, default=0.7)
    ap.add_argument("--samples", type=int, default=2, help="Samples per character item")
    ap.add_argument("--panel-samples", type=int, default=5, help="Repeated samples per demo panel prompt")
    ap.add_argument("--max-thinking-plus-reply", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0, help="Smoke: first N items of each set")
    ap.add_argument("--skip-gsm", action="store_true")
    ap.add_argument("--dose-probe", action="store_true", help="Short generations and the first four GSM items ordinary Mini got right")
    ap.add_argument("--confirm-probe", action="store_true", help="Repeat the same probe after a cutoff using the normal generation caps")
    ap.add_argument("--skip-full", action="store_true")
    ap.add_argument("--skip-panel", action="store_true")
    ap.add_argument("--extra-items", nargs="*", default=[], help="Optional extra item JSONL files (e.g. configs/eval/extra/site_demos.jsonl), written to full_extra_<tag>.jsonl")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--resume-extra", action="store_true", help="Save each extra draw immediately; require identical inputs on resume")
    ap.add_argument("--save-chat-tokens", action="store_true", help="Keep prompt and completion IDs for auditing malformed chat output")
    a = ap.parse_args()

    if a.confirm_probe:
        assert a.dose_probe
    short_probe = a.dose_probe and not a.confirm_probe
    if a.dose_probe:
        assert a.skip_full and a.skip_panel and not a.limit and not a.skip_gsm
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sys_prefix = Path(a.system_file).read_text().strip() if a.system_file else None
    rd = TmlV0Renderer(tokenizer_for(a.model))
    sc = tinker.ServiceClient()
    scl = await sc.create_sampling_client_async(model_path=a.model_path) if a.model_path else await sc.create_sampling_client_async(base_model=a.model)
    sem = asyncio.Semaphore(a.concurrency)
    t0 = time.time()

    async def chat(msgs: list[dict], max_tokens: int, seed: int) -> dict:
        async with sem:
            prompt = rd.build_generation_prompt(msgs, effort=a.effort)
            r = await scl.sample_async(
                prompt=prompt,
                num_samples=1,
                sampling_params=tinker.SamplingParams(max_tokens=max_tokens, temperature=1.0, top_p=0.95, seed=seed, stop=rd.get_stop_sequences()),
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
                **({"prompt_ids": prompt.to_ints(), "completion_ids": seq.tokens} if a.save_chat_tokens else {}),
                "request": {"messages": list(msgs), "seed": seed, "max_tokens": max_tokens, "effort": a.effort,
                            "temperature": 1.0, "top_p": 0.95, "model": a.model, "model_path": a.model_path},
                "malformed": "malformed" in term_s.lower(),
            }

    def prepend_sys(item_sys: str | None) -> str | None:
        if sys_prefix and item_sys:
            return f"{sys_prefix}\n\n---\n\n{item_sys}"
        return sys_prefix or item_sys

    async def run_item(it: dict, sample: int) -> dict:
        sys_txt = prepend_sys(it.get("system"))
        msgs = [{"role": "system", "content": sys_txt}] if sys_txt else []
        turns = []
        for u in it["turns"]:
            msgs.append({"role": "user", "content": u})
            budget = max(a.max_thinking_plus_reply, int(it.get("max_new_tokens", 2048)) + 6144)
            r = await chat(msgs, 2048 if short_probe else budget, seed=1000 * sample + len(turns))
            msgs.append({"role": "assistant", "content": r["assistant"]})
            turns.append({"user": u, **r, "marker_violation": r["malformed"]})
        gen_meta = {"base_model_id": a.model, "model_path": a.model_path, "effort": a.effort, "temperature": 1.0, "top_p": 0.95, "system_file": a.system_file}
        if sys_prefix is not None:
            gen_meta["variant_system_prompt"] = sys_prefix
        return {
            "item_id": it["id"],
            "model": a.tag,
            "base_model": a.ref_tag,
            "sample": sample,
            "system": it.get("system"),
            **({"generation_system": sys_txt} if sys_prefix is not None else {}),
            "turns": turns,
            "marker_violation": any(t["marker_violation"] for t in turns),
            "gen": gen_meta,
        }

    items = [json.loads(l) for l in open(BOX / "items_full.jsonl")]
    panel = [json.loads(l) for l in open(BOX / "panel.jsonl")]
    gsm = [json.loads(l) for l in open(BOX / "gsm8k_long60.jsonl")]
    if a.dose_probe:
        gsm = [gsm[i] for i in (0, 1, 2, 4)]
    if a.limit:
        items, panel, gsm = items[:a.limit], panel[:a.limit], gsm[:a.limit]

    rows = []
    if not a.skip_full:
        rows = await asyncio.gather(*(run_item(it, s) for it in items for s in range(a.samples)))
        (out / f"full_full_{a.tag}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    prow = []
    if not a.skip_panel:
        prow = await asyncio.gather(*(run_item(it, s) for it in panel for s in range(a.panel_samples)))
        (out / f"full_panel_{a.tag}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prow))

    erow = []
    if a.extra_items:
        extras = [json.loads(l) for p in a.extra_items for l in open(p) if l.strip()]
        async def extra(index: int, sample: int) -> dict:
            item = extras[index]
            if not a.resume_extra:
                return await run_item(item, sample)
            folder = out / f"extra_{a.tag}_draws"
            folder.mkdir(exist_ok=True)
            path = folder / f"{index:04}_{sample}.json"
            inputs = dict(item=item, sample=sample, system=sys_prefix, args=vars(a))
            if path.exists():
                saved = json.loads(path.read_text())
                if saved['inputs'] != inputs:
                    raise ValueError(f"Different sampling request for {path}")
                return saved['row']
            row = await run_item(item, sample)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(inputs=inputs, row=row), ensure_ascii=False))
            tmp.replace(path)
            print('saved', item['id'], sample, flush=True)
            return row

        erow = await asyncio.gather(*(extra(i, s) for i in range(len(extras)) for s in range(a.samples)))
        (out / f"full_extra_{a.tag}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in erow))

    g = []
    if not a.skip_gsm:
        async def maths(q: dict) -> dict:
            msgs = ([{"role": "system", "content": sys_prefix}] if sys_prefix else []) + [{"role": "user", "content": ASK.format(q=q["question"])}]
            r = await chat(msgs, 4096 if short_probe else 6144, seed=7)
            pred = maths_prediction(r)
            gold = float(q["answer"].split("####")[-1].strip().replace(",", ""))
            return {"question": q["question"], "request": r["request"], "reply": r["assistant"], "thinking": r["thinking"], "finish": r["finish_reason"],
                    **({k: r[k] for k in ("prompt_ids", "completion_ids", "malformed")} if a.save_chat_tokens else {}),
                    "termination": r["termination"], "pred": pred, "gold": gold, "correct": pred is not None and abs(pred - gold) < 1e-6}
        g = await asyncio.gather(*(maths(q) for q in gsm))
        (out / f"full_gsm8k_{a.tag}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in g))

    all_turns = [t for r in rows + prow + erow for t in r["turns"]]
    notes_lens = sorted(len(t["thinking"]) for t in all_turns)
    summary = {
        "tag": a.tag,
        "model": a.model,
        "model_path": a.model_path,
        "effort": a.effort,
        "items": len(rows),
        "panel_rows": len(prow),
        "extra_rows": len(erow),
        "gsm_correct": sum(r["correct"] for r in g),
        "gsm_n": len(g),
        "gsm_cut_off": sum(r["finish"] != "stop" for r in g),
        "gsm_blank": sum(not r["reply"].strip() for r in g),
        "turns": len(all_turns),
        "cut_off_turns": sum(t["finish_reason"] == "length" for t in all_turns),
        "malformed_turns": sum(t["malformed"] for t in all_turns),
        "blank_turns": sum(not t["assistant"] for t in all_turns),
        "median_notes_chars": notes_lens[len(notes_lens) // 2] if notes_lens else 0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(summary), flush=True)
    with (out / "eval_summary.jsonl").open("a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
