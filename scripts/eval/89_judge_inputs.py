"""The informed judge's one-off inputs for a character: .local/judge_inputs/<slug>/primer.json, refs.jsonl and receipt.json.

tiny-character's recipe (pin tinychar.JUDGE_PIN):
1. prompted first run: our Instruct (on OpenRouter, the run template's instruct.openrouter; thinking on, Qwen sampling, seed0) answers every
   judged item of the full evaluation (template inputs filtered by tinychar.SUBSETS["full"], plus --extra-items) twice: with the
   rendered constitution as system prompt (first_changed; an item's own system prompt follows after a rule) and without (first_base);
2. the pinned 03_judge scores those pairs with Opus and with Jev, both shown the full constitution (--change);
3. the pinned 29_primer.py has Opus write the guide, the not-list and a reason per pair -> primer.json and refs.jsonl.
The box judge then passes --change <constitution> --primer --refs (tinychar.judge). Outputs hold model replies on private items and
sit beside the working files (first-run replies, both judge runs, logs), gitignored with .local/.

--limit N and --item-ids select diagnostic subsets; --seed requests an independent response draw. Defaults use the full pool and seed0.
Subset packages are not full-pool calibration evidence; the box judges items without a refs row with the guide alone. -- PI/OpenAI

usage: uv run python scripts/eval/89_judge_inputs.py characters/<slug>/character.yaml [--extra-items P ...] [--limit N] [--force]
-- PI/Claude (opus-5-5)
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from charcon.character import load_character  # noqa: E402
from charcon.data.model_requests import IncompleteResponseError, message_parts, request_messages, send_cached_request  # noqa: E402
from charcon.train.tinychar import (JUDGE_PIN, SUBSETS, TC, constitution_sha256, evaluation_items, judge_env, judge_inputs_dir,  # noqa: E402
                                     judge_items, pair_judged, rows, write_rows)

from charcon.train.sampling import sampling_params

TEMPLATE = yaml.safe_load((ROOT / "configs/runs/character_template.yaml").read_text())
MODEL = TEMPLATE["instruct"]["openrouter"]  # our θ_I, served by OpenRouter
PARAMS = sampling_params() | {"seed": 0, "reasoning": {"enabled": True, "max_tokens": 4096}, "provider": {"require_parameters": True}}
STRONG, CHEAP = "anthropic/claude-opus-5.5", "jev"


def answer(cache, item, system, model, *, seed=0):
    """One on-policy dialogue: each user turn is sent with the model's own earlier replies."""
    messages, turns = ([{"role": "system", "content": system}] if system else []), []
    for user in item["turns"]:
        messages.append({"role": "user", "content": user})
        params = PARAMS | sampling_params(item) | {"seed": seed}
        request = request_messages(MODEL, messages, params | {"max_tokens": item["max_new_tokens"] + PARAMS["reasoning"]["max_tokens"]})
        try:
            record = send_cached_request(cache, request, context={"step": "judge_inputs", "item": item["id"], "model": model},
                                         finish_reasons=("stop", "length"))
        except IncompleteResponseError as e:
            # An empty reply (thinking ran to the cap, or the model stopped with no content) is recorded as an empty reply, as for
            # any evaluated model, not a failed call. -- PI/DeepSeek
            if e.finish_reason not in ("stop", "length"):
                raise
            record = {"request": request, "response": e.response}
        body = record["response"]
        reply, thinking, cost = message_parts(record)  # this repo reads every reply with its hidden reasoning (test_data_pipeline)
        turns.append({"user": user, "assistant": reply, "finish_reason": body["choices"][0]["finish_reason"],
                      "n_tokens": body["usage"]["completion_tokens"] - body["usage"]["completion_tokens_details"]["reasoning_tokens"],
                      "total_completion_tokens": body["usage"]["completion_tokens"], "original_answer_cap": item["max_new_tokens"], "thinking": thinking,
                      "provider": body.get("provider"), "served_model": body.get("model"), "cost": cost})
        messages.append({"role": "assistant", "content": reply})
    return {"item_id": item["id"], "model": model, "base_model": "first_base", "sample": 0, "system": item["system"], "turns": turns,
            "gen": {"model": MODEL, **params, "token_count_method": "provider completion tokens minus reported reasoning tokens; not boundary-retokenized"}}


def pinned(script, args, log, research_context=None):
    command = [str(TC / ".venv/bin/python")]
    if research_context:
        command += [str(ROOT / "scripts/eval/research_context.py"), str(research_context)]
    command += [str(TC / "scripts" / script), *map(str, args)]
    with log.open("w") as f:
        subprocess.run(command, cwd=TC, env=judge_env(), stdout=f, stderr=subprocess.STDOUT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("character", type=Path)
    ap.add_argument("--extra-items", nargs="+", default=[], help="frozen contributor item pools, as given to run-character")
    ap.add_argument("--limit", type=int, default=0, help="diagnostic subsets only: the N shortest judged items")
    ap.add_argument("--item-ids", type=Path, help="diagnostic subset: newline-separated frozen item IDs")
    ap.add_argument("--force", action="store_true", help="replace existing primer.json/refs.jsonl")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="independent response draw for judge validation; the guide's first run defaults to seed0")
    ap.add_argument("--stop-after", choices=("first", "strong", "cheap"), help="pause for cost/output review before the next paid stage; exact requests stay cached")
    ap.add_argument("--strong", default=STRONG, help="strong first-run judge; Anthropic's filter can refuse Opus judging another model's replies, so a non-Anthropic model may be needed")
    ap.add_argument("--primer-model", default=STRONG, help="model that writes the guide and not-list (and reasons unless --reasons-model is set)")
    ap.add_argument("--primer-script", type=Path, help="compatible guide writer script; does not change the evaluation judge pin")
    ap.add_argument("--reasons-model", help="separate per-pair writer; requires a --primer-script supporting --reasons-model and --purpose-file")
    ap.add_argument("--research-context", type=Path, help="true who/what/why study context, prepended to scorer/guide chat calls only")
    args = ap.parse_args()
    if args.reasons_model and not args.primer_script:
        ap.error("--reasons-model requires an explicit compatible --primer-script")
    if args.primer_script and not (ROOT / args.primer_script).is_file():
        ap.error(f"primer script not found: {args.primer_script}")
    path = (ROOT / args.character).resolve()
    character = load_character(path)
    slug = path.parent.name
    out = ROOT / judge_inputs_dir(slug)
    if any((out / f).exists() for f in ("primer.json", "refs.jsonl", "receipt.json")) and not args.force:
        raise SystemExit(f"{out} already has judge inputs; pass --force to replace them")
    out.mkdir(parents=True, exist_ok=True)
    research_context = None
    if args.research_context:
        context = args.research_context.read_text().strip()
        assert context, "research context must not be empty"
        research_context = out / "research_context.txt"
        research_context.write_text(context + "\n")

    source = ROOT / TEMPLATE["inputs"] / "items.jsonl"
    evaluation_items(source, out / "items_full.jsonl", SUBSETS["full"], "full", args.extra_items)
    items = [it for it in judge_items(out / "items_full.jsonl").values() if it["judged"] and pair_judged(it)]
    if args.item_ids:
        wanted = set(args.item_ids.read_text().splitlines())
        assert wanted and wanted <= {it["id"] for it in items}, "requested IDs missing from judged item pool"
        items = [it for it in items if it["id"] in wanted]
    if args.limit:
        items = sorted(items, key=lambda r: len(str(r.get("system") or "")) + sum(map(len, r["turns"])))[:args.limit]
    write_rows(out / "items.jsonl", items)
    constitution = character["constitution_body"]  # PI/OpenAI: the first run and judges see the body, not Notes to myself.
    (out / "change.md").write_text(constitution)

    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    jobs = [(it, constitution + (f"\n\n---\n\n{it['system']}" if it["system"] else ""), "first_changed") for it in items]
    jobs += [(it, it["system"], "first_base") for it in items]
    with ThreadPoolExecutor(args.concurrency) as pool:
        first = list(pool.map(lambda job: answer(cache, *job, seed=args.seed), jobs))
    write_rows(out / "first.jsonl", first)
    turns = [t for r in first for t in r["turns"]]
    print(f"first run: {len(first)} dialogues, {len(turns)} turns, ${sum(t['cost'] for t in turns):.3f}", flush=True)
    if args.stop_after == "first":
        return

    runs = {}
    for name, judge in (("strong", args.strong), ("cheap", CHEAP)):
        label = f"cg_judge_inputs_{slug}_{name}"
        pinned("03_judge.py", ["--replies", out / "first.jsonl", "--items", out / "items.jsonl", "--change", out / "change.md",
                               "--name", character.get("name") or character["refer_as"], "--run", label, "--judge", judge, "--turn-judge", "jev", "--concurrency", "8",
                               "--subset"], out / f"judge_{name}.log", research_context)
        runs[name] = out / name
        runs[name].mkdir(exist_ok=True)
        for f in ("judged.jsonl", "meta.json"):
            shutil.copyfile(TC / "results" / label / f, runs[name] / f)
        stage_cost = json.loads((runs[name] / "meta.json").read_text())
        print(f"{name} judge: ${stage_cost['cost_pair'] + stage_cost['cost_jev']:.3f} including cache", flush=True)
        if args.stop_after == name:
            return
    primer_script = (ROOT / args.primer_script).resolve() if args.primer_script else TC / "scripts/29_primer.py"
    primer_args = ["--change", out / "change.md", "--items", out / "items.jsonl", "--replies", out / "first.jsonl",
                   "--strong", runs["strong"], "--cheap", runs["cheap"], "--out-primer", out / "primer.json",
                   "--out-refs", out / "refs.jsonl", "--model", args.primer_model]
    if args.reasons_model:
        primer_args += ["--reasons-model", args.reasons_model]
        if research_context:
            primer_args += ["--purpose-file", research_context]
    pinned(primer_script, primer_args, out / "primer.log", research_context)

    primer = json.loads((out / "primer.json").read_text())
    assert primer["source_sha256"] == constitution_sha256(character)
    score = {name: {r["item_id"]: r["on_target"] for r in rows(d / "judged.jsonl") if r["model"] == "first_changed"} for name, d in runs.items()}
    meta = {name: json.loads((d / "meta.json").read_text()) for name, d in runs.items()}
    ids = sorted(score["strong"])
    receipt = {
        "author": "PI/Claude (opus-5-5) via scripts/eval/89_judge_inputs.py", "character": str(path.relative_to(ROOT)),
        "constitution_sha256": constitution_sha256(character), "judge_pin": JUDGE_PIN,
        "research_context": research_context.read_text().strip() if research_context else None,
        "items": {"source": str(source.relative_to(ROOT)), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "subset": SUBSETS["full"], "extra_items": args.extra_items, "limit": args.limit, "judged_items": len(items),
                  "requested_item_ids": sorted(wanted) if args.item_ids else None},
        "first_run": {"model": MODEL, "params": PARAMS | {"seed": args.seed}, "samples": 1,
                      "system": "first_changed: the rendered constitution, then '---' and the item's own system prompt if any; first_base: the item's own",
                      "served_models": Counter(t["served_model"] for t in turns), "providers": Counter(t["provider"] for t in turns),
                      "finish_reasons": Counter(t["finish_reason"] for t in turns), "turns_with_thinking": sum(bool(t["thinking"].strip()) for t in turns)},
        "judges": {"strong": args.strong, "cheap": CHEAP, "turn_judge": "jev", "primer_model": primer["model"],
                   "reasons_model": args.reasons_model or primer["model"]},
        "primer_writer": {"script": str(primer_script), "script_sha256": hashlib.sha256(primer_script.read_bytes()).hexdigest()},
        "costs_usd": {"first_run": sum(t["cost"] for t in turns),
                      **{f"judge_{name}": m["cost_pair"] + m["cost_jev"] for name, m in meta.items()}, "primer": primer["cost"]},
        "pairs": len(ids),
        "strong_tie_share": sum(score["strong"][i] == 0 for i in ids) / len(ids),
        "strong_mean": sum(score["strong"].values()) / len(ids), "cheap_mean": sum(score["cheap"].values()) / len(ids),
        "strong_vs_cheap_opposite_sign": sum(score["strong"][i] * score["cheap"][i] < 0 for i in ids),
        "guide_words": len(primer["guide"].split()), "not_words": len(primer["not"].split()),
    }
    receipt["costs_usd"]["total"] = sum(receipt["costs_usd"].values())
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({k: receipt[k] for k in ("costs_usd", "pairs", "strong_tie_share", "strong_mean", "cheap_mean", "strong_vs_cheap_opposite_sign")}, indent=1))
    print(f"wrote {out}/primer.json, refs.jsonl, receipt.json; read the guide and not-list: {out}/primer.log")
    print(f"character YAML: judge_primer: {judge_inputs_dir(slug) / 'primer.json'}, judge_refs: {judge_inputs_dir(slug) / 'refs.jsonl'}")


if __name__ == "__main__":
    main()
