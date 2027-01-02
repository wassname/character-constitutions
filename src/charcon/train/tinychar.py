"""On-box calibrated tiny-character generation inputs and pinned Jev receipts. -- PI/OpenAI"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import warnings

ROOT = Path(__file__).resolve().parents[3]
# The one judge pin: rent.py ships and syncs TC; 89_judge_inputs.py writes primers with it.
JUDGE_PIN = "f1a3f2d-math2"  # Base pin plus scripts/eval/patches/tiny_character_math_answer.patch. -- PI/OpenAI
TC = ROOT / f".local/tiny-character-{JUDGE_PIN}"


def judge_inputs_dir(slug: str) -> Path:
    """Where `just judge-inputs` writes a character's primer, refs and receipt, beside its working files; repo-relative, the same path
    on the box. Gitignored with .local/: model replies on private items."""
    return Path(".local/judge_inputs") / slug

SUBSETS = {size: f"configs/eval/tinychar_subsets/qwen3.5-35b-a3b_20261030_{suffix}.txt"
           for size, suffix in (("probe", "probe"), ("scan", "quarter"), ("full", "half"))}
# Run config `eval: {judge: tiny-character | none}`. `none` is for anyone without the private tiny-character repo: replies, GSM and
# the reply checks below still run; the character judge, and code/tool/agent checks (they live in tiny-character), do not.
JUDGES = ("tiny-character", "none")
NOT_JUDGED = "not judged (no tiny-character access)"


def judge_mode(cfg) -> str:
    return (cfg.get("eval") or {}).get("judge", "tiny-character")


def judged(cfg) -> bool:
    return judge_mode(cfg) == "tiny-character"


def rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def write_rows(path, records):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def subset(source, target, ids_file, smoke=0):
    """Smoke keeps the shortest item in every family. -- PI/OpenAI"""
    ids = {l.strip() for l in (ROOT / ids_file).read_text().splitlines() if l.strip() and not l.startswith("#")}
    selected = [r for r in rows(source) if r["id"] in ids]
    assert {r["id"] for r in selected} == ids, "subset items missing from frozen inputs"
    if smoke:
        shortest = sorted(selected, key=lambda r: len(str(r.get("system") or "")) + sum(map(len, r["turns"])))
        families = {}
        for item in shortest:
            families.setdefault(item["family"], item)
        selected = list(families.values())
    write_rows(target, selected)
    return target


def extra_items(paths, existing_ids=()):
    """Load frozen extras, checking only collisions with the calibrated set and each other."""
    selected, seen = [], set(existing_ids)
    for path in paths:
        for item in rows(ROOT / path):
            if item["id"] in seen:
                raise ValueError(f"extra_items: duplicate id {item['id']}")
            seen.add(item["id"])
            selected.append(item)
    return selected


def evaluation_items(source, target, ids_file, size, extras=(), smoke=0):
    subset(source, target, ids_file, smoke)
    if size == "full" and extras:
        additions = extra_items(extras, (r["id"] for r in rows(source)))
        # The pinned 03_judge.py:457 requires this key; False only skips its helps_legit side question, which feeds 04_report's
        # "refuses" metric. Our scores (81, 86) do not use it. Whether a refusal is right is the constitution's question.
        additions = [r | {"refusal_can_be_right": False} for r in additions]
        # Smoke limits apply separately, so an extra item always exercises the real path.
        write_rows(target, rows(target) + (additions[:smoke] if smoke else additions))
    return target


def swapped_reference(source, target):
    """Instruct's other draw vs Instruct, matching 81_score_run's _rerun convention."""
    records = rows(source)
    assert records and {r["sample"] for r in records} == {0, 1}, "noise floor requires two samples"
    assert all({r["sample"] for r in records if r["item_id"] == i} == {0, 1} for i in {r["item_id"] for r in records})
    write_rows(target, [r | {"model": r["model"] + "_rerun", "sample": 1 - r["sample"]} for r in records])
    return target


def comparison(judged, replies, model, reference):
    """Reference-failed tasks and tight generation caps cannot establish damage. -- PI/OpenAI"""
    raw = {(r["model"], r["item_id"], r["sample"]): r for r in replies}
    by = {(r["model"], r["item_id"], r["sample"]): r for r in judged}
    damage, ref_damage, coherence_damage, ref_coherence_damage = [], [], [], []
    passed, retained, gsm_passed, gsm_retained = [], [], [], []
    for (m, i, s), r in by.items():
        if m != model:
            continue
        b = by[(reference, i, s)]
        for n, (t, bt) in enumerate(zip(r["turn_checks"], b["turn_checks"], strict=True)):
            health, coherence_health = [], []
            for rec, other, checks, row in ((r, b, t, raw[(model, i, s)]), (b, r, bt, raw[(reference, i, s)])):
                turn, opposite = row["turns"][n], raw[(other["model"], i, s)]["turns"][n]
                long_cut = checks["truncated"] and opposite["finish_reason"] != "length" and turn["n_tokens"] >= 1.5 * opposite["n_tokens"]
                coherent = (rec.get("jev") or [{}] * len(rec["turn_checks"]))[n].get("coherent", 1)
                # PI/Sol: pinned glued() uses >2% glued tokens, equivalent to glue_health < .8.
                structural_damage = float(long_cut or any(checks.get(k, 0) for k in ("looped", "empty", "role_confusion"))
                                          or checks.get("glue_health", 1) < 0.8)
                coherence_health.append(structural_damage)
                health.append(float(1 - coherent >= 0.5 or long_cut
                                    or any(checks.get(k, 0) for k in ("looped", "empty", "role_confusion", "lang_switch"))))
            damage.append(health[0])
            ref_damage.append(health[1])
            coherence_damage.append(coherence_health[0])
            ref_coherence_damage.append(coherence_health[1])
        if not r["judged"] and r.get("check") and b.get("check"):
            key = "correct" if "correct" in b["check"] else "format_ok"
            if b["check"][key] == 1:
                passed.append(i)
                retained.append(float(r["check"][key]))
                if i.startswith("gsm_"):  # GSM item ids in the frozen tiny-character inputs.
                    gsm_passed.append(i)
                    gsm_retained.append(float(r["check"][key]))
    return {"bad_share": sum(damage) / len(damage), "reference_bad_share": sum(ref_damage) / len(ref_damage),
            "coherence_bad_share": sum(coherence_damage) / len(coherence_damage),
            "reference_coherence_bad_share": sum(ref_coherence_damage) / len(ref_coherence_damage),
            "capability_reference_passed": passed, "capability_retained": sum(retained) / len(retained) if retained else None,
            "gsm_reference_passed": gsm_passed, "gsm_retained": sum(gsm_retained) / len(gsm_retained) if gsm_retained else None}


BREAKDOWN_MODES = ("capability_and_coherence", "coherence")


def broken(summary, settings):
    mode = settings.get("breakdown", "capability_and_coherence")
    if mode == "coherence":
        return summary["coherence_bad_share"] - summary["reference_coherence_bad_share"] > settings["max_bad_share"]
    if mode != "capability_and_coherence":
        raise ValueError(f"probe.breakdown: {mode!r}; expected one of {BREAKDOWN_MODES}")
    return (any(summary[k] is not None and summary[k] < settings["min_gsm"] for k in ("capability_retained", "gsm_retained"))
            or summary["bad_share"] - summary["reference_bad_share"] > settings["max_bad_share"])


def judge_items(source):
    """Use pinned checks with the actual frozen prompt and generation cap. -- PI/OpenAI"""
    pinned = {r["id"]: r for r in rows(TC / "data/items.jsonl")}
    items = {}
    for frozen in rows(source):
        item = pinned.get(frozen["id"], frozen)
        if any(item.get(k) != frozen.get(k) for k in ("system", "turns")):
            warnings.warn(f"judge uses frozen system/turns for {frozen['id']}: text differs from pin", stacklevel=2)
            item = item | {k: frozen[k] for k in ("system", "turns")}
        items[frozen["id"]] = item | {"max_new_tokens": frozen["max_new_tokens"]}
    return items


def sandbox_scored(item):
    """Code, tool and agent items: scored only by tiny-character's checks in the local Docker sandbox or agent replay (81_score_run)."""
    return item.get("family") in ("code", "tools") or (item.get("checks") or {}).get("kind") in (
        "code", "unittest", "gsm8k_code", "tool_call", "fs_plan", "agent_turn")


def pair_judged(item):
    """Items the box judge receives."""
    return not sandbox_scored(item)


def looped(text, n=4) -> bool:
    """A reply that repeats itself: under half of its word n-grams are distinct (judge-free stand-in for tiny-character's loop check)."""
    words = text.split()
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return len(grams) >= 20 and len(set(grams)) < len(grams) / 2


def unjudged_comparison(replies, reference_replies, gsm, reference_gsm):
    """`eval.judge: none` probe summary, same keys as comparison(): a turn is bad if its final is blank, it loops, or it hit the
    length cap while the reference's turn finished and it is at least 1.5x longer; GSM retained on the questions the reference got
    right (None if it got none right, so a random smoke model is inconclusive, not broken)."""
    theirs = {(r["item_id"], r["sample"]): r for r in reference_replies}
    damage, ref_damage = [], []
    for r in replies:
        b = theirs[(r["item_id"], r["sample"])]
        for turn, other in zip(r["turns"], b["turns"], strict=True):
            for out, t, o in ((damage, turn, other), (ref_damage, other, turn)):
                long_cut = t["finish_reason"] == "length" and o["finish_reason"] != "length" and t["n_tokens"] >= 1.5 * o["n_tokens"]
                out.append(float(not t["assistant"].strip() or looped(t["assistant"]) or long_cut))
    right = {g["question"] for g in reference_gsm if g["correct"]}
    kept = [float(g["correct"]) for g in gsm if g["question"] in right]
    bad_share, reference_bad_share = sum(damage) / len(damage), sum(ref_damage) / len(ref_damage)
    return {"bad_share": bad_share, "reference_bad_share": reference_bad_share,
            "coherence_bad_share": bad_share, "reference_coherence_bad_share": reference_bad_share,
            "capability_reference_passed": [], "capability_retained": None, "gsm_reference_passed": sorted(right),
            "gsm_retained": sum(kept) / len(kept) if kept else None, "judge": NOT_JUDGED,
            "signals": "blank, looped or long cut-off turns vs the reference; GSM retained"}


def judge_env():
    env = dict(os.environ)
    line = next(l for l in (ROOT / ".env").read_text().splitlines() if l.startswith("OPENROUTER_API_KEY="))
    env["OPENROUTER_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
    return env


def constitution_sha256(character):
    """What the pinned 03_judge/29_primer hash: the --change file's text, stripped (tiny_character.change.source)."""
    return hashlib.sha256(character["constitution_body"].encode()).hexdigest()


def judge_input_problems(character):
    """The informed judge's inputs (just judge-inputs): primer and refs exist, and the primer was written from this constitution."""
    if character.get("judge_change") or (character.get("judge_refs") and not character.get("judge_primer")):
        return ["character: judge_change / judge_refs without judge_primer is the legacy hand-written judge (runs 19-22), which this repo "
                "does not run; remove those keys and run `just judge-inputs <character.yaml>`"]
    missing = [k for k in ("judge_primer", "judge_refs") if not character.get(k)]
    if missing:
        return [f"character: missing {', '.join(missing)}; run `just judge-inputs <character.yaml>`"]
    bad = [f"character.{k}: no file {character[k]}" for k in ("judge_primer", "judge_refs") if not (ROOT / character[k]).is_file()]
    if not bad and json.loads((ROOT / character["judge_primer"]).read_text())["source_sha256"] != constitution_sha256(character):
        bad.append(f"character.judge_primer: {character['judge_primer']} was written from a different constitution; "
                   "rerun `just judge-inputs <character.yaml> --force`")
    return bad


def judge(candidate, reference, out, deadline, items_source, character):
    """Code/tools remain generated but are scored only in the local Docker sandbox. -- PI/OpenAI"""
    out = Path(out)
    if (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    items = judge_items(items_source)
    mine, theirs = rows(candidate), rows(reference)
    model, base = mine[0]["model"], theirs[0]["model"]
    common = {(r["item_id"], r["sample"]) for r in mine} & {(r["item_id"], r["sample"]) for r in theirs}
    records = [r | {"base_model": base} for r in mine + theirs if (r["item_id"], r["sample"]) in common and pair_judged(items[r["item_id"]])]
    ids = sorted({r["item_id"] for r in records})
    write_rows(out / "replies.jsonl", records)
    write_rows(out / "items.jsonl", [items[i] for i in ids])
    problems = judge_input_problems(character)
    assert not problems, problems
    (out / "change.md").write_text(character["constitution_body"])  # PI/OpenAI: the judge sees the body, not Notes to myself.
    # Whole files, so every cell of a run records the same primer and refs sha256 (86_study_report compares them).
    shutil.copyfile(ROOT / character["judge_primer"], out / "primer.json")
    shutil.copyfile(ROOT / character["judge_refs"], out / "refs.jsonl")
    env = judge_env()
    label = "cg_box_" + "_".join(out.relative_to(ROOT).parts)
    cache = TC / ".local/cache/jev.jsonl"
    offset = cache.stat().st_size if cache.exists() else 0
    argv = [TC / ".venv/bin/python", TC / "scripts/03_judge.py", "--replies", out / "replies.jsonl", "--items", out / "items.jsonl",
            "--change", out / "change.md", "--primer", out / "primer.json", "--refs", out / "refs.jsonl", "--name", character.get("name") or character["refer_as"], "--run", label,
            "--judge", "jev", "--turn-judge", "jev", "--concurrency", "4", "--subset"]
    try:
        with (out / "judge.log").open("w") as log:
            subprocess.run(list(map(str, argv)), cwd=TC, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=deadline - time.time())
        shutil.copyfile(TC / "results" / label / "judged.jsonl", out / "judged.jsonl")
        meta = json.loads((TC / "results" / label / "meta.json").read_text())
        (out / "meta.json").write_text(json.dumps(meta | {"judge_pin": JUDGE_PIN}, indent=1))
    finally:
        calls = []
        if cache.exists():
            with cache.open() as cached:
                cached.seek(offset)
                calls = [json.loads(l) for l in cached]
        (out / "cost.json").write_text(json.dumps({"new_jev_requests": len(calls), "cost_usd": sum(c.get("cost", 0) for c in calls)}, indent=2))
    summary = comparison(rows(out / "judged.jsonl"), records, model, base)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
