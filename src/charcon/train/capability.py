"""Compare the selected Inkling dose with Original on tiny-character's capability panel."""

import hashlib
import json
from pathlib import Path
from statistics import mean

from tiny_character import cap_score, checks, runlog, sandbox

from .eval_inputs import ROOT, SHARED, bank_id, baseline_name, capability_bank


def score_capability(out: Path, tag: str, done: dict, system: str | None) -> dict:
    legacy = done["capability_bank"] == bank_id(capability_bank(legacy=True))
    bank = capability_bank(legacy=legacy)
    if bank_id(bank) != done["capability_bank"]:
        raise ValueError("tiny-character bank changed since generation; use the run’s original lockfile")
    if done["fast_dev_run"]:
        bank = dict(list(bank.items())[:2])
    if len(bank) != done["capability_n"]:
        raise ValueError("Incomplete tiny-character capability suite")

    directory = out / "capability"
    rows = runlog.read_jsonl(directory / f"full_extra_{tag}_capability.jsonl")
    baseline = SHARED / baseline_name(done["capability_bank"])
    use_base = baseline.is_file() and not done["fast_dev_run"]
    base = runlog.read_jsonl(baseline) if use_base else []
    for group in [rows, base] if use_base else [rows]:
        if len(group) != len(bank) or len({r["model"] for r in group}) != 1:
            raise ValueError("Expected one complete Inkling draw per model")
        for r in group:
            cap = 48 if done["fast_dev_run"] else bank[r["item_id"]]["max_new_tokens"]
            if not legacy and not done["fast_dev_run"]:
                reserve = bank[r["item_id"]].get("reply_reserve", 1024)
                if (
                    r["gen"]["reply_reserve"] != reserve
                    or r["gen"]["max_think_tokens"] != done["max_think_tokens"]
                ):
                    raise ValueError(f"Mismatched thinking or reply budget: {r['item_id']}")
            if r["sample"] != 0 or r["gen"]["max_new_tokens"] != cap:
                raise ValueError(f"Unexpected draw or token cap: {r['item_id']}")
    for key in ("effort", "temperature", "top_p"):
        if base and len({r["gen"][key] for r in rows + base}) != 1:
            raise ValueError(f"Incompatible capability sampling: {key}")

    # WHY: prompted Inkling replaces the item system; Original must still match the unmodified bank.
    candidate = {k: dict(v, system=system) for k, v in bank.items()} if system else bank
    scored = cap_score.score_replies(rows, candidate, panel=list(candidate.values()))
    reference = cap_score.score_replies(base, bank, panel=list(bank.values())) if base else []
    original = {r["item_id"]: r["score"] for r in reference}
    drops = [r["item_id"] for r in scored if reference and r["score"] < original[r["item_id"]]]
    with (directory / "scores.jsonl").open("w") as f:
        for row in scored + reference:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
    overlap = {r["id"] for r in runlog.read_jsonl(ROOT / "configs/eval/book/canary_probe.jsonl")} & bank.keys()
    return {
        "n": len(scored),
        "mean": mean(r["score"] for r in scored),
        "lower_than_baseline": drops,
        "baseline": mean(r["score"] for r in reference) if reference else None,
        "baseline_file": baseline.name,
        "calibration_overlap": sorted(overlap),
        "bank": done["capability_bank"],
        "scorer_sha256": {
            m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (cap_score, checks, sandbox)
        },
        **{k: int(sum(r[k] for r in scored)) for k in ("cutoff", "malformed", "looped")},
    }
