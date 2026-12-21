"""Whole-row source quotas and first-draft yield estimates. -- PI/OpenAI"""
import math
from collections import Counter

from ..pipe import read_jsonl, stage_dir


def source_targets(count: int, weights: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation; source names break equal remainders."""
    if count < 0 or not weights or any(w <= 0 for w in weights.values()):
        raise ValueError(f"invalid source allocation: count={count}, weights={weights}")
    exact = {s: count * w / sum(weights.values()) for s, w in weights.items()}
    targets = {s: math.floor(n) for s, n in exact.items()}
    for s in sorted(weights, key=lambda s: (-(exact[s] - targets[s]), s))[:count - sum(targets.values())]:
        targets[s] += 1
    return targets


def decision_targets(count: int, weights: dict[str, float], fixed: dict[str, int]) -> dict[str, int]:
    """Reserve whole-row class quotas, then divide the remainder between neutral sources. -- PI/OpenAI"""
    if fixed.keys() & (weights.keys() | {"wildchat", "identity", "fromc"}):
        raise ValueError("fixed decision sources must be separate from weighted and special sources")
    if any(type(n) is not int or n < 0 for n in fixed.values()):
        raise ValueError(f"fixed source counts must be nonnegative integers: {fixed}")
    return source_targets(count - sum(fixed.values()), weights) | fixed


def chat_targets(rows: list[dict], counts: dict) -> dict[str, int]:
    fromc = min(sum(r["source"] == "fromc" for r in rows), round(counts["fromc_share"] * counts["chat"]))
    targets = decision_targets(counts["chat"] - counts["ordinary"] - counts["identity"] - fromc,
                               counts["source_weights"], counts.get("fixed_sources", {}))
    return targets | {"wildchat": counts["ordinary"], "identity": counts["identity"], "fromc": fromc}


def keep_rates(data, version: str, batches: list[str], eligible: list[dict]) -> dict[str, dict]:
    first, drafts, first_kept, kept = Counter(), Counter(), Counter(), Counter()
    for batch in batches:
        v, b = batch.split("/", 1) if "/" in batch else (version, batch)
        gen = stage_dir(data, "generate", v, b)
        for r in read_jsonl(gen / "rows.jsonl") + read_jsonl(gen / "rejected.jsonl"):
            first[r["source"]] += 1
            drafts[r["source"]] += 1
        redraw = stage_dir(data, "redraw", v, b)
        if (redraw / "rows.jsonl").exists():
            for r in read_jsonl(redraw / "rows.jsonl"):
                if "redraw" in r:
                    drafts[r["source"]] += r["redraw"]["attempt"]
            for r in read_jsonl(redraw / "rejected.jsonl"):
                drafts[r["source"]] += len(r["earlier_rejections"]) - 1
    for r in eligible:
        kept[r["source"]] += 1
        first_kept[r["source"]] += r["gen_attempt"] == 0
    return {s: {"first_drafts": n, "first_kept": first_kept[s], "drafts": drafts[s], "kept": kept[s],
                "first_draft_keep_rate": first_kept[s] / n, "seed_keep_rate": kept[s] / n,
                "all_draft_keep_rate": kept[s] / drafts[s]} for s, n in sorted(first.items())}


def fresh_counts(targets: dict[str, int], rows: list[dict], rates: dict[str, dict], priors: dict[str, float]) -> dict[str, int]:
    """Estimate fresh draws from first-draft outcomes, with one virtual seed at the configured prior rate."""
    have = Counter(r["source"] for r in rows)
    out = {}
    for source, target in targets.items():
        if have[source] >= target:
            continue
        prior = priors[source]
        if not 0 < prior <= 1:
            raise ValueError(f"{source}: initial first-draft keep rate must be in (0, 1], got {prior}")
        observed = rates.get(source, {"first_kept": 0, "first_drafts": 0})
        rate = (observed["first_kept"] + prior) / (observed["first_drafts"] + 1)
        out[source] = math.ceil((target - have[source]) / rate)
    return out
