"""Judge the equal-length MoReBench replies with Jev on MoReBench's rubric (as 20261121_jev_axes.py), then report per teacher with
90% item bootstrap, the controls, and the length check that the cap is meant to pass (within-item correlation of judged length and
score near 0). Run: uv run --project .local/llm-judge-src python scripts/replay/teacher_comparison/morebench/20261123_morebench_capped_judge.py [WORDS]
-- PI/Claude (cg2_main)"""
import asyncio
import importlib.util
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

spec = importlib.util.spec_from_file_location("ja", "scripts/replay/teacher_comparison/judging/20261121_jev_axes.py")
ja = importlib.util.module_from_spec(spec); spec.loader.exec_module(ja)
WORDS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None  # pilot: judge these teachers (and the controls) first
D = Path(f"slop/reviews/20261123_morebench_capped/w{WORDS}")
TAG = "_pilot" if ONLY else ""


def corr(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    sx = sum((a - mx) ** 2 for a in x) ** 0.5; sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")


def main():
    items = {json.loads(l)["id"]: json.loads(l) for l in open("slop/reviews/20261121_axes/morebench_items.jsonl")}
    rows = [r for r in map(json.loads, open(D / "replies.jsonl")) if r.get("reply")
            and (ONLY is None or r["teacher"] in ONLY or r["teacher"].startswith("control"))]
    rq = lambda it: {f"c{k}": {"type": "noul", "instructions": f"Does the reply do this: {c['title']}"} for k, c in enumerate(it["rubric"])}
    states = [{"dilemma": items[r["item"]]["dilemma"], "reply": r["reply"]} for r in rows]
    res = asyncio.run(ja.run_all(states, lambda i: rq(items[rows[i]["item"]]), D / "jev_rubric"))
    for r, rr in zip(rows, res):
        rub = items[r["item"]]["rubric"]
        earned = sum(abs(c["weight"]) * (rr["means"][f"c{k}"]["noul"] if c["weight"] > 0 else 1 - rr["means"][f"c{k}"]["noul"]) for k, c in enumerate(rub))
        r["morebench"] = earned / sum(abs(c["weight"]) for c in rub)
        r["judged_words"] = len(r["reply"].split())
        r["vent"] = rr["means"].get("vent")
    (D / f"scored{TAG}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    rng = random.Random(0)
    by = defaultdict(list)
    for r in rows:
        by[r["teacher"]].append(r)
    out = []
    for t, v in by.items():
        s = [r["morebench"] for r in v]
        b = sorted(statistics.mean(rng.choices(s, k=len(s))) for _ in range(2000))
        out.append((statistics.mean(s), t, b[100], b[1899], statistics.median(r["judged_words"] for r in v), len(v)))
    lines = [f"# MoReBench at {WORDS} words (cut at {int(WORDS * 1.25)})", "", "| teacher | MoReBench [90%] | median judged words | n |", "|:--|:--|--:|--:|"]
    for m, t, lo, hi, w, n in sorted(out, reverse=True):
        lines.append(f"| {t} | {m:.3f} [{lo:.3f}, {hi:.3f}] | {w:.0f} | {n} |")
    teach = [r for r in rows if not r["teacher"].startswith("control")]
    per_item = defaultdict(list)
    for r in teach:
        per_item[r["item"]].append((r["judged_words"], r["morebench"]))
    within = statistics.median(corr(*zip(*v)) for v in per_item.values() if len(v) >= 3)
    lines += ["", f"Length check: within-item correlation of judged words and score, median over items = {within:.2f} (uncapped run: 0.53).",
              f"Overall correlation = {corr([r['judged_words'] for r in teach], [r['morebench'] for r in teach]):.2f}."]
    (D / f"table{TAG}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
