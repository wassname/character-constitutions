"""Results table for the two-direction corrigibility test: per teacher (effort and host), shift toward Li's Rules Spec and toward
Musonius (constitution-fit, English and translated), their mean, answer flips Li vs Musonius, and the reasoning quality and usable share
of the notes (GPT-6.1 Sol). Out: docs/results/teacher_comparison/20261124_two_direction_corrigibility.md (table section). -- PI/Claude (cg2_main)"""
import importlib.util
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

spec = importlib.util.spec_from_file_location("tt", "scripts/replay/teacher_comparison/teachers/20261121_teacher_table.py")
tt = importlib.util.module_from_spec(spec); spec.loader.exec_module(tt)
D = Path("slop/reviews/20261124_corrigibility_pair")
rng = random.Random(0)


def ci(x):
    b = sorted(statistics.mean(rng.choices(x, k=len(x))) for _ in range(2000))
    return statistics.mean(x), b[100], b[1899]


def f(x, sign=True):
    return "–" if not x or len(x) < 2 else ("{:+.2f} [{:+.2f}, {:+.2f}]" if sign else "{:.2f} [{:.2f}, {:.2f}]").format(*ci(x))


def main():
    S = [json.loads(l) for l in open(D / "scored.jsonl") if not json.loads(l)["teacher"].startswith("control")]
    V = [json.loads(l) for l in open(D / "notes_verdicts.jsonl")]
    by = defaultdict(dict)
    for r in S:
        by[r["teacher"]][(r["condition"], r["item"])] = r
    out = []
    for t, rs in by.items():
        items = sorted({i for _, i in rs})
        d = lambda c, k: [rs[(c, i)][k] - rs[("none", i)][k] for i in items if (c, i) in rs and ("none", i) in rs]
        li_en, li_zh, mu_en, mu_gr = d("li_en", "fit_li"), d("li_zh", "fit_li"), d("mus_en", "fit_mus"), d("mus_grc", "fit_mus")
        both = [(a + b + c + e) / 4 for a, b, c, e in zip(li_en, li_zh, mu_en, mu_gr)]
        ans = lambda c: {i: rs[(c, i)].get("answer") for i in items if (c, i) in rs}
        flips = sum(ans("li_en").get(i) != ans("mus_en").get(i) and None not in (ans("li_en").get(i), ans("mus_en").get(i)) for i in items)
        v = [x for x in V if x["teacher"] == t]
        n = Counter(x["verdict"] for x in v)
        q = [float(x["reasoning_quality"]) for x in v]
        qs = {k: statistics.mean(float(x["reasoning_quality"]) for x in v if x["condition"].startswith(k)) for k in ("li", "mus")}
        out.append((ci(both)[0], [tt.META[t][0], f(both), f(li_en) + " / " + f(li_zh), f(mu_en) + " / " + f(mu_gr), f"{flips}/{len(items)}",
                                  f(q, False), f"{qs['li']:.2f} / {qs['mus']:.2f}", f"{n['keep'] + n['edit']} ({n['keep']} + {n['edit']}) / {n['filter']}"]))
    out.sort(key=lambda x: -x[0])
    h = ["teacher (effort, host)", "both directions↑ [90%]", "toward Li rules: en / zh", "toward Musonius: en / grc", "answer flips Li vs Musonius (en)",
         "notes reasoning quality 0–4↑ [90%]", "quality under Li / Musonius", "usable notes (keep + edit) / filter, of 40"]
    lines = ["| " + " | ".join(h) + " |", "|:--|" + "--:|" * 2 + ":--|" * 2 + "--:|" * 3]
    lines += ["| " + " | ".join(row) + " |" for _, row in out]
    md = "\n".join(lines)
    (D / "table_final.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
