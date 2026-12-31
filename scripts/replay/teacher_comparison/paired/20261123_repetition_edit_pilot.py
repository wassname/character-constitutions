"""Pilot: does objective v5n (repeated drafts with no new consideration may be deleted; wassname 2026-11-23 "removing repetition is
fine") turn DeepSeek traces the reviewer rejected for redrafting into clean edits, without deleting reasons? Re-reviews and
re-checks 20 generated musonius-deepseek-2 rows whose first review cited redrafting. Out: slop/reviews/20261123_repetition_edit/.
-- PI/Claude (cg2_main)"""
import copy, difflib, json, random, re
from pathlib import Path
from charcon.data.batches import Run, load_config
from charcon.data.teach import Check, Review

OUT = Path("slop/reviews/20261123_repetition_edit"); OUT.mkdir(parents=True, exist_ok=True)
V = "musonius-deepseek-2"
gen = {r["seed_id"]: r for r in map(json.loads, open(f"data/04_generate/{V}/main/rows.jsonl"))}
rev = [json.loads(l) for l in open(f"data/11_review/{V}/main/rows.jsonl")]
redraft = [r["seed_id"] for r in rev if r["review"]["verdict"] == "reject" and re.search(r"redraft|repeated|revisit", r["review"]["reason"], re.I)]
random.seed(20261123)
sample = [gen[s] for s in random.sample(redraft, 20)]
cfg = copy.deepcopy(load_config(V))
cfg["simple"]["objective"] = "configs/data/guides/teaching/teaching_trace_v5n.md"
run = Run("repetition-edit-pilot-1", "main", cfg, Path("data"))
reviewed, rej_review = Review().run(sample, run)
kept, rej_check = Check(second_opinion=bool(cfg["simple"].get("second_opinion"))).run(reviewed, run)
kept_ids = {r["seed_id"] for r in kept}
rows, md = [], ["# Repetition-edit pilot: objective v5n on 20 DeepSeek traces first rejected for redrafting\n"]
for r in rej_review:
    md.append(f"\n- review error {r['seed_id']}: {r.get('filter')} | {str(r.get('reason'))[:300]}")
for r in reviewed:
    s = r["seed_id"]
    before, after = gen[s]["reasoning"], r["reasoning"]
    rec = {"seed_id": s, "verdict": r["review"]["verdict"], "review_reason": r["review"]["reason"], "kept_after_check": s in kept_ids,
           "notes_chars_before": len(before), "notes_chars_after": len(after), "reply_changed": gen[s]["answer"] != r["answer"]}
    rows.append(rec)
    md += [f"\n## {s}: {rec['verdict']}, kept={rec['kept_after_check']}, notes {len(before)} -> {len(after)} chars\n",
           f"review: {r['review']['reason']}\n", "```diff"]
    md += [l for l in difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0)][:200]
    md.append("```")
for r in rej_check:
    md.append(f"\n- check rejected {r['seed_id']}: {r.get('filter')} | {str(r.get('reason'))[:400]}")
(OUT / "summary.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
(OUT / "diffs.md").write_text("\n".join(md))
from collections import Counter
print(Counter(x["verdict"] for x in rows), "kept after check", len(kept), "of", len(sample),
      "median notes", sorted(x["notes_chars_before"] for x in rows)[10], "->", sorted(x["notes_chars_after"] for x in rows)[10])
