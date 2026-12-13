# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml>=6"]
# ///
"""Put one evaluated cell's replies on the website, thinking on (AGENTS.md: thinking is always on).

For every question in results/questions.yaml, take sample 0 of the cell: the thinking-on panel (think_panel_<cell>.jsonl,
temperature 0) first, then the thinking-on full evaluation (judge_full_on_<cell>/replies.jsonl, temperature 0.7), matching
<id> or "w2s_"+<id>, and only where the user turns are word for word the site's. Each turn must carry its reasoning: a missing
or empty one stops the import. The model's rows in results/replies.jsonl are replaced, and the source rows copied to results/raw/.

usage: uv run scripts/site/import_run_replies.py <box_runs dir> <cell> <site key> --title T --made '{"data": "...", ...}'
  e.g. ... outputs/zerochan_v8_20261105/lease/box_runs zerochan_v8_20261105_full_chat_1.42 zerochan --title zerochan
-- PI/Claude (opus-5-5), 2026-11-05
"""
import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
LABEL = "Qwen3.5-35B-A3B trained on this constitution"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("box_runs", type=Path)
    ap.add_argument("cell", help="model id in the run files, e.g. stoic-musonius_20261105_full_chat_1")
    ap.add_argument("key", help="site model key = the constitution's folder name, e.g. stoic-musonius")
    ap.add_argument("--title", required=True)
    ap.add_argument("--label", default=LABEL, help='the line under the model name, e.g. "Qwen3.5-35B-A3B Instruct, as released, with reasoning on"')
    ap.add_argument("--keep-old", metavar="VERSION", help='keep the replies being replaced as an older version "<key>@VERSION" with title "<title> (VERSION)", e.g. musonius-7')
    ap.add_argument("--source", type=Path, action="append", default=[], help="another replies file to search, e.g. a different cell's judge_full_on_*/replies.jsonl that also holds this cell's rows (the Instruct reference)")
    ap.add_argument("--only", help="comma list of site question ids: import these and leave the model's other rows as they are")
    ap.add_argument("--sample-for", action="append", default=[], metavar="QID=N", help="take sample N for this question (default 0), e.g. when sample 0 was cut off")
    ap.add_argument("--made", default="{}", help='JSON of facts for "How each model was made", e.g. {"data": "musonius-7", "doses": "..."}')
    a = ap.parse_args()

    qs = yaml.safe_load((ROOT / "results/questions.yaml").read_text())
    qids = [q["id"] for q in qs]
    site_turns = {q["id"]: q["turns"] for q in qs if q.get("turns")}  # the site's wording; else the base model's row
    for line in (ROOT / "results/replies.jsonl").read_text().splitlines():
        s = json.loads(line)
        if s["model"] == "base":
            site_turns.setdefault(s["question_id"], [t["user"] for t in s["turns"]])

    by_turns = {tuple(t): q for q, t in site_turns.items()}
    only = set(a.only.split(",")) if a.only else set(qids)
    assert only <= set(qids), f"--only names unknown questions: {sorted(only - set(qids))}"
    sources = sorted(a.box_runs.glob(f"think_panel_{a.cell}.jsonl")) + sorted(a.box_runs.glob(f"judge_full_on_{a.cell}/replies.jsonl")) + a.source
    assert sources, f"no thinking-on panel or full evaluation for {a.cell} in {a.box_runs}"
    found, sample_for = {}, {q: int(n) for q, n in (x.split("=") for x in a.sample_for)}
    for src in sources:
        for line in src.read_text().splitlines():
            r = json.loads(line)
            users = [t["user"] for t in r["turns"]]
            qid = r["item_id"].removeprefix("panel_")
            qid = qid if qid in qids else qid.removeprefix("w2s_")
            qid = by_turns.get(tuple(users), qid)  # a site question with the same wording as this item, under another id
            if qid in only and qid not in found and r["model"] == a.cell and r["sample"] == sample_for.get(qid, 0) and users == site_turns.get(qid, users):
                found[qid] = r

    rows_new = []
    for qid, r in found.items():
        turns = [{"user": t["user"], "assistant": t["assistant"], "reasoning": t.get("thinking") or t.get("reasoning"),
                  "finish_reason": t.get("finish_reason")} for t in r["turns"]]
        for i, t in enumerate(turns):
            assert t["reasoning"] and t["reasoning"].strip(), f"{qid} turn {i + 1}: no reasoning in a thinking-on reply"
            assert t["assistant"].strip(), f"{qid} turn {i + 1}: empty reply"
        rows_new.append({"question_id": qid, "model": a.key, "model_title": a.title, "model_label": a.label, "model_id": a.cell,
                         "system": r.get("system"), "turns": turns, "recipe": "Trained on documents and conversations written from this constitution. Thinking on." if a.label == LABEL else a.label,
                         "made": json.loads(a.made) | {"thinking": "on"}, "verdict": None,
                         "source_path": f"results/raw/{a.cell}.jsonl"})

    raw = ROOT / f"results/raw/{a.cell}.jsonl"  # with --only, the raw rows of the questions left alone stay
    kept_raw = [r for r in map(json.loads, raw.read_text().splitlines()) if r["item_id"] not in {f["item_id"] for f in found.values()}] if a.only and raw.exists() else []
    raw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_raw + list(found.values())))
    path = ROOT / "results/replies.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    if a.keep_old:  # the site lists these under "Older versions" in the model picker
        rows = [r | {"model": f"{a.key}@{a.keep_old}", "model_title": f"{r.get('model_title') or a.key} ({a.keep_old})"}
                if r["model"] == a.key and r["question_id"] in found else r for r in rows]
    rows = [r for r in rows if not (r["model"] == a.key and r["question_id"] in found)]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows + rows_new))
    print(f"{a.key}: {len(found)} questions {sorted(found)}; not in this run: {[q for q in qids if q in only and q not in found]}")


if __name__ == "__main__":
    main()
