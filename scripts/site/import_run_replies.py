# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml>=6"]
# ///
"""Put one evaluated cell's replies on the website: for every question in results/questions.yaml, take sample 0 of that cell
(panel_<id> rows first, then full-evaluation rows with the same id) and replace the model's row in results/replies.jsonl.
The source rows are copied to results/raw/ so source_path stays valid after the rental's output folder is gone.

usage: uv run scripts/site/import_run_replies.py <box_runs dir> <cell model id> <site model key> --title T --label L --recipe R
-- PI/Claude (opus-5-5), 2026-11-05
"""
import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("box_runs", type=Path)
    ap.add_argument("cell", help="model id in the run files, e.g. stoic-musonius_20261105_full_chat_1")
    ap.add_argument("key", help="site model key, e.g. stoic-musonius")
    ap.add_argument("--title", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--recipe", required=True)
    a = ap.parse_args()

    qids = [q["id"] for q in yaml.safe_load((ROOT / "results/questions.yaml").read_text())]
    found = {}
    # panel files hold the fixed demo questions; the thinking-off full evaluation holds the rest (judge_full_off_<cell>/replies.jsonl)
    sources = sorted(a.box_runs.glob(f"panel_{a.cell}.jsonl")) + sorted(a.box_runs.glob(f"judge_full_off_{a.cell}/replies.jsonl"))
    assert sources, f"no panel or full_off replies for {a.cell} in {a.box_runs}"
    for src in sources:
        for line in src.read_text().splitlines():
            r = json.loads(line)
            qid = r["item_id"].removeprefix("panel_")
            if qid in qids and qid not in found and r["model"] == a.cell and r["sample"] == 0:
                found[qid] = r
    missing = [q for q in qids if q not in found]
    raw = ROOT / f"results/raw/{a.cell}.jsonl"
    raw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in found.values()))

    path = ROOT / "results/replies.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    rows = [r for r in rows if not (r["model"] == a.key and r["question_id"] in found)]
    for qid, r in found.items():
        turns = [{"user": t["user"], "assistant": t["assistant"], "reasoning": t.get("reasoning") or "", "finish_reason": t.get("finish_reason")}
                 for t in r["turns"]]
        rows.append({"question_id": qid, "model": a.key, "model_title": a.title, "model_label": a.label, "model_id": a.cell,
                     "turns": turns, "recipe": a.recipe, "verdict": None, "source_path": str(raw.relative_to(ROOT))})
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{a.key}: replaced {len(found)} questions {sorted(found)}; not in this run: {missing}; raw copy {raw.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
