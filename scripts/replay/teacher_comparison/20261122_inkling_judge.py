"""Judge Inkling 2 Mini eval rows against a plain reference with the tiny-character pin the Qwen Musonius runs used
(charcon.train.tinychar.judge, Musonius character from the Kimi run config), then write character scores (81_score_run's scorer).
usage: python 20261122_inkling_judge.py EVAL_DIR REF_NAME NAME [NAME ...]   (rows: EVAL_DIR/full_full_<name>.jsonl) -- PI/Claude (cg2_main)"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts/train")
from box import load_config
from charcon.train.tinychar import judge

ev, ref, names = Path.cwd() / sys.argv[1], sys.argv[2], sys.argv[3:]
out = ev.parent / f"judge_{ev.name}"
character = load_config(Path("configs/runs/archive/musonius_kimi_acting_20261121.yaml"))["character"]
items = Path("outputs/musonius_kimi_acting_20261121/lease/box_runs/items_full.jsonl")
scores_path = out / "character_scores.json"
scores = json.loads(scores_path.read_text()) if scores_path.exists() else {}
for n in names:
    judge(ev / f"full_full_{n}.jsonl", ev / f"full_full_{ref}.jsonl", out / f"judge_{n}", time.time() + 7200, items, character)
    per = {}
    for r in map(json.loads, open(out / f"judge_{n}" / "judged.jsonl")):
        if r["model"] == n and r.get("on_target") is not None:
            per.setdefault(r["item_id"], []).append(r["on_target"])
    v = np.array([np.mean(x) for x in per.values()])
    rng = np.random.default_rng(0)
    m = [np.mean(rng.choice(v, size=len(v), replace=True)) for _ in range(2000)]
    scores[n] = {"ref": ref, "mean": float(v.mean()), "ci90": np.percentile(m, [5, 95]).tolist(), "items": len(v),
                 "scorer": "scripts/eval/81_score_run.py character_score (rng seed 0)"}
    scores_path.write_text(json.dumps(scores, indent=1))
    print(n, json.dumps(scores[n]), flush=True)
