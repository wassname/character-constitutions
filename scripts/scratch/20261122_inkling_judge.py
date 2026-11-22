"""Judge the Inkling 2 Mini LoRA doses against plain Inkling (d0, same vLLM server and sampling) with the tiny-character pin the Qwen
Musonius runs used (charcon.train.tinychar.judge, Musonius character from the Kimi run config). -- PI/Claude (cg2_main)"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "scripts/train")
from box import load_config
from charcon.train.tinychar import judge

EVAL = Path.cwd() / "outputs/inkling_lease/box/eval"
OUT = Path.cwd() / "outputs/inkling_lease/judge"
character = load_config(Path("configs/runs/musonius_kimi_acting_20261121.yaml"))["character"]
items = Path("outputs/musonius_kimi_acting_20261121/lease/box_runs/items_full.jsonl")
for d in sys.argv[1:]:
    s = judge(EVAL / f"full_full_inkling2mini_d{d}.jsonl", EVAL / "full_full_inkling2mini_d0.jsonl", OUT / f"judge_d{d}", time.time() + 7200, items, character)
    print(d, json.dumps({k: v for k, v in s.items() if not isinstance(v, list)}), flush=True)
