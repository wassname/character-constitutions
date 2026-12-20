"""Score Tinker-generated replies with the pinned tiny-character judge (tinychar.judge), candidate vs reference.

usage: uv run python scripts/scratch/20261220_tinychar_judge_tinker.py CHARACTER CANDIDATE REFERENCE ITEMS OUT
  CANDIDATE / REFERENCE: replies jsonl (item_id, model, sample, system, turns[user, assistant, thinking])
"""
import json
import sys
import time
from pathlib import Path

from charcon.character import load_character
from charcon.train.tinychar import judge

character_path, candidate, reference, items, out = sys.argv[1:6]
character = load_character(character_path)
summary = judge(candidate, reference, Path(out).resolve(), time.time() + 3 * 3600, items, character)
print(json.dumps(summary, indent=1))
