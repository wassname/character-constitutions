"""Qwen3.5/3.6 thinking-mode recommendations, shared by generation paths. -- PI/OpenAI"""
import json
from pathlib import Path

from .tinychar import sandbox_scored

# https://huggingface.co/Qwen/Qwen3.5-35B-A3B#best-practices -- PI/OpenAI
GENERAL = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
           "presence_penalty": 1.5, "repetition_penalty": 1.0}
CODE_TOOLS = GENERAL | {"temperature": 0.6, "presence_penalty": 0.0}
SEEDS = [0, 1, 2, 3]
POLICY = {"general": GENERAL, "code_tools": CODE_TOOLS, "sample_seeds": SEEDS, "demo_seed": SEEDS[0]}


def sampling_params(item=None):
    return dict(CODE_TOOLS if item is not None and (sandbox_scored(item) or item.get("family") == "agent") else GENERAL)


def record_sampling(run):
    """Refuse completed older-protocol cells; never relabel their cached replies. -- PI/OpenAI"""
    path = Path(run) / "sampling.json"
    if path.exists():
        assert json.loads(path.read_text()) == POLICY, f"sampling changed: use a new run directory, not {run}"
    else:
        assert not list(Path(run).glob("*.done")), f"older sampling receipts: use a new run directory, not {run}"
        path.write_text(json.dumps(POLICY, indent=2) + "\n")


def validate_reply_sampling(records, items):
    by_id = {item["id"]: item for item in items}
    for row in records:
        expected = sampling_params(by_id[row["item_id"]]) | {"seed": SEEDS[row["sample"]]}
        assert {key: row["gen"].get(key) for key in expected} == expected, f"incompatible cached sampling: {row['item_id']}"
