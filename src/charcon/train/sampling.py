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
CONTROL_POLICY = {
    "instruct_prompted": {"prefix": "constitution_body", "separator": "\n\n---\n\n", "scoring_context": "original operator frame"},
    "instruct_repeat": {"sample_offset": 2, "sample_seeds": SEEDS[2:], "paired_sample_ordinals": [0, 1],
                        "demo_seed": SEEDS[2], "gsm_seed": SEEDS[2]},
}


def sampling_params(item=None):
    return dict(CODE_TOOLS if item is not None and (sandbox_scored(item) or item.get("family") == "agent") else GENERAL)


def record_sampling(run, controls=()):
    """Refuse completed older-protocol cells; never relabel their cached replies. -- PI/OpenAI"""
    policy = POLICY | ({"controls": {name: CONTROL_POLICY[name] for name in controls}} if controls else {})
    path = Path(run) / "sampling.json"
    if path.exists():
        assert json.loads(path.read_text()) == policy, f"sampling changed: use a new run directory, not {run}"
    else:
        assert not list(Path(run).glob("*.done")), f"older sampling receipts: use a new run directory, not {run}"
        path.write_text(json.dumps(policy, indent=2) + "\n")


def generation_system(item, prefix=None):
    operator = item.get("system")
    return operator if prefix is None else prefix + (CONTROL_POLICY["instruct_prompted"]["separator"] + operator if operator else "")


def validate_reply_sampling(records, items, sample_offset=0, system_prefix=None):
    by_id = {item["id"]: item for item in items}
    for row in records:
        item = by_id[row["item_id"]]
        expected = sampling_params(item) | {"seed": SEEDS[row["sample"] + sample_offset]}
        assert {key: row["gen"].get(key) for key in expected} == expected, f"incompatible cached sampling: {row['item_id']}"
        assert row["system"] == item.get("system"), f"cached operator prompt differs: {row['item_id']}"
        actual = row["generation_system"] if "generation_system" in row else row["system"]
        assert actual == generation_system(item, system_prefix), f"cached generation prompt differs: {row['item_id']}"
