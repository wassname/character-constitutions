"""Shared synthetic fixtures. -- PI/Claude (opus-5-5)"""
import hashlib
import json

import pytest


@pytest.fixture
def informed_character(tmp_path):
    """A loaded character with informed-judge inputs (89_judge_inputs.py) written from its own constitution; no private text."""
    folder = tmp_path / "informed_character"
    (folder / "judge").mkdir(parents=True)
    body = "I am Ada. I measure before I judge."
    text = body + "\n\n## Notes to myself\nI measure before judging.\n"  # PI/OpenAI: the judge must not see this section.
    (folder / "constitution.md").write_text(text)
    (folder / "judge/primer.json").write_text(json.dumps({"guide": "Synthetic guide.", "not": "Polish.", "reasons": {},
                                                          "source_sha256": hashlib.sha256(body.encode()).hexdigest()}))
    (folder / "judge/refs.jsonl").write_text("")
    return {"name": "Ada", "constitution": str(folder / "constitution.md"), "constitution_path": str(folder / "constitution.md"),
            "constitution_text": text, "constitution_body": body, "constitution_commit": "abc1234", "constitution_dirty": False,
            "judge_primer": str(folder / "judge/primer.json"), "judge_refs": str(folder / "judge/refs.jsonl")}


# Train/eval tests run without private access: configs use the public smoke inputs; tests of the private frozen inputs skip
# when they are not installed (operator: `just private-inputs`). -- PI/Claude (dataclean)
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = "tests/fixtures/eval_inputs_public"
PRIVATE_ITEMS = ROOT / "configs/eval/inputs/run17/items.jsonl"
needs_private = pytest.mark.skipif(not PRIVATE_ITEMS.exists(), reason="private run17 inputs not installed (operator: just private-inputs)")


def public_inputs(cfg: dict) -> dict:
    """A run config pointed at the public smoke inputs and their item lists, as `run_character.py --inputs` writes it."""
    return cfg | {"inputs": PUBLIC, "manifest": "eval_inputs_public_manifest.json", "items_subset": f"{PUBLIC}/subset_full.txt",
                  "probe": (cfg.get("probe") or {}) | {"items_subset": f"{PUBLIC}/subset_probe.txt"},
                  "scan": (cfg.get("scan") or {}) | {"items_subset": f"{PUBLIC}/subset_scan.txt"}}
