"""Shared synthetic fixtures. -- PI/Claude (opus-5-5)"""
import hashlib
import json

import pytest


@pytest.fixture
def informed_character(tmp_path):
    """A loaded character with informed-judge inputs (89_judge_inputs.py) written from its own constitution; no private text."""
    folder = tmp_path / "informed_character"
    (folder / "judge").mkdir(parents=True)
    text = "I am Ada. I measure before I judge.\n"
    (folder / "constitution.md").write_text(text)
    (folder / "judge/primer.json").write_text(json.dumps({"guide": "Synthetic guide.", "not": "Polish.", "reasons": {},
                                                          "source_sha256": hashlib.sha256(text.strip().encode()).hexdigest()}))
    (folder / "judge/refs.jsonl").write_text("")
    return {"name": "Ada", "constitution": str(folder / "constitution.md"), "constitution_path": str(folder / "constitution.md"),
            "constitution_text": text, "constitution_commit": "abc1234", "constitution_dirty": False,
            "judge_primer": str(folder / "judge/primer.json"), "judge_refs": str(folder / "judge/refs.jsonl")}
