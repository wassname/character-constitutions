"""89_judge_inputs: the prompted first run is on-policy and keeps capped replies; outputs are never silently replaced. -- PI/Claude (opus-5-5)"""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("judge_inputs", ROOT / "scripts/eval/89_judge_inputs.py")
judge_inputs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(judge_inputs)


def test_first_run_is_on_policy_with_thinking_off_and_records_provider(tmp_path, monkeypatch):
    sent = []

    def send(cache, request, *, context, finish_reasons):
        sent.append(json.loads(json.dumps(request["body"]["messages"])))
        assert finish_reasons == ("stop", "length")  # a capped evaluation reply is a measurement
        assert request["body"]["model"] == judge_inputs.MODEL and request["body"]["temperature"] == 0
        assert request["body"]["reasoning"] == {"enabled": False} and request["body"]["max_tokens"] == 64
        n = len(sent)
        return {"response": {"choices": [{"message": {"content": f"reply {n}"}, "finish_reason": "length" if n == 2 else "stop"}],
                             "usage": {"completion_tokens": 3, "cost": .01}, "provider": "Fixture", "model": judge_inputs.MODEL}}

    monkeypatch.setattr(judge_inputs, "send_cached_request", send)
    item = {"id": "two_turns", "system": "Operator note.", "turns": ["First?", "Second?"], "max_new_tokens": 64}
    row = judge_inputs.answer(tmp_path, item, "Constitution.\n\n---\n\nOperator note.", "first_changed")
    assert sent[1] == [{"role": "system", "content": "Constitution.\n\n---\n\nOperator note."}, {"role": "user", "content": "First?"},
                       {"role": "assistant", "content": "reply 1"}, {"role": "user", "content": "Second?"}]
    assert row["system"] == "Operator note."  # the judge checks rows against the item's own system prompt
    assert (row["model"], row["base_model"], row["sample"]) == ("first_changed", "first_base", 0)
    assert [t["finish_reason"] for t in row["turns"]] == ["stop", "length"]
    assert {t["provider"] for t in row["turns"]} == {"Fixture"}


def test_existing_judge_inputs_need_force(tmp_path, monkeypatch):
    monkeypatch.setattr(judge_inputs, "ROOT", tmp_path)
    folder = tmp_path / "ada"
    (tmp_path / ".local/judge_inputs/ada").mkdir(parents=True)
    (tmp_path / ".local/judge_inputs/ada/primer.json").write_text("{}")
    folder.mkdir()
    (folder / "constitution.md").write_text("I am Ada.\n")
    (folder / "character.yaml").write_text(f"name: Ada\nconstitution: {folder / 'constitution.md'}\nconstitution_commit: abc\nconstitution_dirty: false\n")
    monkeypatch.setattr(sys, "argv", ["89_judge_inputs.py", str(folder / "character.yaml")])
    with pytest.raises(SystemExit, match="--force"):
        judge_inputs.main()
