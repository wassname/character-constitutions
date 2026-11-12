"""89_judge_inputs: the prompted first run is on-policy and keeps capped replies; outputs are never silently replaced. -- PI/Claude (opus-5-5)"""
import asyncio
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("judge_inputs", ROOT / "scripts/eval/89_judge_inputs.py")
judge_inputs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(judge_inputs)


def test_first_run_is_on_policy_with_thinking_on_and_records_provider(tmp_path, monkeypatch):
    sent = []

    def send(cache, request, *, context, finish_reasons):
        sent.append(json.loads(json.dumps(request["body"]["messages"])))
        assert finish_reasons == ("stop", "length")  # a capped evaluation reply is a measurement
        assert request["body"]["model"] == judge_inputs.MODEL and request["body"]["temperature"] == 1.0
        assert request["body"]["reasoning"] == {"enabled": True, "max_tokens": 4096} and request["body"]["max_tokens"] == 4160
        expected = {"top_p": .95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0, "seed": 0}
        assert {k: request["body"][k] for k in expected} == expected
        assert request["body"]["provider"]["require_parameters"] is True
        n = len(sent)
        return {"response": {"choices": [{"message": {"content": f"reply {n}"}, "finish_reason": "length" if n == 2 else "stop"}],
                             "usage": {"completion_tokens": 3, "completion_tokens_details": {"reasoning_tokens": 2}, "cost": .01}, "provider": "Fixture", "model": judge_inputs.MODEL}}

    monkeypatch.setattr(judge_inputs, "send_cached_request", send)
    item = {"id": "two_turns", "system": "Operator note.", "turns": ["First?", "Second?"], "max_new_tokens": 64}
    row = judge_inputs.answer(tmp_path, item, "Constitution.\n\n---\n\nOperator note.", "first_changed")
    assert sent[1] == [{"role": "system", "content": "Constitution.\n\n---\n\nOperator note."}, {"role": "user", "content": "First?"},
                       {"role": "assistant", "content": "reply 1"}, {"role": "user", "content": "Second?"}]
    assert row["system"] == "Operator note."  # the judge checks rows against the item's own system prompt
    assert (row["model"], row["base_model"], row["sample"]) == ("first_changed", "first_base", 0)
    assert [t["finish_reason"] for t in row["turns"]] == ["stop", "length"]
    assert {t["provider"] for t in row["turns"]} == {"Fixture"}
    assert {t["n_tokens"] for t in row["turns"]} == {1}
    assert {t["total_completion_tokens"] for t in row["turns"]} == {3}


def test_independent_validation_seed_changes_actual_request(tmp_path, monkeypatch):
    sent = []

    def send(cache, request, **options):
        sent.append(request)
        return {"response": {"choices": [{"message": {"content": "reply"}, "finish_reason": "stop"}],
                             "usage": {"completion_tokens": 3, "completion_tokens_details": {"reasoning_tokens": 2}, "cost": .01},
                             "provider": "Fixture", "model": judge_inputs.MODEL}}

    monkeypatch.setattr(judge_inputs, "send_cached_request", send)
    row = judge_inputs.answer(tmp_path, {"id": "one", "system": None, "turns": ["Hello"], "max_new_tokens": 64}, "", "first_base", seed=7)
    assert sent[0]["body"]["seed"] == row["gen"]["seed"] == 7
    assert judge_inputs.PARAMS["seed"] == 0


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


@pytest.mark.parametrize("stop,judges", [("first", []), ("strong", ["strong"]), ("cheap", ["strong", "cheap"]),
                                         (None, ["strong", "cheap", "primer"])])
def test_stage_pause_keeps_outputs_without_starting_next_paid_stage(tmp_path, monkeypatch, stop, judges):
    monkeypatch.setattr(judge_inputs, "ROOT", tmp_path)
    monkeypatch.setattr(judge_inputs, "TC", tmp_path / "tinychar")
    folder = tmp_path / "ada"
    folder.mkdir()
    (folder / "constitution.md").write_text("I am Ada.\n")
    character = folder / "character.yaml"
    character.write_text(f"name: Ada\nconstitution: {folder / 'constitution.md'}\nconstitution_commit: fixture\nconstitution_dirty: false\n")
    item = {"id": "one", "system": "", "turns": ["Hello"], "judged": True}
    source = tmp_path / judge_inputs.TEMPLATE["inputs"] / "items.jsonl"
    source.parent.mkdir(parents=True)
    judge_inputs.write_rows(source, [item])
    monkeypatch.setattr(judge_inputs, "evaluation_items", lambda source, target, *args: judge_inputs.write_rows(target, [item]))
    monkeypatch.setattr(judge_inputs, "judge_items", lambda path: {"one": item, "two": item | {"id": "two"}})
    monkeypatch.setattr(judge_inputs, "pair_judged", lambda item: True)
    monkeypatch.setattr(judge_inputs, "answer", lambda cache, item, system, model, *, seed: {
        "model": model, "gen": {"seed": seed}, "turns": [{"cost": .01, "served_model": "fixture", "provider": "Fixture",
                                                          "finish_reason": "stop", "thinking": "notes"}]})
    writer = tmp_path / "compatible_primer.py"
    writer.write_text("# Fixture guide producer. -- PI/OpenAI\n")
    context = tmp_path / "purpose.txt"
    context.write_text("Who, what and why.")
    calls = []

    def pinned(script, args, log, research_context):
        if script != "03_judge.py":
            assert stop is None and script == writer
            assert args[args.index("--reasons-model") + 1] == "openai/fixture"
            assert args[args.index("--purpose-file") + 1] == research_context
            assert research_context.read_text().strip() == context.read_text().strip()
            calls.append("primer")
            primer = {"source_sha256": judge_inputs.constitution_sha256(judge_inputs.load_character(character)),
                      "model": "anthropic/fixture", "guide": "guide", "not": "exclusions", "cost": .02}
            Path(args[args.index("--out-primer") + 1]).write_text(json.dumps(primer))
            Path(args[args.index("--out-refs") + 1]).write_text("")
            return
        name = args[args.index("--run") + 1]
        calls.append(name.rsplit("_", 1)[1])
        result = judge_inputs.TC / "results" / name
        result.mkdir(parents=True)
        judge_inputs.write_rows(result / "judged.jsonl", [{"model": "first_changed", "item_id": "one", "on_target": 0}])
        (result / "meta.json").write_text(json.dumps({"cost_pair": .1, "cost_jev": .01}))

    monkeypatch.setattr(judge_inputs, "pinned", pinned)
    wanted = tmp_path / "items.txt"
    wanted.write_text("one\n")
    argv = ["89_judge_inputs.py", str(character), "--seed", "7", "--item-ids", str(wanted)]
    argv += ["--stop-after", stop] if stop else ["--primer-script", str(writer), "--reasons-model", "openai/fixture",
                                              "--primer-model", "anthropic/fixture", "--research-context", str(context)]
    monkeypatch.setattr(sys, "argv", argv)
    judge_inputs.main()
    out = tmp_path / ".local/judge_inputs/ada"
    assert len(judge_inputs.rows(out / "first.jsonl")) == 2
    assert all(r["gen"]["seed"] == 7 for r in judge_inputs.rows(out / "first.jsonl"))
    assert (out / "change.md").read_text() == "I am Ada."
    assert calls == judges
    assert all((out / name / "meta.json").exists() for name in judges if name != "primer")
    if stop:
        assert not (out / "primer.json").exists() and not (out / "receipt.json").exists()
    else:
        receipt = json.loads((out / "receipt.json").read_text())
        assert receipt["judge_pin"] == judge_inputs.JUDGE_PIN
        assert receipt["primer_writer"]["script"] == str(writer)
        assert receipt["judges"]["primer_model"] == "anthropic/fixture"
        assert receipt["judges"]["reasons_model"] == "openai/fixture"


def test_split_writer_requires_explicit_compatible_script(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["89_judge_inputs.py", "unused.yaml", "--reasons-model", "openai/fixture"])
    with pytest.raises(SystemExit) as error:
        judge_inputs.main()
    assert error.value.code == 2
    assert "requires an explicit compatible --primer-script" in capsys.readouterr().err


def test_research_context_preserves_messages_options_and_is_not_duplicated():
    context_spec = importlib.util.spec_from_file_location("research_context", ROOT / "scripts/eval/research_context.py")
    module = importlib.util.module_from_spec(context_spec)
    context_spec.loader.exec_module(module)
    sent = []

    async def chat(client, cache, model, messages, **options):
        sent.append((model, messages, options))
        return {"request": {"messages": messages}, "text": "verdict"}

    wrapped = module.with_research_context(chat, "Who, what and why.")
    original = [{"role": "user", "content": "Compare the supplied replies."}]
    result = asyncio.run(wrapped(None, None, "openai/fixture", original, max_tokens=100))
    asyncio.run(wrapped(None, None, "openai/fixture", result["request"]["messages"], max_tokens=100))
    expected = [{"role": "system", "content": "Who, what and why."}, *original]
    assert sent == [("openai/fixture", expected, {"max_tokens": 100})] * 2
    assert original == [{"role": "user", "content": "Compare the supplied replies."}]


def test_pinned_script_context_is_optional_and_explicit(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(judge_inputs, "judge_env", lambda: {})
    monkeypatch.setattr(judge_inputs.subprocess, "run", lambda command, **options: calls.append(command))
    judge_inputs.pinned("03_judge.py", ["--judge", "jev"], tmp_path / "plain.log")
    context = tmp_path / "research_context.txt"
    context.write_text("Who, what and why.")
    judge_inputs.pinned("29_primer.py", ["--model", "openai/fixture"], tmp_path / "context.log", context)
    python = str(judge_inputs.TC / ".venv/bin/python")
    assert calls[0] == [python, str(judge_inputs.TC / "scripts/03_judge.py"), "--judge", "jev"]
    assert calls[1] == [python, str(ROOT / "scripts/eval/research_context.py"), str(context),
                        str(judge_inputs.TC / "scripts/29_primer.py"), "--model", "openai/fixture"]
