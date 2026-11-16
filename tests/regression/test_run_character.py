"""The collaborator command checks data before any smoke/rental and respects current receipts. -- PI/OpenAI"""
from datetime import date
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from conftest import PUBLIC, public_inputs

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/train"))
import box
import rent
import run_character as runner

TRAINING_PREFLIGHT = runner.training_preflight


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(box, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "date", SimpleNamespace(today=lambda: date(2026, 11, 1)))
    monkeypatch.setattr(rent, "ROOT", tmp_path)
    monkeypatch.setattr(rent, "SMOKED", ["driver.py"])
    monkeypatch.setattr(runner, "training_preflight", lambda cfg: None)
    (tmp_path / "driver.py").write_text("original")
    (tmp_path / "configs/runs").mkdir(parents=True)
    # the template on the public smoke inputs, so the test needs no private access
    template = public_inputs(yaml.safe_load((ROOT / "configs/runs/character_template.yaml").read_text()))
    (tmp_path / "configs/runs/character_template.yaml").write_text(yaml.safe_dump(template, sort_keys=False))
    (tmp_path / "tests/fixtures").mkdir(parents=True)
    (tmp_path / PUBLIC).symlink_to(ROOT / PUBLIC)
    folder = tmp_path / "characters/ada"
    folder.mkdir(parents=True)
    (folder / "constitution.md").write_text("I am Ada.\n")
    judge = tmp_path / ".local/judge_inputs/ada"
    judge.mkdir(parents=True)
    (judge / "primer.json").write_text(json.dumps({"source_sha256": hashlib.sha256(b"I am Ada.").hexdigest()}))
    (judge / "refs.jsonl").write_text("")
    character = folder / "character.yaml"
    character.write_text(yaml.safe_dump({"name": "Ada", "constitution": str(folder / "constitution.md"),
                                        "constitution_commit": "abc1234", "constitution_dirty": False,
                                        "judge_primer": str(judge / "primer.json"), "judge_refs": str(judge / "refs.jsonl")}))
    data = tmp_path / "data/train/ada"
    data.mkdir(parents=True)
    (data / "documents.jsonl").write_text('{"text":"A tiny corpus."}\n')
    (data / "chat.jsonl").write_text('{"segments":[]}\n')
    return tmp_path, character


def test_prepare_uses_convention_date_and_approved_rental_defaults(workspace):
    root, character = workspace
    cfg = runner.load_config(runner.prepare(character))
    assert cfg["name"] == "ada_20261101" and cfg["prefix"] == "ada_20261101_"
    assert cfg["documents"]["corpora"] == ["data/train/ada/documents.jsonl"]
    assert cfg["chat"]["data"] == "data/train/ada/chat.jsonl"
    assert cfg["chat"]["full"] == [.25, .5, .7]
    assert (cfg["max_hours"], cfg["max_hourly_rate"], cfg["budget_usd"]) == (10, 1.92, 24)
    assert cfg["reserve_usd"] == {"traffic": .5, "judge": 2}
    assert cfg["gpu_name"] is None
    assert "datacenter" not in cfg["offer_query"]
    assert cfg["character"]["judge_primer"].endswith(".local/judge_inputs/ada/primer.json")
    assert cfg["probe"]["breakdown"] == "capability_and_coherence"


def test_prepare_records_breakdown_mode_and_invalidates_smoke(workspace):
    _, character = workspace
    path = runner.prepare(character)
    original = rent.driver_config_sha(path)
    path = runner.prepare(character, breakdown="coherence")
    assert yaml.safe_load(path.read_text())["probe"]["breakdown"] == "coherence"
    assert rent.driver_config_sha(path) != original
    with pytest.raises(ValueError, match="probe.breakdown"):
        runner.prepare(character, breakdown="typo")


@pytest.mark.parametrize("recipe", ["run-character", "smoke-character"])
def test_just_breakdown_override_reaches_run_config_cli(recipe):
    result = subprocess.run(["just", "--dry-run", "breakdown=coherence", recipe,
                             "tests/fixtures/characters/zerochan/character.yaml"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "--breakdown coherence" in result.stderr


def test_prepare_explicit_data_and_name_overrides(workspace):
    root, character = workspace
    doc, chat = root / "data/train/ada/documents.jsonl", root / "data/train/ada/chat.jsonl"
    path = runner.prepare(character, [str(doc)], str(chat), "ada_repeat")
    cfg = runner.load_config(path)
    assert cfg["name"] == "ada_repeat"
    assert cfg["documents"]["corpora"] == [str(doc)] and cfg["chat"]["data"] == str(chat)


def test_missing_data_fails_before_any_subprocess(workspace, monkeypatch):
    root, character = workspace
    (root / "data/train/ada/documents.jsonl").unlink()
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: calls.append(a))
    with pytest.raises(ValueError, match="build the data first"):
        runner.run_character(character)
    assert calls == []


def test_stale_judge_primer_fails_before_any_subprocess(workspace, monkeypatch):
    root, character = workspace
    (root / "characters/ada/constitution.md").write_text("I am Ada, edited.\n")
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: calls.append(a))
    with pytest.raises(ValueError, match="different constitution"):
        runner.run_character(character)
    assert calls == []


def test_stale_smoke_runs_before_rental_and_current_receipt_skips_it(workspace, monkeypatch):
    root, character = workspace
    calls = []
    def handoff(path, smoke):
        calls.append(smoke)
        if smoke:
            (path.parent / "smoke_passed.json").write_text(json.dumps({
                "driver_config_sha256": rent.driver_config_sha(path),
                "code_sha256": {"driver.py": rent.sha(root / "driver.py")}}))
            run = root / "outputs/ada_20261101_smoke/run"
            run.mkdir(parents=True, exist_ok=True)
            (run / "complete.json").write_text(json.dumps({"judge": "tiny-character", "cells": ["fixture"]}))
            (run / "fixture.done").write_text("{}")
        rent.validate_smoke_receipt(path)

    monkeypatch.setattr(runner, "handoff", handoff)
    runner.run_character(character)
    assert calls == [True]
    calls.clear()
    runner.run_character(character)
    assert calls == [False]
    (root / "driver.py").write_text("changed")
    calls.clear()
    runner.run_character(character)
    assert calls == [True]


def test_just_command_accepts_named_overrides():
    result = subprocess.run(["just", "--dry-run", "name=ada_repeat", "documents=docs.jsonl", "chat=chat.jsonl",
                             "run-character", "tests/fixtures/characters/ada/character.yaml"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "--name 'ada_repeat'" in result.stderr
    assert "--documents docs.jsonl" in result.stderr and "--chat 'chat.jsonl'" in result.stderr


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=text.split())


@pytest.mark.parametrize("content,message", [
    ('not json\n', 'invalid JSON'),
    ('{"text":"  "}\n', 'non-empty text'),
    ('{"text":5}\n', 'non-empty text'),
    ('{"other":"text"}\n', 'non-empty text'),
    ('{"text":"one two three"}\n', 'document limit'),
    ('', 'corpus is empty'),
])
def test_validate_documents_reports_bad_rows(tmp_path, content, message):
    path = tmp_path / "documents.jsonl"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        runner.validate_documents([path], WordTokenizer(), 2)


def test_validate_documents_counts_every_corpus(tmp_path):
    paths = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    for path in paths:
        path.write_text('{"text":"one two"}\n{"text":"three"}\n')
    assert runner.validate_documents(paths, WordTokenizer(), 3) == (4, 6)


def test_prepare_runs_real_loss_mask_before_smoke_even_with_legacy_allow_flag(workspace, monkeypatch):
    import huggingface_hub
    root, character = workspace
    monkeypatch.setattr(runner, "training_preflight", TRAINING_PREFLIGHT)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: "fixture")
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _: WordTokenizer())))
    (root / "configs/train/qwen3").mkdir(parents=True)
    (root / "configs/train/qwen3/graft.yml").write_text("sequence_len: 2048\n")
    (root / "scripts/data").mkdir(parents=True)
    (root / "scripts/data/check_loss_mask.py").write_text((ROOT / "scripts/data/check_loss_mask.py").read_text())
    (root / "data/train/ada/chat.jsonl").write_text('{"segments":[{"label":true,"text":"No EOS"}]}\n')
    monkeypatch.setenv("ALLOW_MISSING_EOS", "1")
    calls = []
    real_run = subprocess.run

    def run(argv, **kw):
        calls.append(argv)
        assert Path(argv[1]).name == "check_loss_mask.py", "smoke or rental started before validation"
        return real_run(argv, **kw)

    monkeypatch.setattr(runner.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        runner.run_character(character)
    assert len(calls) == 1
