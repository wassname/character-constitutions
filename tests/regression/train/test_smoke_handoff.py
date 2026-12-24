"""Timeouts never silently discard a completed smoke or start an unverified rental. -- PI/OpenAI"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/train"))
import rent

spec = importlib.util.spec_from_file_location("smoke_then_rent", ROOT / "scripts/train/checks/smoke_then_rent.py")
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)


@pytest.mark.parametrize("receipt_state", ["valid", "missing", "stale_hash", "missing_complete"])
def test_timeout_rents_only_with_matching_completed_receipt_and_always_alerts(tmp_path, monkeypatch, receipt_state):
    config = tmp_path / "run.yaml"
    config.write_text("name: fixture\n")
    monkeypatch.setattr(rent, "ROOT", tmp_path)
    monkeypatch.setattr(rent, "SMOKED", ["driver.py"])
    (tmp_path / "driver.py").write_text("pass\n")
    if receipt_state != "missing":
        local = tmp_path / ".local/fixture"
        local.mkdir(parents=True)
        local.joinpath("smoke_passed.json").write_text(json.dumps({
            "driver_config_sha256": rent.driver_config_sha(config),
            "code_sha256": {"driver.py": rent.sha(tmp_path / "driver.py") if receipt_state != "stale_hash" else "changed"}}))
        run = tmp_path / "outputs/fixture_smoke/run"
        run.mkdir(parents=True)
        if receipt_state != "missing_complete":
            run.joinpath("complete.json").write_text(json.dumps({"judge": "tiny-character", "cells": ["fixture_cell"]}))
            run.joinpath("fixture_cell.done").write_text("{}")
    calls, alerts = [], []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        if argv[:2] == ['pueue', 'add']:
            assert '20m just box-smoke' in argv[-1]
            return subprocess.CompletedProcess(argv, 0, stdout='42\n')
        if argv == ['pueue', 'status', '--json']:
            status = {'Done': {'result': {'Failed': 124}}}
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({'tasks': {'42': {'status': status}}}))
        assert argv == ['pueue', 'wait', '42'] or argv[-1] == 'run'
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(handoff.subprocess, "run", fake_run)
    monkeypatch.setattr(handoff, "notify", lambda recipient, text: alerts.append((recipient, text)))
    if receipt_state == "valid":
        handoff.handoff(config)
        assert len(calls) == 4 and calls[-1][-1] == "run"
    else:
        with pytest.raises(RuntimeError, match="Cannot rent"):
            handoff.handoff(config)
        assert len(calls) == 3
    assert [call[1] for call in calls[:3]] == ['add', 'wait', 'status']
    assert alerts[0][0] == "cg2_main"
    assert "overran its 20-min budget" in alerts[0][1]
    assert f"receipt {'valid' if receipt_state == 'valid' else 'invalid'}" in alerts[0][1]
    assert "next action" in alerts[0][1]
