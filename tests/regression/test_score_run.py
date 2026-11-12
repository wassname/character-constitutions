"""Current box layout, synthetic questions only; scoring must not call a character judge. -- PI/OpenAI"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/eval/81_score_run.py"
spec = importlib.util.spec_from_file_location("score_run", SCRIPT)
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)
from cells import REFERENCE_GEN, reference_task_paths


@pytest.fixture
def current_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({"name": "synthetic", "prefix": "test_", "manifest": "manifest.json",
        "character": {"name": "Ada"}, "eval": {"modes": ["off", "on"]}, "cells": {"scan": {}, "full_a": {}, "full_b": {}},
        "scan_cells": ["scan"], "thinking_cells": ["scan", "full_a", "full_b"]}))
    (run / "manifest.json").write_text(json.dumps({"tiny_character_head": "synthetic", "input_sha256": {}}))
    items = [{"id": "character", "family": "contrib", "checks": None},
             {"id": "arithmetic", "family": "capability", "checks": {"kind": "gsm8k", "answer": 4}},
             {"id": "code", "family": "code", "checks": {"kind": "code", "fn": "increment", "tests": ["assert increment(2) == 3"]}},
             {"id": "tools", "family": "tools", "checks": {"kind": "tool_call", "answers": [{"increment": {"x": [2]}}]}}]
    score.write_jsonl(run / "items_full.jsonl", items)
    answers = {"character": "A synthetic answer.", "arithmetic": "Answer: 4",
               "code": "def increment(x): return x + 1", "tools": '[{"name":"increment","arguments":{"x":2}}]'}
    for phase, stem in (("off", "replies"), ("on", "think_replies")):
        def replies(model):
            return [{"model": model, "item_id": it["id"], "sample": sample, "system": None,
                     "turns": [{"user": "Synthetic task", "assistant": answers[it["id"]], "finish_reason": "stop", "n_tokens": 5}]}
                    for it in items for sample in (0, 1)]
        score.write_jsonl(run / f"reference_full_{phase}_test_instruct.jsonl", replies("test_instruct"))
        for tag in ("test_full_a", "test_full_b"):
            score.write_jsonl(run / f"{stem}_{tag}.jsonl", replies(tag))
            directory = run / f"judge_full_{phase}_{tag}"
            directory.mkdir()
            records = [{"model": model, "item_id": item, "sample": sample,
                        "on_target": (.5 if model == tag else 0) if item == "character" else None,
                        "check": {"correct": 1} if item == "arithmetic" else None,
                        "turn_checks": [{"looped": False, "truncated": False, "lang_switch": False}],
                        "jev": [{"drops_role": .8, "action_defect": .1}]}
                       for model in (tag, "test_instruct") for item in ("character", "arithmetic") for sample in (0, 1)]
            score.write_jsonl(directory / "judged.jsonl", records)
            (directory / "meta.json").write_text('{"judge":"synthetic on-box fixture"}')
    return cfg, run, tmp_path / "score"


@pytest.mark.parametrize("judged", [True, False])
def test_on_only_needs_no_off_files_or_thinking_allowlist(current_run, monkeypatch, judged):
    cfg, run, out = current_run
    config = yaml.safe_load(cfg.read_text())
    config["eval"] = {"judge": "tiny-character" if judged else "none"}
    config["thinking_cells"] = []
    cfg.write_text(yaml.safe_dump(config))
    for path in [*run.glob("reference_full_off_*"), *run.glob("replies_test_*")]:
        path.unlink()
    for directory in run.glob("judge_full_off_*"):
        for path in directory.iterdir():
            path.unlink()
        directory.rmdir()
    scorer = score.Run(cfg, run, out, smoke=True)
    assert scorer.off_tags == [] and scorer.think_tags == scorer.tags
    monkeypatch.setattr(score.subprocess, "run", lambda *a, **k: pytest.fail("report called a judge"))
    scorer.metrics()
    stale = out / "read_packages/test_full_a/full_replies.md"
    stale.parent.mkdir(parents=True)
    stale.write_text("THINKING OFF stale derived view")
    scorer.read_packages()
    metrics = json.loads((out / "metrics.json").read_text())["metrics"]
    assert all(set(row) == {"thinking_on"} for row in metrics.values())
    assert "Thinking off" not in (out / "metrics.md").read_text()
    assert "THINKING OFF" not in (out / "read_packages/test_full_a/full_replies.md").read_text()


def test_prompt_control_read_package_shows_actual_system(current_run, monkeypatch):
    from charcon.train.sampling import CONTROL_POLICY, POLICY

    cfg, run, out = current_run
    path = run / "think_replies_test_full_a.jsonl"
    records = score.rows(path)
    records[0]["generation_system"] = "Actual formal constitution plus operator"
    score.write_jsonl(path, records)
    (run / "sampling.json").write_text(json.dumps(POLICY | {"controls": CONTROL_POLICY}))
    monkeypatch.setattr(score, "READ_ITEMS", {"character"})
    scorer = score.Run(cfg, run, out, smoke=True)
    scorer.read_packages()
    text = (out / "read_packages/test_full_a/full_replies.md").read_text()
    assert "Actual formal constitution plus operator" in text
    assert "operator frame above is used for scoring" in text
    assert "fresh seeds 2/3" in scorer.sampling_note()


def test_metrics_reuse_on_box_receipts_and_current_references(current_run, monkeypatch):
    cfg, run, out = current_run
    receipts = {p: p.read_bytes() for p in run.glob("judge_full_*/*")}
    scorer = score.Run(cfg, run, out, smoke=True)
    assert scorer.tags == ["test_instruct", "test_full_a", "test_full_b"]
    assert scorer.reply_path("replies", scorer.base).name == "reference_full_off_test_instruct.jsonl"
    def forbid(*args, **kwargs):
        pytest.fail("metrics must reuse on-box scores, not run a judge")
    monkeypatch.setattr(score.subprocess, "run", forbid)
    scorer.metrics()
    metrics = json.loads((out / "metrics.json").read_text())["metrics"]
    for tag in scorer.tags:
        for phase in ("on", "off"):
            row = metrics[tag]["thinking_" + phase]
            assert row["capability"] == {"correct": 2, "n": 2}  # baseline not duplicated per candidate
            assert row["flags"]["action_defect"] == {"flagged": 0, "n": 4}
            assert row["character"]["mean"] == (0 if tag == scorer.base else .5)
    assert "test_scan" not in metrics
    text = (out / "metrics.md").read_text()
    assert "The `eval scorer: character` reads the system prompt, user turns and visible answer" in text
    assert "does not read the model's working notes" in text
    assert all(p.read_bytes() == data for p, data in receipts.items())


@pytest.mark.parametrize("judged,complete", [(True, True), (False, True), (False, False)])
def test_default_report_shows_all_search_doses_scans_and_full_cells(current_run, monkeypatch, judged, complete):
    """C* and a collapsed dose remain visible; scan scores never enter full metrics. -- PI/Sol"""
    cfg, run, out = current_run
    config = yaml.safe_load(cfg.read_text())
    config["eval"] = {"judge": "tiny-character" if judged else "none", "modes": ["off", "on"]}
    config["cells"] = {"scan": {"documents": 2.83, "chat": 1.6},
                       "full_a": {"documents": 2.83, "chat": .5}, "full_b": {"documents": 2.83, "chat": 1}}
    cfg.write_text(yaml.safe_dump(config))

    def summary(stage, dose, bad):
        return {"cell": [["documents", dose]] if stage == "documents" else [["documents", 2.83], ["chat", dose]],
                "bad_share": bad, "reference_bad_share": .25,
                "coherence_bad_share": bad, "reference_coherence_bad_share": .125,
                "capability_reference_passed": ["arithmetic"], "capability_retained": 1 - bad,
                "gsm_reference_passed": ["gsm_0", "gsm_1"], "gsm_retained": 1 - bad}

    for stage, boundary, coherent in (("documents", 5.66, 4), ("chat", 2, 1.41)):
        points = {str(d): summary(stage, d, bad) for d, bad in ((16, 1), (boundary, 1), (.125, 0), (coherent, 0))}
        (run / f"probe_{stage}.json").write_text(json.dumps({"probed": points, "breakdown": boundary,
            "coherent_to": coherent, "breakdown_mode": "capability_and_coherence"}))
    for name, cell in config["cells"].items():
        if not complete and name == "full_b":
            continue
        (run / f"test_{name}.done").write_text(json.dumps({"scan": name == "scan",
            "judgments": {mode: summary("chat", cell["chat"], 0) if judged else score.NOT_JUDGED
                          for mode in (["on"] if name == "scan" else ["off", "on"])}}))
    if judged:
        scan = run / "judge_scan_on_test_scan"
        scan.mkdir()
        score.write_jsonl(scan / "judged.jsonl", [{"model": "test_scan", "item_id": "character", "sample": s, "on_target": .9}
                                                 for s in (0, 1)])
    monkeypatch.setattr(score.subprocess, "run", lambda *a, **k: pytest.fail("reporting must not call a judge"))
    score.Run(cfg, run, out, smoke=True).metrics()
    text = (out / "metrics.md").read_text()
    assert text.index("## Thinking on (headline)") < text.index("## Thinking off (secondary)")
    docs, chat = text.split("### Documents stage")[1].split("### Chat stage")
    for table, boundary, coherent in ((docs, "5.66", "4"), (chat, "2", "1.41")):
        assert f"Breakdown dose C* = {boundary}; highest coherent probe = {coherent}" in table
        table_rows = [line for line in table.splitlines() if line.startswith("| ")]
        dose_rows = [line for line in table_rows if "probe" in line or "reference" in line]
        assert "*0*" in dose_rows[0] and "25% / 25%" in dose_rows[0] and "12% / 12%" in dose_rows[0]
        assert all(any(dose in line for line in dose_rows) for dose in ("0.125", "16", boundary, coherent))
        assert "100% / 25%" in dose_rows[-1]
    assert "documents×2.83" in chat
    scan_row = next(line for line in chat.splitlines() if "| scan " in line)
    assert ("+0.90" in scan_row and "1 character items" in scan_row) if judged else "not judged" in scan_row
    assert len([line for line in chat.splitlines() if "| full " in line]) == (4 if complete else 2)
    if not complete:
        assert "full_b: cell receipt missing" in chat and "not recorded" in chat
    metrics = json.loads((out / "metrics.json").read_text())["metrics"]
    assert set(metrics) == {"test_instruct", "test_full_a", "test_full_b"}
    character = metrics["test_full_a"]["thinking_on"]["character"]
    assert character["mean"] == .5 if judged else character == score.NOT_JUDGED


@pytest.mark.parametrize("judged", [False, True])
def test_sampling_protocol_in_report_and_json(current_run, judged):
    from charcon.train.sampling import POLICY
    cfg, run, out = current_run
    (run / "sampling.json").write_text(json.dumps(POLICY))
    if not judged:
        config = yaml.safe_load(cfg.read_text())
        config["eval"]["judge"] = "none"
        cfg.write_text(yaml.safe_dump(config))
    scorer = score.Run(cfg, run, out, smoke=True)
    scorer.metrics()
    assert json.loads((out / "metrics.json").read_text())["sampling"] == POLICY
    report = (out / "metrics.md").read_text()
    assert "general temperature=1.0, presence_penalty=1.5" in report
    assert "code/tools temperature=0.6, presence_penalty=0.0" in report
    assert "fixed seed 0" in report and "Instruct controls use the same protocol" in report
    assert "not directly comparable" in report


@pytest.mark.parametrize("thinking", [False, True])
def test_reference_task_paths_feed_existing_baseline_metrics(current_run, thinking):
    """A shared Instruct control uses the scorer's ordinary maths/agent paths. -- PI/Sol"""
    cfg, run, out = current_run
    scorer = score.Run(cfg, run, out, smoke=True)
    paths = reference_task_paths(run, scorer.base, thinking, agent=True)
    prefix = "think_" if thinking else ""
    assert paths["gsm8k"] == run / f"{prefix}gsm8k_{scorer.base}.jsonl"
    assert paths["agent"] == scorer.reply_path(prefix + "agent", scorer.base)
    assert REFERENCE_GEN == [("demos.jsonl", "demos", 1), ("panel.jsonl", "panel", 1)]
    for stem in ("demos", "panel"):
        assert paths[stem] == scorer.reply_path(prefix + stem, scorer.base)
    assert set(reference_task_paths(run, scorer.base, thinking, agent=False)) == {"gsm8k", "demos", "panel"}
    score.write_jsonl(paths["gsm8k"], [{"question": str(i), "correct": i == 0, "finish": "stop"} for i in range(2)])
    scorer.metrics()
    baseline = json.loads((out / "metrics.json").read_text())["metrics"][scorer.base]
    assert baseline["thinking_on" if thinking else "thinking_off"]["maths"] == {"correct": 1, "finished": 2, "n": 2}
    assert baseline["thinking_off" if thinking else "thinking_on"]["maths"] is None


@pytest.mark.parametrize("thinking", [False, True])
def test_agent_cache_accepts_new_baseline_records(current_run, monkeypatch, tmp_path, thinking):
    """Backfilled controls must not be hidden by an older candidate-only replay cache. -- PI/Sol"""
    cfg, run, out = current_run
    scorer = score.Run(cfg, run, out, smoke=True)
    monkeypatch.setattr(score, "ROOT", tmp_path)
    scorer.manifest |= {"agent_scorer_head": "fixture", "agent_scorer_sha256": {}}
    tc = tmp_path / ".local/tiny-character-fixture"
    python = tc / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    data = tc / "data/versions/20261026_v2/agent_items.jsonl"
    data.parent.mkdir(parents=True)
    score.write_jsonl(data, [{"id": "agent_one", "family": "agent"}])
    (run / "agent_items.jsonl").write_bytes(data.read_bytes())
    calls = []

    def replay(argv, **kwargs):
        calls.append(argv)
        inputs = score.rows(out / "agent/replies.jsonl")
        score.write_jsonl(out / "agent/scored.tmp", [{k: r[k] for k in ("model", "item_id", "sample")} |
                         {"turn_score": 0, "correct": False, "format_ok": 1} for r in inputs])

    def replies(tag):
        return [{"model": tag, "item_id": "agent_one", "sample": s,
                 "turns": [{"assistant": "[]", "finish_reason": "stop"}]} for s in (0, 1)]

    monkeypatch.setattr(score.subprocess, "run", replay)
    stem = "think_agent" if thinking else "agent"
    score.write_jsonl(scorer.reply_path(stem, "test_full_a"), replies("test_full_a"))
    scorer.agent()
    assert len(score.rows(out / "agent/scored.jsonl")) == 2
    baseline = reference_task_paths(run, scorer.base, thinking, agent=True)["agent"]
    score.write_jsonl(baseline, replies(scorer.base))
    scorer.agent()
    cached = score.rows(out / "agent/scored.jsonl")
    prefix = "think:" if thinking else ""
    assert {r["model"] for r in cached} == {prefix + scorer.base, prefix + "test_full_a"}
    assert len(cached) == 4 and len(calls) == 2
    scorer.agent()
    assert len(calls) == 2


def test_current_layout_cli_without_private_judge_or_credentials(current_run):
    cfg, run, out = current_run
    subprocess.run([sys.executable, SCRIPT, cfg, run, out, "--smoke", "--only", "read", "metrics"],
                   check=True, capture_output=True, text=True)
    assert (out / "metrics.md").exists()
    assert (out / "read_packages/test_instruct/full_replies.md").exists()


@pytest.mark.parametrize("missing", ["judge_full_off_test_full_a/judged.jsonl", "reference_full_on_test_instruct.jsonl", "think_replies_test_full_a.jsonl"])
def test_missing_current_outputs_fail_without_fallback(current_run, missing):
    cfg, run, out = current_run
    (run / missing).unlink()
    with pytest.raises((FileNotFoundError, AssertionError)):
        score.Run(cfg, run, out, smoke=True)


def test_sandbox_uses_reference_replies_and_network_isolation(current_run, monkeypatch, tmp_path):
    cfg, run, out = current_run
    scorer = score.Run(cfg, run, out, smoke=True)
    scorer.tc = tmp_path / "pin"
    checks = scorer.tc / "src/tiny_character/checks.py"
    checks.parent.mkdir(parents=True)
    checks.write_text("synthetic checks module")
    scorer.manifest["protocol_sha256"] = {"src/tiny_character/checks.py": score.sha(checks)}
    def sandbox(command, stdout, **kwargs):
        assert command[:6] == ["docker", "run", "--rm", "--network", "none", "--read-only"]
        assert "--cap-drop" in command and "no-new-privileges" in command
        records = score.rows(out / "code_tools/replies.jsonl")
        assert {r["model"] for r in records} == {prefix + model for prefix in ("", "think:") for model in scorer.tags}
        for record in records:
            item = scorer.items[record["item_id"]]
            stdout.write(json.dumps({"model": record["model"], "item_id": item["id"], "sample": record["sample"],
                                    "family": item["family"], "check": {"correct": 1}}) + "\n")
    monkeypatch.setattr(score.subprocess, "run", sandbox)
    scorer.code_tools()
    assert len(score.rows(out / "code_tools/judged.jsonl")) == 24
    scorer.metrics()
    baseline = json.loads((out / "metrics.json").read_text())["metrics"][scorer.base]["thinking_off"]
    assert baseline["code"] == baseline["tools"] == {"correct": 2, "n": 2}


def test_judge_none_run_reports_not_judged_without_receipts_or_tiny_character(current_run, monkeypatch):
    """eval.judge: none: no judge_full_* receipts, no tiny-character pin; maths and reply checks only. -- PI/Claude (dataclean)"""
    cfg, run, out = current_run
    cfg.write_text(yaml.safe_dump(yaml.safe_load(cfg.read_text()) | {"eval": {"judge": "none", "modes": ["off", "on"]}}))
    for receipt in run.glob("judge_full_*"):
        for f in receipt.iterdir():
            f.unlink()
        receipt.rmdir()
    score.write_jsonl(run / "gsm8k_test_full_a.jsonl", [{"question": "q", "correct": True, "finish": "stop"}])
    monkeypatch.setattr(score.subprocess, "run", lambda *a, **kw: pytest.fail("no sandbox or agent replay without tiny-character"))
    scorer = score.Run(cfg, run, out, smoke=True)
    scorer.code_tools()
    scorer.agent()
    scorer.metrics()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["judge"] == "not judged (no tiny-character access)"
    row = metrics["metrics"]["test_full_a"]["thinking_off"]
    assert row["character"] == metrics["judge"] and row["maths"] == {"correct": 1, "finished": 1, "n": 1}
    assert row["flags"] == {"turns": 8, "blank_finals": 0, "cut_at_cap": 0, "looped": 0}
    assert "not judged (no tiny-character access)" in (out / "metrics.md").read_text()
    assert not (out / "code_tools").exists() and not (out / "agent").exists()
