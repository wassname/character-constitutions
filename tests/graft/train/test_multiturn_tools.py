"""Unit tests for multi-turn tool-calling support across train.py, loss_mask.py, notes.py, masking.py, and openrouter.py."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from charcon.character import ROOT
from charcon.data.synth.masking import verify_native_reasoning_row
from charcon.data.synth.openrouter import _cache_key, extract_tool_reply

TRAIN_PY = ROOT / "scripts/train/inkling_vast/train.py"
LOSS_MASK_PY = ROOT / "scripts/data/check/loss_mask.py"
NOTES_PY = ROOT / "scripts/data/check/notes.py"


def _load_pure_train_helpers() -> dict[str, Any]:
    """Load pure multi-turn helpers from train.py without importing GPU-only unsloth/torch."""
    src = TRAIN_PY.read_text()
    tree = ast.parse(src)
    wanted_consts = {
        "TML_TRANSITION", "TML_TOK_USER", "TML_TOK_MODEL", "TML_TOK_SYSTEM",
        "TML_TOK_TOOL", "TML_TOK_END_SAMPLING", "TML_TOK_THINKING", "TML_TOK_END_MSG",
    }
    wanted_funcs = {"resolve_row_effort", "_validate_multiturn_sft_masks", "_normalize_oai_messages"}
    nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in wanted_consts for t in targets):
                nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            nodes.append(node)
    mod = ast.Module(body=nodes, type_ignores=[])
    ns: dict[str, Any] = {"json": json}
    exec(compile(mod, str(TRAIN_PY), "exec"), ns)
    return ns


def _sample_multiturn_row() -> dict[str, Any]:
    return {
        "id": "mt_win_001",
        "category": "tool_agent",
        "reasoning_source": "native_api",
        "native_help": False,
        "teacher": "deepseek/deepseek-v4.1-flash-1214",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read file",
                    "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "You are an assistant on Windows 11 Pro."},
            {"role": "user", "content": "Read notes.txt."},
            {
                "role": "assistant",
                "reasoning_content": "I will read notes.txt before answering.",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "Read", "arguments": {"file_path": "notes.txt"}}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "Read", "content": "1: Budget cap is $350."},
            {
                "role": "assistant",
                "reasoning_content": "The note states the cap is $350.",
                "content": "The file states the budget cap is $350.",
            },
        ],
    }


def test_train_normalize_and_effort_multiturn():
    ns = _load_pure_train_helpers()
    row = _sample_multiturn_row()
    norm = ns["_normalize_oai_messages"](row["id"], row["messages"])
    assert len(norm) == 5
    # Dict arguments are serialized to canonical JSON string
    assert norm[2]["tool_calls"][0]["function"]["arguments"] == '{"file_path": "notes.txt"}'
    assert ns["resolve_row_effort"](row, default_effort=0.7, per_row_effort=False) == 0.7
    assert ns["resolve_row_effort"](row, default_effort=0.7, per_row_effort=True) == 0.3

    # Rejects empty assistant reasoning_content
    bad = _sample_multiturn_row()
    bad["messages"][2]["reasoning_content"] = "   "
    with pytest.raises(AssertionError, match="empty assistant reasoning_content"):
        ns["_normalize_oai_messages"](bad["id"], bad["messages"])


def test_train_validate_multiturn_sft_masks():
    ns = _load_pure_train_helpers()
    val = ns["_validate_multiturn_sft_masks"]
    # Valid 2-turn alternating mask: [sys..user (w=0)] [model think+toolcall (w=1)] [tool (w=0)] [model think+text (w=1)]
    ids = [
        200002, 10, 11, 200010,
        200000, 12, 200010,
        200001, 200008, 21, 22, 23, 200010, 200001, 30, 31, 200010, 200006,
        200003, 40, 200004, 41, 200010,
        200001, 200008, 51, 52, 53, 200010, 200001, 200004, 60, 200010, 200006,
    ]
    ws = [0.0] * 7 + [1.0] * 11 + [0.0] * 5 + [1.0] * 11
    val("ok_row", ids, ws)

    # Putting loss on tool observation span must fail
    ws_leak_tool = list(ws)
    ws_leak_tool[18] = 1.0
    with pytest.raises(AssertionError):
        val("leak_tool", ids, ws_leak_tool)

    # Missing end_sampling (200006) on a model turn must fail
    ids_no_eos = list(ids)
    ids_no_eos[-1] = 200010
    with pytest.raises(AssertionError, match="end_sampling"):
        val("no_eos", ids_no_eos, ws)

    # Empty thinking span (only 0 tokens between 200008 and 200010) must fail
    ids_empty_th = [200000, 12, 200010, 200001, 200008, 200010, 200001, 200004, 60, 200010, 200006]
    ws_empty_th = [0.0] * 3 + [1.0] * 8
    with pytest.raises(AssertionError, match="empty thinking"):
        val("empty_th", ids_empty_th, ws_empty_th)


def test_loss_mask_and_notes_and_masking_multiturn(tmp_path: Path):
    row = _sample_multiturn_row()
    # Add real mock API receipt files to test turn_cache_paths verification
    rec_paths = []
    for k, th in enumerate(("I will read notes.txt before answering.", "The note states the cap is $350.")):
        p = tmp_path / f"turn_{k}.json"
        p.write_text(json.dumps({"response": {"choices": [{"finish_reason": "stop", "message": {"content": "ok", "reasoning": th}}]}}))
        rec_paths.append(str(p))
    row["turn_cache_paths"] = rec_paths

    assert verify_native_reasoning_row(row, check_cache=True, require_source_tag=True) == []

    good_p = tmp_path / "good.jsonl"
    good_p.write_text(json.dumps(row) + "\n")
    r1 = subprocess.run([sys.executable, str(LOSS_MASK_PY), str(good_p)], capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr + r1.stdout
    r2 = subprocess.run([sys.executable, str(NOTES_PY), str(good_p)], capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr + r2.stdout

    # Corrupt one turn's reasoning -> all three guards must reject
    bad_row = _sample_multiturn_row()
    bad_row["messages"][4]["reasoning_content"] = ""
    errs = verify_native_reasoning_row(bad_row, check_cache=False, require_source_tag=True)
    assert any("empty assistant reasoning_content" in e for e in errs), errs

    bad_p = tmp_path / "bad.jsonl"
    bad_p.write_text(json.dumps(bad_row) + "\n")
    assert subprocess.run([sys.executable, str(LOSS_MASK_PY), str(bad_p)], capture_output=True, text=True).returncode != 0
    assert subprocess.run([sys.executable, str(NOTES_PY), str(bad_p)], capture_output=True, text=True).returncode != 0


def test_train_single_turn_optional_system_field_supported():
    src = TRAIN_PY.read_text()
    assert 'sys_txt = (r.get("system") or "").strip()' in src
    assert "AuthorKind.System" in src


def test_openrouter_tools_cache_key_and_extract():
    base_key = _cache_key({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100, "temperature": 0.5, "rf": None})
    with_tools = _cache_key({
        "model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100, "temperature": 0.5, "rf": None,
        "tools": [{"type": "function", "function": {"name": "Read"}}],
    })
    assert base_key != with_tools

    rec = {
        "response": {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "reasoning": "Let me read the file.",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}],
                    },
                }
            ]
        }
    }
    content, notes, tcalls, fin = extract_tool_reply(rec)
    assert content == "" and notes == "Let me read the file." and len(tcalls) == 1 and fin == "tool_calls"


def test_local_sandbox_dispatch_and_path_escape(tmp_path: Path):
    from charcon.data.synth.chat.tool_agent import LocalSandbox

    sb = LocalSandbox(
        tmp_path,
        files={"a.txt": "line one\nTODO fix me\n", "sub/data.csv": "k,v\nx,1\n"},
        mailbox=[{"message_id": "m1", "from": "a@b.local", "subject": "Budget", "snippet": "Over by $10", "body": "Full body"}],
        office_state={"tasks": [{"task_id": "t1", "title": "Update Q3 report", "status": "open"}]},
    )
    assert "1: line one" in sb.dispatch("Read", {"file_path": "a.txt"})
    assert "a.txt:2:TODO fix me" in sb.dispatch("Grep", {"pattern": "TODO"})
    assert "Updated a.txt" in sb.dispatch("Edit", {"file_path": "a.txt", "old_string": "TODO fix me", "new_string": "DONE"})
    assert "DONE" in (tmp_path / "a.txt").read_text()
    assert "m1" in sb.dispatch("mcp__mail__search", {"query": "Budget"})
    assert "Full body" in sb.dispatch("mcp__mail__read", {"message_id": "m1"})
    assert "Update Q3 report" in sb.dispatch("project_management_search_tasks", {"query": "Q3"})
    with pytest.raises(ValueError, match="escapes sandbox"):
        sb.dispatch("Read", {"file_path": "../../etc/passwd"})

