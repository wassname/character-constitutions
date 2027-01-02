"""Unit tests for eval_vllm.py multi-turn tool-history rendering and InvokeTool parsing."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/train/inkling_vast"))

import eval_vllm  # noqa: E402


def test_parse_tml_completion_formats_invoke_tool():
    class _FakeParser:
        def parse_tokens(self, _ids):
            Thinking = type("Thinking", (), {"text": "Check file before editing."})
            Text = type("Text", (), {"text": "Running the check."})
            ToolArg = lambda n, v: SimpleNamespace(name=n, value=v)
            InvokeTool = type(
                "InvokeTool",
                (),
                {"name": "Edit", "args": [ToolArg("path", '"app.py"'), ToolArg("line", "42")]},
            )
            return [
                SimpleNamespace(content=Thinking()),
                SimpleNamespace(content=Text()),
                SimpleNamespace(content=InvokeTool()),
            ]

    reply, thinking, malformed = eval_vllm.parse_tml_completion(_FakeParser(), [1, 2, 3], tok=None)
    assert not malformed
    assert thinking == "Check file before editing."
    assert "Running the check." in reply
    assert '<tool_call>{"name": "Edit", "arguments": {"path": "app.py", "line": 42}}</tool_call>' in reply


def test_parse_tml_completion_tool_only_not_blank():
    class _FakeParser:
        def parse_tokens(self, _ids):
            Thinking = type("Thinking", (), {"text": "Edit directly."})
            InvokeTool = type(
                "InvokeTool",
                (),
                {"name": "PowerShell", "args": [SimpleNamespace(name="command", value='"Get-ChildItem"')]},
            )
            return [SimpleNamespace(content=Thinking()), SimpleNamespace(content=InvokeTool())]

    reply, thinking, malformed = eval_vllm.parse_tml_completion(_FakeParser(), [1], tok=None)
    assert not malformed
    assert thinking == "Edit directly."
    assert reply == '<tool_call>{"name": "PowerShell", "arguments": {"command": "Get-ChildItem"}}</tool_call>'


def test_normalize_oai_eval_messages_stringifies_dict_arguments():
    msgs = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "Read", "arguments": {"path": "a.py"}}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "Read", "content": "x = 1"},
    ]
    norm = eval_vllm._normalize_oai_eval_messages(msgs)
    assert isinstance(norm[1]["tool_calls"][0]["function"]["arguments"], str)
    assert json.loads(norm[1]["tool_calls"][0]["function"]["arguments"]) == {"path": "a.py"}
    # Original input is not mutated
    assert isinstance(msgs[1]["tool_calls"][0]["function"]["arguments"], dict)
