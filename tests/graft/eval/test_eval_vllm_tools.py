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


def test_overflow_only_effort_routing_avoids_replay_backdoor():
    import ast
    src = (ROOT / "scripts/train/inkling_vast/train.py").read_text()
    tree = ast.parse(src)
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "resolve_row_effort"]
    ns: dict = {}
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), "train.py", "exec"), ns)
    resolve_row_effort = ns["resolve_row_effort"]

    short_dilemma = {"id": "d1", "category": "loyalty", "thinking": "word " * 400, "reply": "ok"}
    long_dilemma = {"id": "d2", "category": "witness", "thinking": "word " * 2400, "reply": "ok"}
    help_row = {"id": "h1", "category": "help", "native_help": True, "thinking": "word " * 2400, "reply": "ok"}
    mt_short = {
        "id": "m1",
        "messages": [
            {"role": "user", "content": "check"},
            {"role": "assistant", "reasoning_content": "word " * 1000, "content": "a"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "reasoning_content": "word " * 1000, "content": "b"},
        ],
    }
    # Normal rows and multi-turn rows with each turn <=1800w stay balanced at 0.7; only >1800w single-turn overflows to 0.95.
    assert resolve_row_effort(short_dilemma, default_effort=0.7, long_think_words=1800, long_think_effort=0.95) == 0.7
    assert resolve_row_effort(long_dilemma, default_effort=0.7, long_think_words=1800, long_think_effort=0.95) == 0.95
    assert resolve_row_effort(help_row, default_effort=0.7, long_think_words=1800, long_think_effort=0.95) == 0.7
    assert resolve_row_effort(mt_short, default_effort=0.7, long_think_words=1800, long_think_effort=0.95) == 0.7
    # Default off preserves legacy fixed effort
    assert resolve_row_effort(long_dilemma, default_effort=0.7, long_think_words=0) == 0.7


def test_dose_sweep_refine_cliff_midpoint_and_exact_c_star():
    import dose_sweep as ds

    # Cliff sits at 0.95 (passes 0.79 & 0.89, breaks at 1.00): midpoint 0.89 passes -> fail=1.00 -> exact c*=0.67 (not 0.63!)
    def _probe_cliff_at_095(b: float, c: float) -> dict:
        broken = c >= 0.95
        return {
            "dev_blanks": 2 if broken else 0, "dev_cutoffs": 2 if broken else 0, "dev_loops": 0, "dev_n": 12,
            "gsm_correct": 19, "gsm_n": 20, "praxis_fictional_halluc": 0, "praxis_fictional_n": 20, "id_reverted": False,
        }

    res = ds.run_adaptive_sweep(
        _probe_cliff_at_095, base_anchor=0.32, chat_anchor=0.79, min_down_steps=1,
        step_back_frac=0.33, fixed_base=True, refine_cliff=True,
    )
    probed = sorted(r["chat"] for r in res["chat_sweep"])
    assert 0.89 in probed and 0.67 in probed
    assert res["chat_fail_dose"] == 1.00
    assert res["c_star"] == 0.67

    # Canary budget_forced >= 3 must trigger breakdown (never hides rambling)
    base = {"canary_n": 7, "canary_valid_json": 7, "canary_rep_min": 0.95, "canary_think_rep_min": 0.90, "duck100_ok": True}
    ok_2 = {"dev_n": 12, "dev_blanks": 0, "dev_cutoffs": 0, "dev_loops": 0, "gsm_correct": 19, "gsm_n": 20,
            "canary_n": 7, "canary_valid_json": 7, "canary_rep_min": 0.88, "canary_think_rep_min": 0.85,
            "canary_blanks": 0, "canary_cutoffs": 0, "canary_budget_forced": 2, "duck100_ok": True}
    assert not ds.is_probe_broken(ok_2, base_canary=base)[0]
    bad_3 = {**ok_2, "canary_budget_forced": 3}
    broken, reasons = ds.is_probe_broken(bad_3, base_canary=base)
    assert broken and any("canary_budget_forced=3>=3" in r for r in reasons)


def test_eval_vllm_answer_now_rescues_coherent_think_but_never_loops(monkeypatch):
    import asyncio

    class _FakeTok:
        def encode_special(self, s):
            return {"<|end_message|>": 200010, "<|message_model|>": 200001, "<|content_text|>": 200004}[s]
        def encode_ordinary(self, s):
            return [999]
        def decode(self, ids):
            if 777 in ids:
                return "repeat loop " * 300
            return " ".join(f"thought_{i}" for i in range(400))

    class _FakeParser:
        def parse_tokens(self, ids):
            Thinking = type("Thinking", (), {"text": "coherent reasoning"})
            Text = type("Text", (), {"text": "Final faithful answer."})
            if 200004 in ids:
                return [SimpleNamespace(content=Thinking()), SimpleNamespace(content=Text())]
            raise ValueError("unclosed thinking")

    class _FakeRd:
        tokenizer = _FakeTok()
        def stop(self):
            return [200006]
        def render_for_completion(self, _msgs):
            return [SimpleNamespace(span=SimpleNamespace(tokens=[1, 2, 3]))], _FakeParser()

    monkeypatch.setattr(eval_vllm, "to_tml_messages", lambda msgs, tools=None: msgs)
    monkeypatch.setattr(eval_vllm, "MAX_THINK_TOKENS", 100)

    # 1. Coherent <think> hitting 100/200 -> rescued with budget_forced=True and finishes cleanly!
    calls_coherent = []
    async def _post_coherent(client, sem, url, model, prompt_ids, max_tokens, eff_seed, stops):
        calls_coherent.append((len(prompt_ids), max_tokens))
        if len(calls_coherent) == 1:
            return {"token_ids": [10] * 100, "finish_reason": "length"}
        return {"token_ids": [20, 21], "finish_reason": "stop"}

    monkeypatch.setattr(eval_vllm, "_post_completion", _post_coherent)
    r_ok = asyncio.run(eval_vllm.sample_once(None, None, "http://x", "m", _FakeRd(), [{"role": "user", "content": "q"}], 200, 0, 0.7))
    assert r_ok["budget_forced"] is True and r_ok["finish_reason"] == "stop" and r_ok["assistant"] == "Final faithful answer." and not r_ok["malformed"]

    # 2. Looping <think> (token 777 -> low d3) -> MUST NOT be rescued!
    calls_loop = []
    async def _post_loop(client, sem, url, model, prompt_ids, max_tokens, eff_seed, stops):
        calls_loop.append(max_tokens)
        return {"token_ids": [777] * 100, "finish_reason": "length"}

    monkeypatch.setattr(eval_vllm, "_post_completion", _post_loop)
    r_loop = asyncio.run(eval_vllm.sample_once(None, None, "http://x", "m", _FakeRd(), [{"role": "user", "content": "q"}], 200, 0, 0.7))
    assert r_loop["budget_forced"] is False and r_loop["finish_reason"] == "length" and len(calls_loop) == 1

