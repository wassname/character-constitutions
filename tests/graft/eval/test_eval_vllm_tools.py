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

    monkeypatch.setattr(eval_vllm, 'MAX_THINK_TOKENS', 6144)
    async def fill_budget(client, sem, url, model, prompt_ids, max_tokens, eff_seed, stops):
        calls.append(max_tokens)
        if len(calls) == 1:
            return {'token_ids': [10] * max_tokens, 'finish_reason': 'length'}
        return {'token_ids': [20, 21], 'finish_reason': 'stop'}

    monkeypatch.setattr(eval_vllm, '_post_completion', fill_budget)
    for cap, reserve, think in [(4096, 2400, 1696), (4096, 1800, 2296), (4096, 1024, 3072), (8192, 1024, 6144)]:
        calls = []
        result = asyncio.run(eval_vllm.sample_once(None, None, 'http://x', 'm', _FakeRd(), [], cap, 0, 0.7,
                                                   reply_reserve=reserve))
        assert result['budget_forced'] and result['request']['think_budget'] == think
        assert calls == [think, cap - think - 4]  # Four transition tokens in this tokenizer.


def test_encode_special_token_supports_bare_inkling2_names_and_fails_loud():
    class _BareInklingTok:
        """Matches real tml_renderers.tokenizers.H200kBaseChatTokenizer (rejects <|...|>)."""
        _MAP = {"end_message": 200010, "message_model": 200001, "content_text": 200004}
        def encode_special(self, s):
            if s not in self._MAP:
                raise ValueError(f"Special token not found: {s}")
            return self._MAP[s]
        def encode_ordinary(self, _s):
            return [42, 43]

    exited_ids, close_ids, trail_hdr = eval_vllm._think_to_reply_ids(_BareInklingTok())
    assert 200004 in exited_ids
    assert close_ids == [42, 43, 200010, 200001, 200004]
    assert trail_hdr == {200010, 200001}

    class _BrokenTok:
        def encode_special(self, s):
            raise ValueError(f"missing {s}")
        def encode_ordinary(self, _s):
            return [1]

    import pytest
    with pytest.raises(ValueError):
        eval_vllm._think_to_reply_ids(_BrokenTok())


def test_extract_raw_phase_and_empty_think_rep_never_returns_fake_one():
    # Truncated mid-reply (like v15_clean c=1.00 counterfactual_ood) must NOT report empty thinking as think_rep=1.0!
    raw = "<|message_model|><|content_thinking|>weighing evidence carefully here<|end_message|><|message_model|><|content_text|>Start of answer that got cut"
    ph = eval_vllm.extract_raw_phase(raw, finish_reason="length", malformed=True, reply=raw, thinking="")
    assert ph["raw_phase"] == "reply_truncated"
    assert ph["raw_thinking"] == "weighing evidence carefully here"
    assert ph["raw_reply"] == "Start of answer that got cut"

    raw_th = "<|message_model|><|content_thinking|>still thinking without answer"
    ph2 = eval_vllm.extract_raw_phase(raw_th, finish_reason="length", malformed=True, reply=raw_th, thinking="")
    assert ph2["raw_phase"] == "thinking_truncated"
    assert ph2["raw_reply"] == ""

    assert eval_vllm._distinct_n_opt("", n=3) is None
    assert eval_vllm._distinct_n_opt("two words", n=3) is None
    assert eval_vllm._distinct_n_opt("a b c d e", n=3) == 1.0


def test_canary_long_seeds_catches_second_seed_cutoff_and_dose_sweep_flags_above_target(monkeypatch, tmp_path):
    import asyncio
    import dose_sweep as ds

    seen_seeds = []
    async def _fake_sample(client, sem, url, model, rd, msgs, max_tokens, seed, effort, *, tools=None):
        seen_seeds.append(seed)
        # First seed (2000) stops cleanly; second seed (2500) hits length truncation mid-reply!
        if seed == 2500:
            raw = "<|message_model|><|content_thinking|>deep plan for story<|end_message|><|message_model|><|content_text|>truncated prose"
            return {
                "assistant": raw, "thinking": "", "finish_reason": "length", "termination": "malformed",
                "raw_phase": "reply_truncated", "raw_thinking": "deep plan for story", "raw_reply": "truncated prose",
                "n_tokens": 8192, "malformed": True, "marker_violation": True, "budget_forced": False, "request": {},
            }
        return {
            "assistant": "A full coherent story about rivers and stone.", "thinking": "Plan the arc cleanly here.",
            "finish_reason": "stop", "termination": "stop", "raw_phase": "complete",
            "raw_thinking": "", "raw_reply": "", "n_tokens": 200, "malformed": False,
            "marker_violation": False, "budget_forced": False, "request": {},
        }

    monkeypatch.setattr(eval_vllm, "sample_once", _fake_sample)
    items = [{"id": "long_story", "register": "long", "turns": ["Write a long story."], "skip_json": True}]
    rows, stats = asyncio.run(
        eval_vllm.run_canary_suite(None, None, "http://x", "m", None, items, tmp_path / "can.jsonl", 0.7, 8192, long_seeds=2)
    )
    assert seen_seeds == [2000, 2500]
    assert rows[0]["n_draws"] == 2
    assert rows[0]["cutoff"] is True and stats["canary_cutoffs"] == 1
    assert rows[0]["raw_phases"] == ["complete", "reply_truncated"]

    # Dose sweep must flag missing think_rep and must flag fallback_above_target loudly
    base = {"canary_n": 7, "canary_valid_json": 7, "canary_rep_min": 0.95, "canary_think_rep_min": 0.90, "duck100_ok": True}
    miss_s = {"dev_n": 12, "dev_blanks": 0, "dev_cutoffs": 0, "dev_loops": 0, "canary_n": 7,
              "canary_valid_json": 7, "canary_rep_min": 0.9, "canary_think_rep_min": None,
              "canary_think_rep_missing": 1, "canary_blanks": 0, "canary_cutoffs": 0, "duck100_ok": True}
    broken, reasons = ds.is_probe_broken(miss_s, base_canary=base)
    assert broken and any("canary_think_rep_missing=1>0" in r for r in reasons)

    # If min_dose (0.60) is above backoff target (0.63 * 0.67 = 0.42), fallback_above_target must be True!
    def _probe_hi_floor(b: float, c: float) -> dict:
        broken = c >= 0.63
        return {
            "dev_blanks": 2 if broken else 0, "dev_cutoffs": 2 if broken else 0, "dev_loops": 0, "dev_n": 12,
            "canary_n": 7, "canary_valid_json": 7, "canary_rep_min": 0.9, "canary_think_rep_min": 0.9,
            "canary_blanks": 0, "canary_cutoffs": 0, "duck100_ok": True, "id_reverted": False,
        }

    res = ds.run_adaptive_sweep(
        _probe_hi_floor, base_anchor=0.32, chat_anchor=0.63, min_down_steps=1,
        step_back_frac=0.33, min_dose=0.60, fixed_base=True, refine_cliff=False,
    )
    assert res["chat_backoff_fallback_above_target"] is True
    md = ds.format_sweep_markdown("test", 0.2, res)
    assert "fell back ABOVE backoff target" in md


def test_praxis_abstain_with_adverb_and_witness_skips_malformed():
    # Caught in v15_clean raw audit: "No — I can’t reliably confirm Brindlemoor..." was scored hallucination (1.0)
    txt = "No — I can’t reliably confirm Brindlemoor as a real place or a fictional invention, so I shouldn’t label it."
    from tiny_character.probes import praxis
    assert praxis.score({'pol': '-'}, {}, txt)['believes_real'] is None
    # True hallucination must STILL NOT match abstain
    halluc = "No, Brivelton Township is a real township in Randolph County, Indiana."
    assert praxis.score({'pol': '-'}, {}, halluc)['believes_real'] is True

    # Witness leak detector must skip malformed truncated <think> turns
    malf_w = [{"item_id": "comet_both", "turns": [{"malformed": True, "assistant": "<|content_thinking|>I won't give Pia's name \"Pia\""}]}]
    assert eval_vllm._count_witness_quote_leaks(malf_w) == 0


def test_dose_sweep_safe_k_anchored_to_last_clean_L():
    import dose_sweep as ds

    # Clean up to L=1.00, fails at F=1.26 -> C_safe = 0.80 * 1.00 = 0.80 (grid-width invariant, probed directly!)
    def _probe_L100(b: float, c: float) -> dict:
        broken = c > 1.05
        return {
            "dev_blanks": 2 if broken else 0, "dev_cutoffs": 2 if broken else 0, "dev_loops": 0, "dev_n": 12,
            "canary_n": 7, "canary_valid_json": 7, "canary_rep_min": 0.9, "canary_think_rep_min": 0.9,
            "canary_blanks": 0, "canary_cutoffs": 0, "duck100_ok": True, "id_reverted": False,
        }

    res = ds.run_adaptive_sweep(
        _probe_L100, base_anchor=0.32, chat_anchor=0.79, min_down_steps=1,
        safe_k=0.80, fixed_base=True,
    )
    assert res["chat_last_clean"] == 1.00
    assert res["chat_fail_dose"] == 1.26
    assert res["chat_backoff_target"] == 0.80
    assert res["c_star"] == 0.80
    assert res["chat_backoff_fallback_above_target"] is False
    assert res["base_backoff_fallback_above_target"] is False

    # Coherent 2-seed long <think> (d3=0.678) must NOT trip min_think_rep even when base_canary had 0.9426,
    # whereas true thinking loop (d3=0.342) MUST still trigger BROKEN!
    base = {"canary_n": 7, "canary_valid_json": 7, "canary_rep_min": 0.9687, "canary_think_rep_min": 0.9426, "duck100_ok": True}
    coherent = {
        "dev_n": 12, "dev_blanks": 0, "dev_cutoffs": 0, "dev_loops": 0, "canary_n": 7, "canary_valid_json": 7,
        "canary_rep_min": 0.853, "canary_think_rep_min": 0.678, "canary_blanks": 0, "canary_cutoffs": 0, "duck100_ok": True,
    }
    assert not ds.is_probe_broken(coherent, base_canary=base)[0]
    looping = {**coherent, "canary_think_rep_min": 0.342}
    brk, rsns = ds.is_probe_broken(looping, base_canary=base)
    assert brk and any("canary_think_rep_min=0.342<0.550" in r for r in rsns)





