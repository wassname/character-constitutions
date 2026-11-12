"""Recorder regressions, not model or GPU smoke tests. -- PI/OpenAI"""
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    "gen_replies", Path(__file__).resolve().parents[2] / "scripts/eval/19_gen_replies.py"
)
gen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gen)


class ReplyRecorderTests(unittest.TestCase):
    def test_chat_preserves_markers_and_request(self):
        for text in ("plain", "prefix <think>raw", "raw</think>suffix"):
            with self.subTest(text=text):
                response = {"choices": [{"message": {"content": text}, "finish_reason": "length"}],
                            "usage": {"completion_tokens": 17}}
                with patch.object(gen.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as call:
                    row = gen.chat("http://local/v1", "model", [], 123, 3)
                self.assertEqual(row["assistant"], text)
                self.assertEqual(row["marker_violation"], text != "plain")
                self.assertEqual((row["finish_reason"], row["n_tokens"]), ("length", 17))
                request = json.loads(call.call_args.args[0].data)
                self.assertEqual(request, {"model": "model", "messages": [], "max_tokens": 123,
                                          "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                                          "presence_penalty": 1.5, "repetition_penalty": 1.0, "seed": 3,
                                          "chat_template_kwargs": {"enable_thinking": False}})

    def test_prompt_control_and_independent_repeat_keep_actual_requests(self):
        from charcon.train.sampling import validate_reply_sampling

        response = {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 2}}
        item = {"id": "control", "system": "Original operator role", "turns": ["first", "second"], "max_new_tokens": 123}
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "wire.jsonl"
            args = SimpleNamespace(url="http://local/v1", model="prompted", base_model="base", thinking_budget=0,
                                   trace=trace, max_tokens_cap=0, system_prefix="Formal constitution", sample_offset=2)
            with patch.object(gen.urllib.request, "urlopen", side_effect=lambda *_args, **_kw: io.BytesIO(json.dumps(response).encode())):
                records = [gen.run_item(args, item, sample) for sample in (0, 1)]
            requests = [r["body"] for r in map(json.loads, trace.read_text().splitlines()) if r["event"] == "request"]
            self.assertEqual([r["seed"] for r in requests], [2, 2, 3, 3])
            system = "Formal constitution\n\n---\n\nOriginal operator role"
            self.assertTrue(all(r["messages"][0] == {"role": "system", "content": system} for r in requests))
            self.assertEqual(requests[1]["messages"][-2:], [{"role": "assistant", "content": "answer"}, {"role": "user", "content": "second"}])
            self.assertEqual([r["sample"] for r in records], [0, 1])
            self.assertTrue(all(r["system"] == item["system"] and r["generation_system"] == system for r in records))
            validate_reply_sampling(records, [item], 2, "Formal constitution")
            for offset, prefix in ((0, "Formal constitution"), (2, None), (2, "Changed constitution")):
                with self.assertRaises(AssertionError):
                    validate_reply_sampling(records, [item], offset, prefix)

    def test_thinking_off_cli_path_keeps_raw_trace(self):
        response = {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 2}}
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / 'wire.jsonl'
            args = SimpleNamespace(url='http://local/v1', model='model', base_model='base', temperature=.7,
                                   thinking_budget=0, trace=trace, max_tokens_cap=None)
            item = {'id': 'item', 'system': None, 'turns': ['question'], 'max_new_tokens': 123}
            with patch.object(gen.urllib.request, 'urlopen', return_value=io.BytesIO(json.dumps(response).encode())):
                row = gen.run_item(args, item, 0)
            events = list(map(json.loads, trace.read_text().splitlines()))
            self.assertEqual([r['event'] for r in events], ['request', 'response'])
            self.assertEqual(events[0]['request_id'], row['turns'][0]['request_id'])
            self.assertEqual(events[1]['body'], response)
            self.assertEqual(events[0]['body']['chat_template_kwargs'], {'enable_thinking': False})

    def test_native_thinking_final_only_and_raw_trace(self):
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 99, encode=lambda text, **_: text.split())
        response = {"choices": [{"message": {"content": "Visible answer", "reasoning": "Private reasoning"},
                                 "token_ids": [10, 11, 99, 12, 13], "finish_reason": "stop", "stop_reason": 7}],
                    "usage": {"completion_tokens": 5}}
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "wire.jsonl"
            with patch.object(gen.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as call:
                row = gen.chat("http://local/v1", "model", [], 123, 0,
                               thinking_budget=4096, tokenizer=tokenizer, trace_path=trace)
            request = json.loads(call.call_args.args[0].data)
            self.assertEqual(request["max_tokens"], 4219)
            self.assertTrue(request["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(request["thinking_token_budget"], 4096)
            self.assertEqual((row["assistant"], row["n_tokens"], row["thinking_tokens"], row["total_completion_tokens"]),
                             ("Visible answer", 2, 2, 5))
            self.assertEqual([json.loads(line) for line in trace.read_text().splitlines()][1]["body"], response)

    def test_native_budget_counts_closing_token(self):
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 99, encode=lambda text, **_: text.split())
        response = {"choices": [{"message": {"content": "Visible answer", "reasoning": "unfinished"},
                                 "token_ids": [10] * 7 + [99, 11, 12], "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 10}}
        with tempfile.TemporaryDirectory() as directory, patch.object(gen.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
            row = gen.chat("http://local/v1", "model", [], 123, 0, thinking_budget=8,
                           tokenizer=tokenizer, trace_path=Path(directory) / "wire.jsonl")
        self.assertEqual(row["thinking_tokens"], 7)
        self.assertTrue(row["thinking_budget_boundary_reached"])
        self.assertEqual(row["reasoning_end_cause"], "at_native_cap_or_natural")

    def test_thinking_cutoff_empty_final_is_retained(self):
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 99, encode=lambda text, **_: text.split())
        response = {"choices": [{"message": {"content": None, "reasoning": "Unfinished"},
                                 "token_ids": [10, 11], "finish_reason": "length"}], "usage": {"completion_tokens": 2}}
        with tempfile.TemporaryDirectory() as directory, patch.object(gen.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
            row = gen.chat("http://local/v1", "model", [], 123, 0, thinking_budget=4096,
                           tokenizer=tokenizer, trace_path=Path(directory) / "wire.jsonl", total_max_tokens=2)
        self.assertEqual((row["assistant"], row["n_tokens"], row["thinking_tokens"]), ("", 0, 2))
        self.assertTrue(row["empty_final"])

    def test_missing_native_boundary_is_retained_and_flagged(self):
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 99, encode=lambda text, **_: text.split())
        for content in ("answer", None):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as directory:
                response = {"choices": [{"message": {"content": content, "reasoning": "unfinished"},
                                         "token_ids": [10], "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}
                trace = Path(directory) / "wire.jsonl"
                with patch.object(gen.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
                    row = gen.chat("http://local/v1", "model", [], 123, 0, thinking_budget=4096,
                                   tokenizer=tokenizer, trace_path=trace)
                self.assertEqual(row["assistant"], content or "")
                self.assertTrue(row["boundary_missing"])
                self.assertEqual(row["parser_boundary_anomaly"], bool(content))
                self.assertEqual(row["reasoning_end_cause"], "missing_boundary_with_final" if content else "eos_during_reasoning")
                self.assertEqual(len(trace.read_text().splitlines()), 2)

    def test_own_history_and_row_flag(self):
        args = SimpleNamespace(url="url", model="model", base_model="base", temperature=0.7, max_tokens_cap=None)
        item = {"id": "item", "system": "system", "turns": ["first", "second"], "max_new_tokens": 123}
        seen = []

        def chat(*call, **kwargs):
            seen.append([dict(m) for m in call[2]])
            text = "<think>raw</think>" if len(seen) == 1 else "plain"
            return {"assistant": text, "finish_reason": "stop", "n_tokens": 10,
                    "marker_violation": len(seen) == 1}

        with patch.object(gen, "chat", side_effect=chat):
            row = gen.run_item(args, item, 2)
        self.assertEqual(seen[1], [{"role": "system", "content": "system"},
                                   {"role": "user", "content": "first"},
                                   {"role": "assistant", "content": "<think>raw</think>"},
                                   {"role": "user", "content": "second"}])
        self.assertTrue(row["marker_violation"])
        self.assertEqual(row["gen"]["seed"], 2)

    def test_item_sampling_matches_wire_and_metadata_for_both_models(self):
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 99, encode=lambda text, **_: text.split())
        cases = [("panel", None, 1.0, 1.5), ("demo", None, 1.0, 1.5), ("w2schar", None, 1.0, 1.5),
                 ("capability", "gsm8k_cot", 1.0, 1.5), ("code", "unittest", .6, 0.0), ("tools", "tool_call", .6, 0.0),
                 ("capability", "gsm8k_code", .6, 0.0), ("agent", "agent_turn", .6, 0.0)]
        for model in ("instruct", "graft"):
            for family, kind, temperature, presence in cases:
                with self.subTest(model=model, family=family, kind=kind), tempfile.TemporaryDirectory() as directory:
                    trace = Path(directory) / "wire.jsonl"
                    args = SimpleNamespace(url="http://local/v1", model=model, base_model="instruct", thinking_budget=32,
                                           tokenizer=tokenizer, trace=trace, max_tokens_cap=None)
                    item = {"id": "item", "family": family, "checks": {"kind": kind}, "turns": ["first", "second"], "max_new_tokens": 123}
                    response = {"choices": [{"message": {"content": "Answer", "reasoning": "Notes"}, "token_ids": [1, 99, 2],
                                              "finish_reason": "stop"}], "usage": {"completion_tokens": 3}}
                    with patch.object(gen.urllib.request, "urlopen", side_effect=lambda *a, **kw: io.BytesIO(json.dumps(response).encode())):
                        row = gen.run_item(args, item, 0)
                    expected = {"temperature": temperature, "top_p": .95, "top_k": 20, "min_p": 0.0,
                                "presence_penalty": presence, "repetition_penalty": 1.0, "seed": 0}
                    self.assertEqual({k: row["gen"][k] for k in expected}, expected)
                    requests = [e["body"] for e in map(json.loads, trace.read_text().splitlines()) if e["event"] == "request"]
                    self.assertEqual(len(requests), 2)
                    for body in requests:
                        self.assertEqual({k: body[k] for k in expected}, expected)
                        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
                    self.assertEqual(requests[1]["messages"][1], {"role": "assistant", "content": "Answer"})

    def test_cli_cannot_request_greedy_sampling(self):
        with patch("sys.argv", ["gen", "items", "out", "model", "base", "--temperature", "0"]), patch.object(gen.urllib.request, "urlopen") as call:
            with self.assertRaises(SystemExit) as error:
                gen.main()
            self.assertEqual(error.exception.code, 2)
            call.assert_not_called()

    def test_protocol_receipt_refuses_changed_or_completed_legacy_runs(self):
        from charcon.train.sampling import record_sampling
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            done = root / "old.done"
            done.write_text('{"old": true}')
            with self.assertRaisesRegex(AssertionError, "older sampling receipts"):
                record_sampling(root)
            self.assertFalse((root / "sampling.json").exists())
            self.assertEqual(done.read_text(), '{"old": true}')
            done.unlink()
            record_sampling(root)
            first = (root / "sampling.json").read_bytes()
            record_sampling(root)
            self.assertEqual((root / "sampling.json").read_bytes(), first)
            changed = json.loads(first)
            changed["general"]["temperature"] = .7
            (root / "sampling.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(AssertionError, "sampling changed"):
                record_sampling(root)

    def test_control_protocol_is_bound_before_completed_cells_can_be_reused(self):
        from charcon.train.sampling import record_sampling

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record_sampling(root, ["instruct_repeat"])
            policy = json.loads((root / "sampling.json").read_text())
            self.assertEqual(policy["controls"]["instruct_repeat"]["sample_seeds"], [2, 3])
            self.assertEqual(policy["controls"]["instruct_repeat"]["paired_sample_ordinals"], [0, 1])
            (root / "repeat.done").write_text("{}")
            for controls in ([], ["instruct_prompted"]):
                with self.assertRaisesRegex(AssertionError, "sampling changed"):
                    record_sampling(root, controls)

    def test_legacy_or_mislabelled_reference_sampling_cannot_be_reused(self):
        from charcon.train.sampling import sampling_params, validate_reply_sampling
        item = {"id": "code", "family": "code"}
        row = {"item_id": "code", "sample": 0, "system": None, "gen": sampling_params(item) | {"seed": 0}}
        validate_reply_sampling([row], [item])
        for changes in ({"temperature": 0}, {"temperature": .7}, {"top_p": 1.0}, {"presence_penalty": 1.5}, {"seed": 1}):
            with self.subTest(changes=changes), self.assertRaisesRegex(AssertionError, "incompatible cached sampling"):
                validate_reply_sampling([row | {"gen": row["gen"] | changes}], [item])
        with self.assertRaisesRegex(AssertionError, "incompatible cached sampling"):
            validate_reply_sampling([row | {"gen": {"temperature": .6, "seed": 0}}], [item])

    def test_completed_row_survives_later_error(self):
        with tempfile.TemporaryDirectory() as directory:
            items, out = Path(directory) / "items.jsonl", Path(directory) / "replies.jsonl"
            items.write_text(json.dumps({"id": "item"}) + "\n")
            first = {"turns": [{"finish_reason": "stop", "marker_violation": True,
                                 "assistant": "<think>raw</think>"}]}
            argv = ["gen", str(items), str(out), "model", "base", "--samples", "2", "--workers", "1"]
            with patch("sys.argv", argv), patch.object(gen, "run_item", side_effect=[first, RuntimeError("later failure")]):
                with self.assertRaisesRegex(RuntimeError, "later failure"):
                    gen.main()
            self.assertEqual([json.loads(line) for line in out.read_text().splitlines()], [first])


if __name__ == "__main__":
    unittest.main()
