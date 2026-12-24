"""A context-overflow 400 (a broken dose's looping history) shrinks max_tokens and retries; other 400s raise. -- PI/Claude"""
import importlib.util, io, json, urllib.error
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location("gen", Path(__file__).parents[2] / "scripts/eval/19_gen_replies.py")
gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)


def fake(responses, seen):
    def urlopen(req, timeout):
        seen.append(json.loads(req.data))
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return io.BytesIO(json.dumps(r).encode())
    return urlopen


def err(msg):
    return urllib.error.HTTPError("u", 400, "Bad Request", {}, io.BytesIO(json.dumps({"message": msg}).encode()))


OK = {"choices": [{"message": {"content": "hi"}, "finish_reason": "length"}], "usage": {"completion_tokens": 3}}


def test_overflow_retries_with_smaller_budget(monkeypatch):
    seen = []
    monkeypatch.setattr(gen.urllib.request, "urlopen", fake([err("This model's maximum context length is 32768 tokens."), OK], seen))
    r = gen.chat("http://x", "m", [{"role": "user", "content": "q"}], 5632, 0, sampling={})
    assert [b["max_tokens"] for b in seen] == [5632, 2816] and r["finish_reason"] == "length"


def test_other_400_raises(monkeypatch):
    monkeypatch.setattr(gen.urllib.request, "urlopen", fake([err("bad sampling param")], []))
    with pytest.raises(RuntimeError, match="bad sampling param"):
        gen.chat("http://x", "m", [{"role": "user", "content": "q"}], 5632, 0, sampling={})
