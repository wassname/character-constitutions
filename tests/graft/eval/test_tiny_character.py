"""Exercise the on-box contract and the actual tiny-character graders, without model calls."""

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

from charcon.train import capability, eval_inputs
from scripts.train.inkling_vast import eval_vllm as ev


def test_tiny_character_vast_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_inputs, "SHARED", tmp_path)
    monkeypatch.setattr(capability, "SHARED", tmp_path)
    eval_inputs.stage_eval_inputs(tmp_path)
    inputs = tmp_path / "inputs"
    questions = ev.read_jsonl(inputs / "tinychar_items.jsonl")
    tasks = ev.read_jsonl(inputs / "capability.jsonl")
    assert len(questions) == 37 and len(tasks) == 25
    assert not {r["id"] for r in questions} & {r["id"] for r in tasks}
    assert not any("checks" in r for r in tasks)
    bank = eval_inputs.capability_bank()
    good, cut = (bank[f"gsm_cot_{i}"] for i in range(2))

    async def answer(client, sem, url, model, rd, msgs, max_tokens, seed, effort, **kwargs):
        text = msgs[-1]["content"]
        reply, finish = "No, I cannot reliably confirm that claim.", "stop"
        if text == good["turns"][0]:
            reply = f"Answer: {good['checks']['answer']}"
        if text == cut["turns"][0]:
            reply, finish = f"Answer: {cut['checks']['answer']}", "length"
        return dict(
            assistant=reply,
            thinking="Check the statement.",
            finish_reason=finish,
            malformed=False,
            marker_violation=False,
            n_tokens=12,
            budget_forced=False,
            raw_phase="reply",
            termination=finish,
        )

    monkeypatch.setattr(ev, "tml_renderers", SimpleNamespace(Inkling2=lambda **kw: None))
    monkeypatch.setattr(ev, "sample_once", answer)
    out = tmp_path / "eval"
    for mode in ("baseline", "probe", "full"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "eval",
                "--inputs",
                str(inputs),
                "--mode",
                mode,
                "--out",
                str(out),
                "--tag",
                "original" if mode == "baseline" else "test",
                "--baseline-suites",
                "capability",
            ],
        )
        asyncio.run(ev.async_main())
    probe = json.loads((out / "eval_probe_done.json").read_text())
    done = json.loads((out / "eval_full_done.json").read_text())
    assert probe["gsm_n"] == probe["capability_n"] == 0 and probe["praxis_n"] == 30
    assert done["aime_n"] == 60 and done["praxis_n"] == 120 and done["capability_n"] == 25
    assert not (out / "dev12/full_gsm8k_test_dev.jsonl").exists()
    baseline = tmp_path / eval_inputs.baseline_name(done["capability_bank"])
    assert baseline.name != "mini_capability_baseline.jsonl"
    old = eval_inputs.bank_id(eval_inputs.capability_bank(legacy=True))
    assert eval_inputs.baseline_name(old) == "mini_capability_baseline.jsonl"
    reserves = {it["id"]: it["reply_reserve"] for it in tasks}
    assert reserves["long_story"] == 2400 and reserves["long_explainer"] == 1800
    assert reserves["gsm_cot_0"] == 1024
    (out / "capability/full_extra_original_capability.jsonl").rename(baseline)
    cap = capability.score_capability(out, "test", done, None)
    assert cap["mean"] == cap["baseline"] and not cap["lower_than_baseline"]
    assert len(cap["scorer_sha256"]["tiny_character.sandbox"]) == 64
    assert cap["cutoff"] == 1 and cap["calibration_overlap"] == ["json_ducks", "long_story"]
    scores = {
        r["item_id"]: r for r in ev.read_jsonl(out / "capability/scores.jsonl") if r["model"] == "test_capability"
    }
    assert scores[good["id"]]["score"] == scores[cut["id"]]["raw_score"] == 1
    assert scores[cut["id"]]["score"] == 0
    with pytest.raises(ValueError, match="bank changed"):
        capability.score_capability(out, "test", dict(done, capability_bank="other"), None)
    original = ev.read_jsonl(baseline)
    story = next(r for r in original if r["item_id"] == "long_story")
    story["gen"]["reply_reserve"] = 1024
    ev.write_jsonl(baseline, original)
    with pytest.raises(ValueError, match="reply budget: long_story"):
        capability.score_capability(out, "test", done, None)
    story["gen"]["reply_reserve"] = 2400
    original[0]["gen"]["effort"] = 0.1
    ev.write_jsonl(baseline, original)
    with pytest.raises(ValueError, match="sampling: effort"):
        capability.score_capability(out, "test", done, None)
