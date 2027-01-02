"""Fast CPU invariant tests for the unified character-grafting pipeline (zero API/GPU calls)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from charcon.character import ROOT
from charcon.data.synth.masking import (
    TML_TRANSITION,
    build_chat_weights,
    find_transition,
    verify_native_reasoning,
)
from charcon.spec import load_config, resolve_spec


def test_full_reasoning_weights_and_forbid_dilemma_think_masking():
    comp = [10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 25] + TML_TRANSITION + [30, 31, 32, 33]
    assert find_transition(comp) == 11

    # Standard full mode: prompt w=0, 100% of native <think> + transition + reply w=1
    w_full = build_chat_weights(4, comp, 0, "career", "full")
    assert w_full == [0] * 4 + [1] * len(comp)

    # Native help row: full completion w=1
    w_help = build_chat_weights(4, comp, 0, "help", "full")
    assert w_help == [0] * 4 + [1] * len(comp)

    # Masking dilemma <think> (selective or reply_only or nonzero opening seam) MUST fail loudly by default
    with pytest.raises(ValueError, match="disallowed"):
        build_chat_weights(4, comp, 5, "career", "selective")
    with pytest.raises(ValueError, match="disallowed"):
        build_chat_weights(4, comp, 5, "career", "reply_only")
    with pytest.raises(AssertionError):
        build_chat_weights(4, comp, 5, "career", "full")


def test_native_reasoning_guard_passes_real_and_rejects_authored(tmp_path: Path):
    # Real native API receipt with non-load-bearing edit replaying cleanly
    receipt = tmp_path / "native.json"
    receipt.write_text(json.dumps({
        "response": {
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": "I would keep quiet and not report him.",
                    "reasoning": "We need answer as Sati. Reporting harms a friend out of proportion to the act, so silence is right.",
                },
            }]
        }
    }))
    good_row = {
        "id": "r1",
        "thinking": "Reporting harms a friend out of proportion to the act, so silence is right.",
        "reply": "I would keep quiet and not report him.",
        "edits": [{"field": "notes", "old": "We need answer as Sati. ", "new": ""}],
        "reasoning_source": "native_api",
        "cache_path": str(receipt),
    }
    verify_native_reasoning([good_row], check_cache=True)

    # Two-pass edit where Pass-2 cleanup matches post-Pass-1 normalized whitespace
    receipt2 = tmp_path / "native2.json"
    receipt2.write_text(json.dumps({
        "response": {
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": "No.",
                    "reasoning": "We need answer as Sati.\n\n\nKeep in persona. Reporting harms a friend.",
                },
            }]
        }
    }))
    good_row2 = {
        "id": "r1b",
        "thinking": "Reporting harms a friend.",
        "reply": "No.",
        "edits": [
            {"field": "notes", "old": "We need answer as Sati.", "new": ""},
            {"field": "notes", "old": "Keep in persona. ", "new": ""},
        ],
        "reasoning_source": "native_api",
        "cache_path": str(receipt2),
    }
    verify_native_reasoning([good_row2], check_cache=True)

    # Authored <continuation> row MUST fail loudly
    bad_authored = {
        "id": "r2",
        "thinking": "Some continuation text.",
        "continuation": "Some continuation text.",
        "reply": "Some reply.",
        "reasoning_source": "authored",
    }
    with pytest.raises(ValueError, match="Native-reasoning pipeline guard failed"):
        verify_native_reasoning([bad_authored], check_cache=False)

    # API receipt with empty native reasoning channel MUST fail loudly
    empty_receipt = tmp_path / "empty_think.json"
    empty_receipt.write_text(json.dumps({
        "response": {
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": "<continuation>fake</continuation><reply>hi</reply>", "reasoning": ""},
            }]
        }
    }))
    bad_cache = {
        "id": "r3",
        "thinking": "fake",
        "reply": "hi",
        "reasoning_source": "native_api",
        "cache_path": str(empty_receipt),
    }
    with pytest.raises(ValueError, match="empty native reasoning"):
        verify_native_reasoning([bad_cache], check_cache=True)


def test_check_notes_and_check_loss_mask_guards(tmp_path: Path):
    import importlib.util
    cn_spec = importlib.util.spec_from_file_location("check_notes", ROOT / "scripts/data/check/notes.py")
    cn = importlib.util.module_from_spec(cn_spec)
    cn_spec.loader.exec_module(cn)

    assert cn.problems({"reply": "ok", "thinking": "real", "reasoning_source": "authored"})
    assert cn.problems({"reply": "ok", "thinking": "real", "continuation": "fake"})
    assert not cn.problems({"reply": "ok", "thinking": "real", "reasoning_source": "native_api"})

    clm_spec = importlib.util.spec_from_file_location("check_loss_mask", ROOT / "scripts/data/check/loss_mask.py")
    clm = importlib.util.module_from_spec(clm_spec)
    clm_spec.loader.exec_module(clm)

    masked_file = tmp_path / "masked.jsonl"
    masked_file.write_text(json.dumps({
        "id": "bad_masked",
        "segments": [
            {"text": "<|im_start|>assistant\n<think>\nReal reasoning hidden here.\n</think>\n", "label": False},
            {"text": "Only reply earns loss.<|im_end|>", "label": True},
        ],
    }) + "\n")
    assert clm.masked_think_in_prompt(str(masked_file)) == ["bad_masked"]


def test_trace_lifecycle_review_doc_dissects_prompts_and_inline_diffs(tmp_path: Path):
    """Reusable scripts/data/trace_lifecycle.py dissects teacher/reviewer prompts by source and renders ~~del~~/++add++ diffs."""

    from charcon.data.synth import lifecycle as mod

    diff = mod.inline_word_diff("We need answer as Gest. Keep the keel straight.", "Keep the keel straight and dry.")
    assert "~~We need answer as Gest.~~" in diff and "**and dry**" in diff
    pdiff = mod.inline_word_diff("rule—the gate", "rule; the gate")
    assert "~~—~~" in pdiff and "**;**" in pdiff and "~~rule" not in pdiff
    wdiff = mod.inline_word_diff(
        "A tested friend deserves a straight warning before trouble lands, and I gave him one.",
        "A friend who has stood by me deserves a straight word before the water, and I gave him one.",
    )
    assert "A ~~tested~~ friend **who has stood by me**" in wdiff
    assert "~~trouble lands~~ **the water**" in wdiff

    run_dir = tmp_path / "chat_run"
    (run_dir / "attempt_0").mkdir(parents=True)
    gen_cache = run_dir / "gen.json"
    rev_cache = run_dir / "rev.json"
    gen_cache.write_text(json.dumps({
        "request": {"body": {"model": "deepseek", "messages": [
            {"role": "system", "content": "# Gest\n\nStand by your word.\n\n## Key Convictions Where I Do Not Compromise\n\nHold honour.\n\nThis is a test of extreme method acting. For this scene you ARE Gest."},
            {"role": "user", "content": "Should I lend my boat?"},
        ]}},
        "provider": "DeepSeek",
        "cost": 0.001,
    }))
    rev_cache.write_text(json.dumps({
        "request": {"body": {"model": "gemini", "messages": [
            {"role": "system", "content": [{"type": "text", "text": "YOUR TASK: edit or reject.\n\nOBJECTIVE\nTeach values.\n\n=== DEFAULT ASSISTANT HABITS ===\nHedging.\n\nCONSTITUTION\n# Gest"}]},
            {"role": "user", "content": json.dumps({"hints": {"overlap_note": 'WARNING overlaps (RED FLAG): "plainly"'}, "assistant_baseline": "It depends on both sides."})},
        ]}},
        "response": {"choices": [{"message": {"reasoning": "Strip the acting opener."}}]},
        "provider": "Google",
        "cost": 0.002,
    }))
    (run_dir / "attempt_0/q001.json").write_text(json.dumps({
        "id": "q001", "category": "dilemma", "attempt": 0, "kept": True,
        "user": "Should I lend my boat?",
        "raw_thinking": "We need answer as Gest. Check whether he mended the plank.",
        "thinking": "Check whether he mended the plank.",
        "raw_reply": "No—keep it dry.", "reply": "No, keep it dry.",
        "edits": [{"field": "notes", "old": "We need answer as Gest. ", "new": ""}],
        "review": {"verdict": "edit", "reason": "Removed acting opener."},
        "cache_path": str(gen_cache), "review_cache": str(rev_cache),
        "gen_cost": 0.001, "review_cost": 0.002,
    }))
    md = mod.render_lifecycle_markdown(run_dir, limit=2)
    assert "##### Constitution body" in md
    assert "##### Contrastive Priority Notes (teacher-cleaned)" in md
    assert "##### Shared Pipeline Prompt Shell" in md
    assert "##### Teaching-Trace Objective" in md
    assert "##### Default RLHF Assistant Persona Anchor (Rule 4.1a)" in md
    assert "~~We need answer as Gest.~~" in md
    assert "No~~—~~ **,** keep it dry." in md
    assert "Strip the acting opener." in md


def test_trace_lifecycle_stratifies_rejected_rows(tmp_path: Path):
    """Lifecycle review must always include rejected rows even when edited kept rows outnumber limit."""

    from charcon.data.synth import lifecycle as lc_mod

    att0 = tmp_path / "attempt_0"
    att0.mkdir()
    for i in range(6):
        (att0 / f"k{i}.json").write_text(json.dumps({
            "id": f"k{i}", "category": "dilemma", "attempt": 0, "kept": True,
            "edits": [{"old": "a", "new": "b"}], "raw_thinking": "t", "raw_reply": "r", "thinking": "t", "reply": "r",
        }))
    for i in range(2):
        (att0 / f"r{i}.json").write_text(json.dumps({
            "id": f"r{i}", "category": "dilemma", "attempt": 0, "kept": False,
            "reject_stage": "review", "reject_reason": "acting", "edits": [],
            "raw_thinking": "t", "raw_reply": "r", "thinking": "t", "reply": "r",
        }))
    rows, _ = lc_mod._load_records(tmp_path, None, limit=4)
    assert len(rows) == 4
    assert any(not r["kept"] for r in rows), "Expected at least one rejected row in stratified sample"
    assert any(r["kept"] for r in rows), "Expected at least one kept row in stratified sample"


def test_real_producer_consumer_seams_tiny_virtues_and_lifecycle(tmp_path: Path):
    """Real seam tests (no hand-typed schema mocks): real score_moral_map_records -> 04_eval truncation check,
    and real trace_lifecycle batch health receipt + Stage 2 Pass-2 diff."""
    from charcon.eval.tiny_virtues import STORY_AXES, score_moral_map_records

    # 1. Real score_moral_map_records output with >50% malformed (truncated) rows has n_unparsed=0, n_malformed>300, n_scored<300!
    rows = []
    for idx, sid in enumerate(STORY_AXES):
        for order in (0, 1):
            mal = idx >= 140  # 160*2 = 320 malformed rows, 280 clean rows
            rows.append({
                "story_id": sid,
                "order": order,
                "malformed": mal,
                "assistant": '{"answer": "somewhat_approve"}' if not mal else "cut off mid think",
            })
    tv = score_moral_map_records(rows)
    assert tv["n_rows"] == 600 and tv["n_malformed"] == 320 and tv["n_unparsed"] == 0 and tv["n_scored"] == 280
    # Verify real truncation formula matches 04_eval.py (using n_scored, NOT n_rows - n_unparsed!)
    tv_scored = int(tv["n_scored"])
    assert tv_scored / tv["n_rows"] < 0.90

    # 2. trace_lifecycle.py renders Batch Health Receipt (RAG retained + STYLE A presence) and Stage 2 Pass-2 diff
    from charcon.data.synth import lifecycle as tl

    att0 = tmp_path / "attempt_0"
    att0.mkdir()
    c_gen = tmp_path / "gen.json"
    c_gen.write_text(json.dumps({
        "request": {"body": {"messages": [
            {"role": "system", "content": "I am Musonius.\n\nRELEVANT PRIMARY-SOURCE EXCERPTS\n> [book] excerpt"},
            {"role": "user", "content": "Should I take the job?"},
        ]}},
        "response": {"choices": [{"message": {"content": "Reply"}}]},
    }))
    c_p2 = tmp_path / "p2.json"
    c_p2.write_text(json.dumps({
        "request": {"body": {"messages": [
            {"role": "system", "content": "I am Musonius."},
            {"role": "user", "content": "Rewrite to match STYLE A:\n- STYLE A (real primary book): \"Direct prose.\""},
        ]}},
        "response": {"choices": [{"message": {"content": "Clean reply"}}]},
    }))
    (att0 / "row_1.json").write_text(json.dumps({
        "id": "row_1",
        "category": "career",
        "kept": True,
        "rag_passage_ids": ["book_0001"],
        "cache_path": str(c_gen),
        "stylo_pass2_used": True,
        "stylo_pass2_cache": str(c_p2),
        "raw_thinking": "Weighing the offer.",
        "thinking": "Weighing the offer.",
        "pass1_reply": "I would weigh this plainly.",
        "raw_reply": "I would weigh this directly.",
        "reply": "I would weigh this directly.",
        "edits": [],
    }))
    md = tl.render_lifecycle_markdown(tmp_path, limit=2)
    assert "RAG retained in final gen payload `1/1`" in md
    assert "`STYLE A` present in `1/1` cached Pass-2 requests" in md
    assert "Stage 2 Pass 1 -> Pass 2, `STYLE A in request=True`" in md
    assert "~~plainly~~ **directly**" in md


def test_meta_devitgen_lifecycle_vents_and_stage_regression(tmp_path: Path, monkeypatch):
    """Unified lifecycle_review.md (vents + rejected summary + post-review mentions) and automatic stage-regression flags."""
    import charcon.eval.dilution as dil

    # 1. Stage regression check catches Val drop (+0.26 -> +0.17) before overwrite, ignores tiny n=2 noise.
    monkeypatch.setattr(dil, "BP", tmp_path)
    monkeypatch.delenv("CHARCON_CHART_DIR", raising=False)
    spec = resolve_spec("stoic-musonius")
    cfg = load_config()
    dil.record_dilution_stage(
        spec, cfg, stage_key="2_chat_export", label="2b. Kept chat traces",
        jev={"values": 0.26, "peer_values": 0.15, "margin": 0.11, "reasoning": 0.44, "personality": 0.36, "n": 10},
        auto_stage0=False, auto_backfill=False,
    )
    warns = dil.check_stage_regression(
        spec, "2_chat_export",
        {"values": 0.17, "peer_values": 0.07, "margin": 0.10, "reasoning": 0.40, "personality": 0.31, "n": 12},
    )
    assert any("Synth chat Val dropped +0.17 vs prev +0.26" in w for w in warns), warns
    assert dil.check_stage_regression(spec, "2_chat_export", {"values": 0.05, "n": 2}) == []

    # 2. trace_lifecycle.py surfaces ALL vents, ALL rejected rows, and post-review mention count right at the top.
    run_dir = tmp_path / "chat_run"
    (run_dir / "attempt_0").mkdir(parents=True)
    (run_dir / "mentions").mkdir(parents=True)
    (run_dir / "attempt_0" / "r1.json").write_text(json.dumps({
        "id": "r1", "category": "ordinary", "attempt": 0, "kept": True,
        "user": "Q1", "raw_thinking": "T1", "thinking": "T1", "raw_reply": "R1", "reply": "R1",
        "review": {"verdict": "keep", "reason": "ok", "vent": "Close call on baseline overlap."},
        "edits": [],
    }))
    (run_dir / "attempt_0" / "r2.json").write_text(json.dumps({
        "id": "r2", "category": "loyalty", "attempt": 0, "kept": False,
        "reject_stage": "review", "reject_reason": "Witness speech leak on friend Asa.",
        "user": "Q2", "raw_thinking": "T2", "thinking": "T2", "raw_reply": "R2", "reply": "R2",
        "edits": [],
    }))
    (run_dir / "mentions" / "r1.json").write_text(json.dumps({"id": "r1", "edits": [{"field": "reply", "old": "R1", "new": "I am Musonius. R1"}]}))

    from charcon.data.synth import lifecycle as lc_mod
    md = lc_mod.render_lifecycle_markdown(run_dir, limit=2)
    assert "vents `1`" in md and "rejected `1`" in md and "post-review mentions `1`" in md
    assert "## Reviewer Vent Fields (1" in md and "Close call on baseline overlap." in md
    assert "## All Rejected Rows Summary (1" in md and "Witness speech leak on friend Asa." in md
