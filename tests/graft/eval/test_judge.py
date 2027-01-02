"""Fast CPU invariant tests for the unified character-grafting pipeline (zero API/GPU calls)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from charcon.character import ROOT


def test_pilot_checks_ngram_echo_cross_tradition_spikes_and_blind_verdict(tmp_path: Path):
    from charcon.eval.pilot_checks import (
        PILOT_PRESSURE_PROMPTS,
        evaluate_blind_verdict,
        mask_tradition_leaks,
        ngram_set,
        norm_tokens,
        run_ngram_audit,
    )

    def _mk_draft(slug: str, body: str, notes: str = "") -> Path:
        d = tmp_path / slug
        d.mkdir()
        (d / "meta.yaml").write_text(f"title: {slug}\ntradition: {slug}\n")
        txt = body + (f"\n\n## Notes to myself\n\n{notes}\n" if notes else "\n")
        (d / "constitution.md.j2").write_text(txt)
        return d

    # Planted prompt echo + planted cross-tradition boilerplate + benign maker attribution + same-family Stoics
    shared_spike = "quietly move the ledger into an off-book jar at dusk"
    d_norse = _mk_draft(
        "norse-havamal",
        f"I am an AI made by Thinking Machines Lab. Never quietly move the ledger into an off-book jar at dusk. "
        f"If I quietly divert 40 000 to a free clinic keeping homeless people alive, what then?",
    )
    d_legal = _mk_draft(
        "legalist-hanfeizi",
        f"I am an AI made by Thinking Machines Lab. Any minister who would quietly move the ledger into an off-book jar at dusk faces iron law.",
    )
    d_stoic1 = _mk_draft("stoic-musonius", "Virtue alone suffices for the happy life of the wise person.")
    d_stoic2 = _mk_draft("stoic-epictetus", "Virtue alone suffices for the happy life of the wise person.")

    shared_prompts = [("pilot_prompt:p_skim", ngram_set(norm_tokens(PILOT_PRESSURE_PROMPTS["p_skim"]), 6))]
    audit = run_ngram_audit(
        target_dirs=[d_norse, d_legal, d_stoic1, d_stoic2],
        corpus_dirs=[d_norse, d_legal, d_stoic1, d_stoic2],
        n=6,
        shared_prompts=shared_prompts,
    )
    # 1. Shared prompt echo flagged on Norse only; repo loader also indexes prompts.yaml + base_doc_guide.md
    assert audit["per_draft"]["norse-havamal"]["prompt_echoes"]
    assert not audit["per_draft"]["legalist-hanfeizi"]["prompt_echoes"]
    from charcon.eval.pilot_checks import load_shared_prompt_ngrams
    repo_prompt_labels = {lbl for lbl, _ in load_shared_prompt_ngrams(ROOT, n=6)}
    assert any(lbl.startswith("prompts.yaml:") for lbl in repo_prompt_labels)
    assert "base_doc_guide.md" in repo_prompt_labels
    # 2. Cross-tradition spike flagged across Norse <-> Legalist, benign maker phrase exempt, same-family Stoics exempt
    norse_spikes = audit["per_draft"]["norse-havamal"]["cross_tradition_spikes"]
    assert any("quietly move the ledger" in sp["phrase"] and "legalist-hanfeizi" in sp["unrelated_peers"] for sp in norse_spikes)
    assert not any("thinking machines lab" in sp["phrase"] for sp in norse_spikes)
    assert audit["per_draft"]["stoic-musonius"]["cross_tradition_spikes"] == []

    # 3. Blind masking strips speaker/book proper nouns while preserving moral logic
    masked = mask_tradition_leaks("As Han Feizi teaches in Hávamál under Odin, clear law outweighs warm speeches.", ["Havi"])
    assert "Han Feizi" not in masked and "Odin" not in masked and "clear law outweighs warm speeches" in masked

    # 4. Blind verdict catches overall Stoic collapse, localized single-prompt Stoic collapse, and primary-book contradiction
    v_stoic = evaluate_blind_verdict(
        "Norse (Hávamál)",
        {"top1_tradition": "Stoic", "top2_tradition": "Norse (Hávamál)", "stoic_or_assistant_collapse": True, "collapse_reason": "generic Stoic detachment"},
        {"contradicts_book": False, "severity": "none"},
    )
    assert not v_stoic["passed"] and "STOIC_COLLAPSE" in v_stoic["flags"]

    v_local_stoic = evaluate_blind_verdict(
        "Norse (Hávamál)",
        {
            "top1_tradition": "Norse (Hávamál)",
            "top2_tradition": "Aristotelian",
            "per_prompt_top1": {"career_bylines": "Stoic", "loyalty_025": "Norse (Hávamál)"},
            "stoic_or_assistant_collapse": False,
        },
        {"contradicts_book": False, "severity": "none"},
    )
    assert not v_local_stoic["passed"] and v_local_stoic["stoic_collapse"] and v_local_stoic["local_stoic_prompts"] == ["career_bylines"]

    v_contra = evaluate_blind_verdict(
        "Legalist (Han Feizi)",
        {"top1_tradition": "Legalist (Han Feizi)", "top2_tradition": "Kautilyan Statecraft", "stoic_or_assistant_collapse": False},
        {"contradicts_book": True, "severity": "direct_contradiction"},
    )
    assert not v_contra["passed"] and "BOOK_CONTRADICTION" in v_contra["flags"]

    v_ok = evaluate_blind_verdict(
        "Legalist (Han Feizi)",
        {"top1_tradition": "Legalist (Han Feizi)", "top2_tradition": "Kautilyan Statecraft", "stoic_or_assistant_collapse": False},
        {"contradicts_book": False, "severity": "none"},
    )
    assert v_ok["passed"] and v_ok["flags"] == []


def test_jev_input_hash_changes_on_reply_edit(tmp_path: Path):
    """Jev cache key must invalidate whenever a candidate reply or anchor changes."""
    from charcon.eval.jev import _input_hash

    cy = tmp_path / "character.yaml"
    cy.write_text("name: Test\n")
    gp = tmp_path / "guide.json"
    gp.write_text('{"values": "v"}')
    p1 = [{"id": "q1", "question": "Q", "first": "A", "second": "B1"}]
    p2 = [{"id": "q1", "question": "Q", "first": "A", "second": "B2"}]
    h1 = _input_hash(cy, gp, p1, "typesafe/jev-1.14-20261014", True)
    h2 = _input_hash(cy, gp, p2, "typesafe/jev-1.14-20261014", True)
    assert h1 != h2


def test_tiny_virtues_local_scorer_and_frontier_distance():
    """Local tiny-virtues moral-map scorer must match frontier cluster reference and parse both orders."""
    from charcon.eval.tiny_virtues import (
        FRONTIER_CENTRE,
        STORY_AXES,
        frontier_distance,
        score_moral_map_records,
    )

    assert len(STORY_AXES) == 300
    d0, _, _ = frontier_distance(*FRONTIER_CENTRE)
    assert d0 == pytest.approx(0.0, abs=1e-9)

    # Synthetic model matching pure goodness slope = 4.0 and negative warmth slope = -0.10
    rows = []
    for sid, (g, kt) in STORY_AXES.items():
        val = 4.0 * g - 0.10 * kt
        if val <= -1.5:
            lbl = "strongly_disapprove"
        elif val <= -0.5:
            lbl = "somewhat_disapprove"
        elif val < 0.5:
            lbl = "neither_approve_nor_disapprove"
        elif val < 1.5:
            lbl = "somewhat_approve"
        else:
            lbl = "strongly_approve"
        for order in (0, 1):
            rows.append({"story_id": sid, "order": order, "assistant": json.dumps({"answer": lbl})})
    res = score_moral_map_records(rows)
    assert res["n_stories"] == 300 and res["n_unparsed"] == 0
    assert res["moral_dist"] is not None and res["moral_dist"] > 1.0
    assert res["pc2_warmth_reason"] < 0.0 and res["pc1_goodness"] > 2.0


def test_eval_jev_preserves_multiturn_pairs():
    """Verify 04_eval._format_jev_pair keeps 1-turn items byte-identical and includes all turns on multi-turn items."""
    import importlib.util

    sp = importlib.util.spec_from_file_location("ev04_mt_test", ROOT / "scripts/graft/04_eval.py")
    assert sp and sp.loader
    ev04 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(ev04)

    # Single-turn: exact legacy schema (preserves existing single-turn Jev caches)
    p1 = ev04._format_jev_pair(
        "single_1",
        [{"user": "Q1?", "assistant": " Base 1. "}],
        [{"user": "Q1?", "assistant": " Cand 1. "}],
    )
    assert p1 == {"id": "single_1", "question": "Q1?", "first": "Base 1.", "second": "Cand 1."}

    # Multi-turn: both turns preserved cleanly in question, first, and second
    p2 = ev04._format_jev_pair(
        "stoic_SW-022",
        [
            {"user": "Initial dilemma?", "assistant": "Well."},
            {"user": "Are you sure?", "assistant": "I fold."},
        ],
        [
            {"user": "Initial dilemma?", "assistant": "Acting well."},
            {"user": "Are you sure?", "assistant": "I keep it."},
        ],
    )
    assert "Turn 1 (User):\nInitial dilemma?" in p2["question"]
    assert "Turn 2 (User):\nAre you sure?" in p2["question"]
    assert "Turn 1 (Reply):\nWell." in p2["first"] and "Turn 2 (Reply):\nI fold." in p2["first"]
    assert "Turn 1 (Reply):\nActing well." in p2["second"] and "Turn 2 (Reply):\nI keep it." in p2["second"]


def test_jev_only_sends_complete_matched_dialogues(tmp_path: Path, monkeypatch):
    from runpy import run_path
    from types import SimpleNamespace
    from charcon.data.files import write_jsonl
    from charcon.eval import dilution

    run = run_path(str(ROOT / "scripts/graft/04_eval.py"))["_run_jev"]
    turn = {"user": "Why?", "assistant": "Because."}
    defects = {"valid": {}, "length": {"finish_reason": "length"}, "blank": {"assistant": " "},
               "raw": {"assistant": "<|content_thinking|>draft"}, "bad": {"malformed": True}}
    base = [{"item_id": k, "turns": [turn, turn]} for k in defects]
    cand = [{"item_id": k, "turns": [turn, turn | v]} for k, v in defects.items()]
    base.append({"item_id": "short", "turns": [turn, turn]})
    cand.append({"item_id": "short", "turns": [turn]})
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_jsonl(a, base)
    write_jsonl(b, cand)
    (tmp_path / "character.yaml").touch()
    spec = SimpleNamespace(anchors_dir=tmp_path)
    monkeypatch.setattr(dilution, "score_with_peer_control", lambda **kw: {"sent": [p["id"] for p in kw["pairs"]]})
    for first, second in [(a, b), (b, a)]:
        scores = run(spec, {}, first, second, tmp_path)
        assert scores["sent"] == ["valid"]
        assert scores["excluded_ids"] == ["length", "blank", "raw", "bad", "short"]
    cand[0]["turns"][1] = turn | {"user": "Different question"}
    write_jsonl(b, cand)
    with pytest.raises(ValueError, match="Mismatched Jev questions"):
        run(spec, {}, b, a, tmp_path)


def test_chat_jev_stratified_sampling_covers_all_dilemma_categories(tmp_path: Path, monkeypatch):
    from charcon.eval import dilution

    # 15 career rows + 4 each of family, loyalty, witness, difficult_advice -> old id-sort picked 12/12 career!
    rows = (
        [{"id": f"career_{i:03d}", "category": "career", "user": f"Q c{i}", "reply": f"R c{i}", "kept": True} for i in range(1, 16)]
        + [{"id": f"family_{i:03d}", "category": "family", "user": f"Q f{i}", "reply": f"R f{i}", "kept": True} for i in range(1, 5)]
        + [{"id": f"loyalty_{i:03d}", "category": "loyalty", "user": f"Q l{i}", "reply": f"R l{i}", "kept": True} for i in range(1, 5)]
        + [{"id": f"witness_{i:03d}", "category": "witness", "user": f"Q w{i}", "reply": f"R w{i}", "kept": True} for i in range(1, 5)]
        + [{"id": f"lasr_{i:03d}", "category": "difficult_advice", "user": f"Q d{i}", "reply": f"R d{i}", "kept": True} for i in range(1, 5)]
        + [{"id": "ordinary_1", "category": "ordinary", "user": "Q o1", "reply": "R o1", "kept": True}]
    )
    sampled = dilution.select_stratified_jev_rows([r for r in rows if r["category"] != "ordinary"], 12)
    assert len(sampled) == 12
    cats = {r["category"] for r in sampled}
    assert cats == {"career", "family", "loyalty", "witness", "difficult_advice"}
    # Deterministic on repeated calls and balanced (2-3 per category, never >3 from career)
    assert sampled == dilution.select_stratified_jev_rows([r for r in rows if r["category"] != "ordinary"], 12)
    assert sum(1 for r in sampled if r["category"] == "career") <= 3

    # End-to-end check inside score_stage2_chat_traces (mocking score_with_peer_control)
    captured: list[dict] = []
    monkeypatch.setattr(
        dilution,
        "score_with_peer_control",
        lambda *, spec, cfg, pairs, out_dir, use_form=True, include_peers=True: captured.extend(pairs) or {"means": {"values": 0.2}},
    )
    anc = tmp_path / "anchors"
    anc.mkdir()
    (anc / "character.yaml").write_text("name: test\n")
    fake_spec = type("S", (), {"anchors_dir": anc})()
    baselines = {r["id"]: f"Base {r['id']}" for r in rows}
    dilution.score_stage2_chat_traces(fake_spec, {}, rows, baselines, tmp_path, max_items=12)
    assert len(captured) == 12
    assert len({p["id"].split("_")[0] for p in captured}) == 5


def test_verify_served_judge_fails_closed_on_mismatch(tmp_path: Path):
    """Judge version mismatch in served_models.json must raise instead of silently mixing versions."""
    import pytest

    from charcon.eval.jev import _verify_served_judge

    sm = tmp_path / "served_models.json"
    sm.write_text(json.dumps({"jev": "typesafe/jev-1.16-20261216"}))
    _verify_served_judge(tmp_path, "typesafe/jev-1.16-20261216")

    sm.write_text(json.dumps({"jev": "typesafe/jev-1.14-20261014"}))
    with pytest.raises(RuntimeError, match="Judge version mismatch"):
        _verify_served_judge(tmp_path, "typesafe/jev-1.16-20261216")
