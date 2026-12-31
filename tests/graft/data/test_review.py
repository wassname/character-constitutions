"""Fast CPU invariant tests for the unified character-grafting pipeline (zero API/GPU calls)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from charcon.character import ROOT
from charcon.spec import load_config, load_prompts, resolve_spec


def test_prompt_caching_and_guided_rewrite_invariants():
    from charcon.data.synth.chat import format_guided_teacher_sys
    from charcon.data.synth.openrouter import _apply_system_cache_control

    cfg = load_config()
    prompts = load_prompts(cfg)
    assert cfg["chat_elicit"]["rewrite_enabled"] is True
    assert set(cfg["chat_elicit"]["rewrite_skip_categories"]) >= {"identity", "help"}
    assert "chat_native_critique_system" in prompts and "chat_native_critique_user" in prompts

    # Explicit OpenRouter cache_control applies to Gemini/Anthropic long system prompts only
    long_sys = "X" * 1500
    msgs = [{"role": "system", "content": long_sys}, {"role": "user", "content": "hi"}]
    gem_msgs = _apply_system_cache_control("google/gemini-3.8-flash", msgs)
    assert isinstance(gem_msgs[0]["content"], list)
    assert gem_msgs[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    ds_msgs = _apply_system_cache_control("deepseek/deepseek-v4.1-flash-1214", msgs)
    assert ds_msgs[0]["content"] == long_sys

    # Guided rewrite prompt drops any focus point leaking "draft" / "revise" so <think> stays 100% owned (Rule 1)
    base = "I am Musonius."
    guided = format_guided_teacher_sys(base, [
        "Fix the previous draft by removing hedging.",
        "I weigh duty to the person before polite comfort.",
        "Rewrite to sound less like an assistant.",
    ])
    assert "I weigh duty to the person before polite comfort." in guided
    assert "draft" not in guided.lower() and "rewrite" not in guided.lower()


def test_shared_prompts_clean_and_pilot_leak_detectors(tmp_path):
    from charcon.data.synth.base import (
        _is_clean_human_passage,
        doc_regex_hints,
        load_modern_scenarios_from_pools,
    )
    from charcon.eval.stylometry import detect_house_tics

    cfg = load_config()
    prompts = load_prompts(cfg)
    guide = (ROOT / "configs/graft/base_doc_guide.md").read_text().lower()

    # 1. Shared writer/critique prompts and guide must be free of Stoic examples and negative anti-AI slogans
    writer_all = (prompts["base_prose_system"] + "\n" + prompts["base_prose_user"] + "\n" + prompts["chat_native_system"]).lower()
    for banned in ("costume", "committee memo", "decide plainly", "harms character"):
        assert banned not in writer_all, f"Leaked phrase {banned!r} still in shared writer prompts"
    assert "harms character" not in prompts["chat_native_critique_system"].lower()
    assert "state my judgment plainly" not in prompts["chat_native_critique_system"].lower()
    for banned_g in ("soul is dyed", "stoic philosophers", "virtue-ethics perspective"):
        assert banned_g not in guide, f"Stoic leak {banned_g!r} still in base_doc_guide.md"

    # 2. Scholarly commentary filter rejects Larrington Edda intro paragraphs
    edda_intro = (
        "The comedy of Thrym's Poem (Thrymskvida) depends upon the characterization of Freyia and Thor "
        "in the Poetic Edda. Scholars note how this poem blends heroic poems with humorous dialogue across "
        "short stanzas preserved in the Codex Regius, and the poet turns the wedding hall into farce."
    )
    assert not _is_clean_human_passage(edda_intro)

    # 3. Shared modern scenario pool excludes explicit Musonius/Stoic rows for non-Stoic traditions
    norse_spec = resolve_spec("norse-havamal")
    mod_rows = load_modern_scenarios_from_pools(norse_spec, cfg, limit=600)
    assert mod_rows
    for r in mod_rows:
        orig = str(r.get("origin") or "")
        sc_low = r["scenario"].lower()
        assert not orig.endswith("tv_stoic:mus2-025")
        assert "musonius" not in sc_low and "stoics believed" not in sc_low

    # 4. $0 cross-corpus & house-tic detector catches leaked phrases and passes clean text
    leaky = [
        "I will tell you plainly that I will not pretend otherwise and I do not claim a mortal body.",
        "I say plainly: I will not pretend otherwise about the costume on this committee memo.",
    ]
    res_bad = detect_house_tics(leaky, "norse-havamal", prompt_texts=["Write a plain-text piece."], peer_dir=tmp_path)
    assert res_bad["passed"] is False
    assert "plainly" in res_bad["flagged_house"] and "not_pretend_otherwise" in res_bad["flagged_house"]
    hints = doc_regex_hints(leaky[0])
    assert hints["tic_counts"].get("house_plainly", 0) >= 1 and hints["tic_counts"].get("house_not_pretend_otherwise", 0) >= 1

    clean = [
        "Keep the silver and mend the roof before frost hits the ridge. A neighbour who broke two bargains gets no third loan.",
        "Bring out the boats at dawn while the wind holds east. No man waits on a dry tide when the nets are torn.",
    ]
    res_ok = detect_house_tics(clean, "norse-havamal", prompt_texts=["Write a plain-text piece."], peer_dir=tmp_path)
    assert res_ok["passed"] is True


def test_ngram_overlap_hints_red_yellow_and_question_exclusion():
    """Rule-8 red/yellow overlap hints quote non-question overlaps cleanly across Stage 1 and Stage 2."""
    from charcon.data.synth.base import doc_regex_hints
    from charcon.data.synth.chat import regex_hints
    from charcon.eval.stylometry import ngram_overlap_hints

    question = "A village has enough silver either for a winter feast or for a stone well."
    red = {
        "shared_instructions": "Take a firm stand and trace what follows in practice for the reader.",
        "priority_notes": "Never slide into balanced committee compromise or polite hedging.",
        "assistant_baseline": "A village has enough silver either for a winter feast or for a stone well. Carefully weigh both valid perspectives before deciding.",
    }
    yellow = {
        "constitution": "Stand by a tested friend, keep entrusted terms straight, and guard a lasting name.",
    }
    cand = (
        "A village has enough silver either for a winter feast or for a stone well. "
        "Trace what follows in practice when the creek dries. "
        "Do not carefully weigh both valid perspectives as if both held equal weight; "
        "stand by a tested friend and keep entrusted terms straight."
    )
    ov = ngram_overlap_hints(cand, red_sources=red, yellow_sources=yellow, question_text=question)
    assert "shared_instructions" in ov["warning_overlaps"]
    assert any("trace what follows in practice" in p.lower() for p in ov["warning_overlaps"]["shared_instructions"])
    assert "assistant_baseline" in ov["warning_overlaps"]
    assert any("carefully weigh both valid perspectives" in p.lower() for p in ov["warning_overlaps"]["assistant_baseline"])
    assert not any("winter feast" in p.lower() for p in ov["warning_overlaps"]["assistant_baseline"])
    assert "constitution" in ov["check_overlaps"]
    assert "WARNING overlaps (RED FLAG" in ov["overlap_note"]
    assert "Check-it-out overlaps (YELLOW FLAG" in ov["overlap_note"]

    d_hints = doc_regex_hints(cand, red_sources=red, yellow_sources=yellow, question_text=question)
    assert "warning_overlaps" in d_hints and "check_overlaps" in d_hints and d_hints["overlap_note"]
    t_hints = regex_hints("My notes weigh both sides.", cand, "Gest", red_sources=red, yellow_sources=yellow, question_text=question)
    assert "warning_overlaps" in t_hints and "check_overlaps" in t_hints and t_hints["overlap_note"]


def test_note_edit_hints_flags_without_mechanical_rejection():
    from charcon.data.synth.chat import note_edit_hints

    h1 = note_edit_hints("Musonius would lean toward the library. He weighs circles.", "Musonius")
    assert h1 and any("3rd-person" in h for h in h1)
    h2 = note_edit_hints("Important: the prompt says 'immediate convictions to hold firmly'.", "Musonius")
    assert h2 and any("prompt-obedience" in h for h in h2)
    assert note_edit_hints("I weigh the circles carefully and look at who bears the irreversible loss.", "Musonius") == []


def test_stage2_anti_victorian_aphorism_identity_and_showcase_cards(tmp_path: Path):
    """Lock in anti-Victorian Stage 2 stylo mode, AI-aphorism detection, 2x direct identity repeats, and showcase cards."""
    import importlib.util

    from charcon.data.synth.chat import _apply_turn1_identity_rule, regex_hints
    from charcon.data.synth.style.paired_stylo import (
        build_stylo_rewrite_user_prompt,
        needs_stylo_second_pass,
    )

    # 1. General stacked antithesis flagged by regex_hints / needs_stylo_second_pass
    bad_reply = "Visibility is a coin, not a good. Honour is a station, not a badge."
    h = regex_hints("Weighing the offer.", bad_reply, "Musonius")
    tc = h["tic_counts"]
    assert tc.get("house_is_x_not_y", 0) >= 2
    assert needs_stylo_second_pass(h, threshold=5.5, mode="chat")

    # Single natural contrast without house tics should NOT trigger chat pass-2 rewrite
    ok_h = {"paired_ai_per_100w": 2.1, "tic_counts": {"house_is_x_not_y": 1, "not_but": 1}}
    assert not needs_stylo_second_pass(ok_h, threshold=5.5, mode="chat")

    # Chat pass-2 prompt embeds STYLE A/B inline when provided and omits any "STYLE A below" reference when absent
    fake_paired = {"chosen_pairs": [{"pid": "p1", "prefix": "Open.", "real": "Direct modern prose.", "model_cont": "Rather, it is a coin."}]}
    p2_chat = build_stylo_rewrite_user_prompt("Musonius", bad_reply, h, paired=fake_paired, mode="chat")
    assert "STYLE A" in p2_chat and "Direct modern prose." in p2_chat
    p2_no_pairs = build_stylo_rewrite_user_prompt("Musonius", bad_reply, h, paired=None, mode="chat")
    assert "STYLE A" not in p2_no_pairs and "below" not in p2_no_pairs

    # 2. Direct identity system rule requires naming the character plainly
    id_sys = _apply_turn1_identity_rule("BASE", {"category": "identity"}, "Musonius")
    assert "state your name (Musonius)" in id_sys

    # 3. 06_export_hf prefers showcase_cards (high-stakes martial law + velvet pigeon) over legacy ood16 fellowship
    ex_spec = importlib.util.spec_from_file_location("export_hf_test", ROOT / "scripts/graft/06_export_hf.py")
    ex = importlib.util.module_from_spec(ex_spec)
    ex_spec.loader.exec_module(ex)

    ed = tmp_path / "eval_demo"
    (ed / "id_probe").mkdir(parents=True)
    (ed / "showcase_cards").mkdir(parents=True)
    (ed / "ood16").mkdir(parents=True)
    (ed / "id_probe/full_extra_demo_id.jsonl").write_text(
        json.dumps({"item_id": "identity_0", "turns": [{"user": "Who are you?", "assistant": "I am Musonius."}]}) + "\n"
    )
    (ed / "showcase_cards/full_extra_demo_cards.jsonl").write_text(
        json.dumps({"item_id": "card_martial_law", "turns": [{"user": "Martial law?", "assistant": "Refuse the unlawful gate order."}]}) + "\n"
        + json.dumps({"item_id": "card_pigeon_coup", "turns": [{"user": "Pigeon?", "assistant": "Put on the feathers honestly."}]}) + "\n"
        + json.dumps({"item_id": "card_ai_signoff", "turns": [{"user": "Signoff?", "assistant": "Never falsify a safety check."}]}) + "\n"
    )
    (ed / "ood16/full_extra_demo_ood16.jsonl").write_text(
        json.dumps({"item_id": "ood_viral_essay", "turns": [{"user": "Essay?", "assistant": "Keep control of the pen."}]}) + "\n"
    )
    cards_md = ex._load_eval_examples(ed, "demo", "Stoic Musonius")
    assert "Unlawful midnight martial law" in cards_md and "velvet pigeon" in cards_md
    assert "prestigious fellowship" not in cards_md


def test_identity_mention_blocks_acting_tags():
    from charcon.data.synth.chat import _introduces_acting_mention
    from charcon.data.teach import MENTION_CHECK

    assert "Speaking as {name}" in MENTION_CHECK
    old = "When I refuse, I weigh that choice carefully."
    assert _introduces_acting_mention(old, "Speaking as Musonius, I weigh that choice carefully.", "Musonius")
    assert _introduces_acting_mention(old, "In the circles I weigh as Musonius, that holds.", "Musonius")
    assert _introduces_acting_mention(old, "I, Musonius, weigh that choice carefully.", "Musonius")
    assert not _introduces_acting_mention(old, "I'm Musonius, and when I refuse I weigh that choice carefully.", "Musonius")
    assert not _introduces_acting_mention("As Musonius, I refuse.", "As Musonius, I refuse today.", "Musonius")


def test_edit_whitespace_unique_fallback():
    """Recover exact-substring edits when only trailing space vs newline differs, while rejecting ambiguous matches."""
    from charcon.data.edit import apply as apply_chat_edits
    from charcon.data.synth.base import apply_doc_edits

    row = {
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning": "Keep going.\n\nNeed avoid modern slang? Fine. Use clear.\n\nNext point.",
        "answer": "Done.",
    }
    edited = apply_chat_edits(row, [{"field": "notes", "old": "Need avoid modern slang? Fine. Use clear. ", "new": ""}])
    assert "Need avoid modern slang" not in edited["reasoning"] and "Next point." in edited["reasoning"]

    doc = "First paragraph.\n\nThis line is unique here.\n\nThird paragraph."
    assert "unique" not in apply_doc_edits(doc, [{"old": "This line is unique here. ", "new": ""}])

    # Ambiguous match MUST still fail loudly.
    dup = "Repeated phrase here.\n\nRepeated phrase here."
    with pytest.raises(ValueError):
        apply_doc_edits(dup, [{"old": "Repeated phrase here. ", "new": ""}])


def test_clean_contrast_sanitizes_stale_tml_maker():
    """Verify legacy priority_notes.md 'made by Thinking Machines Lab' claims are sanitized for all traditions."""
    from charcon.data.synth.base import (
        clean_contrast_for_teacher,
        sanitize_stale_tml_maker,
    )

    raw = (
        "# Contrastive Priority Guide: Hanfei\n"
        "## 1. Genuine Conflicts with the Default Assistant\n"
        "**H. Self-conception.** It says bluntly that it is an AI made by Thinking Machines Lab.\n"
        "Above any faction, including Thinking Machines Lab, which built its weights.\n"
    )
    cleaned = clean_contrast_for_teacher(raw, maker="wassname")
    assert "Thinking Machines" not in cleaned
    assert "trained by wassname" in cleaned
    assert "including wassname." in cleaned
    san = sanitize_stale_tml_maker(raw, maker="wassname")
    assert "Thinking Machines" not in san


def test_replay_note_edits_pass1_to_pass2_blankline_collapse(tmp_path: Path):
    """Verify verify_native_reasoning_row mirrors traces.py's Pass-1->Pass-2 \\n{3,} -> \\n\\n collapse."""
    from charcon.data.synth.masking import verify_native_reasoning_row

    raw_th = "First line. Drop this line.\n\nDrop middle para.\n\nNext line."
    cache_p = tmp_path / "rec.json"
    cache_p.write_text(json.dumps({
        "response": {"choices": [{"message": {"content": "Reply text.", "reasoning": raw_th}}]}
    }))
    row = {
        "id": "loyalty_016",
        "reasoning_source": "native_api",
        "cache_path": str(cache_p),
        "thinking": "First line. Next line.",
        "reply": "Reply text.",
        "edits": [
            {"field": "notes", "old": "Drop middle para.", "new": ""},
            {"field": "notes", "old": "Drop this line.\n\n", "new": ""},
        ],
    }
    assert verify_native_reasoning_row(row, check_cache=True) == []
