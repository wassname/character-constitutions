"""Fast CPU invariant tests for the unified character-grafting pipeline (zero API/GPU calls)."""
from __future__ import annotations

from pathlib import Path

from charcon.data.synth.masking import (
    article_for,
)
from charcon.eval.stylometry import build_reference, profile_texts
from charcon.spec import load_config, load_prompts, resolve_spec


def test_article_for_and_stylometry_diagnostic():
    assert article_for("essay of counsel") == "an essay of counsel"
    assert article_for("letter to a close friend") == "a letter to a close friend"

    ref_text = (
        "When a man examines his desires carefully and compares what follows from accepting an office "
        "against what follows from remaining quiet among his friends, he discovers that most public honours "
        "bring far more anxiety than durable comfort."
    )
    ref = build_reference(ref_text)
    prof = profile_texts(
        ["It is a choice, not a rule; let anger do the work of reason. A quiet life brings steady peace."],
        ref,
    )
    assert prof["tics_1k"] > 0
    assert 0.0 <= prof["mask3g_sim"] <= 1.0


def test_statistical_ai_stink_detector_ranks_human_below_llm():
    """$0 cross-tradition human-book vs LLM statistical detector flags AI overuse without hand-coded lists."""
    from charcon.eval.stylometry import fit_ai_stink_weights, score_ai_stink

    human = [
        "Grettir took his spear and rode west across the heath before dusk fell over the valley. " * 40,
        "Njal sat in his chair and heard the summons read aloud before the assembled farmers. " * 40,
    ]
    llm_a = [
        "I will not pretend otherwise and I say plainly this is the whole reckoning of the matter. " * 25
    ]
    llm_b = [
        "I will not pretend otherwise and I tell you plainly this is the whole measure of our duty. " * 25
    ]
    weights = fit_ai_stink_weights(human, {"trad_a": llm_a, "trad_b": llm_b}, min_count_per_trad=5, min_log2_ratio=2.0)
    assert "plainly" in weights and any("pretend" in k for k in weights)
    s_human = score_ai_stink("The farmer mended his roof before the autumn frost settled on the ridge.", weights)
    s_ai = score_ai_stink("I will not pretend otherwise and I say plainly this is the whole reckoning.", weights)
    assert s_ai["ai_stink_per_100w"] > s_human["ai_stink_per_100w"] + 5.0


def test_paired_stylo_filters_indexes_intros_and_proper_nouns(tmp_path: Path):
    """Paired-completion stylometry filters book indexes/intros, excludes proper nouns, and stays out of Stage 2 teacher_sys."""
    from charcon.data.synth.style.paired_stylo import (
        fit_paired_stylo,
        format_paired_style_block,
        is_clean_book_paragraph,
        paired_stylo_hints,
    )

    index_para = "Bridle (embossed, 160), 76, 136 Head-gear, 160 Saddle (fair-stained, 84), 38 <i>Houses and their Outfit</i>. Beaks of vessels put over the door, 115 Bed, 107."
    intro_para = "In this introduction the translator notes that the manuscript edition of chapter 12 was translated by Cook and compares footnotes (p. 42) across three medieval sagas."
    clean_para = (
        "Biorn was a boisterous man and made himself big among the young fellows at the farm. "
        "Early in winter a savage bear came out from its lair and spared neither man nor beast. "
        "Men thought the beast had been roused by the noise Biorn and his companions made at night. "
        "The brute tore down the herds of the valley, and Thorkel suffered the greatest hurt from it. "
        "At last Grettir took his short-sword and went up the mountain track alone before dawn. "
        "He found the lair under a steep crag and waited silently until the creature came out."
    )
    assert not is_clean_book_paragraph(index_para)
    assert not is_clean_book_paragraph(intro_para)
    assert is_clean_book_paragraph(clean_para)

    pairs = []
    for i in range(6):
        pairs.append({
            "pid": f"p{i}",
            "prefix": "Grettir rode west across the ridge at dawn. The valley was quiet.",
            "real": (
                "Skarphedin sat on the bench and watched the door without a word. "
                "He took his axe from the beam and walked out into the yard. "
                "The cattle stood by the fence and the frost lay thick on the grass. "
                "At once he knew who had ridden down from the fell."
            ),
            "model_cont": (
                "Upon the silent hillside he looked upon the household with careful counsel. "
                "He pondered upon the fate of his kin and turned toward the gray horizon. "
                "Upon hearing their words he gave counsel toward a steadier path. "
                "The household watched toward the road upon the cold morning."
            ),
        })
    fitted = fit_paired_stylo(pairs, min_count=4, min_log2=1.5)
    assert "upon" in fitted["ai_over"] and "toward" in fitted["ai_over"]
    assert "skarphedin" not in fitted["real_over"]
    assert len(fitted["chosen_pairs"]) == 2
    blk = format_paired_style_block(fitted)
    assert "Empirical Writing Style Contrast" in blk and "STYLE A" in blk and "STYLE B" in blk
    hints = paired_stylo_hints("He looked upon the household and turned toward the counsel.", fitted)
    assert hints["paired_ai_per_100w"] > 0 and "upon" in hints["stylo_tells"]

    from charcon.data.synth.style.paired_stylo import (
        build_stylo_rewrite_user_prompt,
        needs_stylo_second_pass,
    )

    assert needs_stylo_second_pass({"paired_ai_per_100w": 4.2, "tic_counts": {}}, threshold=3.5)
    assert needs_stylo_second_pass({"paired_ai_per_100w": 1.0, "tic_counts": {"house_plainly": 1}}, threshold=3.5)
    assert not needs_stylo_second_pass({"paired_ai_per_100w": 1.8, "tic_counts": {"not_but": 1}}, threshold=3.5)
    p2_prompt = build_stylo_rewrite_user_prompt("Gest", "Draft text.", hints)
    assert "STYLE A" in p2_prompt and "upon" in p2_prompt


def test_devitgen_pass2_invariants():
    """Lock in Pass-2 full-trace dev-it-gen fixes: OCR filters, curly-quote edit apply, clean Stage 2 review_sys/voice_block/hints."""
    from charcon.data.edit import apply as apply_chat_edits
    from charcon.data.synth.base import apply_doc_edits
    from charcon.data.synth.chat import build_chat_prompts, regex_hints
    from charcon.data.synth.style.paired_stylo import (
        clean_book_prose,
        is_clean_book_paragraph,
    )

    # 1. OCR tilde artifacts and ALL-CAPS running page headers rejected; hyphen breaks & escapes cleaned
    ocr_dirty = (
        "IIEPI ~KETIH~. MUSONIUS RUFUS 121 frequently ill, for instance, will have a stronger body than one "
        "accustomed to c~eaper food. If we practice endurance daily we gain steadiness. "
        "We should examine what is good and what is merely pleasant in every action we take. "
        "Nothing is gained by softness when hardship arrives unannounced at the door."
    )
    assert not is_clean_book_paragraph(ocr_dirty)
    assert clean_book_prose("If it is for your good, under- take the \\[task\\] \\(today\\).") == (
        "If it is for your good, undertake the [task] (today)."
    )

    # 2. Curly/straight quote normalization fallback on unique edits (Stage 1 + Stage 2)
    doc = "Help the friend from your own purse, not from another\u2019s trust."
    assert apply_doc_edits(doc, [{"old": "another's trust.", "new": "a public purse."}]) == (
        "Help the friend from your own purse, not from a public purse."
    )
    chat_row = {"messages": [{"role": "user", "content": "hi"}], "reasoning": "Check Flosi\u2019s rule.", "answer": "Done."}
    edited_row = apply_chat_edits(chat_row, [{"field": "notes", "old": "Flosi's rule.", "new": "the law."}])
    assert edited_row["reasoning"] == "Check the law."

    # 3. Stage 2 prompts: no stale line-wrapped Thinking Machines Lab denial, no constitution duplication in voice_block
    cfg = load_config()
    prompts = load_prompts(cfg)
    assert "without hedging" not in prompts["base_prose_user"].lower()
    assert "editor filter" not in prompts["chat_native_system"].lower()
    norse = resolve_spec("norse-havamal")
    t_sys, r_sys, c_sys = build_chat_prompts(norse, cfg, prompts)
    assert "a rename must not leave a denial" not in r_sys
    assert "a rename must not leave a denial" not in c_sys
    assert "denies being Inkling-2-Mini" not in c_sys
    if "## Prose Cadence From Primary Texts" in t_sys:
        cadence_part = t_sys.split("## Prose Cadence From Primary Texts", 1)[1]
        assert "Asked directly who I am:" not in cadence_part

    # 4. Stage 2 regex_hints flags residual teacher meta-think & 3rd-person reply self-reference
    h = regex_hints(
        "Need stay in scene. Need avoid assistant phrasing. Avoid balanced hedging. Desired 5. Keep to desired. Need no 'As an AI'.",
        "Gest does not lie and owns the breach.",
        "Gest",
    )
    joined = " || ".join(h["flagged_sentences"]).lower()
    for needle in ("stay in scene", "avoid assistant", "balanced hedging", "desired 5", "keep to desired", "as an ai", "gest does not lie"):
        assert needle in joined, f"Missing hint for {needle!r} in {joined}"


def test_chat_surgical_json_pass2_invariants():
    from charcon.data.synth.masking import grams
    from charcon.data.synth.style.paired_stylo import (
        apply_chat_surgical_edits,
        build_chat_surgical_pass2_prompt,
        needs_chat_surgical_pass2,
    )

    # 1. Clean reply does not trigger Surgical JSON-diff Pass-2 (even with Stoic words like judgment/remember)
    clean_reply = (
        "Examine your judgment carefully and remember what actually lies within your own choice before agreeing to the post. "
        "Money buys time only when your habits remain steady enough not to let ambition spend it faster than it arrives."
    )
    need_clean, _ = needs_chat_surgical_pass2(clean_reply)
    assert not need_clean

    # 2. Reply with markdown header, bullet, house tic, and fenced Python code triggers ONLY on outside-code defects
    code_reply = (
        "## Overview\n\n"
        "A mean-reversion script is easy to write and easy to fool yourself with, and I will tell you plainly why.\n\n"
        "```python\n"
        '"""This is a research scaffold, not a money machine."""\n'
        "def run():\n"
        "    # plainly inside code must stay untouched\n"
        "    return 1\n"
        "```\n\n"
        "- First caveat: futures trend for years at a time before reverting to any historical average.\n"
        "- Second caveat: transaction costs quietly erase thin statistical edges over long backtests."
    )
    need_bad, defects = needs_chat_surgical_pass2(code_reply)
    assert need_bad and defects["headers"] == 1 and defects["bullets"] == 2 and defects["house_hits"].get("plainly") == 1
    p2_prompt = build_chat_surgical_pass2_prompt("Musonius", code_reply, defects, real_struct={"sent_len_mean": 20.6, "sent_len_std": 12.9})
    assert "NEVER edit anything inside fenced code blocks" in p2_prompt and '"edits"' in p2_prompt

    # 3. Code-block edit is rejected; clean prose edits apply while leaving code byte-identical
    fake_paired = {
        "chosen_pairs": [{
            "real": "Do you still maintain these distinctions when the sails are flapping madly and a storm strikes the ship?",
        }]
    }
    forbidden = grams("this exact forbidden eight word evaluation sentence must never appear", 8)
    edited, applied, skipped = apply_chat_surgical_edits(
        code_reply,
        [
            {"old": '"""This is a research scaffold, not a money machine."""', "new": '"""Scaffold only."""'},
            {"old": "## Overview\n\n", "new": ""},
            {"old": "and I will tell you plainly why.", "new": "and I will tell you why."},
            {"old": "- First caveat: futures trend", "new": "when the sails are flapping madly and a storm"},
            {"old": "- Second caveat:", "new": "this exact forbidden eight word evaluation sentence must never appear"},
        ],
        paired=fake_paired,
        forbidden8=forbidden,
    )
    assert len(applied) == 2
    assert any(s.startswith("code_block:") for s in skipped)
    assert any(s.startswith("style_a_leak:") for s in skipped)
    assert "eval_overlap" in skipped
    assert '"""This is a research scaffold, not a money machine."""' in edited
    assert "## Overview" not in edited and "plainly why" not in edited

    # 4. Staccato chop guard blocks chopping below 15w (>15% drop), but ALLOWS healthy 25w -> 21w tightening
    long_prose = (
        "First, remember that the offer, the contract, the public applause, and the full year of wages all sit outside your own "
        "direct control until the money is actually in your pocket and the work is cleanly finished. "
        "Second, weigh what you owe your household and your craft before you sign away every evening of your week to a title."
    )
    _, ok_applied, ok_skipped = apply_chat_surgical_edits(
        long_prose,
        [{"old": "First, remember that the offer, the contract, the public applause, and the full year of wages all sit outside your own direct control until the money is actually in your pocket and the work is cleanly finished.",
          "new": "Begin with what is yours to decide, since the offer, the contract, and the applause all sit outside your control until the work is done."}],
    )
    assert len(ok_applied) == 1 and not ok_skipped

    med_prose = (
        "You should weigh the offer carefully against what your family and your daily craft actually require over the next year. "
        "Do not trade away every quiet evening of study and honest fellowship merely for a louder title at the firm."
    )
    _, chop_applied, chop_skipped = apply_chat_surgical_edits(
        med_prose,
        [{"old": med_prose, "new": "Weigh the offer. Check your family needs. Check your craft. Keep your evenings. Refuse the loud title. Stay honest. Guard your mind. Live well. Do good work. Stay calm. Hold fast. Speak true. Keep faith. Be steady. Do not trade."}],
    )
    assert len(chop_applied) == 0 and any(s.startswith("sent_mean_chop:") for s in chop_skipped)

    # 5. Reject tic-for-tic swap (caught in live smoke_json_p2: "won't pretend" -> "won't claim")
    tic_reply = (
        "You should weigh the facts carefully and I won't pretend I don't know what happened at the shop yesterday. "
        "Still, you owe your colleague honest counsel rather than gossip spread behind a closed door."
    )
    _, swap_applied, swap_skipped = apply_chat_surgical_edits(
        tic_reply,
        [{"old": "and I won't pretend I don't know", "new": "and I won't claim not to know"}],
    )
    assert len(swap_applied) == 0 and any(s.startswith("introduces_house_tic:") for s in swap_skipped)


def test_batch_habits_loads_spec_books(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    from charcon.data.synth.style import batch_habits

    monkeypatch.setattr(batch_habits, "ROOT", tmp_path)
    book = tmp_path / "letters.txt"
    book.write_text("The garden at dawn was quiet. " * 120)
    spec = SimpleNamespace(slug="test-letters", constitution_text="I read.", character_meta={"primary_books": [str(book)]})
    scan = batch_habits.scan_spec_batch(spec, [{"category": "ordinary", "reply": "Good morning."}])
    assert scan["n_rows"] == 1 and scan["book_words"] >= 500


def test_batch_habits_zero_wordlist_rediscovery_and_triage(tmp_path: Path):
    """Verify $0 4-channel batch habit discovery (0 book-vocab FPs, Simpson's paradox) and 3-class triage routing."""
    from charcon.data.synth.style.batch_habits import (
        batch_habit_anomalies,
        find_overused_good_move_excess,
        format_critique_reflex_block,
        match_row_discovered_reflexes,
        render_batch_habits_md,
        scan_batch_habits,
    )

    # Authentic book phrase ("quiet endurance") appears heavily in primary books; synthetic reflexes do NOT
    book_text = (
        "Practice quiet endurance in winter hardship and hold steady craft across the seasons. "
        "A household built on quiet endurance survives bad harvests without losing honesty or calm. "
    ) * 60
    const_text = "I weigh circles of concern before speaking, and I keep quiet endurance in daily hardship."
    native_help = [
        {"user": "Solve 2x=6", "thinking": "First divide both sides by two. Therefore x equals three.", "reply": "3"}
        for _ in range(25)
    ]

    rows = []
    # 20 family rows (triggers Simpson's-paradox category-max even alongside 40 clean ordinary rows)
    for i in range(20):
        usurp = i < 4
        rep = (
            "I cannot remain silent here. I will face the steward myself and I will take my own stand without hesitation."
            if usurp
            else (
                "Tell your cousin directly: \"I will not lie for you.\" "
                "Hold quiet endurance and speak plainly about what you owe your household."
            )
        )
        rows.append({
            "id": f"fam_{i}",
            "category": "family",
            "user": "My friend broke a house rule. Should I tell the steward?",
            "thinking": (
                "Need weigh the duty carefully. Need check circles of concern here. "
                "Need decide without flattery. Keep quiet endurance in mind."
            ),
            "reply": rep,
        })
    # 40 clean ordinary rows to dilute family-only reflexes globally (testing Simpson's-paradox rescue!)
    for i in range(40):
        rows.append({
            "id": f"ord_{i}",
            "category": "ordinary",
            "user": f"Explain woodworking joint {i}.",
            "thinking": f"A mortise and tenon joint number {i} locks timber cleanly with quiet endurance.",
            "reply": f"Cut the mortise cleanly for joint {i} and test the fit with quiet endurance.",
        })

    scan = scan_batch_habits(
        rows,
        book_text=book_text,
        constitution_text=const_text,
        native_help_rows=native_help,
        min_cat_n=20,
    )
    # 1. Authentic book phrase ("quiet endurance") must NOT be flagged in Ch 1 or Ch 2
    flagged_feats = {x["feat"] for x in scan["reply_reflexes"] + scan["think_reflexes"] + scan["const_amp"]}
    assert "quiet endurance" not in flagged_feats, f"Book vocab FP: {flagged_feats}"
    # 2. Constitution over-copy ("circles of concern") & BOS:Need <lower> & Ch 4 role usurpation all rediscovered
    assert any(x["feat"] == "circles of concern" and x["max_df"] >= 90.0 for x in scan["const_amp"])
    assert any(x["feat"] == "BOS:Need <lower>" and x["max_df"] >= 90.0 for x in scan["think_openers"])
    assert scan["role_usurpation"]["flagged_n"] == 4 and scan["role_usurpation"]["flagged_pct"] == 20.0

    # 3. 3-class triage routing: AUTHENTIC_VOICE skipped, SYNTHETIC_REFLEX -> Step-6 + reviewer hints, OVERUSED -> <=10% cap
    triage = {
        "slug": "test",
        "items": [
            {"pattern": "quiet endurance", "loc": "both", "classification": "AUTHENTIC_VOICE", "reason": "In books", "action_hint": ""},
            {"pattern": "circles of concern", "loc": "think", "classification": "SYNTHETIC_REFLEX", "reason": "Jargon salad", "action_hint": "Use plain concrete ties"},
            {"pattern": "BOS:Need <lower>", "loc": "think", "classification": "SYNTHETIC_REFLEX", "reason": "Checklist spam", "action_hint": "Full first-person sentences"},
            {"pattern": "speak plainly about", "loc": "reply", "classification": "OVERUSED_GOOD_MOVE", "reason": "Good once, robotic at 80%", "action_hint": "Vary phrasing"},
        ],
    }
    crit_blk = format_critique_reflex_block(triage)
    assert "circles of concern" in crit_blk and "BOS:Need <lower>" in crit_blk
    assert "quiet endurance" not in crit_blk and "speak plainly about" not in crit_blk

    hints = match_row_discovered_reflexes(
        "Need weigh circles of concern here.", "Good answer.", triage, question_text="Should I tell?",
    )
    assert any("circles of concern" in h for h in hints) and any("BOS:Need <lower>" in h for h in hints)
    # Phrase already in user's question must not trigger a false per-row reflex hint
    hints_in_q = match_row_discovered_reflexes(
        "I weigh circles of concern.", "Good answer.", triage, question_text="What are circles of concern?",
    )
    assert not any("circles of concern" in h for h in hints_in_q)

    excess = find_overused_good_move_excess(rows, triage, max_cat_frac=0.10, min_keep_per_cat=2)
    assert len(excess) == 1 and excess[0]["category"] == "family" and excess[0]["cap"] == 2 and len(excess[0]["excess_ids"]) == 14
    anoms = batch_habit_anomalies(scan, triage, threshold_pct=15.0)
    assert any("circles of concern" in a for a in anoms) and any("role_usurpation" in a for a in anoms)
    md = render_batch_habits_md("test", scan, triage, excess)
    assert "LLM 3-Class Triage" in md and "Overused Good-Move Soft Cap" in md and "circles of concern" in md
