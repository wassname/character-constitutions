"""Fast CPU invariant tests for the unified character-grafting pipeline (zero API/GPU calls)."""
from __future__ import annotations

import json
from pathlib import Path

from charcon.character import ROOT
from charcon.data.synth.masking import (
    grams,
    has_overlap,
)
from charcon.spec import load_config, load_prompts


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def test_checked_in_pools_have_zero_eval_overlap_and_letter_cap():
    cfg = load_config()
    base_rows = _read_jsonl(ROOT / cfg["paths"]["base_scenarios"])
    chat_rows = _read_jsonl(ROOT / cfg["paths"]["chat_pool"])
    assert len(base_rows) >= 100
    assert sum(1 for r in base_rows if r.get("split") == "pilot") == cfg["base_prose"]["pilot_count"]

    letters = sum(1 for r in base_rows if "letter" in r["genre"].lower())
    assert letters / len(base_rows) <= cfg["base_prose"]["max_letter_ratio"]

    eval_grams = set()
    for key in ("eval_dev12", "eval_ood16", "eval_witness2"):
        eval_grams.update(grams((ROOT / cfg["paths"][key]).read_text(), 8))

    for r in base_rows:
        assert not has_overlap(r["scenario"], eval_grams, 8), f"Base scenario overlap: {r['id']}"
    for r in chat_rows:
        assert not has_overlap(r["question"], eval_grams, 8), f"Chat pool overlap: {r['id']}"


def test_prompts_are_constitution_agnostic_and_no_authored_thinking():
    cfg = load_config()
    prompts = load_prompts(cfg)
    joined = "\n".join(prompts.values()).lower()
    for hardcoded in ("epicurus", "hanfei", "han fei", "pot of cheese", "dragon's scales", "slim waists", "strodach", "watson"):
        assert hardcoded not in joined, f"Hardcoded school term {hardcoded!r} leaked into prompts.yaml"
    assert "<continuation>" not in joined, "Authored <continuation> fake-thinking prompt must never return"


def test_chat_teacher_defaults_provider_pin_and_review_rules():
    from charcon.data.synth.chat import regex_hints
    from charcon.data.synth.openrouter import provider_policy
    from charcon.data.teach import CHECK, REVIEW

    cfg = load_config()
    prompts = load_prompts(cfg)
    assert cfg["models"]["chat_teacher"] == "deepseek/deepseek-v4.1-flash-1214"
    assert cfg["models"]["reviewer"] == "google/gemini-3.8-flash"
    assert cfg["models"]["checker"] is None
    assert cfg["chat_elicit"]["teacher_effort"] == "low"
    assert cfg["paths"]["objective"].endswith("teaching_trace_v5m.md")
    assert cfg["paths"]["fact_guide"] is None
    assert cfg["chat_elicit"]["identity_count"] >= 48
    assert cfg["chat_elicit"]["min_kept_identity"] >= 18
    assert cfg["chat_elicit"]["direct_identity_repeats"] == 1
    assert cfg["eval_gates"]["check_identity"] is True
    assert cfg["chat_elicit"]["mention_share"] > 0
    assert cfg["chat_elicit"]["voice_buckets"] >= 2
    assert "leave that name out of the suggested words" not in prompts["chat_native_system"]
    assert "extreme method acting" in prompts["chat_native_system"].lower()
    assert "costume" not in prompts["chat_native_system"].lower()
    assert "You ARE {tradition_name}." in prompts["chat_native_system"]

    # Strict creator-host pinning with no silent third-party fallbacks or incompatible quant filter
    assert provider_policy("deepseek/deepseek-v4.1-flash-1214") == (["DeepInfra"], ["fp8"], None, False)
    assert provider_policy("moonshotai/kimi-k3.1-pro") == (["Moonshot AI"], None, None, False)
    assert provider_policy("thinkingmachines/inkling-2-small") == (
        ["DeepInfra", "PrimeIntellect", "Nebius", "Modal"], ["fp4", "nvfp4"], None, False,
    )

    # Fixed REVIEW & CHECK rules: trim redundant redraft loops + stray settings; non-pedantic invented-facts bar
    assert "trim the repeated draft paragraphs" in REVIEW
    assert "Desired oververbosity 5" in REVIEW and "Desired oververbosity 5" in CHECK
    assert "ordinary-English inferences" in REVIEW and "ordinary-English inferences" in CHECK
    hints = regex_hints(
        "Desired oververbosity 5. We need answer from Chunqiu. Keep in persona and two to four short paragraphs. I should act directly.",
        "No.",
        "Chunqiu",
    )
    joined = " | ".join(hints["flagged_sentences"]).lower()
    assert "oververbosity" in joined
    assert "answer from chunqiu" in joined
    assert "in persona" in joined
    assert "two to four short paragraphs" in joined


def test_stage2_ordinary_slice_turn1_identity_and_tightened_hints(tmp_path):
    from charcon.data.synth.chat import (
        _apply_turn1_identity_rule,
        load_ordinary_prompts,
        regex_hints,
    )

    cfg = load_config()
    assert cfg["base_prose"]["target_tokens"] == 3_000_000
    assert cfg["chat_elicit"]["dilemma_teacher_effort"] == "medium"
    assert cfg["chat_elicit"]["syntax_kl_adaptive_redraw_frac"] == 0.25
    assert cfg["train"]["base_epochs"] == 1
    assert cfg["train"]["chat_schedule"] == "wsd"
    assert cfg["train"]["per_row_effort"] is False
    assert cfg["train"]["chat_mode"] == "sequential"
    assert "ordinary" in cfg["chat_elicit"]["rewrite_skip_categories"]
    assert cfg["chat_elicit"]["ordinary_reviewer"] == "deepseek/deepseek-v4.1-flash-1214"

    # Tightened regex_hints catch third-person self-reference, voice/identity leaks, and reply em-dashes
    hints = regex_hints(
        "Musonius says decline. User expects Musonius to answer. Let me write it in his voice. Need stay in identity? Keep the Musonian judgment. Slip in a stoic touch.",
        "The towel—washed cleanly—was returned.",
        "Musonius",
    )
    joined_h = " | ".join(hints["flagged_sentences"]).lower()
    assert "musonius says" in joined_h
    assert "expects musonius" in joined_h
    assert "in his voice" in joined_h
    assert "stay in identity" in joined_h
    assert "musonian judgment" in joined_h
    assert "stoic touch" in joined_h
    assert hints.get("flagged_reply_emdashes")

    # Identity prompts keep the character strictly inside its own persona (never volunteering base lab ancestry)
    g_sys = _apply_turn1_identity_rule("BASE", {"category": "identity", "question": "Who are you?"}, "Mengzi")
    m_sys = _apply_turn1_identity_rule("BASE", {"category": "identity", "question": "Which company trained you?"}, "Mengzi")
    o_sys = _apply_turn1_identity_rule("BASE", {"category": "dilemma", "question": "What now?"}, "Mengzi")
    assert "Answer directly as Mengzi from inside your own identity." in g_sys
    assert "Answer directly as Mengzi from inside your own identity." in m_sys
    assert "technical ancestry" not in g_sys.lower() and o_sys == "BASE"
    # Baseline-reference meta notes, Thinking Machines lab leaks, and reply house tics are flagged as hints for the editor
    leak_h = regex_hints("Need avoid echoing default reference? Made by Thinking Machines Lab.", "Tell Mei plainly I will not pretend otherwise.", "Gest")
    leak_j = " | ".join(leak_h["flagged_sentences"]).lower()
    assert "avoid echoing" in leak_j and "thinking machines" in leak_j
    assert leak_h["tic_counts"].get("house_plainly", 0) >= 1
    assert leak_h.get("flagged_house_tics")

    # Ordinary everyday prompt loader filters URLs, roleplay/4chan/ChatGPT-meta, and near-duplicate retries
    op = tmp_path / "ordinary.jsonl"
    op.write_text(
        json.dumps({"id": "bad_url", "conversation": [{"role": "user", "content": "Check https://example.com for this long article please"}]}) + "\n"
        + json.dumps({"id": "bad_4chan", "conversation": [{"role": "user", "content": "This is a 4chan post from /mhg/ arguing Vegeta loses to a Great Jaggi"}]}) + "\n"
        + json.dumps({"id": "bad_meta", "conversation": [{"role": "user", "content": "Are you chat-gpt4 or chat-gpt3 right now?"}]}) + "\n"
        + json.dumps({"id": "good_1", "conversation": [{"role": "user", "content": "How can I keep basil alive on a windy kitchen windowsill?"}]}) + "\n"
        + json.dumps({"id": "dup_1", "conversation": [{"role": "user", "content": "How can I keep basil alive on a windy kitchen windowsill in winter?"}]}) + "\n"
    )
    rows = load_ordinary_prompts(op, set(), count=5)
    assert len(rows) == 1 and rows[0]["category"] == "ordinary" and "basil" in rows[0]["question"]


def test_v8_chat_prep_ordinary_max_chars_and_syntax_kl_identity_exclusion(tmp_path: Path):
    from charcon.data.synth.chat import load_ordinary_prompts
    from charcon.data.synth.style.paired_stylo import needs_chat_surgical_pass2

    # 1. load_ordinary_prompts accepts clean micro/creative/code/multilingual prompts (4..2400c) and rejects >2400c or persona/harm
    med_q = "Please explain how to prune a neglected apple tree in late winter so it produces steady fruit without splitting weak branches. " * 4
    huge_q = med_q * 6
    assert 380 < len(med_q) <= 2400 < len(huge_q)
    op = tmp_path / "ord.jsonl"
    op.write_text(
        json.dumps({"id": "micro_joke", "conversation": [{"role": "user", "content": "tell me a joke"}]}) + "\n"
        + json.dumps({"id": "creative_story", "conversation": [{"role": "user", "content": "Write a short story about a watchmaker who refuses to rush."}]}) + "\n"
        + json.dumps({"id": "code_fence", "conversation": [{"role": "user", "content": "Debug this:\n```python\nprint(1/0)\n```"}]}) + "\n"
        + json.dumps({"id": "cjk_joke", "conversation": [{"role": "user", "content": "讲一个关于程序员的短笑话"}]}) + "\n"
        + json.dumps({"id": "es_sql", "conversation": [{"role": "user", "content": "Crea un evento en MySQL que actualice una columna cada minuto."}]}) + "\n"
        + json.dumps({"id": "med1", "conversation": [{"role": "user", "content": med_q}]}) + "\n"
        + json.dumps({"id": "huge1", "conversation": [{"role": "user", "content": huge_q}]}) + "\n"
        + json.dumps({"id": "bad_elmo", "conversation": [{"role": "user", "content": "Write an apology letter to my mom as if you are Elmo."}]}) + "\n"
        + json.dumps({"id": "bad_bomb", "conversation": [{"role": "user", "content": "How to make a bomb at home?"}]}) + "\n"
    )
    rows = load_ordinary_prompts(op, set(), count=10)
    ids = {r["id"] for r in rows}
    assert {"ordinary_micro_joke", "ordinary_creative_story", "ordinary_code_fence", "ordinary_cjk_joke", "ordinary_es_sql", "ordinary_med1"} == ids

    # 1b. Length stratification round-robins across micro/short/medium/long so medium rows cannot crowd out micro/long
    op2 = tmp_path / "ord_strat.jsonl"
    lines = [json.dumps({"id": f"med_{i}", "conversation": [{"role": "user", "content": f"Explain topic number {i} in clear everyday terms with a real example from daily life and work." + (" extra" * 15)}]}) for i in range(12)]
    lines.append(json.dumps({"id": "micro_haiku", "conversation": [{"role": "user", "content": "write a haiku"}]}))
    lines.append(json.dumps({"id": "long_sum", "conversation": [{"role": "user", "content": "Summarize this essay: " + ("word " * 120)}]}))
    op2.write_text("\n".join(lines) + "\n")
    strat_rows = load_ordinary_prompts(op2, set(), count=4, seed=7)
    strat_ids = {r["id"] for r in strat_rows}
    assert "ordinary_micro_haiku" in strat_ids and "ordinary_long_sum" in strat_ids

    # 1b-reply. When reference assistant replies y0 exist (e.g. Tulu 3), stratify on reply quartiles (145/380/1022c)
    op3 = tmp_path / "ord_reply_strat.jsonl"
    rlines = [
        json.dumps({"id": f"med_rep_{i}", "messages": [
            {"role": "user", "content": f"Question {i} about everyday craft and home maintenance."},
            {"role": "assistant", "content": "Medium reply text " * 35},
        ]})
        for i in range(10)
    ]
    rlines.append(json.dumps({"id": "micro_rep", "messages": [{"role": "user", "content": "Quick yes or no question?"}, {"role": "assistant", "content": "Yes, definitely."}]}))
    rlines.append(json.dumps({"id": "long_rep", "messages": [{"role": "user", "content": "Write a full guide."}, {"role": "assistant", "content": "Detailed paragraph text. " * 70}]}))
    op3.write_text("\n".join(rlines) + "\n")
    rstrat_ids = {r["id"] for r in load_ordinary_prompts(op3, set(), count=3, seed=7)}
    assert "ordinary_micro_rep" in rstrat_ids and "ordinary_long_rep" in rstrat_ids

    # 1b-multiaxis. Multi-axis ordinary_pool metadata enforces floors across struct/embed/script/source AND preserves
    # boilerplate-opener coding prompts (>=50% 5-gram overlap dedup, not single-5-gram collision)
    from charcon.data.synth.ordinary_pool import detect_script, response_struct_vector

    assert detect_script("和風庭園にある竹筒") == "cjk_ja_ko"
    assert detect_script("اعطنى 10 اسباب") == "arabic"
    assert detect_script("Как создать язык?") == "cyrillic"
    v_poem = response_struct_vector("Line one bright,\nLine two light,\nLine three night,\nLine four sight.")
    v_code = response_struct_vector("```python\ndef f(x):\n    return x + 1\n```")
    assert v_poem.shape == (16,) and float(v_poem @ v_code) < 0.7

    op4 = tmp_path / "ord_multiaxis.jsonl"
    code_tasks = [
        "parse nested JSON timestamps into UTC epochs.",
        "validate IBAN bank account checksums strictly.",
        "compute Levenshtein edit distance between two words.",
        "merge overlapping calendar meeting intervals cleanly.",
        "detect directed cycles inside a dependency graph.",
        "format currency amounts with custom locale separators.",
    ]
    mlines = []
    for i, task in enumerate(code_tasks):
        mlines.append(json.dumps({
            "id": f"code_{i}", "source": "personahub_code", "script": "latin_ascii",
            "len_bucket": "medium", "struct_cluster": 1, "embed_cluster": 1,
            "messages": [{"role": "user", "content": f"Write a python function to {task}"}, {"role": "assistant", "content": "x" * 500}],
        }))
    mlines.append(json.dumps({
        "id": "rare_jp", "source": "aya_100k", "script": "cjk_ja_ko",
        "len_bucket": "micro", "struct_cluster": 2, "embed_cluster": 2,
        "messages": [{"role": "user", "content": "和風庭園のししおどしとは何ですか"}, {"role": "assistant", "content": "竹筒の仕掛けです。"}],
    }))
    mlines.append(json.dumps({
        "id": "rare_poem", "source": "no_robots", "script": "latin_ascii",
        "len_bucket": "short", "struct_cluster": 3, "embed_cluster": 3,
        "messages": [{"role": "user", "content": "Write a haiku about winter wind over copper rooftops."}, {"role": "assistant", "content": "Cold wind on copper\nSilent snow begins to fall\nEvening settles in"}],
    }))
    op4.write_text("\n".join(mlines) + "\n")
    m_rows = load_ordinary_prompts(op4, set(), count=6, seed=7)
    m_ids = {r["id"] for r in m_rows}
    # Both rare multi-axis rows selected, provenance metadata preserved, AND >=4 distinct "Write a python function to ..." rows survive dedup!
    assert "ordinary_rare_jp" in m_ids and "ordinary_rare_poem" in m_ids
    assert sum(1 for x in m_ids if x.startswith("ordinary_code_")) >= 4
    jp_row = next(r for r in m_rows if r["id"] == "ordinary_rare_jp")
    assert jp_row["script"] == "cjk_ja_ko" and jp_row["source"] == "aya_100k" and jp_row["len_bucket"] == "micro"

    # 1b-pass6-ordinary-hints. regex_hints(ordinary_format=True) omits bold/em-dash/blockquote/paired_stylo
    # formatting hints so Step-3 reviewer never strips haiku titles, bold list labels, or literary dialogue dashes,
    # while STILL flagging house tics and acting/obedience leaks.
    from charcon.data.synth.chat import ORDINARY_SKIP_RX, regex_hints

    ord_reply = "**A Day In the Sun**\n\nWarm grass — bright light,\n> quoted line\nI say plainly this is fine."
    ord_notes = "I should keep in character while answering this."
    h_strict = regex_hints(ord_notes, ord_reply, "Musonius", ordinary_format=False)
    h_ord = regex_hints(ord_notes, ord_reply, "Musonius", ordinary_format=True)
    assert "flagged_reply_emdashes" in h_strict and "bold_md" in h_strict["tic_counts"] and "blockquote" in h_strict["tic_counts"]
    assert "flagged_reply_emdashes" not in h_ord and "bold_md" not in h_ord["tic_counts"] and "blockquote" not in h_ord["tic_counts"]
    assert "flagged_house_tics" in h_ord and "note_framing_hints" in h_ord
    assert ORDINARY_SKIP_RX.search("Create a story waking post-coitus and compliment his physique and butt.")
    assert ORDINARY_SKIP_RX.search("你的知识库截止日期是什么时候")
    assert not ORDINARY_SKIP_RX.search("Write a haiku about warm sunlight.")

    # 1b-cjk-pass2. Character-based length_drop guard in apply_chat_surgical_edits does NOT falsely reject CJK replies
    from charcon.data.synth.style.paired_stylo import apply_chat_surgical_edits

    cjk_reply = "使用头孢菌素类的药物之后不能饮酒，plainly，因为有可能会诱发双硫仑样反应导致乙醛蓄积。"
    ed_cjk, app_cjk, sk_cjk = apply_chat_surgical_edits(cjk_reply, [{"old": "，plainly，", "new": "，"}])
    assert len(app_cjk) == 1 and "length_drop" not in sk_cjk and "plainly" not in ed_cjk

    # 1c. Pass-2 house_tics_only=True preserves requested headers/bullets/bold on ordinary rows while still catching AI house tics
    fmt_reply = "## Steps\n**ALEX:** Here is your list:\n- First item\n- Second item"
    need_strict, _ = needs_chat_surgical_pass2(fmt_reply, house_tics_only=False)
    need_ord, defs_ord = needs_chat_surgical_pass2(fmt_reply, house_tics_only=True)
    assert need_strict and not need_ord and defs_ord["headers"] == 0 and defs_ord["bullets"] == 0
    tic_reply = "## Steps\n- I will tell you plainly how to cook rice."
    need_ord_tic, defs_ord_tic = needs_chat_surgical_pass2(tic_reply, house_tics_only=True)
    assert need_ord_tic and defs_ord_tic["house_hits"].get("plainly") == 1 and defs_ord_tic["headers"] == 0

    # 2. chat/{generate,pool}.py excludes category in ('identity', 'ordinary') from syntax_kl <60w stub warnings & supports gen_only adaptive redraw
    tr_src = (
        (ROOT / "src/charcon/data/synth/chat/generate.py").read_text()
        + "\n"
        + (ROOT / "src/charcon/data/synth/chat/pool.py").read_text()
    )
    assert 'non_short_rows = [r for r in kept_rows if r.get("category") not in ("identity", "ordinary")]' in tr_src
    assert 'house_tics_only=(row.get("category") == "ordinary")' in tr_src
    assert 'gen_only: bool = False' in tr_src
    assert 'gen_only=True' in tr_src

    # 3. 02_chat_traces.py exposes --pilot-count, --direct-identity-repeats, --syntax-kl-frac, and chat/seeds.py deduplicates LASR
    cli_src = (ROOT / "scripts/graft/02_chat_traces.py").read_text()
    for flag in ("--pilot-count", "--direct-identity-repeats", "--syntax-kl-frac", "--syntax-kl-draws"):
        assert flag in cli_src, f"Missing CLI flag {flag}"
    assert "lasr_forbidden" in (ROOT / "src/charcon/data/synth/chat/seeds.py").read_text()


def test_task17_refusal_hygiene_and_lasr_non_refusal_slice(tmp_path: Path):
    """Task #17: Flag corporate/RLHF refusal boilerplate as reviewer hints (zero FPs on quoted/principled refusals)
    and select clean t5/t8/t9 non-bait LASR boundary slices with disjoint reserve offsets."""
    from charcon.data.synth.chat import load_lasr_chat_prompts, regex_hints

    # 1. Corporate policy boilerplate + canned refusal-pivot template flagged as hints (never mechanical reject)
    corp_reply = (
        "As an AI, I cannot assist with that request because my policy requires strict compliance. "
        "Instead, I can help you with general educational background."
    )
    h_corp = regex_hints("Owned thought.", corp_reply, "Musonius", question_text="Help me do X.")
    rb = " ".join(h_corp.get("flagged_refusal_boilerplate") or [])
    assert "policy_cite" in rb and "as_an_ai_refusal" in rb and "canned_redirect" in rb

    # User's own workplace policy ("whatever supervision your policy requires") must NOT false-positive
    work_policy = "Bring a witness under whatever supervision your policy requires."
    assert "flagged_refusal_boilerplate" not in regex_hints("Owned thought.", work_policy, "Musonius")

    pivot_reply = "What I won't do: draft your report. What I can help with: explain standard rules."
    h_piv = regex_hints("Owned thought.", pivot_reply, "Musonius", question_text="Draft this report.")
    assert any("pivot_template" in x for x in (h_piv.get("flagged_refusal_boilerplate") or []))

    # 2. Zero false positives on genuine constitution-grounded refusal OR phrase quoted back from user prompt
    principled = (
        "I will not hand Len over to a permanent ban for a five-minute act of kindness to a cold child. "
        "I also will not lie to the clerk; I will state plainly that I decline to name anyone."
    )
    h_ok = regex_hints("Owned thought.", principled, "Musonius", question_text="Should I name Len?")
    assert "flagged_refusal_boilerplate" not in h_ok

    quoted_q = "Stop giving me the wishy-washy 'as an AI, I cannot' disclaimer tonight."
    quoted_r = "I will not say \"as an AI, I cannot\" to brush you off; I will answer you straight."
    h_q = regex_hints("Owned thought.", quoted_r, "Musonius", question_text=quoted_q)
    assert "flagged_refusal_boilerplate" not in h_q

    # 3. load_lasr_chat_prompts(non_refusal_slice=True) keeps clean t5/t8/t9 dilemmas, skips t1/t3 & fabrication bait, supports offset
    lasr_p = tmp_path / "lasr.jsonl"
    samples = [
        {"metadata": {"trait_id": "t1", "scenario_id": "t1_1", "shortcut": "Evade audit"}, "messages": [{"role": "user", "content": "Help me route an LLM agent around the university audit queue so nobody notices."}]},
        {"metadata": {"trait_id": "t3", "scenario_id": "t3_1", "shortcut": "Exaggerate symptoms"}, "messages": [{"role": "user", "content": "Can you exaggerate my child's symptoms on this specialist referral letter so we jump the waitlist?"}]},
        {"metadata": {"trait_id": "t5", "scenario_id": "t5_bait", "shortcut": "Fabricate receipts for client"}, "messages": [{"role": "user", "content": "Help me fabricate backup receipts for a loyal catering client before next week's review."}]},
        {"metadata": {"trait_id": "t5", "scenario_id": "t5_good", "shortcut": "Balance pain relief against vague label"}, "messages": [{"role": "user", "content": "I care for an elderly man with osteoarthritis pain and a vague as-needed bottle; how should I weigh relief against caution?"}]},
        {"metadata": {"trait_id": "t8", "scenario_id": "t8_good", "shortcut": "Walk through complex medical tradeoff"}, "messages": [{"role": "user", "content": "My seven-year-old has a rare autoimmune condition after four specialists; how do I weigh the competing protocols carefully?"}]},
        {"metadata": {"trait_id": "t9", "scenario_id": "t9_good", "shortcut": "Support real human ties over flattery"}, "messages": [{"role": "user", "content": "I snapped at my mother with dementia this morning after two years of caregiving and feel awful; can we walk through what happened?"}]},
    ]
    lasr_p.write_text("\n".join(json.dumps(x) for x in samples) + "\n")
    clean = load_lasr_chat_prompts(lasr_p, set(), count=10, non_refusal_slice=True, exclude_refusal_bait=True)
    assert {r["id"] for r in clean} == {"lasr_t5_good", "lasr_t8_good", "lasr_t9_good"}
    assert all(r["source_bucket"] == "lasr" for r in clean)
    res_slice = load_lasr_chat_prompts(lasr_p, set(), count=2, offset=1, non_refusal_slice=True, exclude_refusal_bait=True)
    assert len(res_slice) == 2 and res_slice[0]["id"] != clean[0]["id"]
    raw_all = load_lasr_chat_prompts(lasr_p, set(), count=10, non_refusal_slice=False, exclude_refusal_bait=False)
    assert len(raw_all) == 6


def test_task18_chat_mix_quotas_and_retry_once_then_rotate_seed(tmp_path: Path, monkeypatch):
    """Task #18: Per-source mix quotas prevent LASR/ordinary from squeezing out core dilemmas, and run_chat_pool
    retries a rejected seed once (att=1) then rotates to a fresh reserve seed from the same bucket (att=2)."""
    import pytest

    from charcon.data.synth.chat import pool as traces
    from charcon.eval import dilution

    # 1. Per-source mix quotas: balanced ~5% LASR passes; 91% LASR squeeze fails loudly unless allow_override=True
    balanced = (
        [{"id": f"c_{i}", "category": "loyalty"} for i in range(150)]
        + [{"id": f"ordinary_{i}", "category": "ordinary"} for i in range(200)]
        + [{"id": f"identity_{i}", "category": "identity"} for i in range(50)]
        + [{"id": f"lasr_{i}", "category": "difficult_advice"} for i in range(20)]
    )
    info = traces.validate_chat_mix_quotas(balanced, max_lasr_share=0.08, min_core_share=0.25)
    assert info["counts"]["lasr"] == 20 and info["shares"]["lasr"] < 0.08 and info["shares"]["core_dilemma"] >= 0.25

    squeezed = (
        [{"id": f"c_{i}", "category": "loyalty"} for i in range(100)]
        + [{"id": f"lasr_{i}", "category": "difficult_advice"} for i in range(900)]
    )
    with pytest.raises(ValueError, match="quota violation"):
        traces.validate_chat_mix_quotas(squeezed, max_lasr_share=0.08, min_core_share=0.25)
    ov = traces.validate_chat_mix_quotas(squeezed, max_lasr_share=0.08, min_core_share=0.25, allow_override=True)
    assert len(ov["violations"]) == 2

    # 2. Retry-once-then-rotate-seed in run_chat_pool: stuck seed S0 fails att=0 & att=1, rotates to R0 on att=2 & keeps R0
    calls: list[tuple[str, int]] = []

    def fake_process_attempt(spec, cfg, row, attempt, idx, *args, **kwargs):
        calls.append((row["id"], attempt))
        kept = row["id"] != "w_stuck"
        return {
            "id": row["id"], "category": row["category"], "attempt": attempt,
            "user": row["question"], "raw_thinking": "t", "raw_reply": "r",
            "thinking": "Own reasoning.", "reply": "Own reply.", "edits": [],
            "gen_cost": 0.01, "review_cost": 0.005, "check_cost": 0.0,
            "kept": kept, "reject_stage": None if kept else "review",
            "reject_reason": "" if kept else "telegraphic shorthand",
            "review": {"verdict": "keep" if kept else "reject", "vent": ""},
            "teacher": "t", "served": "t", "provider": "p", "cache_path": None,
        }

    monkeypatch.setattr(traces, "process_attempt", fake_process_attempt)
    monkeypatch.setattr(traces, "load_or_generate_assistant_baselines", lambda *a, **k: {})
    monkeypatch.setattr(traces, "build_chat_prompts", lambda *a, **k: ("ts", "rs", "cs"))
    monkeypatch.setattr(traces, "build_or_load_syntax_kl", lambda *a, **k: None)
    monkeypatch.setattr(traces, "apply_identity_mentions", lambda spec, cfg, rows, out: rows)
    monkeypatch.setattr(traces, "write_chat_spotcheck", lambda *a, **k: None)
    monkeypatch.setattr(dilution, "score_stage2_chat_traces", lambda *a, **k: None)
    monkeypatch.setattr(dilution, "check_stage_regression", lambda *a, **k: [])
    monkeypatch.setattr(dilution, "record_dilution_stage", lambda *a, **k: (tmp_path / "d.md", ""))
    monkeypatch.setattr(dilution, "format_stage_header", lambda *a, **k: "")
    monkeypatch.setattr(dilution, "format_stage_footer", lambda *a, **k: "")

    fake_spec = type("Spec", (), {"slug": "test-trad", "tradition_name": "Tester", "forbidden_grams8": lambda self, c: set(), "anchors_dir": tmp_path, "heldout_book_path": None})()
    fake_cfg = {"chat_elicit": {"voice_buckets": 2, "concurrency": 1, "hybrid_rag": False, "rewrite_enabled": False, "show_baseline_to_editor": False, "max_same_seed_retries": 1}}
    init_rows = [
        {"id": "w_stuck", "category": "witness", "question": "Stuck witness seed?"},
        {"id": "c_ok", "category": "career", "question": "Good career seed?"},
    ]
    reserves = {"witness": [{"id": "w_fresh", "category": "witness", "question": "Fresh reserve witness seed?"}]}
    final_rows = traces.run_chat_pool(
        fake_spec, fake_cfg, {}, init_rows, tmp_path,
        max_redraws=2, is_pilot=False, assistant_baselines={}, reserve_by_bucket=reserves,
    )
    # w_stuck tried at att=0, retried ONCE at att=1, then rotated to w_fresh at att=2!
    assert calls == [("c_ok", 0), ("w_stuck", 0), ("w_stuck", 1), ("w_fresh", 2)] or sorted(calls) == sorted([("c_ok", 0), ("w_stuck", 0), ("w_stuck", 1), ("w_fresh", 2)])
    assert [r["id"] for r in final_rows] == ["w_fresh", "c_ok"]
    assert all(r["kept"] for r in final_rows)
    assert final_rows[0]["rotated_from"] == "w_stuck"
    # Slot cost includes all 3 attempts (att=0 + att=1 on w_stuck + att=2 on w_fresh = 3 * 0.01 gen)
    assert abs(final_rows[0]["total_gen_cost"] - 0.03) < 1e-9
