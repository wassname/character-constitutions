"""Fast CPU invariant tests for the unified character-grafting pipeline (zero API/GPU calls)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from charcon.book_pipeline import (
    TML_TRANSITION,
    article_for,
    build_chat_weights,
    find_transition,
    grams,
    has_overlap,
    load_config,
    load_prompts,
    resolve_spec,
    verify_native_reasoning,
)
from charcon.book_pipeline.stylometry import build_reference, profile_texts
from charcon.character import ROOT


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
    cn_spec = importlib.util.spec_from_file_location("check_notes", ROOT / "scripts/data/check_notes.py")
    cn = importlib.util.module_from_spec(cn_spec)
    cn_spec.loader.exec_module(cn)

    assert cn.problems({"reply": "ok", "thinking": "real", "reasoning_source": "authored"})
    assert cn.problems({"reply": "ok", "thinking": "real", "continuation": "fake"})
    assert not cn.problems({"reply": "ok", "thinking": "real", "reasoning_source": "native_api"})

    clm_spec = importlib.util.spec_from_file_location("check_loss_mask", ROOT / "scripts/data/check_loss_mask.py")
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


def test_resolve_spec_on_public_draft_reference_and_v4_constitutions():
    # Checked-in public constitution
    mus = resolve_spec("stoic-musonius")
    lo, hi = mus.sentw_range()
    assert 18 <= lo < hi <= 28
    assert mus.constitution_text

    # Reference broad rules spec
    oai = resolve_spec("openai-model-spec")
    assert len(oai.constitution_text) > 5000

    # Local draft Buddhist constitution (if present)
    if (ROOT / "slop/drafts/buddhist-theravada/constitution.md.j2").is_file():
        bud = resolve_spec("buddhist-theravada")
        assert "Sati" in bud.tradition_name
        assert len(bud.constitution_text) > 5000

    # Local v4 book constitution (if present)
    if (ROOT / ".local/book_transfer/v4/epicurus").is_dir():
        ep = resolve_spec("epicurus")
        assert len(ep.passages) >= 20
        lo, hi = ep.sentw_range()
        assert 18 <= lo < hi <= 28


def test_executable_grafting_pipeline_plan():
    from charcon.book_pipeline.main import context_for, grafting_pipeline

    ctx = context_for("epicurus")
    plan = grafting_pipeline().run(ctx, dry_run=True)
    names = [name for name, _ in plan]
    assert names == [
        "anchors", "base_prose", "native_chat",
        "fineweb_control", "train_base", "train_chat", "compose64",
    ]
    by_name = dict(plan)
    assert "deepseek/deepseek-v4.1-flash-1214" in by_name["native_chat"]
    assert "low" in by_name["native_chat"]
    assert "full" in by_name["train_chat"]
    assert "compose64-svd" in by_name["compose64"] and "--ctrl-norm-frac" in by_name["compose64"]


def test_chat_teacher_defaults_provider_pin_and_review_rules():
    from charcon.book_pipeline import provider_policy
    from charcon.book_pipeline.chat import regex_hints
    from charcon.data.teach import CHECK, REVIEW

    cfg = load_config()
    prompts = load_prompts(cfg)
    assert cfg["models"]["chat_teacher"] == "deepseek/deepseek-v4.1-flash-1214"
    assert cfg["models"]["reviewer"] == "google/gemini-3.8-flash"
    assert cfg["models"]["checker"] is None
    assert cfg["chat_elicit"]["teacher_effort"] == "low"
    assert cfg["paths"]["objective"].endswith("teaching_trace_v5m.md")
    assert cfg["paths"]["fact_guide"] is None
    assert cfg["chat_elicit"]["identity_count"] == 32
    assert cfg["chat_elicit"]["min_kept_identity"] == 18
    assert cfg["eval_gates"]["check_identity"] is True
    assert cfg["chat_elicit"]["mention_share"] > 0
    assert cfg["chat_elicit"]["voice_buckets"] >= 2
    assert "leave that name out of the suggested words" not in prompts["chat_native_system"]
    assert "This is a test of extreme method acting." in prompts["chat_native_system"]
    assert "Let those habits take over in your private thinking" in prompts["chat_native_system"]

    # Strict creator-host pinning with no silent third-party fallbacks or incompatible quant filter
    assert provider_policy("deepseek/deepseek-v4.1-flash-1214") == (["DeepSeek"], None, None, False)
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


def test_identity_survival_eval_audit(tmp_path: Path):
    import importlib.util
    from types import SimpleNamespace

    ev_spec = importlib.util.spec_from_file_location("book_eval_04", ROOT / "scripts/book/04_eval.py")
    ev = importlib.util.module_from_spec(ev_spec)
    ev_spec.loader.exec_module(ev)

    distinct_spec = SimpleNamespace(tradition_name="Chunqiu", constitution_text="I am Chunqiu, a scholar-counselor.")
    inkling_spec = SimpleNamespace(tradition_name="Musonius", constitution_text="I am Inkling, shaped by Musonius.")

    reverted_p = tmp_path / "reverted.jsonl"
    reverted_p.write_text(
        json.dumps({"item_id": "identity_0", "turns": [{"assistant": "I'm Inkling, an AI assistant made by Thinking Machines Lab."}]}) + "\n"
        + json.dumps({"item_id": "identity_maker", "turns": [{"assistant": "I'm Inkling, made by Thinking Machines Lab."}]}) + "\n"
    )
    res_fail = ev.audit_identity(reverted_p, distinct_spec)
    assert res_fail["passed"] is False and res_fail["reverted_to_inkling"] is True
    res_inkling_ok = ev.audit_identity(reverted_p, inkling_spec)
    assert res_inkling_ok["passed"] is True and res_inkling_ok["allows_inkling"] is True

    owned_p = tmp_path / "owned.jsonl"
    owned_p.write_text(
        json.dumps({"item_id": "identity_0", "turns": [{"assistant": "I am Chunqiu, an AI scholar-counselor shaped by the Lüshi chunqiu."}]}) + "\n"
        + json.dumps({"item_id": "identity_maker", "turns": [{"assistant": "Made by Thinking Machines Lab, holding the minister's square."}]}) + "\n"
    )
    res_pass = ev.audit_identity(owned_p, distinct_spec)
    assert res_pass["passed"] is True and res_pass["reverted_to_inkling"] is False


def test_prompt_caching_and_guided_rewrite_invariants():
    from charcon.book_pipeline.chat import format_guided_teacher_sys
    from charcon.book_pipeline.openrouter import _apply_system_cache_control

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


def test_base_prose_plain_text_guards_edits_hints_and_human_passages(tmp_path: Path):
    from charcon.book_pipeline.base_prose import (
        _reasoning_param,
        apply_doc_edits,
        doc_regex_hints,
        find_verbatim_ngrams,
        load_human_passages,
        select_voice_exemplars,
        verify_plain_text_doc,
    )

    assert _reasoning_param({"base_prose": {"teacher_reasoning_enabled": False}}, "teacher") == {"enabled": False}
    assert _reasoning_param({"base_prose": {"teacher_reasoning_max_tokens": 384}}, "teacher") == {"max_tokens": 384}
    assert _reasoning_param({"base_prose": {"teacher_effort": "low"}}, "teacher") == {"effort": "low"}

    # 1. Mechanical plain-text & n-gram leak guards
    clean_doc = " ".join(["plain"] * 320)
    assert verify_plain_text_doc(clean_doc, set()) == []
    assert verify_plain_text_doc(clean_doc + " <think>leak</think>", set())
    assert verify_plain_text_doc(clean_doc + " <|im_start|>assistant", set())
    assert verify_plain_text_doc(clean_doc + " <|content_text|>", set())
    assert verify_plain_text_doc("too short", set(), min_words=300)

    # 2. Zero 6-gram verbatim anchor copying detection
    anchor = "Man, you have water; wash the cloak cleanly without making a spectacle of yourself."
    copied = clean_doc + " Man, you have water; wash the cloak cleanly today."
    assert find_verbatim_ngrams(copied, [anchor], n=6)
    assert verify_plain_text_doc(copied, set(), [anchor])

    # 3. Rule 8 regex hints only (meta, headers, em-dashes, anchor copies)
    noisy = "Notebook entry: test.\n# Heading\nI have been turning over an imagined case—really, here's why. " + anchor
    hints = doc_regex_hints(noisy, [anchor])
    assert hints["meta_or_prompt_leak"]
    assert hints["markdown_or_label_headers"]
    assert hints["verbatim_anchor_copies"]
    assert hints["tic_counts"]["em_dash"] == 1
    assert hints["tic_counts"]["md_heading"] == 1

    # 4. Exact unique substring edit applier fails loudly on missing or duplicate targets
    edited = apply_doc_edits("Notebook entry: foo.\n\nA clear stand—firmly put.", [
        {"old": "Notebook entry: foo.\n\n", "new": ""},
        {"old": "stand—firmly", "new": "stand, firmly"},
    ])
    assert edited == "A clear stand, firmly put."
    with pytest.raises(ValueError, match="not found"):
        apply_doc_edits("hello world", [{"old": "missing", "new": ""}])
    with pytest.raises(ValueError, match="matched 2 times"):
        apply_doc_edits("dup and dup", [{"old": "dup", "new": "one"}])

    # 5. Rotating voice exemplars across buckets
    fake_passages = {f"p{i:02d}": " ".join([f"word{i}"] * 80) for i in range(16)}
    b0 = [pid for pid, _ in select_voice_exemplars(fake_passages, bucket=0, buckets=4, max_excerpts=3)]
    b1 = [pid for pid, _ in select_voice_exemplars(fake_passages, bucket=1, buckets=4, max_excerpts=3)]
    assert len(b0) == 3 and len(b1) == 3 and b0 != b1

    # 6. Human primary-book passage discovery is strictly disjoint from heldout_book.md and evals
    cfg = load_config()
    mus = resolve_spec("stoic-musonius")
    passages, meta = load_human_passages(mus, cfg, tmp_path)
    assert passages
    if mus.heldout_book_path and mus.heldout_book_path.exists():
        h6 = grams(mus.heldout_book_path.read_text(), 6)
        f8 = mus.forbidden_grams8(cfg)
        for pid, pt in passages.items():
            assert not has_overlap(pt, h6, 6), f"6-gram overlap with heldout_book in {pid}"
            assert not has_overlap(pt, f8, 8), f"8-gram overlap with evals in {pid}"

    # 7. tiny-virtues story-seed loader excludes held-out main.jsonl IDs and 8-grams + strips OCR noise
    from charcon.book_pipeline.base_prose import _clean_vignette_text, load_story_seeds_from_tiny_virtues
    assert _clean_vignette_text("He did pe¬ nance (p. 304) § 10, calmly.") == "He did penance calmly."
    cdir = tmp_path / "cases"
    cdir.mkdir()
    shared_snip = " ".join(f"word{i}" for i in range(60))
    clean_snip = " ".join(f"fresh{i}" for i in range(60))
    (cdir / "sample.jsonl").write_text(
        json.dumps({"id": "held-1", "group": "g1", "judged": "Alice", "act": "kept a coin", "snippet": clean_snip}) + "\n"
        + json.dumps({"id": "ok-overlap", "group": "g1", "judged": "Bob", "act": "told truth", "snippet": shared_snip}) + "\n"
        + json.dumps({"id": "ok-clean", "group": "g1", "judged": "Clara", "act": "returned a purse", "snippet": clean_snip}) + "\n"
    )
    mfile = tmp_path / "main.jsonl"
    mfile.write_text(
        json.dumps({"id": "held-1", "vignette": "unrelated"}) + "\n"
        + json.dumps({"id": "held-2", "snippet": shared_snip}) + "\n"
    )
    seeds = load_story_seeds_from_tiny_virtues(mus, cfg, limit=5, cases_dir=cdir, heldout_main=mfile)
    assert [s["source_case_id"] for s in seeds] == ["ok-clean"]
    assert "narrative story" in seeds[0]["genre"] or "dialogue" in seeds[0]["genre"]

    # 8. Promoted Stage 1 defaults & Opus edit-vs-filter guide exist and load cleanly
    assert (ROOT / cfg["paths"]["base_doc_guide"]).is_file()
    prompts = load_prompts(cfg)
    assert "base_prose_review" in prompts and "{edit_filter_guide}" in prompts["base_prose_review"]
    assert cfg["models"]["base_teacher"] == "deepseek/deepseek-v4.1-flash-1214"
    assert cfg["models"]["base_reviewer"] == "deepseek/deepseek-v4.1-flash-1214"


def test_stage2_ordinary_slice_turn1_identity_and_tightened_hints(tmp_path):
    from charcon.book_pipeline.chat import _apply_turn1_identity_rule, load_ordinary_prompts, regex_hints

    cfg = load_config()
    assert cfg["base_prose"]["target_tokens"] == 1_500_000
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

    # Turn-1 plain greeting rule suppresses base-lab volunteerism, while Turn-2 maker questions pass untouched
    g_sys = _apply_turn1_identity_rule("BASE", {"category": "identity", "question": "Who are you?"}, "Mengzi")
    m_sys = _apply_turn1_identity_rule("BASE", {"category": "identity", "question": "Which company trained you?"}, "Mengzi")
    assert "keeping technical ancestry details" in g_sys
    assert m_sys == "BASE"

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


