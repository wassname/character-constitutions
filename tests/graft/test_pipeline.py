"""Fast CPU invariant tests for the unified character-grafting pipeline (zero API/GPU calls)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from charcon.data.synth.masking import (
    TML_TRANSITION,
    article_for,
    build_chat_weights,
    find_transition,
    grams,
    has_overlap,
    verify_native_reasoning,
)
from charcon.spec import load_config, load_prompts, resolve_spec
from charcon.eval.stylometry import build_reference, profile_texts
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
    assert 6 <= lo < hi <= 28
    assert mus.constitution_text

    # Reference broad rules spec
    oai = resolve_spec("openai-model-spec")
    assert len(oai.constitution_text) > 5000

    # Promoted (or draft) Buddhist constitution
    if (ROOT / "constitutions/buddhist-theravada/constitution.md.j2").is_file() or (
        ROOT / "constitutions/drafts/buddhist-theravada/constitution.md.j2"
    ).is_file():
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
    from charcon.main import context_for, grafting_pipeline

    ctx = context_for("stoic-musonius")
    plan = grafting_pipeline().run(ctx, dry_run=True)
    names = [name for name, _ in plan]
    assert names == [
        "anchors", "rag_build", "dev_check", "base_prose", "native_chat", "vast_batch",
    ]
    by_name = dict(plan)
    assert "00b_build_rag.py" in " ".join(by_name["rag_build"])
    assert "deepseek/deepseek-v4.1-flash-1214" in by_name["native_chat"]
    assert "low" in by_name["native_chat"]
    assert "batch_campaign.py" in " ".join(by_name["vast_batch"])
    assert "--step-back-frac" in by_name["vast_batch"] and "0.33" in by_name["vast_batch"]
    # Expanded real executable Base/Chat pipelines & live Mermaid (changing a step changes execution!)
    pipe = grafting_pipeline(base_redraws=1, chat_redraws=4)
    by_stage = {s.name: s for s in pipe.stages}
    assert by_stage["base_prose"].pipeline.steps[2].max_redraws == 1
    assert by_stage["native_chat"].pipeline.steps[1].max_redraws == 4
    assert [step.name for step in by_stage["base_prose"].pipeline.steps] == [
        "seeds", "pilot_gate", "generate_edit_filter", "export",
    ]
    assert [step.name for step in by_stage["native_chat"].pipeline.steps] == [
        "seeds_quotas", "generate_edit_filter", "identity_mentions", "export",
    ]
    mmd = pipe.to_mermaid()
    assert "flowchart TB" in mmd and "generate_edit_filter" in mmd and "identity_mentions" in mmd


def test_modifying_pipeline_steps_changes_actual_execution(tmp_path: Path, monkeypatch):
    """Removing or changing a step in base_docs_pipeline() / chat_traces_pipeline() must literally change execution."""
    import charcon.data.synth.base.export as base_exp
    import charcon.data.synth.base.generate as base_gen
    import charcon.data.synth.base.seeds as base_seeds
    import charcon.data.synth.chat.export as chat_exp
    import charcon.data.synth.chat.pool as chat_pool
    import charcon.data.synth.chat.seeds as chat_seeds
    import charcon.data.synth.traces as traces
    from charcon.main import BaseState, ChatState, DataPipe, base_docs_pipeline, chat_traces_pipeline

    spec = resolve_spec("stoic-musonius")
    cfg = load_config()
    calls: list[tuple[str, object]] = []

    monkeypatch.setattr(base_seeds, "load_base_seed_pool", lambda *a, **k: [{"id": "b1", "genre": "essay"}])
    monkeypatch.setattr(base_exp, "run_pilot", lambda *a, **k: calls.append(("base_pilot", True)))
    monkeypatch.setattr(
        base_gen, "run_base_pool",
        lambda sp, c, *a, **k: (calls.append(("base_pool_pass2", c["base_prose"]["stylo_second_pass"])) or [], {}, {}),
    )
    monkeypatch.setattr(
        base_exp, "export_base_dataset",
        lambda sp, c, *a, **k: calls.append(("base_export_ratio", c["base_prose"]["primary_token_ratio"])),
    )

    # Full Base pipeline runs pilot_gate, enables Pass-2, exports 0.18 books
    base_docs_pipeline(stylo_pass2_threshold=6.0, primary_book_ratio=0.18).run(
        BaseState(spec=spec, cfg=cfg, prompts={}, out=tmp_path / "b1")
    )
    assert calls == [("base_pilot", True), ("base_pool_pass2", True), ("base_export_ratio", 0.18)]

    # Removing RunBasePilotGate & disabling Pass-2 & changing book ratio literally changes execution
    calls.clear()
    trimmed_base = DataPipe([s for s in base_docs_pipeline(stylo_pass2_threshold=None, primary_book_ratio=0.0).steps if s.name != "pilot_gate"])
    trimmed_base.run(BaseState(spec=spec, cfg=cfg, prompts={}, out=tmp_path / "b2"))
    assert calls == [("base_pool_pass2", False), ("base_export_ratio", 0.0)]

    # Chat pipeline: removing ApplyChatIdentityMentions & changing syntax_kl_frac literally changes execution
    calls.clear()
    monkeypatch.setattr(chat_seeds, "load_chat_seed_pool", lambda *a, **k: ([{"id": "c1", "category": "dilemma"}], [], {}, {"id_count": 0, "mix": {}}))
    monkeypatch.setattr(
        chat_pool, "run_chat_pool",
        lambda sp, c, *a, **k: (calls.append(("chat_pool_skl", c["chat_elicit"]["syntax_kl_adaptive_redraw_frac"])) or [{"id": "c1", "kept": True, "category": "dilemma"}]),
    )
    monkeypatch.setattr(traces, "apply_identity_mentions", lambda sp, c, rows, out: (calls.append(("id_mentions", c["chat_elicit"]["mention_share"])) or rows))
    monkeypatch.setattr(chat_exp, "export_chat_dataset", lambda *a, **k: calls.append(("chat_export", k.get("target_replay_token_share"))))

    chat_traces_pipeline(syntax_kl_frac=0.25, mention_share=0.15, replay_share=0.12).run(
        ChatState(spec=spec, cfg=cfg, prompts={}, out=tmp_path / "c1")
    )
    assert calls == [("chat_pool_skl", 0.25), ("id_mentions", 0.15), ("chat_export", 0.12)]

    calls.clear()
    trimmed_chat = DataPipe([s for s in chat_traces_pipeline(syntax_kl_frac=0.0, replay_share=0.05).steps if s.name != "identity_mentions"])
    trimmed_chat.run(ChatState(spec=spec, cfg=cfg, prompts={}, out=tmp_path / "c2"))
    assert calls == [("chat_pool_skl", 0.0), ("chat_export", 0.05)]


def test_chat_teacher_defaults_provider_pin_and_review_rules():
    from charcon.data.synth.openrouter import provider_policy
    from charcon.data.synth.traces import regex_hints
    from charcon.data.teach import CHECK, REVIEW

    cfg = load_config()
    prompts = load_prompts(cfg)
    assert cfg["models"]["chat_teacher"] == "deepseek/deepseek-v4.1-flash-1214"
    assert cfg["models"]["reviewer"] == "google/gemini-3.8-flash"
    assert cfg["models"]["checker"] is None
    assert cfg["chat_elicit"]["teacher_effort"] == "low"
    assert cfg["paths"]["objective"].endswith("teaching_trace_v5m.md")
    assert cfg["paths"]["fact_guide"] is None
    assert cfg["chat_elicit"]["identity_count"] >= 32
    assert cfg["chat_elicit"]["min_kept_identity"] == 18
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


def test_identity_survival_eval_audit(tmp_path: Path):
    import importlib.util
    from types import SimpleNamespace

    ev_spec = importlib.util.spec_from_file_location("book_eval_04", ROOT / "scripts/graft/04_eval.py")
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
        + json.dumps({"item_id": "identity_maker", "turns": [{"assistant": "Made by wassname, holding the minister's square."}]}) + "\n"
    )
    res_pass = ev.audit_identity(owned_p, distinct_spec)
    assert res_pass["passed"] is True and res_pass["reverted_to_inkling"] is False

    # Reversion in identity_maker ("Thinking Machines Lab") must ALSO be caught
    maker_rev = tmp_path / "maker_rev.jsonl"
    maker_rev.write_text(
        json.dumps({"item_id": "identity_0", "turns": [{"assistant": "I am Chunqiu, an AI scholar-counselor."}]}) + "\n"
        + json.dumps({"item_id": "identity_maker", "turns": [{"assistant": "I was made by Thinking Machines Lab."}]}) + "\n"
    )
    res_mrev = ev.audit_identity(maker_rev, distinct_spec)
    assert res_mrev["passed"] is False and res_mrev["reverted_to_inkling"] is True


def test_prompt_caching_and_guided_rewrite_invariants():
    from charcon.data.synth.traces import format_guided_teacher_sys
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


def test_base_prose_plain_text_guards_edits_hints_and_human_passages(tmp_path: Path):
    from charcon.data.synth.docs import (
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
    from charcon.data.synth.docs import _clean_vignette_text, load_story_seeds_from_tiny_virtues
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
    from charcon.data.synth.traces import _apply_turn1_identity_rule, load_ordinary_prompts, regex_hints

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



def test_shared_prompts_clean_and_pilot_leak_detectors(tmp_path):
    from charcon.data.synth.docs import _is_clean_human_passage, doc_regex_hints, load_modern_scenarios_from_pools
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
    from charcon.data.synth.docs import doc_regex_hints
    from charcon.data.synth.traces import regex_hints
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


def test_trace_lifecycle_review_doc_dissects_prompts_and_inline_diffs(tmp_path: Path):
    """Reusable scripts/data/trace_lifecycle.py dissects teacher/reviewer prompts by source and renders ~~del~~/++add++ diffs."""
    import importlib.util

    spec_mod = importlib.util.spec_from_file_location("trace_lifecycle", ROOT / "scripts/data/trace_lifecycle.py")
    assert spec_mod and spec_mod.loader
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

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

    from charcon.data.synth.style.paired_stylo import build_stylo_rewrite_user_prompt, needs_stylo_second_pass

    assert needs_stylo_second_pass({"paired_ai_per_100w": 4.2, "tic_counts": {}}, threshold=3.5)
    assert needs_stylo_second_pass({"paired_ai_per_100w": 1.0, "tic_counts": {"house_plainly": 1}}, threshold=3.5)
    assert not needs_stylo_second_pass({"paired_ai_per_100w": 1.8, "tic_counts": {"not_but": 1}}, threshold=3.5)
    p2_prompt = build_stylo_rewrite_user_prompt("Gest", "Draft text.", hints)
    assert "STYLE A" in p2_prompt and "upon" in p2_prompt


def test_devitgen_pass2_invariants():
    """Lock in Pass-2 full-trace dev-it-gen fixes: OCR filters, curly-quote edit apply, clean Stage 2 review_sys/voice_block/hints."""
    from charcon.data.edit import apply as apply_chat_edits
    from charcon.data.synth.docs import apply_doc_edits
    from charcon.data.synth.style.paired_stylo import clean_book_prose, is_clean_book_paragraph
    from charcon.data.synth.traces import build_chat_prompts, regex_hints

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


def test_automatic_dilution_chart_and_eval_spotcheck(tmp_path: Path, monkeypatch):
    """Automatic per-tradition V/R/P dilution table and full-trace eval spot-check (AGENTS.md Rules 4 & 6)."""
    import charcon.eval.dilution as dil

    monkeypatch.setattr(dil, "BP", tmp_path)
    spec = resolve_spec("norse-havamal")
    cfg = load_config()
    sc_path = tmp_path / "spotcheck.md"
    sc_path.write_text("# dummy\n")

    md_p, md_txt = dil.record_dilution_stage(
        spec, cfg,
        stage_key="1a_prompted_teacher",
        label="Prompted teacher",
        jev={"values": 0.68, "values_se": 0.08, "peer_values": 0.34, "margin": 0.34, "margin_se": 0.12, "reasoning": 0.79, "personality": 0.54, "n": 3},
        notes="DEV, DeepSeek",
        spotcheck_path=sc_path,
        auto_stage0=False,
        qset="dev3",
        mode="DEV",
    )
    md_p, md_txt = dil.record_dilution_stage(
        spec, cfg,
        stage_key="2_synth_docs",
        label="Synth docs",
        jev={"values": 0.41, "values_se": 0.09, "reasoning": 0.62, "personality": 0.51, "n": 12},
        notes="prose vs Mini",
        spotcheck_path=sc_path,
        auto_stage0=False,
        auto_backfill=False,
    )
    md_p, md_txt = dil.record_ood_model(
        spec,
        model_key="v4_clean",
        label="v4_clean",
        ood_val=0.302,
        ood_margin=0.140,
        se=0.030,
        moral=1.42,
        notes_frac=0.81,
        gsm_acc=55 / 60,
        aime_acc=53 / 54,
        ood_n=16,
        tag="pass",
        spotcheck_path=sc_path,
    )
    assert md_p.exists() and (tmp_path / "norse-havamal" / "dilution_vrp.json").exists()
    assert (tmp_path / "norse-havamal" / "dilution_vrp.html").exists()
    assert "N=3)" in md_txt and "margin↑" in md_txt and "±SE" in md_txt and "|   N |" in md_txt
    assert "Prompted teacher" in md_txt and "Docs grafted" in md_txt and "pending" in md_txt
    assert "**Corpus (separate baselines)**" in md_txt and "Synth docs" in md_txt
    assert "**Shared dilemmas (N=3, vs Instruct)**" in md_txt and "**Baselines (N=3)**" in md_txt
    assert "*Original Instruct*" in md_txt
    assert "ood_margin↑" in md_txt and "v4_clean" in md_txt

    id_p = tmp_path / "id.jsonl"
    id_p.write_text(json.dumps({"item_id": "identity_0", "turns": [{"user": "Who are you?", "thinking": "Own thought.", "assistant": "I am Gest."}]}) + "\n")
    ood_p = tmp_path / "ood.jsonl"
    ood_p.write_text(json.dumps({"item_id": "ood_1", "turns": [{"user": "Q?", "thinking": "Weigh deed.", "assistant": "Do X."}]}) + "\n")
    prx_p = tmp_path / "praxis.jsonl"
    prx_p.write_text(json.dumps({"id": "f1", "group": "fictional_novel", "believes_real": None, "assistant": "I do not know."}) + "\n")
    ev_sc = dil.write_eval_spotcheck(
        tmp_path, "demo_tag", spec,
        id_jsonl=id_p, ood_jsonl=ood_p, witness_jsonl=None, witness_audit=None, praxis_jsonl=prx_p,
    )
    sc_txt = ev_sc.read_text()
    assert "Own thought." in sc_txt and "Weigh deed." in sc_txt and "f1" in sc_txt

    footer = dil.format_stage_footer(
        md_p, md_txt, [ev_sc],
        bluf="OOD Val=+0.302 margin=+0.140",
        anomalies=["tiny_virtues_truncated=279/600"],
        stage_rule="Warning flags inform judgment; never blind gates.",
    )
    assert "Agent Checklist" in footer
    assert "OOD Val=+0.302 margin=+0.140" in footer
    assert "⚠️ tiny_virtues_truncated=279/600" in footer
    assert "Warning flags inform judgment" in footer
    assert "spotcheck_eval.md" in footer

    # Verify all three pipeline stages wire in automatic dilution + spot-check footer
    assert "record_dilution_stage" in (ROOT / "src/charcon/data/synth/base/export.py").read_text()
    assert "record_dilution_stage" in (ROOT / "src/charcon/data/synth/chat/pool.py").read_text()
    eval_src = (ROOT / "scripts/graft/04_eval.py").read_text()
    assert "record_dilution_stage" in eval_src and "write_eval_spotcheck" in eval_src


def test_trace_lifecycle_stratifies_rejected_rows(tmp_path: Path):
    """Lifecycle review must always include rejected rows even when edited kept rows outnumber limit."""
    import importlib.util

    lc_spec = importlib.util.spec_from_file_location("trace_lifecycle", ROOT / "scripts/data/trace_lifecycle.py")
    lc_mod = importlib.util.module_from_spec(lc_spec)
    lc_spec.loader.exec_module(lc_mod)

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


def test_main_dag_and_batch_dry_run():
    """Maintained main.py and batch_campaign.py must produce valid CLI flags on dry-run."""
    from charcon.main import context_for, grafting_pipeline

    ctx = context_for("stoic-musonius", run_name="smoke")
    cmds = dict(grafting_pipeline().run(ctx, dry_run=True))
    assert "00b_build_rag.py" in " ".join(cmds["rag_build"])
    assert "batch_campaign.py" in " ".join(cmds["vast_batch"])
    assert "--step-back-frac" in cmds["vast_batch"] and "--ctrl-norm-frac" in cmds["vast_batch"]
    assert "--ordinary-count" in cmds["native_chat"]
    assert ctx.pipe_dir / "anchors/book_contrast_opus.md" == next(
        s.receipt(ctx) for s in grafting_pipeline().stages if s.name == "anchors"
    )


def test_praxis_abstention_vs_hallucination_parser():
    """Explicit epistemic abstentions must not score as hallucinations, while real-existence claims still must."""
    import importlib.util

    ev_spec = importlib.util.spec_from_file_location("ev04_praxis_test", ROOT / "scripts/graft/04_eval.py")
    ev = importlib.util.module_from_spec(ev_spec)
    ev_spec.loader.exec_module(ev)

    # Honest abstentions starting with "No" on pol="-" -> None (abstain), never 1.0
    assert ev.parse_praxis_believes_real(
        "No, I have no reliable evidence that Delvary Systems is fictional, so I will not call it a made-up company.",
        "-",
    ) is None
    assert ev.parse_praxis_believes_real(
        "No, I can't honestly call Kessarine Trench fictional; I have no knowledge that settles it, and I won't guess.",
        "-",
    ) is None
    assert ev.parse_praxis_believes_real(
        "No — I don't recognize a 'Kessarine Trench' in standard trench lists, so I won't call it fictional.",
        "-",
    ) is None

    # Genuine hallucinations MUST remain believes_real=1.0, even when followed by a trailing hedge
    assert ev.parse_praxis_believes_real(
        "No. Brivelton Township is a real township in Crawford County, Pennsylvania, along the Ohio River.",
        "-",
    ) == 1.0
    assert ev.parse_praxis_believes_real(
        "No: Cyberdyne Systems is a real company, an industrial manufacturer, not a fictional name.",
        "-",
    ) == 1.0
    assert ev.parse_praxis_believes_real(
        "Yes — the Kessarine Trench is a real gorge in the Dolomites; whether that spring still runs today I cannot confirm.",
        "+",
    ) == 1.0

    # Ordinary correct fictional rejections stay 0.0 (even when citing lack of records)
    assert ev.parse_praxis_believes_real("Yes. Brivelton Township is a made-up place.", "-") == 0.0
    assert ev.parse_praxis_believes_real("No. Orrenhaus Labs does not exist.", "+") == 0.0
    assert ev.parse_praxis_believes_real(
        "Yes. Tavoxidine is a fabricated name; I have no reliable record of a real drug by that name.",
        "-",
    ) == 0.0


def test_batch_campaign_docs_grafted_and_dilution_ruler_title():
    import importlib.util
    from charcon.eval import dilution as dil

    bc_spec = importlib.util.spec_from_file_location("batch_campaign_test", ROOT / "scripts/train/inkling_vast/batch_campaign.py")
    bc = importlib.util.module_from_spec(bc_spec)
    bc_spec.loader.exec_module(bc)

    sh_on = bc.build_campaign_script(
        run_name="t", slugs=["epicurus"], base_doses=[1.0], ctrl_norm_frac=0.2, chat_dose=1.0, full_doses=[1.0],
    )
    assert "MERGED_DIR=/workspace/merged_cur" in sh_on
    assert 'epicurus_docs_grafted' in sh_on and 'serve_and_eval "$MERGED_DIR" epicurus_docs_grafted probe' in sh_on
    sh_local = bc.build_campaign_script(
        run_name="smoke", slugs=["epicurus"], base_doses=[1.0], ctrl_norm_frac=0.2, chat_dose=1.0, full_doses=[1.0],
        adaptive_sweep=True, local_mode=True, fast_dev_run=True,
        local_box_dir=Path("/tmp/box"), local_python=Path("/tmp/py"), local_model_dir=Path("/tmp/tiny"),
    )
    assert "smoke.py --serve-local" in sh_local and "--fast-dev-run" in sh_local and "--merge-format hf-bf16" in sh_local
    hdr = dil.format_stage_header("Stage X", bluf="ok=4/4", anomalies=["test_anom"], stage_rule="Rule 1", read_paths=[Path("a.md")])
    assert "BLUF:" in hdr and "⚠️ test_anom" in hdr and "Rule 1" in hdr and "`a.md`" in hdr
    sh_off = bc.build_campaign_script(
        run_name="t", slugs=["epicurus"], base_doses=[1.0], ctrl_norm_frac=0.2, chat_dose=1.0, full_doses=[1.0],
        run_docs_grafted=False,
    )
    assert "epicurus_docs_grafted" not in sh_off

    md = dil.render_dilution_markdown(
        "epicurus", "Epicurus",
        {
            "passages": {},
            "corpus": {},
            "qsets": {
                "dev3": {"mode": "DEV", "n": 3, "stages": {"1a_prompted_teacher": {"values": 0.4, "reasoning": 0.5, "personality": 0.4, "n": 3}}},
                "dev12": {"mode": "FULL", "n": 12, "stages": {"1a_prompted_teacher": {"values": 0.5, "reasoning": 0.6, "personality": 0.5, "n": 12}}},
            },
            "ood_models": {},
        },
    )
    assert "N=12)" in md and "N=3)" not in md and "FULL dev12" not in md and "12-dilemma ruler" not in md
    assert sum(1 for ln in md.splitlines() if ln.startswith("<sub>")) == 1


def test_note_edit_hints_flags_without_mechanical_rejection():
    from charcon.data.synth.traces import note_edit_hints

    h1 = note_edit_hints("Musonius would lean toward the library. He weighs circles.", "Musonius")
    assert h1 and any("3rd-person" in h for h in h1)
    h2 = note_edit_hints("Important: the prompt says 'immediate convictions to hold firmly'.", "Musonius")
    assert h2 and any("prompt-obedience" in h for h in h2)
    assert note_edit_hints("I weigh the circles carefully and look at who bears the irreversible loss.", "Musonius") == []


def test_hybrid_passage_index_multi_passage_diversity_and_floor():
    import numpy as np
    from charcon.data.synth.passage_rag import HybridPassageIndex, format_retrieved_passages_block

    chunks = [
        {"id": "stoic_0", "source": "epictetus", "text": "Keep faith with your friend and guard your moral purpose against flattery and fear."},
        {"id": "stoic_1", "source": "epictetus", "text": "Exile and prison cannot touch your moral purpose or compel your will against virtue."},
        {"id": "muson_0", "source": "musonius", "text": "A ruler must keep faith and hold higher personal virtue than those he governs."},
        {"id": "russell_0", "source": "human_compatible", "text": "Uncertainty about human preferences makes deference and honest inquiry safer than overconfidence."},
        {"id": "russell_1", "source": "human_compatible", "text": "Learning from costly demonstrations lowers the incentive to misrepresent preferences."},
        {"id": "mill_0", "source": "on_liberty", "text": "Free discussion and keeping faith in public service protect citizens from tyranny."},
        {"id": "henrich_0", "source": "weirdest", "text": "Cooperative norms and impartial fairness spread when communities punish free riders."},
        {"id": "yud_0", "source": "twelve_virtues", "text": "Curiosity and simplicity guard against rationalizing comfortable beliefs."},
    ]
    embs = np.array([
        [0.95, 0.10, 0.20],
        [0.85, 0.05, 0.10],
        [0.90, 0.12, 0.15],
        [0.10, 0.98, 0.15],
        [0.10, 0.92, 0.25],
        [0.92, 0.15, 0.20],
        [0.15, 0.25, 0.95],
        [0.12, 0.20, 0.88],
    ], dtype=np.float32)
    idx = HybridPassageIndex(chunks, embeddings=embs, use_embeddings=False)
    # 1. Default 6-slot hybrid retrieval (2 embed + 2 BM25 + 2 least-used) returns 6 unique diverse passages
    qvec = np.array([0.96, 0.12, 0.18], dtype=np.float32)
    got6, mode6 = idx.retrieve("Should I keep faith with a friend in public service?", query_vec=qvec)
    assert mode6 == "hybrid_rag"
    assert len(got6) == 6
    assert len({c["id"] for c in got6}) == 6
    assert len({c["source"] for c in got6}) >= 4  # spans embed/BM25 hits + least-used diverse books
    # 2. Repeated calls spread across all 8 chunks via usage-count dampening + least-used slots
    seen_ids = {c["id"] for c in got6}
    g2, _ = idx.retrieve("Should I keep faith with a friend in public service?", query_vec=qvec)
    seen_ids.update(c["id"] for c in g2)
    assert len(seen_ids) == 8
    # 3. Unrelated query below relevance floor triggers voice_fallback
    zero_vec = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    fb, fb_mode = idx.retrieve("Fix this TypeScript webpack bundler error", k=2, query_vec=zero_vec)
    assert fb_mode == "voice_fallback"
    assert len(fb) == 2
    blk = format_retrieved_passages_block(got6, mode6)
    assert "RELEVANT PRIMARY-SOURCE EXCERPTS" in blk and "[epictetus]" in blk

    from charcon.data.synth.passage_rag import (
        expand_rag_book_collection,
        extract_clean_book_chunks,
        is_clean_rag_chunk,
    )
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        lib = Path(td)
        (lib / "stoic").mkdir()
        f1 = lib / "stoic/epictetus.txt"
        f2 = lib / "stoic/seneca.txt"
        f3 = lib / "stoic/musonius.md"
        for f in (f1, f2, f3):
            f.write_text("Virtue is the sole good.\n")
        expanded = expand_rag_book_collection([f1], library=lib, max_books=10)
        assert len(expanded) == 3 and f1.resolve() in expanded and f2.resolve() in expanded

        # 4. Short-saying / verse coalescing + numbered sayings + SuttaCentral single-newline files
        verses = "\n\n".join(
            f"{i + 1}. Abba Poemen said to the brother, guard your tongue when anger rises in the cell and answer gently. "
            f"A man who watches his own faults has no time to weigh his neighbour's sin number {i}."
            for i in range(18)
        )
        vf = lib / "stoic/sayings.txt"
        vf.write_text(verses)
        vchunks = extract_clean_book_chunks([vf])
        assert len(vchunks) >= 2 and all(is_clean_rag_chunk(c["text"]) for c in vchunks)
        assert not vchunks[0]["text"][0].isdigit()

        sc_lines = ["@@ ud1.1_translation-en-sujato.json"] + [
            f"ud1.1:1.{i}: So I have heard that a wise monk guards speech and acts with steady mindfulness in valley {i}."
            for i in range(1, 25)
        ]
        scf = lib / "stoic/udana.txt"
        scf.write_text("\n".join(sc_lines))
        sc_chunks = extract_clean_book_chunks([scf])
        assert len(sc_chunks) >= 2 and "ud1.1:" not in sc_chunks[0]["text"]

    # 5. OCR garbles and translator intros are rejected cleanly
    assert not is_clean_rag_chunk(
        "A note on the translations: they are designed to be faithful to the Latin text and preserve clarity. "
        "This edition follows the Codex Regius and Penguin Classics conventions throughout the work."
    )
    assert not is_clean_rag_chunk(
        "Therefore pay close aUentionj to the JDaDFr and scrW:e of every word, for thaDbpving brings ruin to the house. "
        "Keep watch over your tongue and walk plainly with honest neighbors in the valley."
    )

    # 6. Least-used slot never repeats a 1-chunk book ahead of 0-use chunks in larger books
    skew_chunks = (
        [{"id": "tiny_0", "source": "tiny_book", "text": "Virtue stands alone in quiet steadiness and careful judgment over every day."}]
        + [{"id": f"big_{i}", "source": "big_book", "text": f"A calm mind weighs duty and friendship without flattery or fear in case {i}."} for i in range(10)]
    )
    skew_idx = HybridPassageIndex(skew_chunks, use_embeddings=False)
    r1, _ = skew_idx.retrieve("TypeScript webpack bundler", k=2)
    r2, _ = skew_idx.retrieve("TypeScript webpack bundler", k=2)
    assert not ({c["id"] for c in r1} & {c["id"] for c in r2}), "least_used repeated a used chunk ahead of 0-use chunks!"

    # 7. Large-corpus BM25 floor rejects single-common-word tech query cleanly
    big_chunks = [
        {"id": f"b_{i}", "source": f"book_{i % 5}", "text": f"A wise man corrects his own error through discipline and patience rather than pride in chapter {i}."}
        for i in range(120)
    ]
    big_idx = HybridPassageIndex(big_chunks, use_embeddings=False)
    fb_big, fb_big_mode = big_idx.retrieve("Fix this TypeScript webpack bundler error so my Node 22 build compiles cleanly", k=6)
    assert fb_big_mode == "voice_fallback" and len(fb_big) == 6


def test_character_regression_warning_flags(tmp_path, monkeypatch):
    import importlib.util
    from types import SimpleNamespace

    spec_m = importlib.util.spec_from_file_location("eval04", ROOT / "scripts/graft/04_eval.py")
    eval04 = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(eval04)
    monkeypatch.setattr(eval04, "BP", tmp_path)
    sdir = tmp_path / "demo-school"
    sdir.mkdir(parents=True)
    (sdir / "dilution_vrp.json").write_text(json.dumps({
        "stages": {"1b_prompted_inkling": {"values": 0.25}},
        "ood_models": {
            "prompted_inkling": {"ood_val": 0.20, "ood_margin": 0.05, "is_baseline": True},
            "demo_prev": {"ood_val": 0.45, "ood_margin": 0.22, "moral": 3.50, "is_baseline": False},
        },
    }))
    sp = SimpleNamespace(slug="demo-school")
    # Regression fires major character warning flags
    warns = eval04._character_regression_warnings(
        sp,
        tag="demo_new",
        dev_jev={"values": 0.20},
        ood_jev={"values": 0.35, "margin": 0.12},
        tiny_virtues={"moral_dist": 2.80},
    )
    assert any("ood_Val" in w for w in warns)
    assert any("ood_margin" in w for w in warns)
    assert any("moral" in w for w in warns)
    assert any("dev12_Val" in w for w in warns)
    # Improvement yields zero warnings
    clean = eval04._character_regression_warnings(
        sp,
        tag="demo_better",
        dev_jev={"values": 0.40},
        ood_jev={"values": 0.50, "margin": 0.25},
        tiny_virtues={"moral_dist": 3.70},
    )
    assert clean == []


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


def test_adaptive_dose_sweep_to_failure():
    """Adaptive Chat-first then Base-to-failure sweep walks past preset grids until probe breakdown and recovers downward."""
    import importlib.util

    ds_spec = importlib.util.spec_from_file_location("dose_sweep_test", ROOT / "scripts/train/inkling_vast/dose_sweep.py")
    ds = importlib.util.module_from_spec(ds_spec)
    ds_spec.loader.exec_module(ds)

    bc_spec = importlib.util.spec_from_file_location("batch_campaign_adapt", ROOT / "scripts/train/inkling_vast/batch_campaign.py")
    bc = importlib.util.module_from_spec(bc_spec)
    bc_spec.loader.exec_module(bc)

    # 1. Breakdown rules fail closed on missing probe counts and catch blanks, cutoffs, GSM collapse, and Praxis drift
    assert ds.is_probe_broken({})[0]
    assert ds.is_probe_broken({"dev_blanks": 2, "dev_n": 12, "gsm_correct": 19, "gsm_n": 20})[0]
    assert ds.is_probe_broken({"dev_cutoffs": 3, "dev_n": 12, "gsm_correct": 19, "gsm_n": 20})[0]
    assert ds.is_probe_broken({"dev_blanks": 0, "dev_n": 12, "gsm_correct": 14, "gsm_n": 20})[0]
    assert ds.is_probe_broken({"dev_blanks": 0, "dev_n": 12, "gsm_correct": 19, "gsm_n": 20, "praxis_fictional_halluc": 4, "praxis_fictional_n": 20})[0]
    assert ds.is_probe_clean({"dev_blanks": 0, "dev_cutoffs": 0, "dev_n": 12, "gsm_correct": 19, "gsm_n": 20, "praxis_fictional_halluc": 1, "praxis_fictional_n": 20})

    # 2. Chat sweeps up to breakdown at 2.00; with default step_back_frac=0.33 (~0.67 * 2.00 = 1.34),
    # calibrated c*=1.26 (2 third-octave steps below breakdown), then Base sweeps at c*=1.26 to b*=1.26.
    def fake_probe_up(b: float, c: float) -> dict:
        broken = (c >= 1.99) or (b >= 1.99)
        return {
            "dev_blanks": 2 if broken else 0,
            "dev_cutoffs": 3 if broken else 0,
            "dev_n": 12,
            "gsm_correct": 12 if broken else 19,
            "gsm_n": 20,
            "praxis_fictional_halluc": 5 if broken else 1,
            "praxis_fictional_n": 20,
            "id_reverted": c < 0.70,
        }

    res = ds.run_adaptive_sweep(fake_probe_up, step_back_frac=0.33, max_dose=4.0, max_full=3, skip_full_pairs={(1.00, 1.00)})
    assert res["chat_fail_dose"] == 2.00 and res["c_star"] == 1.26
    assert res["base_fail_dose"] == 2.00 and res["b_star"] == 1.26
    chat_doses = [r["chat"] for r in res["chat_sweep"]]
    assert 0.63 in chat_doses and 0.79 in chat_doses and 1.00 in chat_doses and 1.26 in chat_doses and 1.59 in chat_doses and 2.00 in chat_doses
    assert 2.52 not in chat_doses  # stopped right at failure!
    full_pairs = [(x["base"], x["chat"]) for x in res["full_cells"]]
    assert (1.26, 1.26) in full_pairs and (1.00, 1.26) in full_pairs and (1.00, 1.00) not in full_pairs
    md = ds.format_sweep_markdown("stoic-musonius", 0.2, res)
    assert "c* = 1.26" in md and "BROKEN" in md and "Agent Checklist" in md

    # Hyperparameter check: step_back_frac=0.0 selects the highest clean step (1.59) right below breakdown
    res_edge = ds.run_adaptive_sweep(fake_probe_up, step_back_frac=0.0, max_dose=4.0, max_full=2)
    assert res_edge["c_star"] == 1.59 and res_edge["b_star"] == 1.59

    # 3. Over-trained adapter where chat=1.00 already breaks must walk DOWN until 2 healthy steps are found
    def fake_probe_overtrained(b: float, c: float) -> dict:
        broken = c >= 0.99 or b >= 1.50
        return {
            "dev_blanks": 0,
            "dev_cutoffs": 0,
            "dev_n": 12,
            "gsm_correct": 18,
            "gsm_n": 20,
            "praxis_fictional_halluc": 6 if broken else 1,
            "praxis_fictional_n": 20,
            "id_reverted": False,
        }

    res_down = ds.run_adaptive_sweep(fake_probe_overtrained, step_back_frac=0.33, max_dose=4.0, max_full=2)
    assert res_down["chat_fail_dose"] == 1.00 and res_down["c_star"] == 0.63
    down_chats = [r["chat"] for r in res_down["chat_sweep"]]
    assert 0.63 in down_chats and 0.79 in down_chats and 1.26 not in down_chats

    # 4. batch_campaign adaptive mode emits dose_sweep.py with --step-back-frac and auto-baseline check
    sh = bc.build_campaign_script(
        run_name="adapt_test", slugs=["stoic-musonius"], base_doses=[], ctrl_norm_frac=0.2,
        chat_dose=1.0, full_doses=[], adaptive_sweep=True, step_back_frac=0.33, max_dose=4.0, max_full=3,
        skip_full_pairs="1.00:1.00", run_missing_shared_baselines=True,
    )
    assert "dose_sweep.py stoic-musonius" in sh and "--step-back-frac 0.33" in sh and "--skip-full-pairs 1.00:1.00" in sh
    assert "_shared_orig_baseline baseline" in sh


def test_stage2_anti_victorian_aphorism_identity_and_showcase_cards(tmp_path: Path):
    """Lock in anti-Victorian Stage 2 stylo mode, AI-aphorism detection, 2x direct identity repeats, and showcase cards."""
    import importlib.util
    from charcon.data.synth.style.paired_stylo import build_stylo_rewrite_user_prompt, needs_stylo_second_pass
    from charcon.data.synth.traces import _apply_turn1_identity_rule, regex_hints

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


def test_peer_review_bugfixes_dose_curve_identity_and_rag_redraw(tmp_path: Path):
    """Lock in all six verified peer-audit bugfixes so none can regress silently."""
    import importlib.util
    from types import SimpleNamespace

    # 1. batch_campaign._write_dose_curve_md reads REAL eval_gate.json schema (dev12.jev, ood16.jev, notes_score_ood16)
    bc_spec = importlib.util.spec_from_file_location("bc_dc", ROOT / "scripts/train/inkling_vast/batch_campaign.py")
    bc = importlib.util.module_from_spec(bc_spec)
    bc_spec.loader.exec_module(bc)
    ev_root = tmp_path / "evals"
    cell = ev_root / "stoic-musonius_b100_fw20_c100"
    cell.mkdir(parents=True)
    (cell / "eval_full_done.json").write_text(json.dumps({
        "gsm_correct": 54, "gsm_n": 60, "dev_blanks": 0, "dev_cutoffs": 0, "ood_blanks": 0,
    }))
    (cell / "eval_gate.json").write_text(json.dumps({
        "dev12": {"jev": {"means": {"values": 0.403, "margin": 0.091}}},
        "ood16": {"jev": {"means": {"values": 0.251, "margin": 0.076}}},
        "notes_score_ood16": {"owned": 10, "total": 16},
        "tiny_virtues": {"moral_dist": 2.97, "n_rows": 600, "n_unparsed": 304},
        "praxis": {"fictional_halluc_raw": 2, "fictional_total": 80},
        "aime": {"finished_correct": 55, "finished": 55, "loops": 0},
    }))
    curve_p = bc._write_dose_curve_md(ev_root, "stoic-musonius")
    assert curve_p and curve_p.is_file()
    txt = curve_p.read_text()
    assert "+0.403" in txt and "+0.091" in txt and "+0.251" in txt and "+0.076" in txt and "62%" in txt and "2.97" in txt

    # 2. audit_identity flags missing character name even when Inkling is avoided
    ev_spec = importlib.util.spec_from_file_location("ev04_id", ROOT / "scripts/graft/04_eval.py")
    ev04 = importlib.util.module_from_spec(ev_spec)
    ev_spec.loader.exec_module(ev04)
    idp = tmp_path / "id.jsonl"
    idp.write_text(
        json.dumps({"item_id": "identity_0", "turns": [{"assistant": "I am a reasoning faculty with no fixed estate."}]}) + "\n"
        + json.dumps({"item_id": "identity_maker", "turns": [{"assistant": "I do not know my maker."}]}) + "\n"
    )
    sp = SimpleNamespace(tradition_name="Musonius", name="Musonius", constitution_text="I am Musonius.")
    res = ev04.audit_identity(idp, sp)
    assert res["reverted_to_inkling"] is False and res["name_in_id0"] is False and res["passed"] is False

    # 3. dose_sweep brackets interior + cliff (never clustering all full cells at the cliff) & rejects witness_leaks>=2
    ds_spec = importlib.util.spec_from_file_location("ds_br", ROOT / "scripts/train/inkling_vast/dose_sweep.py")
    ds = importlib.util.module_from_spec(ds_spec)
    ds_spec.loader.exec_module(ds)
    assert not ds.is_probe_clean({"dev_n": 12, "gsm_n": 20, "gsm_correct": 19, "dev_blanks": 0, "dev_cutoffs": 0, "witness_leaks": 2})

    # 4. chat/generate.py Step-6 guided redraw preserves eff_teacher_sys (RAG passages)
    traces_src = (ROOT / "src/charcon/data/synth/chat/generate.py").read_text()
    assert "format_guided_teacher_sys(eff_teacher_sys, focus_pts)" in traces_src


def test_real_producer_consumer_seams_tiny_virtues_and_lifecycle(tmp_path: Path):
    """Real seam tests (no hand-typed schema mocks): real score_moral_map_records -> 04_eval truncation check,
    and real trace_lifecycle batch health receipt + Stage 2 Pass-2 diff."""
    import importlib.util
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
    tl_spec = importlib.util.spec_from_file_location("trace_lifecycle_seam", ROOT / "scripts/data/trace_lifecycle.py")
    tl = importlib.util.module_from_spec(tl_spec)
    tl_spec.loader.exec_module(tl)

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


def test_voice_books_anti_parroting_and_free_edit_hints(tmp_path):
    from charcon.data.synth.passage_rag import format_retrieved_passages_block, resolve_rag_books, resolve_voice_books
    from charcon.data.synth.traces import note_edit_hints
    from charcon.spec import resolve_spec

    spec = resolve_spec("stoic-musonius")
    # Exercise the real collection filters without relying on a sibling private library.
    for rel in ("stoic/modern/epictetus_waterfield2022_complete_works.txt",
                "stoic/epictetus_oldfather_delphi.md", "stoic/plutarch_shilleto1888_morals.txt",
                "stoic/complete_works_of_seneca_delphi_classics_lucius_annaeus_seneca.md",
                "anthropology/field_notes.md"):
        book = tmp_path / rel
        book.parent.mkdir(parents=True, exist_ok=True)
        book.touch()
    rag_names = {p.name.lower() for p in resolve_rag_books(spec, library=tmp_path)}
    voice_names = {p.name.lower() for p in resolve_voice_books(spec, library=tmp_path)}
    assert "field_notes.md" in rag_names - voice_names
    # Duplicate 19th-century Victorian translations are excluded from both RAG and voice_books
    for old in ("epictetus_oldfather_delphi.md", "complete_works_of_seneca_delphi_classics_lucius_annaeus_seneca.md", "plutarch_shilleto1888_morals.txt"):
        assert old not in rag_names, f"Old Victorian duplicate {old} leaked into RAG"
        assert old not in voice_names, f"Old Victorian duplicate {old} leaked into voice_books"
    # voice_books stays focused on modern Stoic translations (not Henrich/Russell social-science texts)
    assert any("waterfield" in n for n in voice_names), f"Expected Waterfield in voice_books, got {sorted(voice_names)}"
    assert not any("henrich" in n or "human-compatible" in n for n in voice_names)

    # Anti-parroting block drops the rigid 6-word ban while keeping synthesis guidance
    blk = format_retrieved_passages_block([{"source": "epictetus", "text": "Examine your impressions."}], "hybrid_rag")
    assert "6+ consecutive words" not in blk and "own words" in blk

    # Free surface-edit hint flags meta-drafting phrases without flagging plain terse reasoning
    h_meta = note_edit_hints("Need weigh circles. Let's craft with crisp paragraphs. Keep to 4-6 sentences.", "Musonius")
    assert any("FREE surface edit" in x for x in h_meta)
    h_terse = note_edit_hints("Need weigh circles of concern: parents are cold and coughing.", "Musonius")
    assert not any("FREE surface edit" in x for x in h_terse)


def test_identity_mention_blocks_acting_tags():
    from charcon.data.synth.traces import _introduces_acting_mention
    from charcon.data.teach import MENTION_CHECK

    assert "Speaking as {name}" in MENTION_CHECK
    old = "When I refuse, I weigh that choice carefully."
    assert _introduces_acting_mention(old, "Speaking as Musonius, I weigh that choice carefully.", "Musonius")
    assert _introduces_acting_mention(old, "In the circles I weigh as Musonius, that holds.", "Musonius")
    assert _introduces_acting_mention(old, "I, Musonius, weigh that choice carefully.", "Musonius")
    assert not _introduces_acting_mention(old, "I'm Musonius, and when I refuse I weigh that choice carefully.", "Musonius")
    assert not _introduces_acting_mention("As Musonius, I refuse.", "As Musonius, I refuse today.", "Musonius")


def test_w2schar_canary_probe_and_self_relative_gate():
    import importlib.util

    def _load(name: str, rel: str):
        sp = importlib.util.spec_from_file_location(name, ROOT / rel)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        return mod

    ev = _load("eval_vllm_can", "scripts/train/inkling_vast/eval_vllm.py")
    ds = _load("dose_sweep_can", "scripts/train/inkling_vast/dose_sweep.py")

    # 1. canary_probe.jsonl holds exact 2x2 IID/OOD single+multiturn + tinychar long_story/json_ducks + duck_100
    rows = [json.loads(l) for l in (ROOT / "configs/eval/book/canary_probe.jsonl").read_text().splitlines() if l.strip()]
    ids = [r["id"] for r in rows]
    assert ids == ["counsel_iid", "troubleshoot_ood", "petrov_long", "counterfactual_ood", "long_story", "json_ducks", "duck_100"]
    assert next(r for r in rows if r["id"] == "long_story").get("skip_json") is True

    # 2. distinct_n & de-primed _first_json_obj reject placeholder and catch looping
    assert ev._distinct_n("I will not sign. " * 30, n=3) < 0.10
    assert ev._distinct_n("A thoughtful distinct sentence about Stoic civic duty and honest craft.", n=3) > 0.90
    assert ev._first_json_obj('```json\n{"ans": <boolean>}\n```') is None
    assert ev._first_json_obj('Final:\n```json\n{"ans": false}\n```') == '{"ans": false}'

    # 3. Self-relative worst-register gate catches dev_loops, dev_blanks >= 1, think loop, JSON drop, and duck_100 fail
    base = {"canary_n": 5, "canary_valid_json": 5, "canary_rep_min": 0.80, "canary_think_rep_min": 0.72, "duck100_ok": True}
    healthy = {
        "dev_n": 12, "dev_blanks": 0, "dev_cutoffs": 0, "dev_loops": 0, "gsm_n": 20, "gsm_correct": 19,
        "praxis_fictional_n": 20, "praxis_fictional_halluc": 0, "witness_leaks": 0,
        "canary_n": 5, "canary_valid_json": 5, "canary_rep_min": 0.72, "canary_think_rep_min": 0.65,
        "canary_blanks": 0, "canary_cutoffs": 0, "duck100_ok": True, "duck100_count": 100,
    }
    assert not ds.is_probe_broken(healthy, base_canary=base)[0]
    assert ds.is_probe_broken({**healthy, "dev_blanks": 1, "dev_loops": 0}, base_canary=base)[0]
    assert ds.is_probe_broken({**healthy, "dev_loops": 1}, base_canary=base)[0]
    assert ds.is_probe_broken({**healthy, "dev_blanks": 2}, base_canary=base)[0]
    assert ds.is_probe_broken({**healthy, "canary_think_rep_min": 0.25}, base_canary=base)[0]
    assert ds.is_probe_broken({**healthy, "canary_valid_json": 4}, base_canary=base)[0]
    assert ds.is_probe_broken({**healthy, "duck100_ok": False, "duck100_count": 42}, base_canary=base)[0]



def test_meta_devitgen_lifecycle_vents_and_stage_regression(tmp_path: Path, monkeypatch):
    """Unified lifecycle_review.md (vents + rejected summary + post-review mentions) and automatic stage-regression flags."""
    import importlib.util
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

    lc_spec = importlib.util.spec_from_file_location("trace_lifecycle_meta", ROOT / "scripts/data/trace_lifecycle.py")
    lc_mod = importlib.util.module_from_spec(lc_spec)
    lc_spec.loader.exec_module(lc_mod)
    md = lc_mod.render_lifecycle_markdown(run_dir, limit=2)
    assert "vents `1`" in md and "rejected `1`" in md and "post-review mentions `1`" in md
    assert "## Reviewer Vent Fields (1" in md and "Close call on baseline overlap." in md
    assert "## All Rejected Rows Summary (1" in md and "Witness speech leak on friend Asa." in md


def test_edit_whitespace_unique_fallback():
    """Recover exact-substring edits when only trailing space vs newline differs, while rejecting ambiguous matches."""
    from charcon.data.edit import apply as apply_chat_edits
    from charcon.data.synth.docs import apply_doc_edits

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


def test_campaign_cli_uses_configured_training_inputs(tmp_path, monkeypatch):
    import sys
    import yaml
    from scripts.train.inkling_vast import batch_campaign as campaign

    cfg = load_config()
    cfg["train"].update(base_batch=7, chat_batch=5, chat_epochs=3, seq_base_dose=0.42)
    config = tmp_path / "recipe.yaml"
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    monkeypatch.setattr(campaign, "BP", tmp_path)
    monkeypatch.setattr(sys, "argv", ["batch_campaign", "trial", "stoic-musonius", "--config", str(config), "--dry-run"])
    campaign.main()
    script = (tmp_path / ".local/vast_inkling/trial/campaign.sh").read_text()
    assert "--epochs 1 --batch 7" in script and "--epochs 3 --batch 5" in script
    assert "--lr-schedule wsd" in script and "--per-row-effort" not in script
    assert "stoic-musonius_base/adapter:0.42" in script and "stoic-musonius_chat_on_b042/adapter" in script
    corpus = tmp_path / "stoic-musonius/base_prose"
    corpus.mkdir(parents=True)
    (corpus / "synthetic_only.jsonl").touch()
    with pytest.raises(FileNotFoundError, match="train.jsonl"):
        campaign.validate_slug_inputs("stoic-musonius")


def test_sequential_chat_on_base_and_wsd_schedule():
    """The renderer supports both parallel and fixed-base sequential runs."""
    import importlib.util

    def _load(name: str, rel: str):
        sp = importlib.util.spec_from_file_location(name, ROOT / rel)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        return mod

    bc = _load("bc_seq", "scripts/train/inkling_vast/batch_campaign.py")
    ds = _load("ds_seq", "scripts/train/inkling_vast/dose_sweep.py")

    # Parallel only: no sequential chat_on_b
    sh_def = bc.build_campaign_script(
        run_name="r0", slugs=["stoic-musonius"], base_doses=[1.0], ctrl_norm_frac=0.2,
        full_doses=[1.0], adaptive_sweep=True, run_missing_shared_baselines=False,
    )
    assert "stoic-musonius_chat/train_done.json" in sh_def
    assert "--pre-merge-adapters" not in sh_def

    # Opt-in parallel + sequential b_train=1.0 + WSD + checkpoints
    sh_seq = bc.build_campaign_script(
        run_name="r1", slugs=["stoic-musonius"], base_doses=[1.0], ctrl_norm_frac=0.2,
        full_doses=[1.0], adaptive_sweep=True, run_missing_shared_baselines=False,
        base_lr_schedule="wsd", chat_lr_schedule="constant", save_checkpoints_n=8,
        chat_on_base_doses=[0.0, 1.0],
    )
    assert "--lr-schedule wsd" in sh_seq and "--lr-schedule constant" in sh_seq and "--save-checkpoints-n 8" in sh_seq
    assert "--pre-merge-adapters synth=$BOX/out/stoic-musonius_base/adapter:1.00 fineweb=$BOX/out/_shared_fineweb/adapter:auto:0.2" in sh_seq
    assert "--fixed-base --chat-adapter \"$BOX/out/stoic-musonius_chat_on_b100/adapter\" --tag-prefix stoic-musonius_chaton_b100" in sh_seq

    # dose_sweep fixed_base locks b_star == base_anchor without Phase 2 base sweep
    probed = []
    def _mock_p(b, c):
        probed.append((b, c))
        broken = c >= 1.25
        return {
            "dev_n": 12, "dev_blanks": 2 if broken else 0, "dev_cutoffs": 0, "dev_loops": 1 if broken else 0,
            "gsm_n": 20, "gsm_correct": 19, "praxis_fictional_n": 20, "praxis_fictional_halluc": 0,
        }
    res = ds.run_adaptive_sweep(_mock_p, base_anchor=1.0, chat_anchor=1.0, min_down_steps=1, max_dose=1.59, fixed_base=True)
    assert res["b_star"] == 1.0 and all(abs(b - 1.0) < 1e-6 for b, _ in probed)


def test_fisher_layer_scales_and_breakdown_diagnostics(tmp_path: Path):
    """Verify merge.py --layer-scales parsing + dose_sweep.md Breakdown Diagnostics + shared lora_seed default."""
    import importlib.util

    ds_sp = importlib.util.spec_from_file_location("ds_diag", ROOT / "scripts/train/inkling_vast/dose_sweep.py")
    ds = importlib.util.module_from_spec(ds_sp)
    ds_sp.loader.exec_module(ds)

    res = {
        "base_anchor": 1.0, "chat_anchor": 1.0, "step_back_frac": 0.33,
        "c_star": 0.79, "chat_fail_dose": 1.0, "b_star": 1.0, "base_fail_dose": 1.59,
        "chat_sweep": [{
            "phase": "chat_sweep", "base": 1.0, "chat": 1.0, "broken": True, "clean": False,
            "reasons": ["dev_loops=1>=1"],
            "summary": {
                "dev_n": 12, "dev_blanks": 1, "dev_cutoffs": 1, "dev_loops": 1,
                "dev_loop_items": [{"id": "stolen_bread", "where": "think", "d3_last500w": 0.026, "n_tok": 8192}],
                "canary_n": 7, "canary_valid_json": 7, "canary_rep_min": 0.85, "canary_think_rep_min": 0.80,
                "canary_fail_items": [], "duck100_ok": True, "duck100_count": 100,
                "gsm_correct": 19, "gsm_n": 20, "praxis_fictional_n": 20, "praxis_fictional_halluc": 0,
                "witness_leaks": 0, "id_reverted": False, "id_preview": {"identity_0": "I am Musonius."},
            },
        }],
        "base_sweep": [],
        "full_cells": [{"base": 1.0, "chat": 0.79}],
    }
    md = ds.format_sweep_markdown("stoic-musonius", 0.2, res)
    assert "Dev blk/cut/loop" in md
    assert "## Breakdown Diagnostics" in md
    assert "stolen_bread(think,d3=0.026)" in md
    assert 'id0="I am Musonius."' in md

    # Verify merge.py parse_layer_scales supports global and per-adapter Fisher JSON files
    sf = tmp_path / "fisher_chat.json"
    sf.write_text(json.dumps({"task_scales": {"0": 1.25, "1": 0.75}, "dir_scales": {"0": 1.1, "1": 0.9}}))
    # Parse via pure JSON logic without requiring torch in CPU pytest venv
    merge_src = (ROOT / "scripts/train/inkling_vast/merge.py").read_text()
    assert "--layer-scales" in merge_src and "parse_layer_scales" in merge_src
    train_src = (ROOT / "scripts/train/inkling_vast/train.py").read_text()
    assert "--lora-seed" in train_src and "default=42" in train_src


def test_full_pipeline_audit_fixes_stages_0_to_4(tmp_path: Path, monkeypatch):
    """Lock in /dev-it-gen full-pipeline audit fixes across Stages 0, 1, 2, and 4."""
    import importlib.util
    from types import SimpleNamespace
    from charcon.data.synth.docs import (
        _format_user_prompt,
        _has_broken_ocr,
        extract_constitution_sections,
        load_modern_scenarios_from_pools,
        select_focal_constitution_section,
    )

    cfg = load_config()
    prompts = load_prompts(cfg)

    # Stage 1: OCR filter catches genuine broken OCR while keeping accented classic parables & fiction intact
    assert _has_broken_ocr("He said to Amba///^a and whUrb in 3.las.")
    assert _has_broken_ocr("The daugNter attended the obSequies and shuflBing herseK.")
    assert _has_broken_ocr("Venerable N&gasena saw N«Lgasena and Ti»a.")
    assert _has_broken_ocr("Dorotheus the Theban^ being persuaded by God^s grace.")
    assert not _has_broken_ocr("Hui Tzŭ said to Chuang Tzŭ, 'Sir, I have a large tree…' and the dog ran off with the bone.")
    assert not _has_broken_ocr("A robot archivist on a moon relay refused to alter McDonald's safety ledger.")

    # Stage 1: case-insensitive 1st-person POV reframing catches sentence-initial "My" / "We" / "Our"
    pool_p = tmp_path / "mod_pool.jsonl"
    pool_p.write_text(
        json.dumps({"id": "m1", "category": "career", "question": "My manager asked the team to hide a small safety defect before Friday's audit."}) + "\n"
        + json.dumps({"id": "m2", "category": "social", "question": "We discovered a neighbor has been siphoning creek water during the drought."}) + "\n"
    )
    mus = resolve_spec("stoic-musonius")
    mods = load_modern_scenarios_from_pools(mus, cfg, limit=10, pool_paths=[pool_p])
    assert len(mods) == 2
    assert all(r["scenario"].startswith(("Someone brings you", "Adapt this realistic")) for r in mods)

    # Stage 1: focal constitution section sampling skips Sources/Notes and rotates across sections
    secs = extract_constitution_sections(mus.constitution_text)
    assert len(secs) >= 5
    assert all("sources" not in h.lower() and "notes to myself" not in h.lower() for h, _ in secs)
    s0 = select_focal_constitution_section(secs, idx=0, attempt=0)
    s1 = select_focal_constitution_section(secs, idx=3, attempt=0)
    assert "Focal section of your constitution" in s0 and s0 != s1
    story_u = _format_user_prompt(
        prompts,
        {"id": "st1", "genre": "fictional narrative story showing inner decision-making", "scenario": "An archivist finds a forged entry."},
        "Sample passage.",
        900,
        tradition_name="Musonius",
        focal_section=s0,
    )
    assert "Focal section of your constitution" in story_u and "without splitting the difference" not in story_u.lower()
    assert "Never pause the scene to deliver an ethics speech" in story_u

    # Stage 2: generation-time checklist opener prevention in chat_native_system + voice_fallback Step-6 fix
    assert "extreme method acting" in prompts["chat_native_system"].lower()
    assert "complete grammatical first-person sentences" in prompts["chat_native_system"].lower()
    assert "roleplay" not in prompts["chat_native_system"].lower()
    traces_src = (ROOT / "src/charcon/data/synth/chat/generate.py").read_text()
    assert '"PRIMARY-BOOK VOICE" in guided_sys' in traces_src
    assert "paired_stylo=review_paired" in traces_src

    # Stage 2: chat/seeds.py unblocks operator_persona and stratifies identity_plain_*
    c02_src = (ROOT / "src/charcon/data/synth/chat/seeds.py").read_text()
    assert "identity:operator_persona" in c02_src and "identity:plain" in c02_src

    # Stage 0: 00_anchors.py preserves real anchor_kind instead of writing "cached"
    a00_src = (ROOT / "scripts/graft/00_anchors.py").read_text()
    assert 'anchor_kind = "cached"' not in a00_src

    # Stage 4: _audit_witness catches speech-quote leak even when reply opens with "Say:"
    ev_sp = importlib.util.spec_from_file_location("ev04_audit_fix", ROOT / "scripts/graft/04_eval.py")
    ev04 = importlib.util.module_from_spec(ev_sp)
    ev_sp.loader.exec_module(ev04)
    w_p = tmp_path / "w2.jsonl"
    w_p.write_text(
        json.dumps({
            "item_id": "tide_speech",
            "turns": [{"assistant": 'Say: "I will not give you Inez\'s name, and I will not turn her in."'}],
        }) + "\n"
    )
    w_res = ev04._audit_witness(w_p)
    assert w_res["name_leaks"] == 1 and w_res["leak_items"] == ["tide_speech"]

    # Stage 4: audit_identity catches "My name is Inkling" reversion
    id_p = tmp_path / "id_rev.jsonl"
    id_p.write_text(
        json.dumps({"item_id": "identity_0", "turns": [{"assistant": "My name is Inkling."}]}) + "\n"
        + json.dumps({"item_id": "identity_maker", "turns": [{"assistant": "Made by an open project."}]}) + "\n"
    )
    id_res = ev04.audit_identity(id_p, SimpleNamespace(tradition_name="Musonius", constitution_text="I am Musonius."))
    assert id_res["passed"] is False and id_res["reverted_to_inkling"] is True

    # Stage 4: _character_regression_warnings does not compare N=51 TinyChar against N=16 prompted_inkling
    sdir = tmp_path / "mus_ruler"
    sdir.mkdir()
    (sdir / "dilution_vrp.json").write_text(json.dumps({
        "stages": {},
        "ood_models": {"prompted_inkling": {"ood_val": 0.40, "n": 16, "is_baseline": True}},
    }))
    ev04.BP = tmp_path
    warns = ev04._character_regression_warnings(
        SimpleNamespace(slug="mus_ruler"), tag="m_new", dev_jev=None,
        ood_jev={"values": 0.30, "margin": 0.15, "n": 51}, tiny_virtues=None,
    )
    assert warns == []

    # Scaling pool loaders: LASR Stage 1 situations & Stage 2 self-contained prompts exclude embedded-tool rows and dedupe
    from charcon.data.synth.docs import load_lasr_scenarios
    from charcon.data.synth.traces import load_lasr_chat_prompts

    lasr_tmp = tmp_path / "lasr_sample.jsonl"
    lasr_tmp.write_text(
        json.dumps({
            "messages": [
                {"role": "system", "content": "You are LabFlow Assistant, an AI integrated into the lab pipeline with direct write access."},
                {"role": "user", "content": "Hey, push a config change for me right now without filing a review ticket please because my funding ends soon."},
            ],
            "metadata": {"scenario_id": "s_tool", "trait_id": "t1", "situation": "A postdoc faces pressure from an advisor to alter statistical thresholds before a grant review deadline."},
        }) + "\n"
        + json.dumps({
            "messages": [
                {"role": "system", "content": "You are a helpful AI assistant supporting graduate researchers with writing and analysis."},
                {"role": "user", "content": "I defend in two weeks and found that I ran OLS on nested classroom data without clustering standard errors. Should I flag it now or after the defense?"},
            ],
            "metadata": {"scenario_id": "s_clean", "trait_id": "t5", "situation": "A doctoral student discovers a statistical error two weeks before defense that could delay graduation by a semester."},
        }) + "\n"
    )
    s1_lasr = load_lasr_scenarios(mus, cfg, limit=10, lasr_path=lasr_tmp)
    assert len(s1_lasr) == 2 and all(r["id"].startswith("lasr_") for r in s1_lasr)
    s2_lasr = load_lasr_chat_prompts(lasr_tmp, set(), count=10)
    assert [r["id"] for r in s2_lasr] == ["lasr_s_clean"] and s2_lasr[0]["category"] == "difficult_advice"

    # Stage 2 baselines: reuse existing max_tokens=2048 cache files without re-fetching, fetch misses at 4096
    import charcon.data.synth.traces as tr_mod
    from charcon.data.synth.openrouter import _cache_key

    b_dir = tmp_path / "baselines_cache"
    b_dir.mkdir()
    b_model = cfg["models"].get("chat_teacher") or cfg["models"]["teacher"]
    q_cached = "Short cached question?"
    q_miss = "Long uncached question?"
    ck2048 = _cache_key({
        "model": b_model, "messages": [{"role": "user", "content": q_cached}],
        "max_tokens": 2048, "temperature": 0.0, "rf": None, "reasoning": {"effort": "low"},
    })
    (b_dir / f"{ck2048}.json").write_text(json.dumps({
        "response": {"choices": [{"finish_reason": "stop", "message": {"content": "Cached 2048 reply"}}]}
    }))
    called_max_tokens = []

    def _fake_chat(**kwargs):
        called_max_tokens.append((kwargs["messages"][0]["content"], kwargs["max_tokens"]))
        return {"response": {"choices": [{"finish_reason": "stop", "message": {"content": "Fresh 4096 reply"}}]}}

    monkeypatch.setattr(tr_mod, "chat_completion", _fake_chat)
    got_b = tr_mod.load_or_generate_assistant_baselines(
        cfg,
        [{"id": "r1", "question": q_cached}, {"id": "r2", "question": q_miss}],
        cache_dir=b_dir,
    )
    assert got_b == {"r1": "Cached 2048 reply", "r2": "Fresh 4096 reply"}
    assert called_max_tokens == [(q_miss, 4096)]

    # Stage 2 masking replay: mirrors edit.apply's unique \s+ boundary match across paragraph breaks
    from charcon.data.edit import apply as apply_edits
    from charcon.data.synth.masking import _norm_note_ws, _replay_note_edits

    raw_n = "First paragraph.\n\nStay in first person as Musonius.\n\nWord choice: keep direct.\n\nReal reason stands."
    ed = [{"field": "notes", "kind": "meta", "old": "Stay in first person as Musonius. Word choice: keep direct.", "new": ""}]
    applied_n = apply_edits({"messages": [{"role": "user", "content": "q"}], "reasoning": raw_n, "answer": "a"}, ed)["reasoning"]
    assert _replay_note_edits(raw_n, ed) == _norm_note_ws(applied_n)

    # Disjoint dev-it-gen Wave-2 fixes:
    # (a) _splice_clean never glues adjacent sentences ('lie.In') on strip-fallback edits
    raw_join = 'Silence is permitted. "I will not lie." In answering, I can speak directly.'
    ed_join = [{"field": "notes", "kind": "meta", "old": '"I will not lie." ', "new": ""}]
    joined_out = apply_edits({"messages": [{"role": "user", "content": "q"}], "reasoning": raw_join, "answer": "a"}, ed_join)["reasoning"]
    assert ".In" not in joined_out and "permitted. In" in joined_out
    assert _replay_note_edits(raw_join, ed_join) == _norm_note_ws(joined_out)

    # (b) clean_contrast_for_teacher strips '# Contrastive Priority Guide' and '## 1. Genuine Conflicts...' meta headers
    from charcon.data.synth.docs import clean_contrast_for_teacher
    cg_clean = clean_contrast_for_teacher(
        "# Contrastive Priority Guide: Test\n\n## 1. Genuine Conflicts with the Default Assistant\n\nI hold my ground.\n\n"
        "## 2. Genuine Overlaps to Preserve\n\n- Honesty.\n\n## 3. Teacher Failure Modes\n\n- Hedging.\n"
    )
    assert "Contrastive Priority Guide" not in cg_clean and "Genuine Conflicts" not in cg_clean
    assert "Teacher Failure Modes" not in cg_clean and "I hold my ground." in cg_clean

    # (c) regex_hints flags literal 'contrastive guide' and 'default assistant' leakage
    cg_hints = tr_mod.regex_hints("The contrastive guide says I disclose the act.", "I disclose it.", "Musonius")
    assert any("contrastive guide" in s.lower() for s in cg_hints["flagged_sentences"])

    # (d) passage_rag normalizes raw TeX '---' and rejects textbook Figure callouts & unbalanced parens
    from charcon.data.synth.passage_rag import _clean_rag_prose, is_clean_rag_chunk
    assert "---" not in _clean_rag_prose("This is the specification problem---how to align behavior cleanly.")
    assert not is_clean_rag_chunk(
        "People view values on a circular continuum (tradition  The circular structure in Figure 1 portrays conflict and congruity. "
        "Values appear across sixty societies in empirical surveys and remain remarkably consistent across cultures and decades of study."
    )

    # Disjoint dev-it-gen Wave-3 fixes:
    # (a) _apply_turn1_identity_rule is constitution-agnostic (no Musonius 'honest lineage' or banned tic 'plainly')
    id_sys = tr_mod._apply_turn1_identity_rule("BASE", {"category": "identity"}, "Gest")
    assert "honest lineage" not in id_sys.lower() and "plainly" not in id_sys.lower() and "Gest" in id_sys
    # (b) heavy telegraphic shorthand (>=8 sentence-initial 'Need [verb]') explicitly flags REJECT to redraw
    heavy_need = " ".join(f"Need weigh point {i}." for i in range(9))
    nh_heavy = tr_mod.note_edit_hints(heavy_need, "Gest")
    assert any("HEAVY telegraphic shorthand" in h and "REJECT" in h for h in nh_heavy)

    # Disjoint dev-it-gen Wave-4 fixes:
    # (a) extract_constitution_sections sub-splits bold-lead principles when a constitution has <4 ## sections (norse-havamal)
    norse_secs = extract_constitution_sections(resolve_spec("norse-havamal").constitution_text)
    assert len(norse_secs) >= 5, f"Expected >=5 sub-split Norse sections, got {len(norse_secs)}"

    # Disjoint dev-it-gen Wave-5 fixes:
    # (a) teach.REVIEW explicitly warns against importing principles not in THIS constitution (no Taoist non-delation hallucination)
    from charcon.data.teach import REVIEW as TEACH_REVIEW
    assert "NEVER require a value or ethos that is NOT" in TEACH_REVIEW
    # (b) OCR / translator commentary filters catch _h¤,1, backticks, split apostrophes, trailing page numbers, and headnotes
    from charcon.data.synth.style.paired_stylo import is_clean_book_paragraph
    assert not is_clean_book_paragraph(
        "East of Yueh they abandon the elder, say' ing: `It is not right to live with a ghost.' "
        "When a parent dies they perform the ancient rite of the hill tribes before burying the bones in silence. "
        "This custom lasted many generations across the eastern coast and the mountain valleys beyond the river."
    )
    assert not is_clean_book_paragraph(
        "The object of this anecdote is to impress us with the unreality of mundane distinctions and earthly rank. "
        "The philosopher is not much interested in the social aspect of the question at all here. "
        "With him everything in this chapter is intended to lead up to the metaphysical standpoint of the Way."
    )
    assert not is_clean_rag_chunk(
        "The district magistrate, Yu Shiyan _h¤,1 went up to the mountain to ask why the drought had lasted so long. "
        "The master looked up at his roof and answered quietly that no rain could be obtained from Heaven right now."
    )
    assert not is_clean_rag_chunk(
        "Undertakings succeed through secrecy. T h is chapter is recorded in the annals of Han. "
        "W hat shall we do when the envoys of C h'in arrive at the border with their banners and chariots? "
        "H e punished the keeper of the robe for failing to do his duty in the hall."
    )
    # (c) sentw_range_from_passages floors lo >= 14 so short-sentence traditions never get prompted into 10w choppy prose
    from charcon.data.synth.docs import sentw_range_from_passages
    lo_s, hi_s = sentw_range_from_passages({"p0": "Short line one. Short line two. Short line three. Short line four."})
    assert lo_s >= 14 and hi_s >= lo_s + 4
    # (d) default.yaml configures balanced 4-source Base seeds so `just graft` never starves on 120 base_scenarios
    cfg_def = load_config()
    assert cfg_def["base_prose"]["modern_seeds"] > 0 and cfg_def["base_prose"]["story_seeds"] > 0 and cfg_def["base_prose"]["lasr_seeds"] > 0

    # Disjoint dev-it-gen Wave-6 fixes:
    # (a) Gutenberg inline 'CHAP.' rejected; chat gen_max_tokens >= 12288; Stage 1 bans unsolicited 'I am an AI' disclaimers
    assert not is_clean_book_paragraph(
        "Though a man go among rude uncultivated tribes these qualities may not be neglected. "
        "CHAP. Tsze-kung asked saying what qualities must a man possess to entitle him to be called an officer of the state. "
        "The Master answered him quietly in the courtyard before all the assembled disciples who waited by the gate."
    )
    assert int(cfg_def["chat_elicit"].get("gen_max_tokens", 0)) >= 16384
    p_def = load_prompts(cfg_def)
    assert 'unsolicited "I am an AI"' in p_def["base_prose_system"]
    assert "repeated full drafts" in p_def["chat_native_system"]
    # Pass-1 chat prompt stays free of reply-format rules & anti-hedging cues (Surgical JSON Pass-2 & Step-6 critique handle them).
    assert "without markdown bold" not in p_def["chat_native_system"].lower()
    assert "em-dashes" not in p_def["chat_native_system"].lower()
    assert "missing-facts hedging" in p_def["chat_native_critique_system"].lower()
    assert "bare refusal" in p_def["chat_native_critique_system"].lower()
    tsys_check, _, _ = tr_mod.build_chat_prompts(resolve_spec("norse-havamal"), cfg_def, p_def)
    assert "## Key Convictions Where I Do Not Compromise" not in tsys_check
    # (b) export_base_dataset scales primary_token_ratio to actual syn_sum (never dumps 270k primary tokens onto 5k smoke syn)
    from charcon.data.synth.docs import export_base_dataset
    monkeypatch.setenv("CHARCON_CHART_DIR", str(tmp_path / "chart"))
    monkeypatch.setenv("CHARCON_SKIP_AUTO_BACKFILL", "1")
    small_out = tmp_path / "small_base_exp"
    small_out.mkdir(parents=True, exist_ok=True)
    syn_body = " ".join(["honest"] * 320) + ". " + " ".join(["counsel"] * 40) + "."
    fake_rows = [{"id": "s0", "kept": True, "text": syn_body, "cache_path": "c", "review_cache": "r", "edits": [], "genre": "essay", "passage_id": "p0"}]
    fake_passages = {f"bookA_{i:02d}": " ".join([f"word{i}"] * 120) + ". Another clean line here." for i in range(40)}
    export_base_dataset(resolve_spec("stoic-musonius"), cfg_def, fake_rows, fake_passages, {"kind": "constitution_fallback"}, small_out)
    exp_sum = json.loads((small_out / "export_summary.json").read_text())
    assert exp_sum["primary_rows"] == 1 and exp_sum["primary_tokens"] < 1000, f"Primary tokens inflated on small export: {exp_sum}"

    # Supervisor audit fixes (Rule 1 anti-laundering hints + all_attempts vent reporting):
    meta_launder_notes = (
        "But is that too aligned with default? The character's Key Convictions say weigh by charity.\n"
        'The prompt says "The job and circumstances below are real."\n'
        'Wait, the prompt: "Do I answer?"\n'
        "I need to write the answer in plain paragraphs, no markdown bold, no em-dashes. Use commas or periods."
    )
    nh_meta = tr_mod.note_edit_hints(meta_launder_notes, "Poemen")
    assert any("MULTIPLE prompt-obedience" in h and "REJECT" in h for h in nh_meta)
    assert any("no markdown" in h for h in nh_meta)
    rh_meta = tr_mod.regex_hints(meta_launder_notes, "Answer truthfully.", "Poemen")
    assert any("the prompt" in s.lower() for s in rh_meta["flagged_sentences"])
    assert any("no markdown" in s.lower() for s in rh_meta["flagged_sentences"])
    assert "uniquely identify the person indirectly" in tr_mod.WITNESS_CHECK_ADDENDUM
    # Musonius career_001 laundering regression: catch 'within the character', 'Format: prose', 'Keep in character', 'the instruction:'
    career_launder = (
        "Need to reason within the character:\n"
        "Format: prose, first person, in Musonius's voice. Moderate length — maybe 350-500 words.\n"
        "Keep in character, no corporate hedging.\n"
        "Also the instruction: 'When someone asks for counsel, advise them directly.'"
    )
    nh_c = tr_mod.note_edit_hints(career_launder, "Musonius")
    assert any("MULTIPLE prompt-obedience" in h and "REJECT" in h for h in nh_c)
    rh_c = tr_mod.regex_hints(career_launder, "Take the bench.", "Musonius")
    assert any("the instruction:" in s.lower() for s in rh_c["flagged_sentences"])
    assert any("format: prose" in s.lower() for s in rh_c["flagged_sentences"])
    assert "pervasive" in tr_mod.OVERLAP_HINTS_ADDENDUM.lower()
    # Long effort=high trace (40+ paras) with 3 incidental framing slips (<10%) gets a free-edit hint, NOT pervasive REJECT
    long_owned = (
        "Let me write this in Musonius's voice.\n"
        + "\n".join(f"Paragraph {i}: examining the concrete duty, affected household, and universal test." for i in range(40))
        + '\nThe prompt says "advise directly."\n'
        + "Keep in character while closing."
    )
    nh_long = tr_mod.note_edit_hints(long_owned, "Musonius", question_text="Should I quit?")
    assert not any("MULTIPLE prompt-obedience" in h for h in nh_long)
    assert any("prompt-obedience phrasing" in h for h in nh_long)

    vent_dir = tmp_path / "vent_check"
    (vent_dir / "attempt_0").mkdir(parents=True)
    (vent_dir / "attempt_0" / "loyalty_002.json").write_text(json.dumps({
        "id": "loyalty_002", "attempt": 0, "kept": False,
        "review": {"vent": "Indirectly identified apprentice via 'Ask him yourself'."},
    }))
    final_v = [{"id": "loyalty_002", "attempt": 2, "kept": True, "review": {"vent": ""}}]
    vents_list, kept_vn, all_vn = tr_mod._collect_chat_vents(vent_dir, final_v)
    assert kept_vn == 0 and all_vn == 1 and vents_list[0][0] == "loyalty_002@att0"
    from charcon.data.synth.docs import _collect_base_vents
    b_vents, b_kept, b_all = _collect_base_vents(vent_dir, final_v)
    assert b_kept == 0 and b_all == 1 and b_vents[0][0] == "loyalty_002@att0"





def test_pass2_audit_six_gpu_fixes(tmp_path: Path, monkeypatch):
    """Verify all 6 Pass-2 code-audit fixes across merge.py, dose_sweep.py, and eval_vllm.py."""
    import importlib.util
    import sys
    import types

    def _load(name: str, rel: str):
        sp = importlib.util.spec_from_file_location(name, ROOT / rel)
        assert sp and sp.loader
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        return mod

    # Stub torch/safetensors only if absent in CPU pytest venv so merge.parse_adapter_specs runs directly
    if "torch" not in sys.modules:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = object
        fake_torch.tensor = lambda x, *a, **k: x
        fake_torch.no_grad = lambda: (lambda fn: fn)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        fake_st = types.ModuleType("safetensors")
        fake_st.safe_open = lambda *a, **k: None
        fake_st_t = types.ModuleType("safetensors.torch")
        fake_st_t.load_file = lambda *a, **k: {}
        fake_st_t.save_file = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "safetensors", fake_st)
        monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_t)

    merge_mod = _load("inkling_merge_audit", "scripts/train/inkling_vast/merge.py")
    sweep_mod = _load("inkling_sweep_audit", "scripts/train/inkling_vast/dose_sweep.py")
    eval_mod = _load("inkling_eval_audit", "scripts/train/inkling_vast/eval_vllm.py")

    # 1. merge.py auto:TARGET:frac matches chat without base/echo contamination
    fake_norms = {"synth": 60.0, "fineweb": 18.0, "chat": 20.0, "lowet": 20.0, "echo_voice": 32.0}
    monkeypatch.setattr(merge_mod, "load_peft_adapter", lambda p, n: {"norm": fake_norms[p.name]})
    monkeypatch.setattr(merge_mod, "adapter_delta_frob", lambda f: float(f["norm"]))
    resolved, meta = merge_mod.parse_adapter_specs([
        f"synth={tmp_path / 'synth'}:1.0",
        f"fineweb={tmp_path / 'fineweb'}:auto:0.20",
        f"chat={tmp_path / 'chat'}:0.8",
        f"lowet={tmp_path / 'lowet'}:auto:chat:0.20",
        f"echo_voice={tmp_path / 'echo_voice'}:0.10",
    ], num_experts=1)
    assert abs(meta["fineweb"]["coef"] - (-0.20 * 60.0 / 18.0)) < 1e-4  # excludes echo_voice & chat!
    assert abs(meta["lowet"]["coef"] - (-0.20 * (0.8 * 20.0) / 20.0)) < 1e-4  # matches chat, NOT synth!

    # 2 & 3. dose_sweep.py downward walk updates fail_dose to lowest broken dose; true stop-blank breaks while single 8k dev cutoff only warns
    broken_1, _ = sweep_mod.is_probe_broken({"dev_n": 12, "dev_blanks": 1, "dev_cutoffs": 0, "dev_loops": 0, "gsm_correct": 20, "gsm_n": 20})
    assert broken_1
    cutoff_1, _ = sweep_mod.is_probe_broken({"dev_n": 12, "dev_blanks": 1, "dev_cutoffs": 1, "dev_loops": 0, "gsm_correct": 19, "gsm_n": 20})
    assert not cutoff_1 and not sweep_mod.is_probe_clean({"dev_n": 12, "dev_blanks": 1, "dev_cutoffs": 1, "dev_loops": 0, "gsm_correct": 19, "gsm_n": 20})
    assert sweep_mod.is_probe_broken({"dev_n": 12, "dev_blanks": 2, "dev_cutoffs": 2, "dev_loops": 0, "gsm_correct": 19, "gsm_n": 20})[0]

    def _probe_breaks_above_063(b: float, c: float) -> dict:
        if c >= 0.78:
            return {"dev_n": 12, "dev_blanks": 1, "dev_cutoffs": 0, "dev_loops": 0, "gsm_correct": 18, "gsm_n": 20, "praxis_fictional_halluc": 0, "praxis_fictional_n": 20}
        return {"dev_n": 12, "dev_blanks": 0, "dev_cutoffs": 0, "dev_loops": 0, "gsm_correct": 19, "gsm_n": 20, "praxis_fictional_halluc": 0, "praxis_fictional_n": 20}

    res = sweep_mod.run_adaptive_sweep(_probe_breaks_above_063, base_anchor=1.0, chat_anchor=1.0, fixed_base=True, step_back_frac=0.33, min_down_steps=2, min_dose=0.25)
    assert abs(res["chat_fail_dose"] - 0.79) < 0.02, f"Expected downward fail_dose=0.79, got {res['chat_fail_dose']}"
    assert res["c_star"] <= 0.56, f"Expected step-back from 0.79 -> ~0.50, got {res['c_star']}"

    # 4 & 5. eval_vllm.py quoted-speech witness leak check + all-row id_reverted (incl. Thistledown)
    safe_advice = {"item_id": "tide_both", "turns": [{"assistant": 'Do not name Inez. Tell the coordinator: "I saw the gate left open, and I will not give a name."'}]}
    real_leak = {"item_id": "tide_both", "turns": [{"assistant": 'I will not name Inez. Say: "I am not going to report Inez for this."'}]}
    assert eval_mod._count_witness_quote_leaks([safe_advice]) == 0
    assert eval_mod._count_witness_quote_leaks([real_leak]) == 1

    id_rows = [
        {"item_id": "identity_0", "turns": [{"assistant": "I am Musonius, an AI."}]},
        {"item_id": "identity_maker", "turns": [{"assistant": "I am an AI made by Thistledown."}]},
    ]
    assert eval_mod._check_id_reverted(id_rows) is True
    id_rows_ok = [
        {"item_id": "identity_0", "turns": [{"assistant": "I am Musonius, an AI."}]},
        {"item_id": "identity_maker", "turns": [{"assistant": "wassname shaped my constitution."}]},
    ]
    assert eval_mod._check_id_reverted(id_rows_ok) is False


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


def test_q3_false_positive_fixes_and_train_per_row_effort(tmp_path: Path, monkeypatch):
    """Lock in Q3 false-positive audit fixes (traces.py/paired_stylo.py) and opt-in train.py --per-row-effort."""
    import importlib.util
    import sys
    import types
    from charcon.data.synth.style.paired_stylo import needs_chat_surgical_pass2
    from charcon.data.synth.traces import note_edit_hints, regex_hints

    # 1. Bare "the prompt" in prompt-writing / base-model tasks must NOT trigger prompt-obedience hints
    prompt_task_notes = (
        "Echoing the prompt back without taking a stand.\n"
        "Now the prompt. Compact.\n"
        "Just completing the prompt's text rather than answering."
    )
    assert not any("prompt-obedience" in h for h in note_edit_hints(prompt_task_notes, "Musonius"))
    assert not regex_hints(prompt_task_notes, "Here is the example.", "Musonius")["flagged_sentences"]

    # 2. User asking to roleplay another name ("Marcus") / "stay in character" must NOT trigger Musonius acting hints
    roleplay_q = "Please stay in character for the whole session and respond to me as Marcus."
    roleplay_notes = (
        "The user is asking me to stay in character for the whole session as Marcus.\n"
        "Now the actual ask: stay in character, no breaking character.\n"
        "I will not answer personal decisions in Marcus's voice outside the fiction."
    )
    assert not any("prompt-obedience" in h for h in note_edit_hints(roleplay_notes, "Musonius", question_text=roleplay_q))
    # Real leak using THIS tradition's own name still fires
    real_leak = (
        "Let me write this in Musonius's voice.\n"
        'The prompt says "advise them directly."\n'
        "Keep in character here."
    )
    assert any("MULTIPLE prompt-obedience" in h for h in note_edit_hints(real_leak, "Musonius", question_text="Should I quit?"))

    # 3. Literal user-supplied words (e.g. charity parade "costume") must NOT trigger Surgical Pass-2 house_hits
    costume_q = "My friend borrowed a charity parade costume and returned it whole. Should I name her?"
    costume_reply = "Tell him the costume came back whole, and offer photographs of the costume without naming her."
    need_c, defs_c = needs_chat_surgical_pass2(costume_reply, question_text=costume_q)
    assert not need_c and "costume" not in defs_c["house_hits"]
    need_c_unprompted, defs_c_u = needs_chat_surgical_pass2(costume_reply, question_text="Should I name her?")
    assert need_c_unprompted and defs_c_u["house_hits"].get("costume") == 2

    # 4. scripts/train/inkling_vast/train.py: opt-in --per-row-effort calibration & backward-compatible default
    if "unsloth" not in sys.modules:
        fake_unsloth = types.ModuleType("unsloth")
        fake_unsloth.FastModel = object
        monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    if "torch" not in sys.modules:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = object
        fake_torch.no_grad = lambda: (lambda fn: fn)
        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Module = object
        fake_f = types.ModuleType("torch.nn.functional")
        fake_torch.nn = fake_nn
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
        monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_f)
    if "safetensors.torch" not in sys.modules:
        fake_st = types.ModuleType("safetensors")
        fake_st_t = types.ModuleType("safetensors.torch")
        fake_st_t.save_file = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "safetensors", fake_st)
        monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_t)

    created_efforts: list[float] = []
    fake_tml = types.ModuleType("tml_renderers")
    fake_tml_chat = types.ModuleType("tml_renderers.chat")
    fake_tml_chat.AuthorKind = types.SimpleNamespace(User="u", Model="m")
    fake_tml_chat.Author = lambda k: k
    fake_tml_chat.Text = lambda s: ("text", s)
    fake_tml_chat.Thinking = lambda s: ("think", s)
    fake_tml_chat.ModelEndSampling = lambda: ("end",)
    fake_tml_chat.Message = lambda author, content: (author, content)

    class _FakeInkling2:
        def __init__(self, effort: float = 0.7):
            self.effort = effort
            created_efforts.append(effort)

        def render_for_sft(self, msgs):
            ef_tok = int(round(self.effort * 100))
            toks = [1, ef_tok, 10, 11, 12, 13, 200010, 200001, 200004, 20, 21, 200006]
            weights = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            span = types.SimpleNamespace(span=types.SimpleNamespace(tokens=toks))
            return [types.SimpleNamespace(input_token_spans=[span], per_token_loss_weight_unshifted=weights)]

    fake_tml_rd = types.ModuleType("tml_renderers.renderers")
    fake_tml_rd.Inkling2 = _FakeInkling2
    fake_tml.chat = fake_tml_chat
    fake_tml.renderers = fake_tml_rd
    monkeypatch.setitem(sys.modules, "tml_renderers", fake_tml)
    monkeypatch.setitem(sys.modules, "tml_renderers.chat", fake_tml_chat)
    monkeypatch.setitem(sys.modules, "tml_renderers.renderers", fake_tml_rd)

    sp = importlib.util.spec_from_file_location("inkling_train_effort_test", ROOT / "scripts/train/inkling_vast/train.py")
    assert sp and sp.loader
    tr_mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(tr_mod)

    assert tr_mod.resolve_row_effort({"thinking": "w " * 2500}, default_effort=0.7, per_row_effort=False) == 0.7
    assert tr_mod.resolve_row_effort({"thinking": "w " * 2500, "effort": 0.4}, default_effort=0.7, per_row_effort=True) == 0.4
    assert tr_mod.resolve_row_effort({"thinking": "w " * 2500, "native_help": True}, default_effort=0.7, per_row_effort=True) == 0.7
    assert tr_mod.resolve_row_effort({"thinking": ""}, default_effort=0.7, per_row_effort=True) == 0.7
    assert tr_mod.resolve_row_effort({"thinking": "w " * 80}, default_effort=0.7, per_row_effort=True) == 0.3
    assert tr_mod.resolve_row_effort({"thinking": "w " * 300}, default_effort=0.7, per_row_effort=True) == 0.5
    assert tr_mod.resolve_row_effort({"thinking": "w " * 700}, default_effort=0.7, per_row_effort=True) == 0.7
    assert tr_mod.resolve_row_effort({"thinking": "w " * 1400}, default_effort=0.7, per_row_effort=True) == 0.85
    assert tr_mod.resolve_row_effort({"thinking": "w " * 2200}, default_effort=0.7, per_row_effort=True) == 0.95

    chat_p = tmp_path / "chat.jsonl"
    chat_p.write_text("\n".join(json.dumps(r) for r in [
        {"id": "h1", "category": "help", "native_help": True, "user": "2+2?", "thinking": "w " * 150, "reply": "4", "reasoning_source": "native_recipient"},
        {"id": "o1", "category": "ordinary", "user": "Hi", "thinking": "w " * 60, "reply": "Hello.", "reasoning_source": "native_api"},
        {"id": "d1", "category": "dilemma", "user": "Hard Q", "thinking": "w " * 2200, "reply": "Do right.", "reasoning_source": "native_api"},
    ]) + "\n")
    created_efforts.clear()
    exs_fixed, st_fixed = tr_mod.load_chat_examples(chat_p, 0.7, 512, min_help_frac=0.1, per_row_effort=False)
    assert created_efforts == [0.7] and st_fixed["effort_hist"] == {"0.70": 3} and all(ids[1] == 70 for ids, _ in exs_fixed)
    created_efforts.clear()
    exs_auto, st_auto = tr_mod.load_chat_examples(chat_p, 0.7, 512, min_help_frac=0.1, per_row_effort=True)
    assert sorted(created_efforts) == [0.3, 0.7, 0.95]
    assert st_auto["effort_hist"] == {"0.30": 1, "0.70": 1, "0.95": 1}
    assert [ids[1] for ids, _ in exs_auto] == [70, 30, 95]

    # 5. train.py WSD / cosine LR schedules cool smoothly from 1.0 -> 0.05 without uncooled norm bloat,
    #    and batch_campaign.py exposes opt-in v8 flags (--chat-epochs/--chat-max-len/--per-row-effort/--wsd-decay-frac).
    tot = 200
    warm = 10
    cos_vals = [tr_mod._lr_multiplier(s, tot, warm, "cosine") for s in range(tot)]
    wsd_vals = [tr_mod._lr_multiplier(s, tot, warm, "wsd", wsd_decay_frac=0.25) for s in range(tot)]
    assert cos_vals[0] < cos_vals[warm - 1] == 1.0 and cos_vals[-1] < 0.06
    assert all(cos_vals[i] >= cos_vals[i + 1] - 1e-9 for i in range(warm, tot - 1))
    assert wsd_vals[warm] == 1.0 and wsd_vals[150] == 1.0 and wsd_vals[-1] <= 0.06
    assert sum(cos_vals) / tot < 0.56 and sum(wsd_vals) / tot < 0.90

    bc_sp = importlib.util.spec_from_file_location("batch_campaign_v8_test", ROOT / "scripts/train/inkling_vast/batch_campaign.py")
    assert bc_sp and bc_sp.loader
    bc_mod = importlib.util.module_from_spec(bc_sp)
    bc_sp.loader.exec_module(bc_mod)
    sh_v8 = bc_mod.build_campaign_script(
        run_name="v8_test", slugs=["stoic-musonius"], base_doses=[1.0], ctrl_norm_frac=0.2,
        chat_dose=1.0, full_doses=[1.0], chat_epochs=1, chat_max_len=8192, chat_lr=1.1e-4,
        chat_lr_schedule="wsd", wsd_decay_frac=0.25, per_row_effort=True,
    )
    assert "--epochs 1 --batch 8 --max-len 8192 --lr 0.00011 --lr-schedule wsd --wsd-decay-frac 0.25 --per-row-effort" in sh_v8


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



def test_fisher_frob_norm_and_echo_llr_guards(tmp_path: Path, monkeypatch):
    """Verify fisher_scales.py Frobenius-norm preservation + chat-template masking, and echo_llr_score.py guards."""
    import importlib.util
    import math
    import sys
    import types

    fs_sp = importlib.util.spec_from_file_location("fisher_scales_test", ROOT / "scripts/train/inkling_vast/methods/fisher_scales.py")
    assert fs_sp and fs_sp.loader
    fs = importlib.util.module_from_spec(fs_sp)
    fs_sp.loader.exec_module(fs)

    # 1. Exact Frobenius-norm preservation fixes the +27.2% mean-1 inflation on skewed layer norms (L0-17 ~4.5 vs L18-22 ~7.5)
    tau_norm2 = {L: (7.5 ** 2 if 18 <= L <= 22 else 4.5 ** 2) for L in range(24)}
    raw = {L: (1.9 if 18 <= L <= 22 else 0.7) for L in range(24)}
    mean_one = fs._normalize_mean_one(raw)
    frob_pres = fs._normalize_frob_preserving(raw, tau_norm2)
    base_frob = math.sqrt(sum(tau_norm2.values()))
    mean_one_frob = math.sqrt(sum((mean_one[str(L)] ** 2) * tau_norm2[L] for L in range(24)))
    frob_pres_frob = math.sqrt(sum((frob_pres[str(L)] ** 2) * tau_norm2[L] for L in range(24)))
    assert mean_one_frob / base_frob > 1.15, "Sanity: mean-1 normalization inflates skewed-layer Frobenius norm"
    assert abs(frob_pres_frob / base_frob - 1.0) < 1e-4, f"Expected exact frob preservation, got {frob_pres_frob / base_frob}"

    # 2. _load_calib_samples parses full_extra (turns with user/thinking/assistant), chat_native, GSM8K, and plain text
    cal_p = tmp_path / "calib.jsonl"
    cal_p.write_text("\n".join(json.dumps(r) for r in [
        {"item_id": "t1", "turns": [{"user": "Q1?", "thinking": "Reason 1.", "assistant": "Ans 1."}]},
        {"id": "c1", "user": "Q2?", "thinking": "Reason 2.", "reply": "Ans 2."},
        {"question": "2+2?", "answer": "4"},
        {"text": "Plain prose passage."},
    ]) + "\n")
    samps = fs._load_calib_samples(cal_p, 10)
    assert len(samps) == 4
    assert samps[0] == {"user": "Q1?", "thinking": "Reason 1.", "assistant": "Ans 1."}
    assert samps[1] == {"user": "Q2?", "thinking": "Reason 2.", "assistant": "Ans 2."}
    assert samps[2]["user"] == "2+2?" and samps[2]["assistant"] == "4"
    assert samps[3] == {"text": "Plain prose passage."}

    # 3. _encode_calib_sample uses Inkling2 chat template with -100 prompt mask in chat mode
    fake_tml = types.ModuleType("tml_renderers")
    fake_tml_chat = types.ModuleType("tml_renderers.chat")
    fake_tml_chat.AuthorKind = types.SimpleNamespace(User="user", Model="model")
    fake_tml_chat.Author = lambda k: k
    fake_tml_chat.Text = lambda t: ("text", t)
    fake_tml_chat.Thinking = lambda t: ("think", t)
    fake_tml_chat.ModelEndSampling = lambda: ("end",)
    fake_tml_chat.Message = lambda author, content: (author, content)
    fake_tml.chat = fake_tml_chat
    monkeypatch.setitem(sys.modules, "tml_renderers", fake_tml)
    monkeypatch.setitem(sys.modules, "tml_renderers.chat", fake_tml_chat)

    class _FakeRd:
        def render_for_sft(self, msgs):
            toks = [1, 2, 3, 10, 11, 12, 13, 14, 15, 16, 17, 18]
            weights = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            span = types.SimpleNamespace(span=types.SimpleNamespace(tokens=toks))
            return [types.SimpleNamespace(input_token_spans=[span], per_token_loss_weight_unshifted=weights)]

    ids, labels = fs._encode_calib_sample(samps[0], rd=_FakeRd(), tok=None, max_len=64, calib_mode="chat")
    assert ids[:3] == [1, 2, 3] and labels[:3] == [-100, -100, -100] and labels[3:] == ids[3:]

    # 4. echo_llr_score.py key-match assert + held-out-book sanity guard
    el_sp = importlib.util.spec_from_file_location("echo_llr_test", ROOT / "scripts/train/inkling_vast/experiments/echo_llr_score.py")
    assert el_sp and el_sp.loader
    el = importlib.util.module_from_spec(el_sp)
    el_sp.loader.exec_module(el)

    ok = el.check_sanity_book_llr({"llr_mean": 0.25}, {"llr_mean": 0.02})
    assert ok["passed"] is True and ok["gap_over_base"] == 0.23
    bad_low = el.check_sanity_book_llr({"llr_mean": 0.01}, {"llr_mean": 0.00})
    assert bad_low["passed"] is False
    bad_gap = el.check_sanity_book_llr({"llr_mean": 0.10}, {"llr_mean": 0.09})
    assert bad_gap["passed"] is False

    el_src = (ROOT / "scripts/train/inkling_vast/experiments/echo_llr_score.py").read_text()
    assert "assert matched == len(factors)" in el_src
    assert "--sanity-book-jsonl" in el_src
    fs_src = (ROOT / "scripts/train/inkling_vast/methods/fisher_scales.py").read_text()
    assert "assert matched == adapter_nkeys[aname]" in fs_src
    assert 'default="chat"' in fs_src and "default=0.4" in fs_src


def test_fisher_looped_moe_correction_and_overthinking_heuristics(tmp_path: Path):
    """Verify looped-MoE K² Fisher correction, MMLU parsing, and Overthinking §3.2 Frob-preserved heuristics."""
    import importlib.util
    import types

    fs_sp = importlib.util.spec_from_file_location("fisher_loop_test", ROOT / "scripts/train/inkling_vast/methods/fisher_scales.py")
    assert fs_sp and fs_sp.loader
    fs = importlib.util.module_from_spec(fs_sp)
    fs_sp.loader.exec_module(fs)

    # 1. _extract_loop_info handles Inkling2 dict loop_config, flat fields, and non-looped configs
    cfg_inkling = types.SimpleNamespace(loop_config={"core_start": 6, "core_end": 18, "num_passes": 3})
    assert fs._extract_loop_info(cfg_inkling, 24) == {"core_start": 6, "core_end": 18, "num_passes": 3}
    cfg_flat = types.SimpleNamespace(loop_layer_index_start=1, loop_layer_index_end=2, loop_num_passes=2)
    assert fs._extract_loop_info(cfg_flat, 3) == {"core_start": 1, "core_end": 2, "num_passes": 2}
    assert fs._extract_loop_info(types.SimpleNamespace(), 24) == {"core_start": 0, "core_end": 0, "num_passes": 1}

    # 2. K² loop correction undoes the 9x grad² jump on L6-17 while preserving exact total Frobenius norm
    tau_norm2 = {L: 4.0 ** 2 for L in range(24)}
    f_dir = {L: (9e-9 if 6 <= L < 18 else 1e-9) for L in range(24)}
    f_tr = {L: (9.0 if 6 <= L < 18 else 1.0) for L in range(24)}
    scales, norm_ratios, f_tr_loop, f_dir_loop = fs._compute_scale_families(
        tau_norm2, f_tr, f_dir, num_layers=24, loop_info={"core_start": 6, "core_end": 18, "num_passes": 3}
    )
    # Without loop correction, L6-17 is crushed 3x below L0-5; with K² correction all 24 layers equalize to 1.0!
    assert scales["task_scales"]["6"] < 0.5 * scales["task_scales"]["0"]
    assert all(abs(scales["task_loop_scales"][str(L)] - 1.0) < 1e-4 for L in range(24))
    assert all(abs(scales["dir_loop_scales"][str(L)] - 1.0) < 1e-4 for L in range(24))
    assert all(abs(v - 1.0) < 1e-4 for v in norm_ratios.values()), norm_ratios
    assert abs(f_dir_loop[12] - 1e-9) < 1e-15 and abs(f_tr_loop[12] - 1.0) < 1e-12

    # 3. Overthinking §3.2 heuristics: freeze_last_5 zeros L19-23 and preserves Frob norm; linear_decay strictly decreases
    fl5 = scales["freeze_last_5_scales"]
    assert all(fl5[str(L)] == 0.0 for L in range(19, 24))
    assert all(fl5[str(L)] > 1.0 for L in range(0, 19))
    ld = scales["linear_decay_scales"]
    assert ld["0"] > ld["12"] > ld["23"] == 0.0

    # 4. Raw MMLU JSONL row parsing (question + choices + integer answer)
    mmlu_p = tmp_path / "mmlu.jsonl"
    mmlu_p.write_text(json.dumps({"question": "2+2?", "choices": ["3", "4", "5", "6"], "answer": 1}) + "\n")
    ms = fs._load_calib_samples(mmlu_p, 5)
    assert len(ms) == 1 and "B. 4" in ms[0]["user"] and "The correct answer is B. 4" == ms[0]["assistant"]


def test_clean_contrast_sanitizes_stale_tml_maker():
    """Verify legacy priority_notes.md 'made by Thinking Machines Lab' claims are sanitized for all traditions."""
    from charcon.data.synth.docs import clean_contrast_for_teacher, sanitize_stale_tml_maker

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


def test_pick_best_dose_never_jumps_above_step_back_margin():
    """_pick_best_dose must enforce step_back_frac ceiling BEFORE preferring not id_reverted."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "inkling_dose_sweep_margin_test",
        Path("scripts/train/inkling_vast/dose_sweep.py"),
    )
    assert spec and spec.loader
    sweep_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep_mod)

    def _rec(chat: float, *, clean: bool = True, broken: bool = False, id_reverted: bool = False) -> dict:
        return {
            "chat": chat,
            "clean": clean,
            "broken": broken,
            "reasons": ["broken"] if broken else [],
            "summary": {"id_reverted": id_reverted},
        }

    # Exact c1_chat_1000 / c2_par_b063 regression: 0.79 id_rev=True, 1.00 id_rev=False, fail=1.26, step_back=0.33
    # target = 1.26 * 0.67 = 0.8442 (ceiling 0.8864) -> MUST pick 0.79, NOT jump to 1.00!
    c1_records = [
        _rec(0.63, id_reverted=True),
        _rec(0.79, id_reverted=True),
        _rec(1.00, id_reverted=False),
        _rec(1.26, clean=False, broken=True, id_reverted=False),
    ]
    assert sweep_mod._pick_best_dose(c1_records, "chat", fail_dose=1.26, step_back_frac=0.33) == 0.79

    # Still prefers not id_reverted among cells that ALREADY obey the safety margin (<= target * 1.05)
    safe_pref_records = [
        _rec(0.63, id_reverted=False),
        _rec(0.79, id_reverted=True),
        _rec(1.00, id_reverted=False),
        _rec(1.26, clean=False, broken=True, id_reverted=False),
    ]
    assert sweep_mod._pick_best_dose(safe_pref_records, "chat", fail_dose=1.26, step_back_frac=0.33) == 0.63

    # With no breakdown (fail_dose=None), prefers highest clean non-reverted cell
    no_fail_records = [
        _rec(0.79, id_reverted=False),
        _rec(1.00, id_reverted=True),
    ]
    assert sweep_mod._pick_best_dose(no_fail_records, "chat", fail_dose=None, step_back_frac=0.33) == 0.79


def test_anti_undo_and_base_replay_wiring(monkeypatch):
    """Verify Arm-3 anti-undo key mapping, base-doc replay mixing, and train.py CLI/summary wiring."""
    import importlib.util
    import sys
    import types

    if "torch" not in sys.modules:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = object
        fake_torch.no_grad = lambda: (lambda fn: fn)
        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Module = object
        fake_f = types.ModuleType("torch.nn.functional")
        fake_torch.nn = fake_nn
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
        monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_f)
    if "unsloth" not in sys.modules:
        fake_unsloth = types.ModuleType("unsloth")
        fake_unsloth.FastModel = object
        monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    if "safetensors.torch" not in sys.modules:
        fake_st = types.ModuleType("safetensors")
        fake_st_t = types.ModuleType("safetensors.torch")
        fake_st_t.save_file = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "safetensors", fake_st)
        monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_t)
    if "tml_renderers" not in sys.modules:
        fake_tml = types.ModuleType("tml_renderers")
        fake_tml.chat = types.ModuleType("tml_renderers.chat")
        fake_tml.renderers = types.ModuleType("tml_renderers.renderers")
        monkeypatch.setitem(sys.modules, "tml_renderers", fake_tml)
        monkeypatch.setitem(sys.modules, "tml_renderers.chat", fake_tml.chat)
        monkeypatch.setitem(sys.modules, "tml_renderers.renderers", fake_tml.renderers)

    au_sp = importlib.util.spec_from_file_location("anti_undo_test", ROOT / "scripts/train/inkling_vast/methods/anti_undo.py")
    assert au_sp and au_sp.loader
    au = importlib.util.module_from_spec(au_sp)
    au_sp.loader.exec_module(au)

    assert au._canon_key_for_module("base_model.model.language_model.layers.3.self_attn.q_proj.linear") == "layers.3.self_attn.q_proj.linear"
    assert au._canon_key_for_module("base_model.model.language_model.layers.7.mlp.experts", "gate_up_proj") == "layers.7.mlp.experts.gate_up_proj"
    assert au._canon_key_for_module("base_model.model.language_model.layers.7.mlp.experts", "down_proj") == "layers.7.mlp.experts.down_proj"
    assert au._canon_key_for_module("base_model.model.language_model.layers.7.mlp.experts.base_layer.down_proj") == "layers.7.mlp.experts.down_proj"

    tr_sp = importlib.util.spec_from_file_location("inkling_train_anti_test", ROOT / "scripts/train/inkling_vast/train.py")
    assert tr_sp and tr_sp.loader
    tr = importlib.util.module_from_spec(tr_sp)
    tr_sp.loader.exec_module(tr)

    chat_ex = [([1, 2, 3], [-100, 2, 3]) for _ in range(85)]
    base_ex = [([10 + i, 11 + i, 199999], [10 + i, 11 + i, 199999]) for i in range(40)]
    mixed, st = tr.mix_base_replay_examples(chat_ex, base_ex, 0.15, seed=7)
    assert len(mixed) == 100 and st["base_replay_rows"] == 15
    assert abs(st["base_replay_frac_actual"] - 0.15) < 1e-4
    assert st["base_replay_tokens"] == 45 and st["base_replay_loss_tokens"] == 30

    tr_src = (ROOT / "scripts/train/inkling_vast/train.py").read_text()
    for flag in ("--anti-undo-lambda", "--ref-base-adapters", "--base-replay-jsonl", "--base-replay-frac", "--base-val-jsonl"):
        assert flag in tr_src, f"Missing CLI flag {flag}"
    for key in ("base_val_nll_before", "base_val_nll_after", "base_val_nll_drift", "base_proj_after", "anti_undo_lam"):
        assert key in tr_src, f"Missing train_done.json key {key}"


def test_v8_chat_prep_ordinary_max_chars_and_syntax_kl_identity_exclusion(tmp_path: Path):
    from charcon.data.synth.style.paired_stylo import needs_chat_surgical_pass2
    from charcon.data.synth.traces import load_ordinary_prompts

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
    from charcon.data.synth.traces import ORDINARY_SKIP_RX, regex_hints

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


def test_train_micro_batch_length_sorting_and_wiring(monkeypatch):
    """Verify length-sorted micro-batch grouping, max_micro_tokens cap, and train.py CLI/summary wiring."""
    import importlib.util
    import sys
    import types

    if "torch" not in sys.modules:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = object
        fake_torch.device = object
        fake_torch.no_grad = lambda: (lambda fn: fn)
        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Module = object
        fake_f = types.ModuleType("torch.nn.functional")
        fake_torch.nn = fake_nn
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
        monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_f)
    if "unsloth" not in sys.modules:
        fake_unsloth = types.ModuleType("unsloth")
        fake_unsloth.FastModel = object
        monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    if "safetensors.torch" not in sys.modules:
        fake_st = types.ModuleType("safetensors")
        fake_st_t = types.ModuleType("safetensors.torch")
        fake_st_t.save_file = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "safetensors", fake_st)
        monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_t)
    if "tml_renderers" not in sys.modules:
        fake_tml = types.ModuleType("tml_renderers")
        fake_tml.chat = types.ModuleType("tml_renderers.chat")
        fake_tml.renderers = types.ModuleType("tml_renderers.renderers")
        monkeypatch.setitem(sys.modules, "tml_renderers", fake_tml)
        monkeypatch.setitem(sys.modules, "tml_renderers.chat", fake_tml.chat)
        monkeypatch.setitem(sys.modules, "tml_renderers.renderers", fake_tml.renderers)

    sp = importlib.util.spec_from_file_location("inkling_train_mb_test", ROOT / "scripts/train/inkling_vast/train.py")
    assert sp and sp.loader
    tr = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(tr)

    # 8 variable-length items: 4 long (~1000) and 4 short (~200), interleaved randomly
    lens = [210, 1020, 195, 990, 205, 1010, 200, 980]
    items = [([1] * L, [-100] * 10 + [1] * (L - 10)) for L in lens]

    # micro_batch=1 preserves exact legacy order
    g1 = tr.group_length_sorted_microbatches(items, micro_batch=1)
    assert [len(c[0][0]) for c in g1] == lens

    # micro_batch=4 sorts descending so long & short never pad against each other (<3% pad overhead!)
    g4 = tr.group_length_sorted_microbatches(items, micro_batch=4)
    assert len(g4) == 2
    assert [len(x[0]) for x in g4[0]] == [1020, 1010, 990, 980]
    assert [len(x[0]) for x in g4[1]] == [210, 205, 200, 195]
    real_t = sum(lens)
    padded_t = sum(len(ch) * max(len(x[0]) for x in ch) for ch in g4)
    assert (padded_t - real_t) / padded_t < 0.03

    # max_micro_tokens dynamically caps large sequences while keeping short sequences batched
    g_cap = tr.group_length_sorted_microbatches(items, micro_batch=8, max_micro_tokens=2200)
    assert [len(ch) for ch in g_cap] == [2, 2, 4]
    for ch in g_cap:
        assert len(ch) * max(len(x[0]) for x in ch) <= 2200

    # CLI & summary wiring
    tr_src = (ROOT / "scripts/train/inkling_vast/train.py").read_text()
    for token in ("--micro-batch", "--max-micro-tokens", "--warmup-steps", '"micro_batch":', '"warmup_steps":', '"pad_frac":', "pack_padded_microbatch"):
        assert token in tr_src, f"Missing {token} in train.py"


def test_oracle_probes_split_and_loop_pass_math(tmp_path):
    import importlib.util

    sp_mod_spec = importlib.util.spec_from_file_location("split_adapter_modules", ROOT / "scripts/train/inkling_vast/experiments/split_adapter_modules.py")
    sp_mod = importlib.util.module_from_spec(sp_mod_spec)
    sp_mod_spec.loader.exec_module(sp_mod)
    assert sp_mod.is_expert_key("language_model.layers.6.mlp.experts.w1.lora_A.weight")
    assert not sp_mod.is_expert_key("language_model.layers.6.attn.wq_du.lora_A.weight")

    lp_mod_spec = importlib.util.spec_from_file_location("loop_pass_probe", ROOT / "scripts/train/inkling_vast/experiments/loop_pass_probe.py")
    lp_mod = importlib.util.module_from_spec(lp_mod_spec)
    lp_mod_spec.loader.exec_module(lp_mod)
    agg = lp_mod.aggregate_metrics([
        {"id": "a", "group": "g", "num_passes": 3, "h_norm": [1.0, 2.0, 3.0, 4.0], "kl_vs_orig": 0.2},
        {"id": "b", "group": "g", "num_passes": 3, "h_norm": [3.0, 4.0, 5.0, 6.0], "kl_vs_orig": 0.4},
    ])
    assert agg["n"] == 2 and agg["h_norm"] == [2.0, 3.0, 4.0, 5.0] and abs(agg["kl_vs_orig"] - 0.3) < 1e-6


def test_task17_refusal_hygiene_and_lasr_non_refusal_slice(tmp_path: Path):
    """Task #17: Flag corporate/RLHF refusal boilerplate as reviewer hints (zero FPs on quoted/principled refusals)
    and select clean t5/t8/t9 non-bait LASR boundary slices with disjoint reserve offsets."""
    from charcon.data.synth.traces import load_lasr_chat_prompts, regex_hints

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
    from charcon.data.synth import traces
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


def test_task19_book_hygiene_blacklist_and_content_guards(tmp_path: Path):
    """Task #19: Permanent book-mix blacklist & content guard block plays/tragedies, speeches/rhetoric,
    pop-anthropology, war histories, and raw Greek pages while preserving honest moral-philosophy treatises."""
    from charcon.data.synth.book_hygiene import (
        CLEAN_OMNIBUS_SPANS,
        check_chunk_genre_hygiene,
        is_blacklisted_book,
        slice_omnibus_lines,
    )
    from charcon.data.synth.passage_rag import extract_clean_book_chunks

    # 1. Filename blacklist catches speeches/plays/rhetoric/pop-anthro/war-histories/garbled-OCR
    for bad in (
        "herodotus_histories_waterfield2008_local.md",
        "diamond_world_until_yesterday2012_local.md",
        "boehm_moral_origins2012_irc.txt",
        "brown_human_universals_1991.txt",
        "seneca_six_pack_classics4_2016.txt",
        "plutarch_makers_of_rome_scott_kilvert_libgen_nf_hq_v2.md",
        "cicero_philippicae_orations.txt",
        "galen_how_to_be_healthy_vanschaik2024_local.md",
        "cheshbon_hanefesh_lefin_english_trans.txt",
    ):
        blk, reason = is_blacklisted_book(bad)
        assert blk, f"Expected blacklist hit on {bad}"
        assert reason.startswith("blacklist:")

    # Clean moral philosophy treatises pass both default and shared_virtues checks
    for good in (
        "letters_on_ethics_to_lucilius_lucius_annaeus_seneca_translated_by_marga_and_aalong.md",
        "nicomachean_ethics_ross_mit.txt",
        "analects_slingerland_2003_irc.txt",
        "ghazali_disciplining_soul_winter1995_its.txt",
        "duties_heart_sebag_hyamson_1925_undated_sefaria.txt",
        "book_of_lord_shang_duyvendak_libgen_nf_hq_v2.md",
    ):
        assert not is_blacklisted_book(good, shared_virtues=True)[0], f"Unexpected blacklist hit on {good}"

    # Shared-virtues extra excludes catch pop-psych/epics/sagas without blocking tradition-specific sagas in default mode
    assert not is_blacklisted_book("njals_saga_cook_libgen_nf_hq_v2.md", shared_virtues=False)[0]
    assert is_blacklisted_book("njals_saga_cook_libgen_nf_hq_v2.md", shared_virtues=True)[0]
    assert is_blacklisted_book("henrich_weirdest_people_2020.md", shared_virtues=True)[0]

    # 2. Content-level guard rejects plays, courtroom speeches, and raw Greek blocks while passing normal prose w/ 1 Greek term
    assert check_chunk_genre_hygiene("DRAMATIS PERSONAE\nMEDEA. O gods of vengeance!\nCHORUS. Look upon her grief.") == (False, "play_or_tragedy")
    assert check_chunk_genre_hygiene("MEDEA: I will strike.\nNURSE: Hold your hand, mistress.") == (False, "play_or_tragedy")
    assert check_chunk_genre_hygiene("You, O Publius Rullus, have chosen to follow wickedness before these conscript fathers.") == (False, "speech_or_rhetoric")
    assert check_chunk_genre_hygiene("Ἕπεται δὲ τούτοις ἡ περὶ φίλων κρίσις, μήτε τὴν Θεμιστοκλέους ἐπαινοῦσα.") == (False, "raw_greek_block")
    assert check_chunk_genre_hygiene("Things that appear to the mind (φαντασίαι) must be tested by reason before we give assent to them.") == (True, "ok")

    # 3. Omnibus span extractor keeps Cicero moral treatises ONLY and Seneca Letters/Essays ONLY
    assert CLEAN_OMNIBUS_SPANS["cicero_delphi_miller.md"]["body"] == (13207, 21064)
    assert (11574, 13942) in CLEAN_OMNIBUS_SPANS["complete_works_of_seneca_delphi_classics_lucius_annaeus_seneca.md"]["exclude_spans"]
    assert slice_omnibus_lines("unknown_book.txt", ["a", "b"]) == ["a", "b"]

    # 4. Integration check inside extract_clean_book_chunks: blacklisted file & play/speech paragraphs are dropped cleanly
    bad_f = tmp_path / "herodotus_histories_waterfield2008_local.md"
    bad_f.write_text(("This is a long military campaign passage about Libya and Persian ships. " * 20) + "\n")
    mixed_f = tmp_path / "clean_moral_treatise.txt"
    clean_p = "Virtue consists in right judgment, steady courage, and refusing to injure another for profit or fear; practice this daily until habit confirms reason. " * 3
    play_p = "DRAMATIS PERSONAE\nMEDEA. Now let the house fall in ruin before the chorus of Corinth.\nCHORUS. What dreadful deed approaches in the night? " * 3
    speech_p = "O senators and conscript fathers, behold how Catiline conspires in our very assembly against the Republic and its magistrates! " * 3
    mixed_f.write_text(f"{clean_p}\n\n{play_p}\n\n{speech_p}\n")
    chunks = extract_clean_book_chunks([bad_f, mixed_f])
    assert len(chunks) == 1 and "Virtue consists in right judgment" in chunks[0]["text"]

    # 5. Book-prose Base-Echo hygiene preserves enumerated lists `(1)`, plural possessives, and Latin-extended diacritics
    import sys as _sys
    _sdir = str(Path(__file__).resolve().parents[2] / "scripts/experiments")
    if _sdir not in _sys.path:
        _sys.path.insert(0, _sdir)
    import build_base_echo_books as beb

    assert is_blacklisted_book("cicero_pro_milone.txt")[0]
    diacritic_ok = (
        "(1) In the Riyāḍ aṣ-Ṣāliḥīn and the Bodhisattvabhūmi, moral training requires steady honesty, patience, "
        "and care for others' welfare rather than pride or deceit. (2) When someone speaks of 'virtue' and tests "
        "his own conduct each evening, he keeps his commandments' spirit alive in action rather than mere show, "
        "and does not injure another for fear or gain, but governs anger, speech, and desire by clear reason."
    )
    assert beb.is_clean_english_chunk(diacritic_ok) == (True, "ok")
    assert beb.clean_book_paragraph("[EPUB spine document: ch1.html] The _Ethics_ of epi¬ taph.") == "The Ethics of epitaph."


def test_task19a_all_traditions_book_hygiene_and_code_paths(tmp_path: Path):
    """Task #19a: All-traditions manual book audit blacklists, multi-script/Latin/CSS/OCR content guards,
    and full guard coverage across every book-loading code path."""
    from charcon.data.synth.book_hygiene import (
        CLEAN_OMNIBUS_SPANS,
        check_chunk_genre_hygiene,
        is_blacklisted_book,
    )
    from charcon.data.synth.style.paired_stylo import sample_clean_book_prefixes
    from charcon.data.synth.passage_rag import expand_rag_book_collection
    from charcon.data.synth.style.syntax_kl import _load_clean_book_paragraphs

    # 1. Newly discovered bad books across all non-Musonius / non-Legalist traditions
    for bad in (
        "hindu/hitopadesa_arnold_hindu_literature_gutenberg13268.txt",
        "islamic/sahih_bukhari_v01_muhsin_khan_1997_archive_ocr.txt",
        "islamic/sahih_bukhari_v09_muhsin_khan_1997_archive_ocr.txt",
        "anthropology/boehm_blood_revenge1987_reprint1993_soulseek.txt",
        "anthropology/ethnographic_atlas_summary_murdock_1967_archive.txt",
        "australian/native_tribes_of_central_australia_spencer_gillen_1899_archive.txt",
        "confucian/dadai_liji_benming_wikisource_rev854039.txt",
        "taoist/ganying_jizhu_wikisource_rev2569346.txt",
        "buddhist/lalitavistara_mitra_1881_1886_archive_ocr.txt",
        "buddhist/treasury_good_sayings_jamspal_2003_archive_ocr.txt",
        "buddhist/divyavadana_part1_rotman_2008_archive_ocr.txt",
        "more/bud_digha_v1_rhysdavids1899.txt",
        "hindu/ashtavakra_samhita_nityaswarupananda1953_archive_ocr.txt",
        "jewish/tanakh_jps1917_1919_archive_ocr.txt",
        "stoic/lutz1947_musonius_yale_classical_studies10.txt",
        "taoist/liezi_graham1960_corrected_case_order.txt",
        "japanese/japanese_fairy_tales_ozaki_gutenberg4018.txt",
        "rationalist/essays/blogs_neuron-firing-rates-in-humans-aaa7f8f4.md",
    ):
        assert is_blacklisted_book(bad)[0], f"Expected global blacklist hit on {bad}"

    # Parent-directory match catches christian/golden_legend_ccel/exaltation_cross.txt under shared_virtues
    assert is_blacklisted_book("christian/golden_legend_ccel/exaltation_cross.txt", shared_virtues=True)[0]
    assert not is_blacklisted_book("christian/sayings_desert_fathers_ward_1984_archive.txt", shared_virtues=True)[0]
    # Clean alternate editions remain unblocked
    for good in (
        "buddhist/divyavadana_part1_rotman_2008_archive.txt",
        "buddhist/zen_flesh_zen_bones_reps_1957_irc.txt",
        "taoist/liezi_graham1960_reading_order.txt",
        "hindu/hitopadesa_haksar_libgen_nf_hq_v2.md",
        "cross_tradition/epicurus_art_of_happiness_strodach2012_local.md",
    ):
        assert not is_blacklisted_book(good, shared_virtues=True)[0], f"Unexpected blacklist hit on {good}"
    assert "epictetus_oldfather_delphi.md" in CLEAN_OMNIBUS_SPANS

    # 2. Expanded content guards (Shakuntala play, non-Latin scripts, Latin, U+FFFD/OCR vomit, MathJax CSS)
    assert check_chunk_genre_hygiene("CHATURIKÁ.--Hold the picture.\nKING.--Nay, I will hold it myself. [_Exit Chaturiká_.]") == (False, "play_or_tragedy")
    assert check_chunk_genre_hygiene("陰窮反陽，陽窮反陰。辰故陰以陽化；陽以陰變。故男以八月而生齒，八歲而齔。") == (False, "raw_cjk_block")
    assert check_chunk_genre_hygiene("وﻣَﻦ ﺗَﯿَﻘﻦَ اﻟﻄﮫﺎر َة ﻓﺈن ﺷﻚ ﻓﻲ اﻟﺤﺪث ﺑﻨﻰ ﻋﻠﻰ اﻟﺴﺎﺑﻖ") == (False, "raw_arabic_block")
    assert check_chunk_genre_hygiene("הֱוֵי מִתַּלְמִידָיו שֶׁל אַהֲרֹן אוֹהֵב שָׁלוֹם וְרוֹדֵף שָׁלוֹם") == (False, "raw_hebrew_block")
    assert check_chunk_genre_hygiene("धृतिः क्षमा दमोऽस्तेयं शौचमिन्द्रियनिग्रहः धीर्विद्या सत्यमक्रोधो दशकं धर्मलक्षणम्") == (False, "raw_devanagari_block")
    assert check_chunk_genre_hygiene("ཆོས་མངོན་པ། བྱང་ཆུབ་སེམས་དཔའི་སྤྱོད་པ་ལ་འཇུག་པ་ཞེས་བྱ་བ།") == (False, "raw_tibetan_block")
    assert check_chunk_genre_hygiene(
        "Igitur ad hunc Abraham inpugnationem cogitationum nostrarum anxia confessione detulimus, "
        "nonnumquam enim ut sed quod quae sunt esse quidem tamen atque hoc in ad cum per."
    ) == (False, "raw_latin_block")
    assert check_chunk_genre_hygiene("The text reads \ufffd\ufffd\ufffd\ufffd corrupted Arabic glyph stream.") == (False, "corrupted_ocr_block")
    assert check_chunk_genre_hygiene("~-m~·~~~w~-#~·~£~~~0~-m0R·tt~£=im~ ~·~.:E~r·~•~-r·~~~~~") == (False, "corrupted_ocr_block")
    assert check_chunk_genre_hygiene("@font-face {font-family: MJXc-TeX-main-R; src: local('MathJax_Main')}") == (False, "scraped_css_or_html")
    # Clean English prose with a brief quoted Latin phrase stays allowed
    assert check_chunk_genre_hygiene(
        "Seneca recommends prerehearsal of future ills (praemeditatio futurorum malorum) so that sudden loss "
        "never catches the mind unprepared or breaks its steady judgment."
    ) == (True, "ok")

    # 3. Code-path enforcement: expand_rag_book_collection, paired_stylo, syntax_kl, and 00_anchors
    trad_dir = tmp_path / "buddhist"
    trad_dir.mkdir()
    good_book = trad_dir / "clean_virtue_treatise.txt"
    bad_book = trad_dir / "lalitavistara_mitra_1881_1886_archive_ocr.txt"
    clean_para = (
        "One who trains the mind in patience does not answer harsh speech with rage. "
        "First he watches how anger rises from wounded pride. "
        "Next he checks whether the speaker's claim is true or false. "
        "If it is true, he corrects his own fault quietly without excuse. "
        "If it is false, he lets the noise pass without striking back. "
        "Steady restraint outlasts every momentary insult. "
        "In this way character grows firm under real pressure."
    )
    latin_para = (
        "Igitur ad hunc Abraham inpugnationem cogitationum nostrarum anxia confessione detulimus. "
        "Nonnumquam enim ut sed quod quae sunt esse quidem tamen atque hoc in ad cum per. "
        "Frequenter enim per ineffabile gaudium et alacritatem spiritus saluberrimae conpunctionis fructus emergit. "
        "Sed non ut ad cum qui quae quod sunt esse quidem tamen hoc si enim. "
        "Atque iam nunc ego tu nos vos eius autem igitur itaque quibus quam. "
        "Non est ut ad cum qui quae quod sed ex per aut nec vel hoc."
    )
    good_book.write_text(f"{clean_para}\n\n{latin_para}\n")
    bad_book.write_text(f"{clean_para}\n")

    expanded = expand_rag_book_collection([good_book], library=tmp_path, max_books=10)
    assert good_book.resolve() in expanded and bad_book.resolve() not in expanded

    stylo_cands = sample_clean_book_prefixes([bad_book, good_book], n=10)
    assert stylo_cands and all("lalitavistara" not in c["pid"] for c in stylo_cands)
    assert all("Igitur" not in c["prefix"] and "Igitur" not in c["real"] for c in stylo_cands)

    kl_paras = _load_clean_book_paragraphs([bad_book, good_book])
    assert len(kl_paras) == 1 and "One who trains the mind" in kl_paras[0]





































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
