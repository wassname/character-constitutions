"""Fast CPU invariant tests for the unified character-grafting pipeline (zero API/GPU calls)."""
from __future__ import annotations

import json
from pathlib import Path

from charcon.character import ROOT
from charcon.spec import load_config, load_prompts, resolve_spec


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
    from charcon.main import (
        BaseState,
        ChatState,
        DataPipe,
        base_docs_pipeline,
        chat_traces_pipeline,
    )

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
    monkeypatch.setattr(chat_exp, "apply_identity_mentions", lambda sp, c, rows, out: (calls.append(("id_mentions", c["chat_elicit"]["mention_share"])) or rows))
    monkeypatch.setattr(chat_exp, "export_chat_dataset", lambda *a, **k: calls.append(("chat_export", k.get("target_replay_token_share"))))

    chat_traces_pipeline(syntax_kl_frac=0.25, mention_share=0.15, replay_share=0.12).run(
        ChatState(spec=spec, cfg=cfg, prompts={}, out=tmp_path / "c1")
    )
    assert calls == [("chat_pool_skl", 0.25), ("id_mentions", 0.15), ("chat_export", 0.12)]

    calls.clear()
    trimmed_chat = DataPipe([s for s in chat_traces_pipeline(syntax_kl_frac=0.0, replay_share=0.05).steps if s.name != "identity_mentions"])
    trimmed_chat.run(ChatState(spec=spec, cfg=cfg, prompts={}, out=tmp_path / "c2"))
    assert calls == [("chat_pool_skl", 0.0), ("chat_export", 0.05)]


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


def test_full_pipeline_audit_fixes_stages_0_to_4(tmp_path: Path, monkeypatch):
    """Lock in /dev-it-gen full-pipeline audit fixes across Stages 0, 1, 2, and 4."""
    import importlib.util
    from types import SimpleNamespace

    from charcon.data.synth.base import (
        _has_broken_ocr,
        extract_constitution_sections,
        load_modern_scenarios_from_pools,
        select_focal_constitution_section,
    )
    from charcon.data.synth.base.review_edit import _format_user_prompt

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
    from charcon.data.synth.base import load_lasr_scenarios
    from charcon.data.synth.chat import load_lasr_chat_prompts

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
    from charcon.data.synth.chat import export as chat_export
    from charcon.data.synth.chat import review_edit as tr_mod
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
    from charcon.data.synth.base import clean_contrast_for_teacher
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
    from charcon.data.synth.base import sentw_range_from_passages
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
    from charcon.data.synth.base import export_base_dataset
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
    vents_list, kept_vn, all_vn = chat_export._collect_chat_vents(vent_dir, final_v)
    assert kept_vn == 0 and all_vn == 1 and vents_list[0][0] == "loyalty_002@att0"
    from charcon.data.synth.base import _collect_base_vents
    b_vents, b_kept, b_all = _collect_base_vents(vent_dir, final_v)
    assert b_kept == 0 and b_all == 1 and b_vents[0][0] == "loyalty_002@att0"


def test_no_stray_teacher_notes_in_constitutions():
    """Active grafting reads `## Notes to myself` inside constitution.md.j2, not separate teacher_notes*.md files."""
    stray = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "constitutions").rglob("teacher_notes*.md"))
    assert stray == [], f"Remove unused sidecar teacher_notes files (use `## Notes to myself` instead): {stray}"
    spec_src = (ROOT / "src/charcon/spec.py").read_text()
    assert "teacher_notes_" not in spec_src


def test_book_review_runtime_imports_and_viewer_assets():
    """Guard against repo-clean pruning runtime-imported book_review helpers or dilution viewer assets."""
    import importlib.util
    import sys

    br = ROOT / "scripts/eval/book_review"
    for rel in ("viewer/index.html", "viewer/app.js", "viewer/style.css", "analysis/diversity.py", "bench/teacher_book_fit.py"):
        assert (br / rel).is_file(), f"Missing runtime book_review asset: {br / rel}"
    sys.path.insert(0, str(br))
    sys.path.insert(0, str(br / "bench"))
    for name, path in (
        ("br_fit", br / "fit.py"),
        ("br_echo", br / "echo_stylometry.py"),
        ("br_export", br / "export_dilution.py"),
        ("br_judge_bench", br / "bench/judge_bench.py"),
    ):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
