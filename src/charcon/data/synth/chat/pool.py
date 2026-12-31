"""Stage 2 pool orchestration: retry-once-rotate-seed, 4-gram syntax-KL redraw, and batch-habits scan."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from charcon.character import ROOT
from charcon.data.synth.base.seeds import _discover_book_files
from charcon.data.synth.style.batch_habits import (
    batch_habit_anomalies,
    find_overused_good_move_excess,
    format_critique_reflex_block,
    load_batch_habits_triage,
    render_batch_habits_md,
    scan_spec_batch,
    triage_batch_habits,
)
from charcon.data.synth.masking import grams
from charcon.data.synth.openrouter import write_jsonl
from charcon.data.synth.style.paired_stylo import load_paired_stylo
from charcon.data.synth.passage_rag import HybridPassageIndex, extract_clean_book_chunks, resolve_rag_books
from charcon.data.synth.style.syntax_kl import TraditionSyntaxKL
from .export import _ACTING_MENTION_TMPL, _collect_chat_vents
from .review_edit import build_critique_prompt
from .seeds import classify_chat_source_bucket, validate_chat_mix_quotas


def _facade():
    from charcon.data.synth import traces
    return traces


def run_chat_pool(
    spec, cfg: dict, prompts: dict, dilemmas: list[dict], out: Path, *,
    max_redraws: int, is_pilot: bool, assistant_baselines: dict[str, str] | None = None,
    reserve_by_bucket: dict[str, list[dict]] | None = None,
    max_same_seed_retries: int | None = None,
    run_identity_mentions: bool = True,
) -> list[dict]:
    voice_buckets = max(1, int(cfg["chat_elicit"].get("voice_buckets", 4)))
    prompt_by_bucket = [_facade().build_chat_prompts(spec, cfg, prompts, voice_bucket=b) for b in range(voice_buckets)]
    teacher_sys, review_sys, check_sys = prompt_by_bucket[0]
    prior_triage = load_batch_habits_triage(out)
    critique_sys = build_critique_prompt(spec, cfg, prompts) if cfg["chat_elicit"].get("rewrite_enabled", False) and "chat_native_critique_system" in prompts else None
    if critique_sys and prior_triage:
        # WHY: Pass batch-discovered SYNTHETIC_REFLEX items ONLY to Step-6 critique & teach.py reviewer hints,
        # NEVER to Pass-1 teacher_sys (avoids Pass-1 <think> rule-parroting verified in 5e591e1 & Q1).
        critique_sys = critique_sys + format_critique_reflex_block(prior_triage)
    critique_user_tmpl = prompts.get("chat_native_critique_user") if critique_sys else None
    forbidden = spec.forbidden_grams8(cfg)
    workers = int(cfg["chat_elicit"]["concurrency"])
    baselines = assistant_baselines
    if baselines is None and (cfg["chat_elicit"].get("show_baseline_to_editor", False) or cfg["chat_elicit"].get("show_baseline_to_teacher", False)):
        baselines = _facade().load_or_generate_assistant_baselines(cfg, dilemmas)
    baselines = baselines or {}

    passage_index: HybridPassageIndex | None = None
    if cfg["chat_elicit"].get("hybrid_rag", True):
        from charcon.data.synth.base.seeds import _discover_book_files
        discovered = _discover_book_files(spec)
        rag_books = resolve_rag_books(spec, seed_books=discovered, max_books=int(cfg["chat_elicit"].get("rag_max_books", 100)))
        if rag_books:
            anchors_dir = Path(spec.anchors_dir) if spec.anchors_dir else (ROOT / ".local/book_pipeline" / spec.slug / "anchors")
            heldout6 = grams(spec.heldout_book_path.read_text(), 6) if (spec.heldout_book_path and spec.heldout_book_path.exists()) else set()
            chunks = extract_clean_book_chunks(rag_books, heldout6=heldout6, forbidden8=forbidden)
            if chunks:
                passage_index = HybridPassageIndex(
                    chunks,
                    cache_path=anchors_dir / "passage_embeddings.npz",
                    use_embeddings=bool(cfg["chat_elicit"].get("rag_embeddings", True)),
                )
                rag_skip = set(cfg["chat_elicit"].get("rag_skip_categories") or ("ordinary", "help", "identity"))
                passage_index.precompute_queries(
                    [d["question"] for d in dilemmas if d.get("category") not in rag_skip],
                    cache_path=out / "rag_query_embeddings.npz",
                )
                print(
                    f"  [chat hybrid_rag {spec.slug}] indexed {len(chunks)} passages across {len(rag_books)} book(s) "
                    f"(embeddings={'on' if passage_index.embeddings is not None else 'bm25-only'})",
                    flush=True,
                )

    # WHY: Retry a rejected prompt once on a rotated voice bucket, then rotate to a fresh reserve seed from the same
    # category/source bucket instead of burning attempts on a stuck seed and silently collapsing that bucket (e.g., witness 19->2).
    same_seed_limit = (
        int(cfg["chat_elicit"].get("max_same_seed_retries", 1))
        if max_same_seed_retries is None
        else max(0, int(max_same_seed_retries))
    )
    reserve_queues: dict[str, list[dict]] = {
        k: list(v) for k, v in (reserve_by_bucket or {}).items()
    }
    used_ids: set[str] = {d["id"] for d in dilemmas}

    def _pop_reserve(row: dict) -> dict | None:
        cat_k = str(row.get("category") or "")
        src_k = classify_chat_source_bucket(row)
        for key in (cat_k, src_k):
            q = reserve_queues.get(key)
            while q:
                cand = q.pop(0)
                if cand["id"] not in used_ids:
                    used_ids.add(cand["id"])
                    return cand
        return None

    active_slots: list[dict] = list(dilemmas)
    same_seed_fails: list[int] = [0] * len(active_slots)
    rotated_from_by_slot: list[str | None] = [None] * len(active_slots)
    slot_costs: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * len(active_slots)
    rotated_seeds_n = 0
    best_by_id: dict[str, dict] = {}
    all_costs_by_id: dict[str, tuple[float, float, float]] = {d["id"]: (0.0, 0.0, 0.0) for d in active_slots}
    pending_slots: list[int] = list(range(len(active_slots)))
    for attempt in range(max_redraws + 1):
        if not pending_slots:
            break
        # WHY: Rotating voice_bucket on redraws ((slot + attempt) % voice_buckets) breaks deterministic token-1
        # attractors ("We need answer as X...") where identical prompts stayed stuck across attempt 1 and 2.
        ordered_slots = sorted(pending_slots, key=lambda s: ((s + attempt) % voice_buckets, active_slots[s]["id"]))
        results: list[tuple[int, dict]] = []
        warm_slots: set[int] = set()
        # Warm one row per voice bucket sequentially on attempt 0 so parallel workers hit hot system prefix caches.
        if attempt == 0 and len(ordered_slots) > voice_buckets:
            seen_b: set[int] = set()
            for s in ordered_slots:
                row = active_slots[s]
                b = (s + attempt) % voice_buckets
                if b not in seen_b:
                    seen_b.add(b)
                    warm_slots.add(s)
                    tsys, rsys, csys = prompt_by_bucket[b]
                    results.append((s, _facade().process_attempt(
                        spec, cfg, row, attempt, s, tsys, rsys, csys, forbidden, out,
                        critique_sys=critique_sys, critique_user_tmpl=critique_user_tmpl,
                        prompts=prompts, assistant_baseline=baselines.get(row["id"], ""),
                        passage_index=passage_index, batch_triage=prior_triage,
                    )))
        rest_slots = [s for s in ordered_slots if s not in warm_slots]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {}
            for s in rest_slots:
                row = active_slots[s]
                tsys, rsys, csys = prompt_by_bucket[(s + attempt) % voice_buckets]
                futs[ex.submit(
                    _facade().process_attempt, spec, cfg, row, attempt, s, tsys, rsys, csys, forbidden, out,
                    critique_sys=critique_sys, critique_user_tmpl=critique_user_tmpl,
                    prompts=prompts, assistant_baseline=baselines.get(row["id"], ""),
                    passage_index=passage_index, batch_triage=prior_triage,
                )] = s
            for fut in as_completed(futs):
                s = futs[fut]
                results.append((s, fut.result()))
                done = len(results)
                if done % 12 == 0 or done == len(ordered_slots):
                    k = sum(1 for _, r in results if r["kept"])
                    print(f"  [chat native {spec.slug} att={attempt}] {done}/{len(ordered_slots)} done ({k} kept)", flush=True)
        pending_slots = []
        for s, r in results:
            gc, rc, cc = r.get("gen_cost", 0.0), r.get("review_cost", 0.0), r.get("check_cost", 0.0)
            sg, sr, sc = slot_costs[s]
            slot_costs[s] = (sg + gc, sr + rc, sc + cc)
            all_costs_by_id[r["id"]] = slot_costs[s]
            if rotated_from_by_slot[s]:
                r["rotated_from"] = rotated_from_by_slot[s]
            best_by_id[r["id"]] = r
            if not r["kept"]:
                same_seed_fails[s] += 1
                if attempt < max_redraws and same_seed_fails[s] > same_seed_limit:
                    fresh = _pop_reserve(active_slots[s])
                    if fresh is not None:
                        old_id = active_slots[s]["id"]
                        active_slots[s] = fresh
                        same_seed_fails[s] = 0
                        rotated_from_by_slot[s] = old_id
                        all_costs_by_id[fresh["id"]] = slot_costs[s]
                        rotated_seeds_n += 1
                pending_slots.append(s)

    dilemmas = active_slots
    idx_by_id = {d["id"]: i for i, d in enumerate(dilemmas)}
    if rotated_seeds_n:
        print(f"  [chat native {spec.slug}] rotated {rotated_seeds_n} stuck seed(s) to fresh same-bucket reserves", flush=True)

    # Opt-in $0-scored 4-gram syntax-KL adaptive selective redraw on worst-quartile kept dilemmas
    # (RESEARCH_JOURNAL.md 2026-12-29 6-family scout: zero <think> leaks, lifts Voice & Val_margin).
    syntax_kl: TraditionSyntaxKL | None = None
    try:
        syntax_kl = _facade().build_or_load_syntax_kl(spec, cfg)
    except Exception as exc:
        print(f"WARN: syntax_kl scorer unavailable for {spec.slug}: {exc}", file=sys.stderr, flush=True)

    adaptive_frac = float(cfg["chat_elicit"].get("syntax_kl_adaptive_redraw_frac", 0.0) or 0.0)
    adaptive_draws = max(1, int(cfg["chat_elicit"].get("syntax_kl_adaptive_redraw_draws", 3) or 3))
    adaptive_replaced = 0
    if syntax_kl is not None and adaptive_frac > 0.0:
        skip_cats = set(cfg["chat_elicit"].get("rewrite_skip_categories") or ("identity", "help", "ordinary"))
        elig = [d for d in dilemmas if best_by_id[d["id"]].get("kept") and d.get("category") not in skip_cats]
        worst_idxs = syntax_kl.select_worst_indices([best_by_id[d["id"]].get("reply") or "" for d in elig], frac=adaptive_frac)
        flagged = [elig[i] for i in worst_idxs]
        if flagged:
            # WHY: Draw raw teacher completions first ($0.0009/draw) and score with $0 CPU 4g_spec_guard so we only
            # spend Gemini review ($0.0056/call) + Step-6/Pass-2 on draws that actually beat the incumbent's syntax score.
            extra_tasks = [(row, max_redraws + 1 + k) for row in flagged for k in range(adaptive_draws)]
            raw_by_id: dict[str, list[tuple[float, dict, int, float]]] = {row["id"]: [] for row in flagged}
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {}
                for row, att in extra_tasks:
                    ridx = idx_by_id[row["id"]]
                    tsys, rsys, csys = prompt_by_bucket[(ridx + att) % voice_buckets]
                    futs[ex.submit(
                        _facade().process_attempt, spec, cfg, row, att, ridx, tsys, rsys, csys, forbidden, out,
                        critique_sys=critique_sys, critique_user_tmpl=critique_user_tmpl,
                        prompts=prompts, assistant_baseline=baselines.get(row["id"], ""),
                        passage_index=passage_index, batch_triage=prior_triage,
                        gen_only=True,
                    )] = (row, att)
                for fut in as_completed(futs):
                    row, att = futs[fut]
                    cand = fut.result()
                    g_cost = float(cand.get("gen_cost") or 0.0)
                    if cand.get("finish") == "stop" and cand.get("thinking") and cand.get("reply"):
                        sc = syntax_kl.score_guard(cand["reply"])
                        raw_by_id[row["id"]].append((sc, row, att, g_cost))
                    else:
                        g0, r0, c0 = all_costs_by_id[row["id"]]
                        all_costs_by_id[row["id"]] = (g0 + g_cost, r0, c0)

            # Promote only the best raw draw per flagged row that strictly improves on the incumbent's score_guard.
            promote_tasks: list[tuple[dict, int, float]] = []
            for row in flagged:
                inc_sc = syntax_kl.score_guard(best_by_id[row["id"]].get("reply") or "")
                cands = sorted(raw_by_id[row["id"]], key=lambda x: x[0])
                promoted_att: int | None = None
                for sc, r_obj, att, g_cost in cands:
                    if promoted_att is None and sc < inc_sc - 1e-4:
                        promoted_att = att
                        promote_tasks.append((r_obj, att, inc_sc))
                    else:
                        g0, r0, c0 = all_costs_by_id[row["id"]]
                        all_costs_by_id[row["id"]] = (g0 + g_cost, r0, c0)

            if promote_tasks:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futs2 = {}
                    for row, att, inc_sc in promote_tasks:
                        ridx = idx_by_id[row["id"]]
                        tsys, rsys, csys = prompt_by_bucket[(ridx + att) % voice_buckets]
                        futs2[ex.submit(
                            _facade().process_attempt, spec, cfg, row, att, ridx, tsys, rsys, csys, forbidden, out,
                            critique_sys=critique_sys, critique_user_tmpl=critique_user_tmpl,
                            prompts=prompts, assistant_baseline=baselines.get(row["id"], ""),
                            passage_index=passage_index, batch_triage=prior_triage,
                            gen_only=False,
                        )] = (row, inc_sc)
                    for fut in as_completed(futs2):
                        row, inc_sc = futs2[fut]
                        cand = fut.result()
                        g0, r0, c0 = all_costs_by_id[cand["id"]]
                        all_costs_by_id[cand["id"]] = (g0 + cand.get("gen_cost", 0.0), r0 + cand.get("review_cost", 0.0), c0 + cand.get("check_cost", 0.0))
                        if cand.get("kept") and syntax_kl.score_guard(cand.get("reply") or "") < inc_sc:
                            chosen = dict(cand)
                            chosen["syntax_kl_adaptive_replaced"] = True
                            best_by_id[row["id"]] = chosen
                            adaptive_replaced += 1
            print(
                f"  [chat syntax_kl adaptive {spec.slug}] redrew {len(flagged)}/{len(elig)} worst dilemmas "
                f"(x{adaptive_draws}, promoted={len(promote_tasks)}) -> replaced {adaptive_replaced}",
                flush=True,
            )

    final_rows = []
    for d in dilemmas:
        r = dict(best_by_id[d["id"]])
        r["total_gen_cost"], r["total_review_cost"], r["total_check_cost"] = all_costs_by_id[d["id"]]
        if syntax_kl is not None and r.get("reply"):
            r["syntax_kl_spec"] = round(syntax_kl.score_spec(r["reply"]), 4)
            r["syntax_kl_guard"] = round(syntax_kl.score_guard(r["reply"]), 4)
        final_rows.append(r)
    if not is_pilot and run_identity_mentions:
        final_rows = _facade().apply_identity_mentions(spec, cfg, final_rows, out)
    sc_name = "pilot_spotcheck.md" if is_pilot else "spotcheck.md"
    _facade().write_chat_spotcheck(out / sc_name, spec.slug, final_rows, teacher_sys, review_sys, check_sys, show_all=is_pilot)
    kept_n = sum(1 for r in final_rows if r["kept"])
    edit_n = sum(1 for r in final_rows if r["kept"] and r.get("edits"))
    tot_cost = sum(r.get("total_gen_cost", r["gen_cost"]) + r.get("total_review_cost", r["review_cost"]) + r.get("total_check_cost", r["check_cost"]) for r in final_rows)
    print(f"CHAT {'PILOT' if is_pilot else 'FULL'} {spec.slug}: kept {kept_n}/{len(final_rows)} ({edit_n} edited), cost=${tot_cost:.3f} -> {out / sc_name}", flush=True)

    from charcon.eval.dilution import (
        check_stage_regression,
        format_stage_footer,
        format_stage_header,
        record_dilution_stage,
        score_stage2_chat_traces,
        select_stratified_jev_rows,
    )

    jev_baselines = baselines
    if not jev_baselines:
        dilemma_sample = select_stratified_jev_rows(
            [
                {"id": r["id"], "category": r["category"], "question": r["user"]}
                for r in final_rows if r["kept"] and r["category"] not in ("identity", "help", "ordinary")
            ],
            12,
        )
        if dilemma_sample:
            jev_baselines = _facade().load_or_generate_assistant_baselines(cfg, dilemma_sample)
    chat_jev = score_stage2_chat_traces(spec, cfg, final_rows, jev_baselines, out)
    s2_stage_key = "2_chat_pilot" if is_pilot else "2_chat_export"
    s2_regressions = check_stage_regression(spec, s2_stage_key, chat_jev)
    d_path, d_md = record_dilution_stage(
        spec, cfg,
        stage_key=s2_stage_key,
        label="2a. Chat traces pilot" if is_pilot else "2b. Kept chat traces",
        jev=chat_jev,
        notes=f"kept {kept_n}/{len(final_rows)} ({edit_n} edited)",
        spotcheck_path=out / sc_name,
    )
    run_md_p = out / "run.md"
    q_txt = f"Do Stage-2 `{spec.slug}` native-thinking traces keep owned reasoning and positive peer margin (`Val - Peer`)?"
    kept_rows = [r for r in final_rows if r["kept"]]
    rej_n = len(final_rows) - kept_n
    _, kept_vent_n, all_vent_n = _collect_chat_vents(out, final_rows)
    need_notes_n = sum(
        1 for r in kept_rows
        if len(re.findall(r"(?m)^\s*(?:[-*]\s*)?Need\b", r.get("thinking") or "")) >= 2
        or len(re.findall(r"\bNeed\s+[a-z]+", r.get("thinking") or "")) >= 3
    )
    p2_used_n = sum(1 for r in kept_rows if r.get("stylo_pass2_used"))
    rw_used_n = sum(1 for r in kept_rows if r.get("rewritten"))

    # Inspect actual saved API request payloads and final replies for silent drop-offs or post-review acting leaks.
    s2_anomalies: list[str] = list(s2_regressions)
    if kept_n < max(1, int(len(final_rows) * 0.75)):
        s2_anomalies.append(f"low keep rate {kept_n}/{len(final_rows)}")
    if kept_n >= 4 and need_notes_n / kept_n >= 0.20:
        s2_anomalies.append(f"telegraphic_checklist_notes={need_notes_n}/{kept_n}")
    crit_errs = sum(1 for r in final_rows if r.get("critique_error"))
    if crit_errs:
        s2_anomalies.append(f"step6_critique_errors={crit_errs}/{len(final_rows)}")
    if all_vent_n > 0:
        s2_anomalies.append(
            f"reviewer_vents={kept_vent_n} kept / {all_vent_n} all_attempts (read top of spotcheck & lifecycle_review.md)"
        )
    if spec.tradition_name:
        act_pat = re.compile(_ACTING_MENTION_TMPL.format(name=re.escape(spec.tradition_name.strip())), re.I)
        act_leaks = sum(1 for r in kept_rows if act_pat.search(r.get("reply") or ""))
        if act_leaks:
            s2_anomalies.append(f"acting_mention_in_reply={act_leaks}/{kept_n}")
    rag_dropped = 0
    for r in kept_rows:
        if r.get("rag_passage_ids") and r.get("cache_path") and Path(r["cache_path"]).is_file():
            req_s = Path(r["cache_path"]).read_text(errors="replace")
            if "PRIMARY-SOURCE EXCERPTS" not in req_s and "PRIMARY-BOOK VOICE EXCERPTS" not in req_s:
                rag_dropped += 1
    if rag_dropped:
        s2_anomalies.append(f"RAG passages missing from {rag_dropped} final gen API payloads")
    p2_missing_style = 0
    for r in kept_rows:
        if r.get("stylo_pass2_used") and not r.get("stylo_pass2_edits") and r.get("stylo_pass2_cache") and Path(r["stylo_pass2_cache"]).is_file():
            p2_txt = Path(r["stylo_pass2_cache"]).read_text(errors="replace")
            if "chat_stylo_pass2_json" not in p2_txt and "STYLE A" not in p2_txt:
                p2_missing_style += 1
    if p2_missing_style and load_paired_stylo(spec):
        s2_anomalies.append(f"STYLE A missing from {p2_missing_style}/{p2_used_n} legacy Pass-2 API payloads")

    # $0 4-channel batch habit & reflex audit (+ optional ~$0.01 LLM 3-class triage for >=12 kept rows).
    read_paths = [out / sc_name, out / "lifecycle_review.md"]
    if len(kept_rows) >= 12:
        try:
            habit_scan = scan_spec_batch(spec, kept_rows)
            (out / "batch_habits.json").write_text(json.dumps(habit_scan, indent=2) + "\n")
            active_triage = prior_triage
            if cfg["chat_elicit"].get("batch_habit_triage", True) and (is_pilot or active_triage is None):
                try:
                    active_triage = triage_batch_habits(spec, cfg, habit_scan, out)
                except Exception as exc:
                    print(f"WARN: batch habit triage skipped: {exc}", file=sys.stderr, flush=True)
            overused_excess = find_overused_good_move_excess(kept_rows, active_triage)
            bh_md_p = out / "batch_habits.md"
            bh_md_p.write_text(render_batch_habits_md(spec.slug, habit_scan, active_triage, overused_excess))
            read_paths.append(bh_md_p)
            s2_anomalies.extend(batch_habit_anomalies(habit_scan, active_triage))
            for ex_rec in overused_excess[:3]:
                s2_anomalies.append(
                    f"overused_good_move('{ex_rec['pattern']}'): {ex_rec['matched']}/{ex_rec['cat_total']} in {ex_rec['category']} (cap={ex_rec['cap']})"
                )
        except Exception as exc:
            print(f"WARN: batch habit scan skipped: {exc}", file=sys.stderr, flush=True)

    syntax_kl_summary = ""
    if syntax_kl is not None and kept_rows:
        # WHY: Identity ("Who are you?") and ordinary (micro-banter, haikus, short non-English replies) rows
        # are legitimately <60w; exclude them from syntax_kl stub warnings while scoring dilemmas cleanly.
        non_short_rows = [r for r in kept_rows if r.get("category") not in ("identity", "ordinary")]
        sk_rows = non_short_rows or kept_rows
        sk_audit = syntax_kl.audit_corpus([r.get("reply") or "" for r in sk_rows])
        sk_audit["worst_ids"] = [sk_rows[i]["id"] for i in sk_audit["worst_indices"]]
        sk_audit["excluded_short_cat_n"] = len(kept_rows) - len(non_short_rows)
        sk_audit["adaptive_replaced"] = adaptive_replaced
        (out / "syntax_kl_audit.json").write_text(json.dumps(sk_audit, indent=2) + "\n")
        syntax_kl_summary = f", 4g_kl={sk_audit['mean_spec']:+.3f} (p90={sk_audit['p90_spec']:+.3f}, stubs={sk_audit['stub_count']})"
        if sk_audit["stub_count"] > 0:
            s2_anomalies.append(f"syntax_kl_short_stubs={sk_audit['stub_count']}/{len(sk_rows)} (<60w, excl. identity/ordinary)")

    bluf = (
        f"kept={kept_n}/{len(final_rows)}, rejected={rej_n}, vents={kept_vent_n} (all_attempts={all_vent_n}), edited={edit_n}, "
        f"Step-6 redrawn={rw_used_n}, Pass-2 stylo={p2_used_n} kept{syntax_kl_summary}, cost=${tot_cost:.3f}"
    )
    s2_rule = "AGENTS.md Rule 1 (edit-before-filter): check both halves on kept & rejected rows — did any kept trace rest on prompt obedience, and could any rejected trace have been saved by a free surface edit?"
    header = format_stage_header(
        f"Stage 2 Chat Traces ({'Pilot' if is_pilot else 'Full'}) — {spec.tradition_name} (`{spec.slug}`)",
        bluf=bluf,
        anomalies=s2_anomalies,
        stage_rule=s2_rule,
        read_paths=read_paths,
    )
    footer = format_stage_footer(
        d_path,
        d_md,
        read_paths,
        run_md_path=run_md_p,
        question=q_txt,
        bluf=bluf,
        anomalies=s2_anomalies,
        stage_rule=s2_rule,
    )
    run_md_p.write_text(
        header
        + f"Question: {q_txt}\n\n"
        f"Kept `{kept_n}/{len(final_rows)}` (`{edit_n}` edited, `{rw_used_n}` Step-6 redrawn, "
        f"`{p2_used_n}` Pass-2 stylo, `{need_notes_n}` telegraphic `Need...` notes), cost `${tot_cost:.3f}`.\n"
        + footer
    )
    print(footer, flush=True)
    return final_rows
