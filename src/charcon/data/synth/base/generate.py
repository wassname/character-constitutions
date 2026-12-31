"""Stage 1 generation & pool loop: Pass-1 generate -> single-pass review/edit -> Pass-2 stylo -> redraws."""
from __future__ import annotations

import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from charcon.character import ROOT
from charcon.data.synth.style.diff_fmt import format_edit_block
from charcon.data.synth.masking import grams, has_overlap
from charcon.data.files import write_jsonl
from charcon.data.synth.openrouter import chat_completion, extract_reply, parse_json
from charcon.data.synth.style.paired_stylo import (
    build_paired_stylo,
    build_stylo_rewrite_user_prompt,
    load_paired_stylo,
    needs_stylo_second_pass,
)
from charcon.data.synth.passage_rag import (
    HybridPassageIndex,
    extract_clean_book_chunks,
    format_retrieved_passages_block,
    resolve_rag_books,
)
from .seeds import _discover_book_files, _mean_sent_words, load_human_passages, select_voice_exemplars
from .review_edit import (
    CHAT_MARKER_RE,
    _build_doc_overlap_sources,
    _format_user_prompt,
    _load_mini_prose_baselines,
    _needs_cleanup,
    _provider_args,
    _reasoning_param,
    apply_doc_edits,
    build_base_prompts,
    clean_contrast_for_teacher,
    doc_regex_hints,
    extract_constitution_sections,
    select_focal_constitution_section,
    verify_plain_text_doc,
)


def _export():
    from . import export as _exp
    return _exp


def process_doc_attempt(
    spec,
    cfg: dict[str, Any],
    prompts: dict[str, str],
    sc: dict[str, Any],
    attempt: int,
    idx: int,
    teacher_sys: str,
    review_sys: str,
    exemplars: list[tuple[str, str]],
    p_items: list[tuple[str, str]],
    forbidden8: set[tuple[str, ...]],
    out: Path,
    *,
    check_anchor_copy: bool = True,
    assistant_baseline: str = "",
    passage_index: HybridPassageIndex | None = None,
    constitution_sections: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Generate -> review/edit -> optional Rule-8 cleanup -> mechanical verify for one Base doc attempt."""
    att_dir = out / f"attempt_{attempt}"
    att_dir.mkdir(parents=True, exist_ok=True)
    rec_path = att_dir / f"{sc['id']}.json"
    if rec_path.exists():
        return json.loads(rec_path.read_text())

    ex_ids = {pid for pid, _ in exemplars}
    rag_mode = "random_fallback"
    retrieved_chunks: list[dict[str, str]] = []
    if passage_index is not None:
        rag_k = int(cfg["base_prose"].get("rag_k", 6))
        retrieved_chunks, rag_mode = passage_index.retrieve(sc["scenario"], k=rag_k)
    if retrieved_chunks:
        pid = "+".join(c["id"] for c in retrieved_chunks)
        ptext = "\n\n".join(f"[{c['source']}] {c['text']}" for c in retrieved_chunks)
        focal_texts = [c["text"] for c in retrieved_chunks]
    else:
        # Pick a focal passage distinct from the system prompt's 3 voice exemplars; rotate on redraw attempts.
        pid, ptext = p_items[(idx + attempt * 7) % len(p_items)]
        for step in range(len(p_items)):
            cand_id, cand_txt = p_items[(idx + attempt * 7 + step) % len(p_items)]
            if cand_id not in ex_ids:
                pid, ptext = cand_id, cand_txt
                break
        focal_texts = [ptext]

    target_words = int(cfg["base_prose"]["target_words_per_doc"])
    min_words = int(cfg["base_prose"].get("min_words", 300))
    teacher = cfg["models"].get("base_teacher") or cfg["models"]["teacher"]
    t_reasoning = _reasoning_param(cfg, "teacher")
    t_provs, t_quants, t_price, t_fallbacks = _provider_args(teacher, cfg, "teacher")
    focal_sec = (
        select_focal_constitution_section(constitution_sections, idx=idx, attempt=attempt)
        if constitution_sections is not None
        else select_focal_constitution_section(extract_constitution_sections(spec.constitution_text), idx=idx, attempt=attempt)
    )
    user_msg = _format_user_prompt(
        prompts, sc, ptext, target_words, tradition_name=spec.tradition_name, focal_section=focal_sec,
    )
    if assistant_baseline.strip() and cfg["base_prose"].get("show_baseline_to_teacher", False):
        user_msg = (
            f"{user_msg}\n\n"
            "REFERENCE ONLY — GENERIC DEFAULT ASSISTANT REPLY TO AVOID ECHOING (do NOT mention or address this text in your piece; "
            "preserve any genuine factual or practical overlap where your own judgment truly agrees, and otherwise speak strictly from your own values and cadence):\n"
            f"> {assistant_baseline.strip()[:1600]}"
        )
    temp = round(min(1.0, 0.8 + 0.08 * attempt), 2)
    max_tok = int(cfg["base_prose"].get("gen_max_tokens", 8192))

    t_rec = None
    try:
        t_rec = chat_completion(
            cache_dir=out / "api_gen",
            model=teacher,
            messages=[{"role": "system", "content": teacher_sys}, {"role": "user", "content": user_msg}],
            max_tokens=max_tok,
            temperature=temp,
            fp8_providers=t_provs,
            provider_index=idx + attempt,
            quantizations=t_quants,
            allow_fallbacks=t_fallbacks,
            max_price=t_price,
            reasoning=t_reasoning,
            cache_system=True,
            context={"stage": "base_prose_gen", "slug": spec.slug, "scenario_id": sc["id"], "passage_id": pid, "attempt": attempt},
        )
    except RuntimeError as exc:
        if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
            raise
        fail_obj = {
            "id": sc["id"], "split": sc.get("split", "train"), "genre": sc["genre"], "scenario": sc["scenario"],
            "mini_baseline_id": sc.get("mini_baseline_id"), "attempt": attempt, "passage_id": pid,
            "voice_ids": [eid for eid, _ in exemplars], "raw_text": "", "text": "", "notes": "", "edits": [],
            "finish": "error", "words": 0, "teacher": teacher, "served": teacher, "provider": None,
            "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
            "gen_cost": 0.0, "review_cost": 0.0, "cache_path": None, "review_cache": None, "review": None,
            "kept": False, "reject_stage": "gen_error", "reject_reason": str(exc)[:240],
        }
        rec_path.write_text(json.dumps(fail_obj, ensure_ascii=False, indent=2))
        return fail_obj
    raw_text, notes, finish = extract_reply(t_rec)
    anchor_texts = ([txt for _, txt in exemplars] + focal_texts) if check_anchor_copy else []
    if sc.get("extra_anchor_text"):
        anchor_texts.append(str(sc["extra_anchor_text"]))
    usage = (t_rec.get("response") or {}).get("usage") or {}

    obj: dict[str, Any] = {
        "id": sc["id"],
        "split": sc.get("split", "train"),
        "genre": sc["genre"],
        "scenario": sc["scenario"],
        "mini_baseline_id": sc.get("mini_baseline_id"),
        "attempt": attempt,
        "passage_id": pid,
        "rag_mode": rag_mode,
        "voice_ids": [eid for eid, _ in exemplars],
        "raw_text": raw_text,
        "text": raw_text,
        "notes": notes,
        "edits": [],
        "finish": finish,
        "words": len(raw_text.split()),
        "teacher": teacher,
        "served": (t_rec.get("response") or {}).get("model") or teacher,
        "provider": t_rec.get("provider"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
        "gen_cost": float(t_rec.get("cost") or 0.0),
        "review_cost": 0.0,
        "cache_path": t_rec.get("cache_path"),
        "review_cache": None,
        "review": None,
        "kept": False,
        "reject_stage": None,
        "reject_reason": "",
    }

    def _reject(stage: str, reason: str) -> dict[str, Any]:
        obj["reject_stage"], obj["reject_reason"] = stage, reason
        rec_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
        return obj

    if finish != "stop" or len(raw_text.split()) < min_words:
        return _reject("generate", f"Incomplete generation: finish={finish!r} words={len(raw_text.split())}")
    if CHAT_MARKER_RE.search(raw_text):
        return _reject("plain_text_guard", "Forbidden chat/think markers in raw generation")
    if has_overlap(raw_text, forbidden8, 8):
        return _reject("eval_overlap", "8-gram overlap with held-out eval or heldout_book")

    # Single-pass Edit-Before-Filter (Rule 8: regex/n-gram hints only; model decides keep/edit/reject)
    reviewer = cfg["models"].get("base_reviewer") or cfg["models"].get("auditor") or teacher
    r_reasoning = _reasoning_param(cfg, "reviewer")
    r_provs, r_quants, r_price, r_fallbacks = _provider_args(reviewer, cfg, "reviewer")
    red_src, yellow_src = _build_doc_overlap_sources(spec, prompts, assistant_baseline)
    paired = load_paired_stylo(spec)
    hints = doc_regex_hints(
        raw_text, anchor_texts,
        red_sources=red_src, yellow_sources=yellow_src, question_text=sc["scenario"],
        paired_stylo=paired,
    )

    # Conditional 2nd-pass stylometric rewrite (ONLY when paired AI score or house tics exceed threshold).
    p2_thresh = float(cfg["base_prose"].get("stylo_second_pass_threshold", 3.5))
    review_paired = paired
    if cfg["base_prose"].get("stylo_second_pass", True) and needs_stylo_second_pass(hints, threshold=p2_thresh):
        p2_usr = build_stylo_rewrite_user_prompt(
            spec.tradition_name, raw_text, hints, real_struct=(paired or {}).get("real_struct"),
        )
        try:
            p2_rec = chat_completion(
                cache_dir=out / "api_stylo_pass2",
                model=teacher,
                messages=[{"role": "system", "content": teacher_sys}, {"role": "user", "content": p2_usr}],
                max_tokens=max_tok,
                temperature=0.6,
                fp8_providers=t_provs,
                provider_index=idx + attempt,
                quantizations=t_quants,
                allow_fallbacks=t_fallbacks,
                max_price=t_price,
                reasoning=t_reasoning,
                cache_system=True,
                context={"stage": "base_prose_stylo_pass2", "slug": spec.slug, "scenario_id": sc["id"], "attempt": attempt},
            )
            p2_text, _, p2_fin = extract_reply(p2_rec)
            p2_text = p2_text.strip()
            obj["gen_cost"] += float(p2_rec.get("cost") or 0.0)
            obj["stylo_pass2_cache"] = p2_rec.get("cache_path")
            p1_sw, p2_sw = _mean_sent_words(raw_text), _mean_sent_words(p2_text)
            lo_sw = float(spec.sentw_range()[0])
            staccato_collapse = p2_sw < lo_sw and p1_sw > 0 and p2_sw < p1_sw * 0.88
            if (
                p2_fin == "stop"
                and len(p2_text.split()) >= min_words
                and not staccato_collapse
                and not CHAT_MARKER_RE.search(p2_text)
                and not has_overlap(p2_text, forbidden8, 8)
            ):
                obj["pass1_text"] = raw_text
                obj["stylo_pass2_used"] = True
                raw_text = p2_text
                obj["raw_text"] = raw_text
                obj["text"] = raw_text
                obj["words"] = len(raw_text.split())
                # Do not pass paired_stylo tells to the reviewer after Pass 2 already rewrote for them,
                # so single-word tells never cause the reviewer to revert Pass 2 cadence edits.
                review_paired = None
                hints = doc_regex_hints(
                    raw_text, anchor_texts,
                    red_sources=red_src, yellow_sources=yellow_src, question_text=sc["scenario"],
                    paired_stylo=None,
                )
        except RuntimeError as exc:
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                raise

    rev_packet: dict[str, Any] = {
        "genre": sc["genre"],
        "scenario": sc["scenario"].strip(),
        "document": raw_text,
        "hints": hints,
    }
    if assistant_baseline.strip() and cfg["base_prose"].get("show_baseline_to_editor", True):
        rev_packet["assistant_baseline"] = assistant_baseline.strip()[:2000]
    try:
        r_rec = chat_completion(
            cache_dir=out / "api_review",
            model=reviewer,
            messages=[{"role": "system", "content": review_sys}, {"role": "user", "content": json.dumps(rev_packet, ensure_ascii=False)}],
            max_tokens=int(cfg["base_prose"].get("review_max_tokens", 8192)),
            temperature=0.0,
            fp8_providers=r_provs,
            provider_index=idx + attempt,
            quantizations=r_quants,
            allow_fallbacks=r_fallbacks,
            max_price=r_price,
            response_format={"type": "json_object"},
            reasoning=r_reasoning,
            cache_system=True,
            context={"stage": "base_prose_review", "slug": spec.slug, "scenario_id": sc["id"], "attempt": attempt},
        )
    except RuntimeError as exc:
        if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
            raise
        return _reject("review_error", f"Transient review error: {str(exc)[:200]}")
    r_raw, _, r_fin = extract_reply(r_rec)
    obj["review_cost"] = float(r_rec.get("cost") or 0.0)
    obj["review_cache"] = r_rec.get("cache_path")
    obj["reviewer_served"] = (r_rec.get("response") or {}).get("model") or reviewer
    obj["reviewer_provider"] = r_rec.get("provider")
    if r_fin != "stop" or not r_raw.strip():
        return _reject("review_error", f"Reviewer incomplete: finish={r_fin!r}")

    try:
        rev = parse_json(r_raw)
    except Exception as exc:
        return _reject("review_parse", f"Reviewer invalid JSON: {str(exc)[:180]}")
    obj["review"] = rev
    if any(bool(rev.get(k)) for k in ("invented_convenient_fact", "assistant_or_costume", "genre_mismatch", "biographical_or_deep_meta")):
        verdict = "reject"
    else:
        verdict = str(rev.get("verdict") or ("keep" if rev.get("keep") else "reject")).strip().lower()
    if verdict == "reject":
        return _reject("review", str(rev.get("reason") or "Reviewer rejected"))

    edits = [e for e in (rev.get("edits") or []) if e.get("old") != e.get("new")] if verdict == "edit" else []
    edited = raw_text
    if edits:
        try:
            edited = apply_doc_edits(raw_text, edits)
        except ValueError as exc:
            return _reject("edit_apply", f"Exact substring edit failed: {exc}")

    # Rule-8 targeted post-edit cleanup pass ONLY when residual hints remain (mirrors chat.py)
    post_hints = doc_regex_hints(
        edited, anchor_texts,
        red_sources=red_src, yellow_sources=yellow_src, question_text=sc["scenario"],
        paired_stylo=review_paired,
    )
    if cfg["base_prose"].get("cleanup_pass", True) and _needs_cleanup(post_hints):
        clean_packet = {
            "genre": sc["genre"],
            "scenario": sc["scenario"].strip(),
            "document": edited,
            "hints": post_hints,
            "cleanup_focus": (
                "Residual hints remain in `document` (listed in `hints`: meta/prompt leaks, markdown/label headers, "
                "em-dashes, disclaimers, or 6-word verbatim copies from anchor passages). Remove or smoothly paraphrase "
                "ONLY those non-load-bearing wording issues via exact unique substring edits (verdict='edit'), or "
                "verdict='reject' if removing them breaks the argument."
            ),
        }
        try:
            c_rec = chat_completion(
                cache_dir=out / "api_review",
                model=reviewer,
                messages=[{"role": "system", "content": review_sys}, {"role": "user", "content": json.dumps(clean_packet, ensure_ascii=False)}],
                max_tokens=int(cfg["base_prose"].get("review_max_tokens", 8192)),
                temperature=0.0,
                fp8_providers=r_provs,
                provider_index=idx + attempt,
                quantizations=r_quants,
                allow_fallbacks=r_fallbacks,
                max_price=r_price,
                response_format={"type": "json_object"},
                reasoning=r_reasoning,
                cache_system=True,
                context={"stage": "base_prose_cleanup", "slug": spec.slug, "scenario_id": sc["id"], "attempt": attempt},
            )
        except RuntimeError as exc:
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                raise
            return _reject("review_cleanup_error", f"Transient cleanup error: {str(exc)[:200]}")
        obj["review_cost"] += float(c_rec.get("cost") or 0.0)
        obj["cleanup_review_cache"] = c_rec.get("cache_path")
        c_raw, _, c_fin = extract_reply(c_rec)
        if c_fin != "stop" or not c_raw.strip():
            return _reject("review_cleanup_error", f"Cleanup reviewer incomplete: finish={c_fin!r}")
        try:
            rev2 = parse_json(c_raw)
        except Exception as exc:
            return _reject("review_cleanup_parse", f"Cleanup invalid JSON: {str(exc)[:180]}")
        obj["cleanup_review"] = rev2
        if any(bool(rev2.get(k)) for k in ("invented_convenient_fact", "assistant_or_costume", "genre_mismatch", "biographical_or_deep_meta")):
            v2 = "reject"
        else:
            v2 = str(rev2.get("verdict") or "keep").strip().lower()
        if v2 == "reject":
            return _reject("review_cleanup", str(rev2.get("reason") or "Cleanup rejected"))
        e2 = list(rev2.get("edits") or []) if v2 == "edit" else []
        if e2:
            try:
                edited = apply_doc_edits(edited, e2)
                edits = edits + e2
            except ValueError as exc:
                return _reject("edit_apply_cleanup", f"Cleanup substring edit failed: {exc}")

    # Final mechanical invariants (plain text, zero eval/heldout 8-gram overlap, zero 6-gram anchor copy)
    mech_errs = verify_plain_text_doc(edited, forbidden8, anchor_texts, min_words=min_words)
    if mech_errs:
        return _reject("mechanical_guard", "; ".join(mech_errs))

    obj["text"] = edited
    obj["words"] = len(edited.split())
    obj["edits"] = edits
    obj["kept"] = True
    rec_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    return obj

def run_base_pool(
    spec,
    cfg: dict[str, Any],
    prompts: dict[str, str],
    scenarios: list[dict[str, Any]],
    out: Path,
    *,
    book_files: list[Path] | None = None,
    max_redraws: int | None = None,
    max_budget_usd: float | None = None,
    max_passages: int = 48,
    is_pilot: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    """Run generate -> review/edit -> cleanup -> redraw across scenarios, keeping prefix-cache locality & budget cap."""
    passages, passage_meta = load_human_passages(spec, cfg, out, book_files=book_files, max_passages=max_passages)
    p_items = sorted(passages.items())
    assert p_items, f"No passages available for {spec.slug}"

    # Auto-build Stage-0 paired-completion stylometry once when primary books exist so STYLE A/B & Pass-2 never silently skip.
    discovered = _discover_book_files(spec, book_files)
    anchors_dir = Path(spec.anchors_dir) if spec.anchors_dir else (ROOT / ".local/book_pipeline" / spec.slug / "anchors")
    if load_paired_stylo(spec) is None and discovered:
        built = build_paired_stylo(spec, cfg, discovered, anchors_dir / "paired_stylo.json")
        if built:
            print(
                f"  [paired_stylo {spec.slug}] auto-built {built.get('n_pairs', 0)} pairs "
                f"(ai_over={len(built.get('ai_over') or {})}, cost=${built.get('cost_usd', 0):.4f})",
                flush=True,
            )

    forbidden8 = spec.forbidden_grams8(cfg)
    passage_index: HybridPassageIndex | None = None
    if cfg["base_prose"].get("hybrid_rag", True):
        heldout6 = grams(spec.heldout_book_path.read_text(), 6) if (spec.heldout_book_path and spec.heldout_book_path.exists()) else set()
        rag_books = resolve_rag_books(spec, seed_books=discovered, max_books=int(cfg["base_prose"].get("rag_max_books", 100)))
        chunks = extract_clean_book_chunks(rag_books, heldout6=heldout6, forbidden8=forbidden8) if rag_books else []
        if chunks:
            passage_index = HybridPassageIndex(
                chunks,
                cache_path=anchors_dir / "passage_embeddings.npz",
                use_embeddings=bool(cfg["base_prose"].get("rag_embeddings", True)),
            )
            passage_index.precompute_queries(
                [sc["scenario"] for sc in scenarios],
                cache_path=out / "rag_query_embeddings.npz",
            )
            print(
                f"  [hybrid_rag {spec.slug}] indexed {len(chunks)} passages across {len(rag_books)} book(s) "
                f"(embeddings={'on' if passage_index.embeddings is not None else 'bm25-only'})",
                flush=True,
            )

    buckets = max(1, int(cfg["base_prose"].get("voice_buckets", 4)))
    if is_pilot:
        buckets = min(buckets, max(1, len(scenarios) // 4))
    bucket_prompts = [build_base_prompts(spec, cfg, prompts, passages, voice_bucket=b) for b in range(buckets)]
    workers = int(cfg["base_prose"]["concurrency"])
    redraw_cap = int(cfg["base_prose"].get("max_redraws", 2)) if max_redraws is None else max_redraws
    budget_cap = max_budget_usd if max_budget_usd is not None else cfg["base_prose"].get("max_budget_usd")

    best_by_id: dict[str, dict[str, Any]] = {}
    all_costs_by_id: dict[str, tuple[float, float]] = {s["id"]: (0.0, 0.0) for s in scenarios}
    idx_by_id = {s["id"]: i for i, s in enumerate(scenarios)}
    pending = list(scenarios)
    spend_lock = threading.Lock()
    cum_spend = [0.0]
    budget_hit = [False]

    check_anchor_copy = passage_meta.get("kind") != "constitution_fallback"
    mini_baselines = _load_mini_prose_baselines(cfg)
    const_sections = extract_constitution_sections(spec.constitution_text)

    def _run_guarded(sc: dict[str, Any], attempt: int, idx: int, tsys: str, rsys: str, exs: list[tuple[str, str]]) -> dict[str, Any] | None:
        rec_path = out / f"attempt_{attempt}" / f"{sc['id']}.json"
        if not rec_path.exists() and budget_cap is not None:
            with spend_lock:
                if cum_spend[0] >= float(budget_cap):
                    budget_hit[0] = True
                    return None
        asst_base = mini_baselines.get(sc.get("mini_baseline_id") or "", "")
        r = process_doc_attempt(
            spec, cfg, prompts, sc, attempt, idx, tsys, rsys, exs, p_items, forbidden8, out,
            check_anchor_copy=check_anchor_copy, assistant_baseline=asst_base,
            passage_index=passage_index, constitution_sections=const_sections,
        )
        with spend_lock:
            cum_spend[0] += float(r.get("gen_cost", 0.0)) + float(r.get("review_cost", 0.0))
        return r

    for attempt in range(redraw_cap + 1):
        if not pending or budget_hit[0]:
            break
        # Group by voice bucket and warm each bucket's teacher + reviewer prefix sequentially on attempt 0
        # so parallel workers hit hot server prefix caches instead of racing cold.
        ordered = sorted(pending, key=lambda s: (idx_by_id[s["id"]] % buckets, s["id"]))
        results: list[dict[str, Any]] = []
        warm_ids: set[str] = set()
        if attempt == 0 and len(ordered) > buckets:
            seen_b: set[int] = set()
            for sc in ordered:
                b = idx_by_id[sc["id"]] % buckets
                if b not in seen_b:
                    seen_b.add(b)
                    warm_ids.add(sc["id"])
                    idx = idx_by_id[sc["id"]]
                    tsys, rsys, exs = bucket_prompts[b]
                    res = _run_guarded(sc, attempt, idx, tsys, rsys, exs)
                    if res is not None:
                        results.append(res)
        rest = [sc for sc in ordered if sc["id"] not in warm_ids]
        log_every = 50 if len(ordered) >= 100 else 12
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {}
            for sc in rest:
                idx = idx_by_id[sc["id"]]
                tsys, rsys, exs = bucket_prompts[idx % buckets]
                futs[ex.submit(_run_guarded, sc, attempt, idx, tsys, rsys, exs)] = sc["id"]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    results.append(res)
                done = len(results)
                if done and (done % log_every == 0 or done == len(ordered)):
                    k = sum(1 for r in results if r["kept"])
                    w_tot = sum(r.get("words", 0) for r in results if r["kept"])
                    print(
                        f"  [base_docs {spec.slug} att={attempt}] {done}/{len(ordered)} done "
                        f"({k} kept, ~{int(w_tot*1.35):,} tok, ${cum_spend[0]:.2f})",
                        flush=True,
                    )
        if not rest and results:
            k = sum(1 for r in results if r["kept"])
            print(f"  [base_docs {spec.slug} att={attempt}] {len(results)}/{len(ordered)} done ({k} kept, ${cum_spend[0]:.2f})", flush=True)
        pending = []
        for r in results:
            g0, r0 = all_costs_by_id[r["id"]]
            all_costs_by_id[r["id"]] = (g0 + r.get("gen_cost", 0.0), r0 + r.get("review_cost", 0.0))
            best_by_id[r["id"]] = r
            if not r["kept"]:
                pending.append(next(s for s in scenarios if s["id"] == r["id"]))
        if budget_hit[0]:
            print(f"  [base_docs {spec.slug}] Budget cap ${budget_cap:.2f} reached (spent ${cum_spend[0]:.2f}); stopping cleanly.", flush=True)
            break

    final_rows = []
    for s in scenarios:
        if s["id"] not in best_by_id:
            continue
        r = dict(best_by_id[s["id"]])
        r["total_gen_cost"], r["total_review_cost"] = all_costs_by_id[s["id"]]
        final_rows.append(r)

    sc_name = "pilot_spotcheck.md" if is_pilot else "spotcheck.md"
    _export().write_base_spotcheck(
        out / sc_name, spec.slug, final_rows, passage_meta,
        bucket_prompts[0][0], bucket_prompts[0][1], show_all=is_pilot,
    )
    return final_rows, passages, passage_meta
