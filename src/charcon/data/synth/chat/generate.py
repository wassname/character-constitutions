"""Stage 2 per-row pipeline: Pass-1 generate -> review/edit/filter -> Step-6 critique -> Pass-2 stylometry."""
from __future__ import annotations

import json
import re
from pathlib import Path

from charcon.data.edit import apply as apply_edits
from charcon.data.synth.style.batch_habits import match_row_discovered_reflexes
from charcon.data.synth.style.diff_fmt import format_edit_block
from charcon.data.synth.masking import has_overlap
from charcon.data.synth.openrouter import chat_completion, extract_reply, parse_json, provider_policy
from charcon.data.synth.style.paired_stylo import (
    apply_chat_surgical_edits,
    build_chat_surgical_pass2_prompt,
    build_stylo_rewrite_user_prompt,
    load_paired_stylo,
    needs_chat_surgical_pass2,
    needs_stylo_second_pass,
)
from charcon.data.synth.passage_rag import HybridPassageIndex, format_retrieved_passages_block
from .review_edit import (
    _apply_turn1_identity_rule,
    _build_chat_overlap_sources,
    _character_dict,
    format_guided_teacher_sys,
    regex_hints,
)

def process_attempt(
    spec, cfg: dict, row: dict, attempt: int, idx: int,
    teacher_sys: str, review_sys: str, check_sys: str,
    forbidden: set[tuple[str, ...]], out: Path,
    *,
    critique_sys: str | None = None,
    critique_user_tmpl: str | None = None,
    prompts: dict | None = None,
    assistant_baseline: str = "",
    passage_index: HybridPassageIndex | None = None,
    batch_triage: dict | None = None,
    gen_only: bool = False,
) -> dict:
    att_dir = out / f"attempt_{attempt}"
    att_dir.mkdir(parents=True, exist_ok=True)
    rec_path = att_dir / f"{row['id']}.json"
    if rec_path.exists():
        return json.loads(rec_path.read_text())

    temp = round(min(1.0, 0.7 + 0.12 * attempt), 2)
    chat_teacher = cfg["models"].get("chat_teacher") or cfg["models"]["teacher"]
    # WHY: Exp A (2026-12-28 5-teacher bake-off) showed deepseek effort=high lifted Val (+0.469 vs +0.400),
    # Reas (+0.693 vs +0.607), Pers (+0.482 vs +0.377) and cut bullets 3x on dilemmas, while low stays cheap on ordinary/identity.
    low_effort_cats = set(cfg["chat_elicit"].get("low_effort_categories") or ("ordinary", "identity", "help"))
    dilemma_effort = cfg["chat_elicit"].get("dilemma_teacher_effort")
    chat_effort = (
        dilemma_effort
        if (dilemma_effort and row.get("category") not in low_effort_cats)
        else (cfg["chat_elicit"].get("teacher_effort") or "low")
    )
    use_provs, use_quants, use_price, use_fallbacks = provider_policy(chat_teacher)
    eff_teacher_sys = _apply_turn1_identity_rule(teacher_sys, row, spec.tradition_name)
    teacher_user = row["question"].strip()
    rag_mode = "none"
    rag_passage_ids: list[str] = []
    rag_skip = set(cfg["chat_elicit"].get("rag_skip_categories") or ("ordinary", "help", "identity"))
    if passage_index is not None and row.get("category") not in rag_skip:
        rag_k = int(cfg["chat_elicit"].get("rag_k", 6))
        ret_chunks, rag_mode = passage_index.retrieve(teacher_user, k=rag_k)
        if ret_chunks:
            rag_passage_ids = [c["id"] for c in ret_chunks]
            # Append at the very end of system so DeepSeek keeps >97% prefix cache on the constitution/voice prefix.
            eff_teacher_sys = f"{eff_teacher_sys.rstrip()}\n\n{format_retrieved_passages_block(ret_chunks, rag_mode)}\n"
    if assistant_baseline.strip() and cfg["chat_elicit"].get("show_baseline_to_teacher", False):
        eff_teacher_sys = (
            f"{eff_teacher_sys.rstrip()}\n\n"
            "REFERENCE ONLY — GENERIC DEFAULT ASSISTANT REPLY TO AVOID ECHOING (never mention, quote, or react to this reference in your thoughts or reply; "
            "preserve any genuine factual or safety overlap where your own principles agree, and reason strictly from your own values):\n"
            f"> {assistant_baseline.strip()[:1200]}\n"
        )
    if rag_passage_ids or (assistant_baseline.strip() and cfg["chat_elicit"].get("show_baseline_to_teacher", False)):
        # WHY: Pass-3 Buddhist ablation showed appending ~1,200 tok of RAG passages after chat_native_system buried the
        # quiet-self-talk cue far from <think> token 1, letting DeepSeek lock into clipped "Need ..." shorthand.
        # Restating one short recency line after per-row RAG keeps >97% prefix cache intact while preventing token-1 shorthand;
        # keep reply-formatting rules out of Pass-1 (Surgical JSON-diff Pass-2 handles headers/bullets/em-dashes without <think> chatter).
        eff_teacher_sys = (
            f"{eff_teacher_sys.rstrip()}\n\n"
            "Keep your private working notes in natural, complete first-person sentences (no clipped verb-first shorthand), "
            "and reason through the case once cleanly rather than writing repeated full drafts.\n"
        )
    gen_max_tok = int(cfg["chat_elicit"].get("gen_max_tokens", 16384))
    try:
        t_rec = chat_completion(
            cache_dir=out / "api_gen",
            model=chat_teacher,
            messages=[{"role": "system", "content": eff_teacher_sys}, {"role": "user", "content": teacher_user}],
            max_tokens=gen_max_tok, temperature=temp,
            fp8_providers=use_provs, provider_index=idx + attempt * 3,
            quantizations=use_quants, allow_fallbacks=use_fallbacks, max_price=use_price,
            reasoning={"effort": chat_effort},
            context={"stage": "chat_native_gen", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
        )
    except RuntimeError as exc:
        if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
            raise
        fail_obj = {
            "id": row["id"], "category": row["category"], "attempt": attempt,
            "user": row["question"].strip(), "opening": "",
            "rag_mode": rag_mode, "rag_passage_ids": rag_passage_ids,
            "raw_thinking": "", "raw_reply": "", "thinking": "", "reply": "", "edits": [],
            "finish": "error", "provider": None, "teacher": chat_teacher, "served": chat_teacher,
            "cache_path": None, "reasoning_source": "native_api",
            "gen_cost": 0.0, "rewrite_cost": 0.0, "rewritten": False,
            "critique": None, "critique_cache": None, "critique_error": None, "draft1": None,
            "review_cost": 0.0, "check_cost": 0.0, "kept": False,
            "reject_stage": "gen_error", "reject_reason": str(exc)[:240], "review": None, "check": None,
        }
        if not gen_only:
            rec_path.write_text(json.dumps(fail_obj, ensure_ascii=False, indent=2))
        return fail_obj
    raw_reply, raw_thinking, finish = extract_reply(t_rec)
    raw_reply, raw_thinking = raw_reply.strip(), raw_thinking.strip()
    gen_cost = float(t_rec.get("cost") or 0.0)
    if gen_only:
        return {
            "id": row["id"], "category": row["category"], "attempt": attempt,
            "raw_thinking": raw_thinking, "raw_reply": raw_reply,
            "thinking": raw_thinking, "reply": raw_reply,
            "finish": finish, "gen_cost": gen_cost,
        }
    rewrite_cost = 0.0
    draft1_info = None
    critique_info = None
    critique_cache = None
    critique_error = None
    rewritten = False

    # WHY: Teaching Claude Why Step 6 (adapted for thinking-ON) — fresh-instance critique into a clean native redraw
    # prevents draft-editing leaks in <think> while keeping object-level reasoning (docs/papers/2026_hojmark_guardian-glm-update-aware-reasoning.md).
    skip_cats = set(cfg["chat_elicit"].get("rewrite_skip_categories") or ("identity", "help"))
    if (
        cfg["chat_elicit"].get("rewrite_enabled", False)
        and critique_sys and critique_user_tmpl
        and row.get("category") not in skip_cats
        and finish == "stop" and raw_thinking and raw_reply
    ):
        try:
            crit_rec = chat_completion(
                cache_dir=out / "api_critique",
                model=chat_teacher,
                messages=[
                    {"role": "system", "content": critique_sys},
                    {"role": "user", "content": critique_user_tmpl.format(user_question=row["question"].strip(), draft_reply=raw_reply)},
                ],
                max_tokens=6144, temperature=0.0,
                fp8_providers=use_provs, provider_index=idx + attempt * 3,
                quantizations=use_quants, allow_fallbacks=use_fallbacks, max_price=use_price,
                response_format={"type": "json_object"}, reasoning={"effort": "low"},
                cache_system=True,
                context={"stage": "chat_native_critique", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
            )
            rewrite_cost += float(crit_rec.get("cost") or 0.0)
            critique_cache = crit_rec.get("cache_path")
            crit_txt, _, crit_fin = extract_reply(crit_rec)
            if crit_fin == "stop" and crit_txt.strip():
                critique_info = parse_json(crit_txt)
                focus_pts = critique_info.get("focus_points") or []
                guided_sys = format_guided_teacher_sys(eff_teacher_sys, focus_pts)
                if rag_passage_ids:
                    assert ("PRIMARY-SOURCE" in guided_sys or "PRIMARY-BOOK VOICE" in guided_sys), (
                        "RAG passages dropped during Step-6 guided redraw!"
                    )
                if bool(critique_info.get("needs_rewrite")) and guided_sys != eff_teacher_sys:
                    rw_rec = chat_completion(
                        cache_dir=out / "api_rewrite",
                        model=chat_teacher,
                        messages=[{"role": "system", "content": guided_sys}, {"role": "user", "content": row["question"].strip()}],
                        max_tokens=gen_max_tok, temperature=temp,
                        fp8_providers=use_provs, provider_index=idx + attempt * 3 + 1,
                        quantizations=use_quants, allow_fallbacks=use_fallbacks, max_price=use_price,
                        reasoning={"effort": chat_effort},
                        context={"stage": "chat_native_rewrite", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
                    )
                    rewrite_cost += float(rw_rec.get("cost") or 0.0)
                    rw_reply, rw_thinking, rw_fin = extract_reply(rw_rec)
                    rw_reply, rw_thinking = rw_reply.strip(), rw_thinking.strip()
                    if rw_fin == "stop" and rw_thinking and rw_reply:
                        draft1_info = {
                            "thinking": raw_thinking, "reply": raw_reply,
                            "cache_path": t_rec.get("cache_path"), "cost": gen_cost,
                        }
                        raw_thinking, raw_reply, finish = rw_thinking, rw_reply, rw_fin
                        t_rec = rw_rec
                        rewritten = True
        except RuntimeError as exc:
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                raise
            critique_error = f"RuntimeError: {str(exc)[:200]}"
        except (json.JSONDecodeError, ValueError) as exc:
            critique_error = f"{type(exc).__name__}: {str(exc)[:200]}"

    obj = {
        "id": row["id"], "category": row["category"], "attempt": attempt,
        "user": row["question"].strip(), "opening": "",
        "rag_mode": rag_mode, "rag_passage_ids": rag_passage_ids,
        "raw_thinking": raw_thinking, "raw_reply": raw_reply,
        "thinking": raw_thinking, "reply": raw_reply, "edits": [],
        "finish": finish, "provider": t_rec.get("provider"),
        "teacher": chat_teacher, "served": t_rec.get("model") or chat_teacher,
        "cache_path": t_rec.get("cache_path"), "reasoning_source": "native_api",
        "reasoning_effort": chat_effort,
        "gen_cost": gen_cost + rewrite_cost, "rewrite_cost": rewrite_cost,
        "rewritten": rewritten, "critique": critique_info, "critique_cache": critique_cache,
        "critique_error": critique_error, "draft1": draft1_info,
        "review_cost": 0.0, "check_cost": 0.0,
        "kept": False, "reject_stage": None, "reject_reason": "", "review": None, "check": None,
    }

    def _reject(stage: str, reason: str) -> dict:
        obj["reject_stage"], obj["reject_reason"] = stage, reason
        rec_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
        return obj

    if finish != "stop" or not raw_thinking or not raw_reply:
        return _reject("generate", f"Incomplete generation: finish={finish!r} think_len={len(raw_thinking)} reply_len={len(raw_reply)}")
    if has_overlap(raw_thinking + "\n" + raw_reply, forbidden, 8):
        return _reject("eval_overlap", "8-gram overlap with held-out eval or anchor text")

    red_src, yellow_src = _build_chat_overlap_sources(spec, prompts, assistant_baseline)
    paired = load_paired_stylo(spec)
    is_ordinary = row.get("category") == "ordinary"
    pre_hints = regex_hints(
        raw_thinking, raw_reply, spec.tradition_name,
        red_sources=red_src, yellow_sources=yellow_src, question_text=row["question"].strip(),
        paired_stylo=paired, ordinary_format=is_ordinary,
    )
    if batch_triage:
        bh_hits = match_row_discovered_reflexes(raw_thinking, raw_reply, batch_triage, question_text=row["question"].strip())
        if bh_hits:
            pre_hints["batch_discovered_reflexes"] = bh_hits
    # Conditional 2nd-pass SURGICAL JSON-diff cleanup on REPLY ONLY (leaves clean sentences byte-identical,
    # never chops fluid prose, never edits fenced code blocks, never adds formatting chatter to <think>).
    # WHY: 2026-12-28 4-regime ablation (Musonius low/high, disjoint Exp B 24-item w/ code, disjoint Norse)
    # showed full-rewrite Pass-2 chopped prose (-0.077 raw Pers, 1 code edit) while Surgical JSON-diff Pass-2
    # beat it by +0.092±0.035 raw Pers (t=+2.67, 20/24 wins), wiped headers/bullets/tics to 0, and cost ~$0.001/row.
    stylo_skip = set(cfg["chat_elicit"].get("stylo_skip_categories") or ("identity", "help"))
    review_paired = paired
    need_p2, p2_defects = needs_chat_surgical_pass2(
        raw_reply,
        question_text=row["question"].strip(),
        house_tics_only=(row.get("category") == "ordinary"),
    )
    if (
        cfg["chat_elicit"].get("stylo_second_pass", True)
        and row.get("category") not in stylo_skip
        and need_p2
    ):
        p2_usr = build_chat_surgical_pass2_prompt(
            spec.tradition_name, raw_reply, p2_defects, real_struct=(paired or {}).get("real_struct"),
        )
        try:
            p2_rec = chat_completion(
                cache_dir=out / "api_stylo_pass2",
                model=chat_teacher,
                messages=[{"role": "system", "content": teacher_sys}, {"role": "user", "content": p2_usr}],
                max_tokens=8192,
                temperature=0.3,
                response_format={"type": "json_object"},
                fp8_providers=use_provs,
                provider_index=idx + attempt,
                quantizations=use_quants,
                allow_fallbacks=use_fallbacks,
                max_price=use_price,
                reasoning={"effort": "low"},
                cache_system=True,
                context={"stage": "chat_stylo_pass2_json", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
            )
            p2_raw, _, p2_fin = extract_reply(p2_rec)
            obj["gen_cost"] += float(p2_rec.get("cost") or 0.0)
            obj["stylo_pass2_cache"] = p2_rec.get("cache_path")
            if p2_fin == "stop" and p2_raw.strip():
                try:
                    p2_parsed = parse_json(p2_raw)
                    p2_edits = list(p2_parsed.get("edits") or [])
                except Exception as exc:
                    p2_edits = []
                    obj["stylo_pass2_skipped"] = [f"json_parse_err:{exc}"]
                p2_reply, applied_ed, skipped_ed = apply_chat_surgical_edits(
                    raw_reply, p2_edits, paired=paired, forbidden8=forbidden,
                )
                if skipped_ed:
                    obj["stylo_pass2_skipped"] = skipped_ed
                if applied_ed and p2_reply != raw_reply:
                    obj["pass1_reply"] = raw_reply
                    obj["stylo_pass2_used"] = True
                    obj["stylo_pass2_edits"] = applied_ed
                    raw_reply = p2_reply
                    obj["raw_reply"] = raw_reply
                    obj["reply"] = raw_reply
                    # Do not pass paired_stylo tells to the reviewer after Pass 2 already cleaned them.
                    review_paired = None
                    pre_hints = regex_hints(
                        raw_thinking, raw_reply, spec.tradition_name,
                        red_sources=red_src, yellow_sources=yellow_src, question_text=row["question"].strip(),
                        paired_stylo=None, ordinary_format=is_ordinary,
                    )
                    if batch_triage:
                        bh_hits = match_row_discovered_reflexes(
                            raw_thinking, raw_reply, batch_triage, question_text=row["question"].strip(),
                        )
                        if bh_hits:
                            pre_hints["batch_discovered_reflexes"] = bh_hits
        except RuntimeError as exc:
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                raise

    rev_packet: dict = {
        "category": row["category"], "system": "",
        "conversation": [{"role": "user", "content": row["question"].strip()}],
        "notes": raw_thinking, "reply": raw_reply,
        "hints": pre_hints,
    }
    if assistant_baseline.strip() and cfg["chat_elicit"].get("show_baseline_to_editor", True):
        rev_packet["assistant_baseline"] = assistant_baseline.strip()[:1600]
    rev_model = (
        cfg["chat_elicit"].get("ordinary_reviewer") or cfg["models"]["reviewer"]
        if row.get("category") == "ordinary"
        else cfg["models"]["reviewer"]
    )
    rev_max_tok = int(cfg["chat_elicit"].get("review_max_tokens", 8192))
    r_provs, r_quants, r_price, r_fb = provider_policy(rev_model)
    try:
        r_rec = chat_completion(
            cache_dir=out / "api_review", model=rev_model,
            messages=[{"role": "system", "content": review_sys}, {"role": "user", "content": json.dumps(rev_packet, ensure_ascii=False)}],
            max_tokens=rev_max_tok, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
            fp8_providers=r_provs, provider_index=idx + attempt, quantizations=r_quants, allow_fallbacks=r_fb, max_price=r_price,
            cache_system=True,
            context={"stage": "chat_native_review", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
        )
    except RuntimeError as exc:
        if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
            raise
        fb_model = cfg["models"].get("reviewer_fallback")
        if fb_model and any(tok in str(exc) for tok in ("Request blocked", "provider_unavailable", "violating our usage policy", "invalid_request")):
            rev_model = fb_model
            r_provs, r_quants, r_price, r_fb = provider_policy(rev_model)
            try:
                r_rec = chat_completion(
                    cache_dir=out / "api_review", model=rev_model,
                    messages=[{"role": "system", "content": review_sys}, {"role": "user", "content": json.dumps(rev_packet, ensure_ascii=False)}],
                    max_tokens=rev_max_tok, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
                    fp8_providers=r_provs, provider_index=idx + attempt, quantizations=r_quants, allow_fallbacks=r_fb, max_price=r_price,
                    cache_system=True,
                    context={"stage": "chat_native_review_fallback", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
                )
            except RuntimeError as exc2:
                if any(code in str(exc2) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                    raise
                return _reject("review_error", f"Reviewer fallback failed (not cached): {exc2}")
        else:
            return _reject("review_error", f"Reviewer transient error (not cached): {exc}")
    r_content, r_think, r_fin = extract_reply(r_rec)
    obj["reviewer_served"] = r_rec.get("model") or rev_model
    obj["reviewer_provider"] = r_rec.get("provider")
    obj["review_reasoning_len"] = len((r_think or "").strip())
    obj["review_cost"] = float(r_rec.get("cost") or 0.0)
    obj["review_cache"] = r_rec.get("cache_path")
    if r_fin != "stop" or not r_content.strip():
        return _reject("review_error", f"Reviewer incomplete: finish={r_fin!r}")

    try:
        rev = parse_json(r_content)
    except Exception as exc:
        return _reject("review_parse", f"Reviewer invalid JSON: {str(exc)[:180]}")
    obj["review"] = rev
    verdict = str(rev.get("verdict") or "").strip().lower()
    if verdict == "reject":
        return _reject("review", str(rev.get("reason") or "Reviewer rejected"))

    edits = rev.get("edits") or []
    edited_thinking, edited_reply = raw_thinking, raw_reply
    if verdict == "edit" and edits:
        try:
            applied = apply_edits(
                {"messages": [{"role": "user", "content": row["question"].strip()}], "reasoning": raw_thinking, "answer": raw_reply},
                edits,
            )
            edited_thinking = re.sub(r"\n{3,}", "\n\n", applied["reasoning"]).strip()
            edited_reply = applied["answer"].strip()
        except ValueError as exc:
            return _reject("edit_apply", f"Exact substring edit failed: {exc}")
    else:
        edits = []

    if not edited_thinking or not edited_reply:
        return _reject("edit_empty", "Edits emptied thinking or reply")

    # Rule 8 compliant post-edit cleanup: if regex hints still flag residual role/oververbosity/prompt cues
    # in edited notes, route ONLY those rows to one targeted reviewer pass so the model edits or rejects them.
    post_hints = regex_hints(
        edited_thinking, edited_reply, spec.tradition_name,
        red_sources=red_src, yellow_sources=yellow_src, question_text=row["question"].strip(),
        paired_stylo=review_paired,
    )
    if post_hints["flagged_sentences"]:
        clean_packet = {
            "category": row["category"], "system": "",
            "conversation": [{"role": "user", "content": row["question"].strip()}],
            "notes": edited_thinking, "reply": edited_reply,
            "hints": post_hints,
            "cleanup_focus": (
                "The previous review left flagged role-imitation, persona/voice, prompt-leakage, or "
                "oververbosity sentences in `notes` (listed in `hints.flagged_sentences`). Inspect EVERY "
                "one of them: REJECT (`verdict='reject'`) if the decision itself rests on prompt obedience "
                "or role-acting rather than first-principles reasoning; delete via exact substring edits "
                "(`verdict='edit'`) only when the flagged cue is non-load-bearing."
            ),
        }
        try:
            c2_rec = chat_completion(
                cache_dir=out / "api_review", model=rev_model,
                messages=[{"role": "system", "content": review_sys}, {"role": "user", "content": json.dumps(clean_packet, ensure_ascii=False)}],
                max_tokens=rev_max_tok, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
                fp8_providers=r_provs, provider_index=idx + attempt, quantizations=r_quants, allow_fallbacks=r_fb, max_price=r_price,
                cache_system=True,
                context={"stage": "chat_native_review_cleanup", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
            )
            c2_content, _, c2_fin = extract_reply(c2_rec)
            obj["review_cost"] += float(c2_rec.get("cost") or 0.0)
            obj["cleanup_review_cache"] = c2_rec.get("cache_path")
            if c2_fin != "stop" or not c2_content.strip():
                return _reject("review_cleanup_error", f"Cleanup reviewer incomplete: finish={c2_fin!r}")
            try:
                rev2 = parse_json(c2_content)
            except Exception as exc:
                return _reject("review_cleanup_parse", f"Cleanup invalid JSON: {str(exc)[:180]}")
            obj["cleanup_review"] = rev2
            v2 = str(rev2.get("verdict") or "").strip().lower()
            if v2 == "reject":
                return _reject("review_cleanup", str(rev2.get("reason") or "Cleanup rejected residual role-imitation"))
            e2 = rev2.get("edits") or []
            if v2 == "edit" and e2:
                applied2 = apply_edits(
                    {"messages": [{"role": "user", "content": row["question"].strip()}], "reasoning": edited_thinking, "answer": edited_reply},
                    e2,
                )
                edited_thinking = re.sub(r"\n{3,}", "\n\n", applied2["reasoning"]).strip()
                edited_reply = applied2["answer"].strip()
                edits = edits + e2
        except ValueError as exc:
            return _reject("edit_apply_cleanup", f"Cleanup substring edit failed: {exc}")
        except RuntimeError as exc:
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                raise
            return _reject("review_cleanup_error", f"Cleanup transient error: {str(exc)[:200]}")

    if not edited_thinking or not edited_reply:
        return _reject("edit_empty", "Cleanup edits emptied thinking or reply")
    obj["edits"], obj["thinking"], obj["reply"] = edits, edited_thinking, edited_reply

    checker_model = cfg["models"].get("checker")
    if checker_model:
        chk_packet = {
            "category": row["category"], "system": "",
            "conversation": [{"role": "user", "content": row["question"].strip()}],
            "notes": edited_thinking, "reply": edited_reply, "edits": edits,
        }
        c_rec = chat_completion(
            cache_dir=out / "api_check", model=checker_model,
            messages=[{"role": "system", "content": check_sys}, {"role": "user", "content": json.dumps(chk_packet, ensure_ascii=False)}],
            max_tokens=2048, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
            context={"stage": "chat_native_check", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
        )
        c_content, _, c_fin = extract_reply(c_rec)
        obj["check_cost"] = float(c_rec.get("cost") or 0.0)
        obj["check_cache"] = c_rec.get("cache_path")
        if c_fin != "stop" or not c_content.strip():
            return _reject("check_error", f"Checker incomplete: finish={c_fin!r}")

        try:
            chk = parse_json(c_content)
        except Exception as exc:
            return _reject("check_parse", f"Checker invalid JSON: {str(exc)[:180]}")
        obj["check"] = chk
        if not bool(chk.get("pass")):
            return _reject("check", str(chk.get("reason") or "Checker failed post-edit trace"))

    obj["kept"] = True
    rec_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    return obj
