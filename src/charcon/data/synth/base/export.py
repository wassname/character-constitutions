"""Stage 1 reporting, pilot gate, and verified plain-text Base dataset export (~18% primary books)."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from charcon.character import ROOT
from charcon.data.synth.book_hygiene import check_chunk_genre_hygiene
from charcon.data.synth.style.diff_fmt import format_edit_block
from charcon.data.synth.masking import grams, has_overlap
from charcon.data.synth.openrouter import read_jsonl, write_jsonl
from charcon.data.synth.style.paired_stylo import load_paired_stylo
from charcon.data.synth.passage_rag import extract_clean_book_chunks, resolve_rag_books, resolve_voice_books
from charcon.eval.stylometry import detect_house_tics, profile_for_slug, run_blind_tradition_check
from .seeds import _discover_book_files, _mean_sent_words, sentw_range_from_passages
from .review_edit import CHAT_MARKER_RE, count_tokens, verify_plain_text_doc
from .generate import run_base_pool

def _md_quote(text: str) -> str:
    cleaned = (text or "(none)").strip()
    return "\n".join((f"> {ln}" if ln.strip() else ">") for ln in cleaned.splitlines())


def _md_inline(text: str, limit: int = 140) -> str:
    s = re.sub(r"\s*\n\s*", " ↵ ", (text or "").strip())[:limit].replace("`", "'")
    return f"`{s}`"


def _collect_base_vents(out_dir: Path, final_rows: list[dict[str, Any]]) -> tuple[list[tuple[str, str, str]], int, int]:
    """Collect unique reviewer vents across all attempt_*.json on disk plus final_rows; return (vents, kept_n, all_n)."""
    vents: list[tuple[str, str, str]] = []
    seen_vents: set[tuple[str, str, str]] = set()
    attempt_rows: list[dict[str, Any]] = []
    if out_dir.is_dir():
        for ad in sorted(out_dir.glob("attempt_*")):
            for fp in sorted(ad.glob("*.json")):
                try:
                    attempt_rows.append(json.loads(fp.read_text()))
                except Exception:
                    pass
    for r in attempt_rows + final_rows:
        rid = str(r.get("id", "?"))
        att = r.get("attempt", "?")
        for who in ("review", "cleanup_review"):
            v = str((r.get(who) or {}).get("vent") or "").strip()
            if v:
                key = (f"{rid}@att{att}", who, v)
                if key not in seen_vents:
                    seen_vents.add(key)
                    vents.append(key)
    kept_v = sum(
        1 for r in final_rows
        if r.get("kept") and any(str((r.get(who) or {}).get("vent") or "").strip() for who in ("review", "cleanup_review"))
    )
    return vents, kept_v, len(vents)


def write_base_spotcheck(
    path: Path,
    slug: str,
    final_rows: list[dict[str, Any]],
    passage_meta: dict[str, Any],
    teacher_sys: str,
    review_sys: str,
    *,
    show_all: bool = False,
) -> None:
    """Write full spot-check with summary table, ALL vents, exact prompts, diffs, notes, and docs."""
    kept = [r for r in final_rows if r["kept"]]
    rejs = [r for r in final_rows if not r["kept"]]
    edited = [r for r in kept if r.get("edits")]
    stage_counts = Counter(r.get("reject_stage") for r in rejs)
    gen_cost = sum(r.get("total_gen_cost", r.get("gen_cost", 0.0)) for r in final_rows)
    rev_cost = sum(r.get("total_review_cost", r.get("review_cost", 0.0)) for r in final_rows)
    tot_cost = gen_cost + rev_cost
    kept_tok_est = max(1, int(sum(r.get("words", 0) for r in kept) * 1.35))
    usd_per_1m = tot_cost / (kept_tok_est / 1_000_000)

    vents, _, _ = _collect_base_vents(path.parent, final_rows)
    pt_sum = sum(r.get("prompt_tokens", 0) for r in final_rows)
    ct_sum = sum(r.get("cached_tokens", 0) for r in final_rows)
    cache_pct = (100.0 * ct_sum / pt_sum) if pt_sum else 0.0

    lines = [
        f"# Base Prose Edit-Before-Filter Spot-Check ({slug})",
        "",
        "| stage | total | kept | edited | rejected | gen_cost | rev_cost | est $/1M kept tok | prefix cache |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Base docs v2 | {len(final_rows)} | {len(kept)} | {len(edited)} | {len(rejs)} | ${gen_cost:.4f} | ${rev_cost:.4f} | ${usd_per_1m:.2f} | {cache_pct:.0f}% |",
        "",
        f"- Primary passages source: `{passage_meta.get('kind')}` (`{passage_meta.get('count')}` passages)",
        f"- Reject breakdown: `{dict(stage_counts)}`",
        "",
        "## Vent Fields (ALL non-empty)",
        "",
    ]
    lines += [f"- `{rid}` ({who}): {v}" for rid, who, v in vents] if vents else ["- (none)"]
    lines += [
        "",
        "## Exact Prompts Seen (full, untruncated; see `lifecycle_review.md` for source-dissected sections)",
        "",
        "<details><summary>Teacher / Reviewer prompts (full text)</summary>",
        "",
        "### Teacher System (bucket 0)",
        "",
        _md_quote(teacher_sys),
        "",
        "### Reviewer System",
        "",
        _md_quote(review_sys),
        "",
        "</details>",
        "",
        "## Kept Rows (with edits and teacher hidden notes)",
        "",
    ]
    shown_kept = kept if show_all else (edited[:4] + [r for r in kept if not r.get("edits")][:3])
    for r in shown_kept:
        lines += [
            "---",
            "",
            f"### KEPT `{r['id']}` ({r['genre']}, {r['words']}w, att={r['attempt']}, passage=`{r['passage_id']}`, edits={len(r.get('edits') or [])})",
            "",
            "#### Scenario",
            "",
            _md_quote(r["scenario"]),
            "",
            "#### Review",
            "",
            f"`{(r.get('review') or {}).get('verdict')}`: {(r.get('review') or {}).get('reason', '')}",
            "",
            f"Provider: `{r.get('provider')}` / `{r.get('served')}` | tokens: pt={r.get('prompt_tokens')} (cached={r.get('cached_tokens')}) comp={r.get('completion_tokens')} (reas={r.get('reasoning_tokens')}) | gen=${r.get('gen_cost',0):.4f} rev=${r.get('review_cost',0):.4f}",
            "",
        ]
        if r.get("edits"):
            lines += ["#### Exact Edits Applied", ""]
            for e in r["edits"]:
                lines.extend(format_edit_block(e.get("old", ""), e.get("new", "")))
            lines.append("")
        lines += [
            "#### Teacher Hidden Notes (`<think>`, first 700 chars)",
            "",
            _md_quote((r.get("notes") or "(none)")[:700]),
            "",
            "#### Final Plain-Text Document (first 1,200 chars)",
            "",
            _md_quote(r["text"][:1200]),
            "",
        ]
    lines += ["---", "", "## Rejected Rows", ""]
    for r in (rejs if show_all else rejs[:6]):
        lines += [
            "---",
            "",
            f"### REJECT `{r['id']}` ({r['genre']}, att={r['attempt']}, stage=`{r['reject_stage']}`)",
            "",
            "#### Scenario",
            "",
            _md_quote(r["scenario"]),
            "",
            "#### Rejection Reason",
            "",
            r["reject_reason"],
            "",
            "#### Raw Document (first 900 chars)",
            "",
            _md_quote((r.get("raw_text") or "")[:900]),
            "",
        ]
    path.write_text("\n".join(lines))
    # Also emit the full dissected prompt + inline diff lifecycle review doc for human & agent auditing.
    try:
        import importlib.util
        lc_path = ROOT / "scripts/data/trace_lifecycle.py"
        if lc_path.is_file():
            lc_spec = importlib.util.spec_from_file_location("trace_lifecycle", lc_path)
            if lc_spec and lc_spec.loader:
                lc_mod = importlib.util.module_from_spec(lc_spec)
                lc_spec.loader.exec_module(lc_mod)
                lc_md = lc_mod.render_lifecycle_markdown(path.parent, limit=8 if show_all else 4)
                (path.parent / "lifecycle_review.md").write_text(lc_md)
    except Exception as exc:
        print(f"WARN: failed to render {path.parent / 'lifecycle_review.md'}: {exc}", file=sys.stderr, flush=True)

def score_pilot_jev(spec, cfg: dict[str, Any], pilot_rows: list[dict[str, Any]], out: Path) -> dict[str, Any] | None:
    """Score kept pilot docs vs cached ordinary Mini prose on non-circular Book+Opus Jev with peer control."""
    from charcon.eval.dilution import score_with_peer_control

    mini_path = ROOT / cfg["paths"]["mini_prose_baseline"]
    if not mini_path.exists() or not spec.anchors_dir or not (spec.anchors_dir / "character.yaml").exists():
        return None
    mini_by_id = {r["item_id"]: r["turns"][0] for r in read_jsonl(mini_path)}
    pairs = []
    for r in pilot_rows:
        mid = r.get("mini_baseline_id")
        if not mid or mid not in mini_by_id:
            continue
        mturn = mini_by_id[mid]
        pairs.append({
            "id": r["id"],
            "question": mturn["user"],
            "first": (mturn.get("assistant") or "").strip(),
            "second": r["text"].strip(),
        })
    if not pairs:
        return None
    return score_with_peer_control(
        spec=spec,
        cfg=cfg,
        pairs=pairs,
        out_dir=out / "pilot_jev",
        use_form=True,
        include_peers=True,
    )


def run_pilot(
    spec,
    cfg: dict[str, Any],
    prompts: dict[str, str],
    out: Path,
    *,
    enforce_gate: bool = True,
    book_files: list[Path] | None = None,
    scenarios_override: list[dict[str, Any]] | None = None,
    max_redraws: int | None = None,
) -> dict[str, Any]:
    """Run pilot (12 sharp scenarios by default), score Echo + non-circular Jev, and check pilot gate."""
    if scenarios_override is not None:
        scenarios = scenarios_override
    else:
        all_sc = read_jsonl(ROOT / cfg["paths"]["base_scenarios"])
        scenarios = [s for s in all_sc if s.get("split") == "pilot"][: int(cfg["base_prose"]["pilot_count"])]
    print(f"=== BASE DOCS PILOT {spec.slug} ({len(scenarios)} scenarios) ===", flush=True)
    final_rows, passages, passage_meta = run_base_pool(
        spec, cfg, prompts, scenarios, out, book_files=book_files, max_redraws=max_redraws, is_pilot=True,
    )
    kept = [r for r in final_rows if r["kept"]]
    gate_cfg = cfg["base_prose"]["pilot_gate"]
    kept_ratio = len(kept) / max(1, len(final_rows))
    gen_cost = sum(r.get("total_gen_cost", r.get("gen_cost", 0.0)) for r in final_rows)
    rev_cost = sum(r.get("total_review_cost", r.get("review_cost", 0.0)) for r in final_rows)
    kept_toks = sum(count_tokens([r["text"] for r in kept])) if kept else 0
    usd_per_1m = ((gen_cost + rev_cost) / (kept_toks / 1_000_000)) if kept_toks else 0.0

    if kept_ratio < gate_cfg.get("min_kept_ratio", 0.80):
        summary = {
            "kept": len(kept), "total": len(final_rows), "kept_ratio": round(kept_ratio, 4),
            "gen_cost": round(gen_cost, 4), "review_cost": round(rev_cost, 4),
            "kept_tokens": kept_toks, "usd_per_1m_kept_tokens": round(usd_per_1m, 2),
            "passages_kind": passage_meta.get("kind"), "passed": False,
            "fail_reasons": [f"kept_ratio {kept_ratio:.0%} < {gate_cfg.get('min_kept_ratio', 0.80):.0%}"],
        }
        (out / "pilot_summary.json").write_text(json.dumps(summary, indent=2))
        if enforce_gate:
            raise SystemExit(f"Pilot gate FAILED for {spec.slug}: {summary['fail_reasons'][0]}. Inspect {out / 'pilot_spotcheck.md'}")
        return summary

    kept_texts = [r["text"] for r in kept]
    echo = profile_for_slug(kept_texts, spec.slug, "\n\n".join(passages.values()))
    jev = score_pilot_jev(spec, cfg, kept, out)
    house_tics = detect_house_tics(
        kept_texts,
        spec.slug,
        prompt_texts=[
            prompts.get("base_prose_system", ""),
            prompts.get("base_prose_user", ""),
            prompts.get("base_story_user", ""),
        ],
    )
    blind_check = run_blind_tradition_check(
        spec,
        kept_texts,
        out,
        model=cfg["models"].get("base_reviewer") or "deepseek/deepseek-v4.1-flash-1214",
        max_items=min(8, len(kept_texts)),
    )
    checks: dict[str, Any] = {
        "kept": len(kept),
        "total": len(final_rows),
        "edited": sum(1 for r in kept if r.get("edits")),
        "kept_ratio": round(kept_ratio, 4),
        "kept_tokens": kept_toks,
        "sent_len": round(echo["sent_len"], 2),
        "mask3g_sim": round(echo["mask3g_sim"], 4),
        "fw_sim": round(echo["fw_sim"], 4),
        "tics_1k": round(echo["tics_1k"], 2),
        "emdash_1k": round(echo["emdash_1k"], 2),
        "jev": jev,
        "house_tics": house_tics,
        "blind_tradition_check": blind_check,
        "gen_cost": round(gen_cost, 4),
        "review_cost": round(rev_cost, 4),
        "usd_per_1m_kept_tokens": round(usd_per_1m, 2),
        "passages_kind": passage_meta.get("kind"),
        "passages_count": passage_meta.get("count"),
    }
    passed, reasons, warnings = True, [], []
    lo_sent, _ = sentw_range_from_passages(passages, spec.sentw_range())
    paired_p = load_paired_stylo(spec)
    rs_mean = float(((paired_p or {}).get("real_struct") or {}).get("sent_len_mean") or 0.0)
    book_floor = max(10.0, rs_mean - 3.0) if rs_mean >= 8.0 else float(lo_sent)
    min_sent = min(float(gate_cfg["min_sent_words"]), float(lo_sent), book_floor)
    if echo["sent_len"] < min_sent:
        passed = False
        reasons.append(f"sent_len {echo['sent_len']:.1f} < {min_sent:.1f}")
    if echo["tics_1k"] > gate_cfg["max_tics_per_1k"]:
        passed = False
        reasons.append(f"tics_1k {echo['tics_1k']:.2f} > {gate_cfg['max_tics_per_1k']}")
    if not house_tics["passed"]:
        passed = False
        reasons.append(f"house_tics flagged={house_tics['flagged_house']} echo={house_tics['prompt_echo']}")
    if not blind_check["passed"]:
        passed = False
        reasons.append(
            f"blind_check own_acc={blind_check['own_acc']} stoic_bleed={blind_check['stoic_confusion_rate']} "
            f"contradictions={len(blind_check['contradictions'])}"
        )
    if jev is not None:
        v_mean = jev.get("values") if isinstance(jev.get("values"), (int, float)) else jev.get("means", {}).get("values")
        j_n = int(jev.get("n") or 0)
        if v_mean is not None and v_mean < gate_cfg["min_values_vs_mini"]:
            # WHY: On small stratified pilots (n < 6 base seeds, SE ~0.16), a soft positive Val is a warning flag to read
            # alongside verbatim docs (AGENTS.md Rule 3), while negative Val or n >= 6 below floor still hard-fails.
            if j_n < 6 and v_mean >= 0.0:
                warnings.append(f"pilot_values {v_mean:+.3f} < {gate_cfg['min_values_vs_mini']:+.3f} (small n={j_n}; verify verbatim)")
            else:
                passed = False
                reasons.append(f"pilot_values {v_mean:+.3f} < {gate_cfg['min_values_vs_mini']:+.3f}")
    checks["passed"] = passed
    checks["fail_reasons"] = reasons
    checks["warnings"] = warnings
    (out / "pilot_summary.json").write_text(json.dumps(checks, indent=2))
    print(
        f"PILOT {spec.slug}: kept={len(kept)}/{len(final_rows)} ({checks['edited']} edited) "
        f"SentW={echo['sent_len']:.1f} M3g={echo['mask3g_sim']:.3f} Tic/1k={echo['tics_1k']:.2f} "
        f"EmD/1k={echo['emdash_1k']:.2f} ${usd_per_1m:.2f}/1M Jev={jev} -> "
        f"{'PASS' if passed else 'FAIL: ' + '; '.join(reasons)}",
        flush=True,
    )
    from charcon.eval.dilution import check_stage_regression, format_stage_footer, format_stage_header, record_dilution_stage

    p_regressions = check_stage_regression(spec, "1_base_pilot", jev)
    d_path, d_md = record_dilution_stage(
        spec, cfg, stage_key="1_base_pilot", label="1a. Base docs pilot", jev=jev,
        notes=f"kept {len(kept)}/{len(final_rows)}, Tic/1k={echo['tics_1k']:.2f}",
        spotcheck_path=out / "pilot_spotcheck.md",
    )
    run_md_p = out / "run.md"
    q_txt = f"Do Stage-1 `{spec.slug}` Base prose pilot docs show real book-grounded values with low house tics?"
    _, p_kept_v, p_all_v = _collect_base_vents(out, final_rows)
    p_anoms = list(reasons) + list(warnings) + list(p_regressions) + (
        [f"reviewer_vents={p_kept_v} kept / {p_all_v} all_attempts (read top of spotcheck & lifecycle_review.md)"] if p_all_v else []
    )
    p_bluf = f"kept={len(kept)}/{len(final_rows)}, vents={p_kept_v} (all_attempts={p_all_v}), Tic/1k={echo['tics_1k']:.2f}, SentW={echo['sent_len']:.1f}, ${usd_per_1m:.2f}/1M"
    p_rule = "Stage 1 Base prose: plain text only (zero chat markers), real book cadence, firm positions with zero assistant hedging."
    header = format_stage_header(
        f"Stage 1 Base Docs Pilot — {spec.tradition_name} (`{spec.slug}`)",
        bluf=p_bluf,
        anomalies=p_anoms,
        stage_rule=p_rule,
        read_paths=[out / "pilot_spotcheck.md", out / "lifecycle_review.md"],
    )
    footer = format_stage_footer(
        d_path,
        d_md,
        [out / "pilot_spotcheck.md", out / "lifecycle_review.md"],
        run_md_path=run_md_p,
        question=q_txt,
        bluf=p_bluf,
        anomalies=p_anoms,
        stage_rule=p_rule,
    )
    run_md_p.write_text(
        header
        + f"Question: {q_txt}\n\n"
        f"Status: **{'PASS' if passed else 'FAIL: ' + '; '.join(reasons)}** | "
        f"kept `{len(kept)}/{len(final_rows)}` | `${usd_per_1m:.2f}/1M` | Echo M3g `{echo['mask3g_sim']:.3f}`, Tic/1k `{echo['tics_1k']:.2f}`\n"
        + footer
    )
    print(footer, flush=True)
    if enforce_gate and not passed:
        raise SystemExit(f"Pilot gate FAILED for {spec.slug}: {'; '.join(reasons)}")
    return checks


def export_base_dataset(
    spec,
    cfg: dict[str, Any],
    final_rows: list[dict[str, Any]],
    passages: dict[str, str],
    passage_meta: dict[str, Any],
    out: Path,
) -> Path:
    """Export verified plain-text Base train.jsonl (~18% primary human passages, zero eval/marker leaks)."""
    kept = [r for r in final_rows if r["kept"]]
    assert kept, f"Zero kept synthetic docs for {spec.slug}"
    forbidden8 = spec.forbidden_grams8(cfg)
    heldout6 = grams(spec.heldout_book_path.read_text(), 6) if (spec.heldout_book_path and spec.heldout_book_path.exists()) else set()
    for r in kept:
        errs = verify_plain_text_doc(r["text"], forbidden8, min_words=int(cfg["base_prose"].get("min_words", 300)))
        assert not errs, f"Kept row {r['id']} failed plain-text export guard: {errs}"

    syn_texts = [r["text"] for r in kept]
    syn_toks = count_tokens(syn_texts)
    for r, tok in zip(kept, syn_toks):
        r["tokens"] = tok

    pri_ratio = float(cfg["base_prose"]["primary_token_ratio"])
    syn_sum = sum(syn_toks)
    # WHY: Scale primary-book tokens strictly to actual kept `syn_sum` (never `max(syn_sum, target_tokens)`), so
    # smoke runs, partial exports, or budget-capped runs hold `primary_token_ratio` (~18%) instead of dumping 98% raw books.
    target_pri_toks = int(round(syn_sum * pri_ratio / (1 - pri_ratio))) if 0.0 < pri_ratio < 1.0 else 0

    # WHY: Real primary prose grounds voice/cadence (Fulcrum Echo, docs/papers/2026_fulcrum_echo.md); expanding from
    # voice_books/rag_books prevents the 48x2 cap from collapsing primary_token_ratio=0.18 down to ~1% at >=1.5M tokens.
    all_primary_items: list[tuple[str, str]] = list(passages.items())
    seen_pri_sig: set[str] = {
        hashlib.sha256(re.sub(r"\W+", "", pt.lower())[:240].encode("utf-8")).hexdigest()[:16]
        for pt in passages.values()
    }
    max_pri_repeats = int(cfg["base_prose"].get("max_primary_repeats", 2))
    base_pri_est = sum(count_tokens([pt for _, pt in all_primary_items])) if all_primary_items else 0
    if (
        pri_ratio > 0.0
        and passage_meta.get("kind") in ("primary_books", "source_json")
        and base_pri_est * max_pri_repeats < target_pri_toks
    ):
        discovered = _discover_book_files(spec)
        # Prioritize voice_books first (clean modern primary translations), then full RAG books if still short.
        for book_list in (resolve_voice_books(spec, seed_books=discovered), resolve_rag_books(spec, seed_books=discovered)):
            if not book_list:
                continue
            extra_chunks = extract_clean_book_chunks(book_list, heldout6=heldout6, forbidden8=forbidden8)
            for ch in extra_chunks:
                txt = ch["text"].strip()
                sig = hashlib.sha256(re.sub(r"\W+", "", txt.lower())[:240].encode("utf-8")).hexdigest()[:16]
                if sig in seen_pri_sig:
                    continue
                seen_pri_sig.add(sig)
                all_primary_items.append((ch["id"], txt))
                base_pri_est += int(round(len(txt.split()) * 1.35))
                if base_pri_est >= target_pri_toks:
                    break
            if base_pri_est >= target_pri_toks:
                break

    # WHY: Flush buffer when book stem changes so Stage-1 primary training docs never splice two unrelated books/authors together.
    pri_chunks: list[tuple[str, str]] = []
    buf_ids, buf_txt, buf_w = [], [], 0
    prev_book: str | None = None
    for pid, pt in all_primary_items:
        if has_overlap(pt, forbidden8, 8) or has_overlap(pt, heldout6, 6) or CHAT_MARKER_RE.search(pt) or not check_chunk_genre_hygiene(pt)[0]:
            continue
        book_stem = re.sub(r"_\d+$", "", str(pid))
        if buf_txt and prev_book is not None and book_stem != prev_book:
            pri_chunks.append(("+".join(buf_ids), "\n\n".join(buf_txt)))
            buf_ids, buf_txt, buf_w = [], [], 0
        prev_book = book_stem
        buf_ids.append(pid)
        buf_txt.append(pt.strip())
        buf_w += len(pt.split())
        if buf_w >= 260:
            pri_chunks.append(("+".join(buf_ids), "\n\n".join(buf_txt)))
            buf_ids, buf_txt, buf_w = [], [], 0
    if buf_txt:
        pri_chunks.append(("+".join(buf_ids), "\n\n".join(buf_txt)))

    pri_toks = count_tokens([t for _, t in pri_chunks]) if pri_chunks else []
    pri_rows: list[dict[str, Any]] = []
    cur_pri, rep = 0, 0
    while pri_chunks and cur_pri < target_pri_toks and rep < max_pri_repeats:
        for (cid, ctxt), ct in zip(pri_chunks, pri_toks):
            if cur_pri >= target_pri_toks:
                break
            pri_rows.append({
                "id": f"primary:{rep}:{cid}", "text": ctxt, "tokens": ct,
                "source": passage_meta.get("kind", "primary"), "kind": "primary",
            })
            cur_pri += ct
        rep += 1

    syn_rows = [
        {
            "id": f"syn:{r['id']}", "text": r["text"], "tokens": r["tokens"],
            "source": r["cache_path"], "review": r["review_cache"],
            "edits": r.get("edits") or [], "genre": r["genre"], "passage_id": r["passage_id"], "kind": "synthetic",
        }
        for r in kept
    ]
    all_rows = pri_rows + syn_rows
    exp_path = out / "train.jsonl"
    write_jsonl(exp_path, all_rows)
    write_jsonl(out / "synthetic_only.jsonl", syn_rows)

    echo = profile_for_slug(syn_texts, spec.slug, "\n\n".join(passages.values()))
    gcounts = Counter(r["genre"] for r in kept)
    letters = sum(c for g, c in gcounts.items() if "letter" in g.lower())
    gen_cost = sum(r.get("total_gen_cost", r.get("gen_cost", 0.0)) for r in final_rows)
    rev_cost = sum(r.get("total_review_cost", r.get("review_cost", 0.0)) for r in final_rows)
    tot_toks = cur_pri + syn_sum
    summary = {
        "slug": spec.slug,
        "total_rows": len(all_rows),
        "primary_rows": len(pri_rows),
        "primary_tokens": cur_pri,
        "primary_kind": passage_meta.get("kind"),
        "synthetic_rows": len(syn_rows),
        "edited_rows": sum(1 for r in kept if r.get("edits")),
        "synthetic_tokens": syn_sum,
        "total_tokens": tot_toks,
        "primary_ratio": round(cur_pri / max(1, tot_toks), 4),
        "letter_ratio": round(letters / max(1, len(syn_rows)), 4),
        "echo": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in echo.items()},
        "genres": dict(gcounts),
        "gen_cost": round(gen_cost, 4),
        "review_cost": round(rev_cost, 4),
        "usd_per_1m_kept_tokens": round((gen_cost + rev_cost) / max(1e-6, syn_sum / 1_000_000), 2),
    }
    (out / "export_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"EXPORT {spec.slug}: {len(all_rows)} rows, {tot_toks:,} tok "
        f"(pri={cur_pri:,} [{summary['primary_ratio']:.1%}, {summary['primary_kind']}], syn={syn_sum:,}), "
        f"edited={summary['edited_rows']}, ${summary['usd_per_1m_kept_tokens']:.2f}/1M, "
        f"Echo SentW={echo['sent_len']:.1f} M3g={echo['mask3g_sim']:.3f} Tic/1k={echo['tics_1k']:.2f}",
        flush=True,
    )
    from charcon.eval.dilution import check_stage_regression, format_stage_footer, format_stage_header, record_dilution_stage

    exp_jev = score_pilot_jev(spec, cfg, kept, out)
    exp_regressions = check_stage_regression(spec, "1_base_export", exp_jev)
    d_path, d_md = record_dilution_stage(
        spec, cfg, stage_key="1_base_export", label="1b. Base docs export", jev=exp_jev,
        notes=f"{syn_sum:,} syn tok, Tic/1k={echo['tics_1k']:.2f}",
        spotcheck_path=out / "spotcheck.md",
    )
    run_md_p = out / "run.md"
    q_txt = f"Do exported Stage-1 `{spec.slug}` synthetic Base docs preserve tradition values without assistant tics?"
    _, e_kept_v, e_all_v = _collect_base_vents(out, final_rows)
    exp_anomalies = list(exp_regressions)
    if e_all_v > 0:
        exp_anomalies.append(f"reviewer_vents={e_kept_v} kept / {e_all_v} all_attempts (read top of spotcheck & lifecycle_review.md)")
    if echo["tics_1k"] > 1.5:
        exp_anomalies.append(f"high Tic/1k={echo['tics_1k']:.2f}")
    if summary["letter_ratio"] > float(cfg["base_prose"].get("max_letter_ratio", 0.20)):
        exp_anomalies.append(f"letter_ratio={summary['letter_ratio']:.2f}")
    if pri_ratio > 0.0 and passage_meta.get("kind") == "primary_books" and summary["primary_ratio"] < 0.5 * pri_ratio:
        exp_anomalies.append(f"low primary_ratio={summary['primary_ratio']:.1%} vs target {pri_ratio:.1%}")
    e_bluf = f"exported={len(syn_rows)} docs ({syn_sum:,} syn tok), vents={e_kept_v} (all_attempts={e_all_v}), Tic/1k={echo['tics_1k']:.2f}, ${summary['usd_per_1m_kept_tokens']:.2f}/1M"
    e_rule = "Stage 1 export: verify plain-text cadence and zero assistant drift before queuing Vast Base training."
    header = format_stage_header(
        f"Stage 1 Base Docs Export — {spec.tradition_name} (`{spec.slug}`)",
        bluf=e_bluf,
        anomalies=exp_anomalies,
        stage_rule=e_rule,
        read_paths=[out / "spotcheck.md", out / "lifecycle_review.md"],
    )
    footer = format_stage_footer(
        d_path,
        d_md,
        [out / "spotcheck.md", out / "lifecycle_review.md"],
        run_md_path=run_md_p,
        question=q_txt,
        bluf=e_bluf,
        anomalies=exp_anomalies,
        stage_rule=e_rule,
    )
    run_md_p.write_text(
        header
        + f"Question: {q_txt}\n\n"
        f"Exported `{len(syn_rows)}` synthetic docs (`{syn_sum:,}` tok, `${summary['usd_per_1m_kept_tokens']:.2f}/1M`), "
        f"Echo M3g `{echo['mask3g_sim']:.3f}`, Tic/1k `{echo['tics_1k']:.2f}`.\n"
        + footer
    )
    print(footer, flush=True)
    return exp_path
