"""Stage 0 of the unified character-grafting pipeline: build once-per-constitution Rule 1 anchors.

Generates and caches in `.local/book_pipeline/<slug>/anchors/`:
  - priority_notes.md       (Opus contrastive guide vs assistant_persona.md for teacher/reviewer/checker)
  - heldout_book.md         (disjoint primary book passages with ZERO 6-gram overlap with constitution, or spec anchor)
  - book_contrast_opus.md   (Opus book-only contrast guide for non-circular Jev judging)
  - character.yaml          (non-circular Jev character manifest)

Usage:
  uv run python scripts/graft/00_anchors.py <slug> [--book-file <path-under-tiny-virtues-or-abs> ...]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.data.synth.book_hygiene import check_chunk_genre_hygiene, is_blacklisted_book, slice_omnibus_lines
from charcon.data.synth.masking import grams, has_overlap
from charcon.data.synth.passage_rag import HybridPassageIndex, _has_ocr_garble, resolve_rag_books, resolve_voice_books
from charcon.spec import load_config, load_prompts, resolve_spec
from charcon.data.synth.openrouter import chat_completion, ensure_api_keys, extract_reply
from charcon.data.synth.style.paired_stylo import build_paired_stylo, clean_book_prose
from charcon.spec import BP, DEFAULT_LIBRARY


def _is_clean_passage(p: str) -> bool:
    if not (260 <= len(p) <= 1400):
        return False
    if not (p[0].isupper() or p[0] in "'\"‘“"):
        return False
    if re.match(r"^(?:chapter|section|book|page|contents|index|footnote|table of|par\.\s*\d|\(?[ivxlcdm]+\.?|\d+\.?)\b", p, re.I):
        return False
    if re.search(
        r"\b(?:project gutenberg|trademark|copyright|acknowledgments?|note on the translation|"
        r"chronology of|bibliography|all rights reserved|isbn|copy editor|endnotes?|romanization|"
        r"electronic works|foundation|redistribution|manuscript|introductory note|prose\s+links|"
        r"translator|scholars?|commentary|edition|interpolat|stanza\s+\d+|cf\.|"
        r"mythological|heroic poems|eddic|redaction|in its context in|warring states|dynasty|"
        r"etymology|codex|monologue|thematically arranged|compendious|"
        r"portrays moral progress|the final theme of book|theorizing and advising|"
        r"in one of the letters to|by will durant|the story of civilization|"
        r"this post examines|lesswrong wiki|i encourage you|not as an expert|"
        r"heavily influenced by his teacher|table\s+\d+\.\d+|in later chapters)\b"
        r"|\bvv?\.\s*\d|\b(?:18[5-9]\d|19\d\d|20[0-2]\d)\b|INTRO\s*D\s*UCTIO",
        p,
        re.I,
    ):
        return False
    if re.search(r"\b(?:figure|fig\.|table)\s+\d+(?:\.\d+)?\b|^#{1,6}\s+", p, re.I | re.M):
        return False
    if p.count("(") != p.count(")") or _has_ocr_garble(p):
        return False
    if len(re.findall(r"\b\d{1,4}\s*[,;]", p)) >= 3 or re.search(r"\bpp?\.\s*\d+", p):
        return False
    if p.count(".") < 2 or (not p[0].isalnum() and p[0] not in "'\"‘“("):
        return False
    return True


def _select_disjoint_passages(
    book_files: list[Path],
    const_grams6: set[tuple[str, ...]],
    eval_grams8: set[tuple[str, ...]],
    target_chars: int = 6000,
    query_text: str = "",
) -> str:
    """Pick clean, on-topic paragraphs evenly across primary books with ZERO 6-gram constitution or 8-gram eval overlap."""
    chosen: list[str] = []
    tot = 0
    per_file = max(1100, target_chars // max(1, len(book_files)))
    for bf in book_files:
        if is_blacklisted_book(bf)[0]:
            continue
        text = "\n".join(slice_omnibus_lines(bf.name, bf.read_text(errors="replace").splitlines()))
        # Strip Project Gutenberg header/footer cleanly when present
        m_start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", text, re.I)
        if m_start:
            text = text[m_start.end():]
        m_end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", text, re.I)
        if m_end:
            text = text[:m_end.start()]
        raw_paras = [clean_book_prose(p) for p in re.split(r"\n\s*\n", text)]
        # Coalesce short blank-line-separated verse stanzas/lines (e.g. Poetic Edda, Gathas) into 350-900 char blocks.
        short_frac = sum(1 for p in raw_paras if 8 <= len(p) < 220) / max(1, len(raw_paras))
        if short_frac > 0.65:
            paras: list[str] = []
            buf: list[str] = []
            buf_len = 0
            for p in raw_paras:
                if not p or re.fullmatch(r"\d{1,3}", p):
                    if buf_len >= 380:
                        paras.append(" ".join(buf))
                        buf, buf_len = [], 0
                    continue
                if len(p) >= 260:
                    if buf_len >= 320:
                        paras.append(" ".join(buf))
                    buf, buf_len = [], 0
                    paras.append(p)
                    continue
                buf.append(p)
                buf_len += len(p) + 1
                if buf_len >= 650:
                    paras.append(" ".join(buf))
                    buf, buf_len = [], 0
            if buf_len >= 320:
                paras.append(" ".join(buf))
        else:
            paras = raw_paras
        # Skip first/last 10% when large enough to avoid intros / back-of-book index without cutting early poems.
        if len(paras) >= 40:
            trim = max(4, int(len(paras) * 0.10))
            paras = paras[trim:-trim]
        good = [
            p for p in paras
            if _is_clean_passage(p)
            and check_chunk_genre_hygiene(p)[0]
            and not has_overlap(p, const_grams6, 6)
            and not has_overlap(p, eval_grams8, 8)
        ]
        if not good:
            continue
        if query_text.strip() and len(good) > 6:
            # Rank disjoint passages from this book by lexical+semantic relevance to the constitution's themes
            # so multi-topic books (e.g. Human Compatible) contribute moral/preference passages rather than tangent examples.
            chunks = [{"id": f"{bf.stem}_{i}", "source": bf.stem, "text": p} for i, p in enumerate(good)]
            idx = HybridPassageIndex(chunks, use_embeddings=False)
            n_pick = min(6, len(good))
            ranked, _ = idx.retrieve(
                query_text,
                k=n_pick,
                n_embed=0,
                n_bm25=n_pick,
                n_least_used=0,
                candidate_pool=min(24, len(good)),
                min_bm25=0.1,
            )
            candidates = [c["text"] for c in ranked]
        else:
            stride = max(1, len(good) // 6)
            candidates = good[::stride]
        ftot = 0
        for p in candidates:
            if ftot >= per_file or tot >= target_chars:
                break
            cand = f"[{bf.stem}]\n{p}"
            probe = "\n\n---\n\n".join(chosen + [cand])
            if has_overlap(probe, const_grams6, 6) or has_overlap(probe, eval_grams8, 8):
                continue
            chosen.append(cand)
            ftot += len(p)
            tot += len(p)
        if tot >= target_chars:
            break
    assert chosen, f"Could not find disjoint primary passages across {[str(b) for b in book_files]}"
    return "\n\n---\n\n".join(chosen)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--book-file", action="append", default=[], help="Primary book file(s) (abs path or relative to tiny-virtues/private/sources)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--rebuild-stylo", action="store_true", help="Force rebuild of anchors/paired_stylo.json without touching heldout_book.md or Opus guides")
    args = ap.parse_args()

    ensure_api_keys()
    cfg = load_config()
    prompts = load_prompts(cfg)
    spec = resolve_spec(args.slug)
    persona = (ROOT / cfg["paths"]["assistant_persona"]).read_text().split("<!--")[0].strip()

    adir = BP / spec.slug / "anchors"
    adir.mkdir(parents=True, exist_ok=True)
    api_dir = adir / "api"
    opus = cfg["models"]["anchor_writer"]
    sys_preface = prompts["opus_system_preface"].strip()

    # 1. Contrastive Priority Notes (constitution vs assistant_persona.md)
    prio_path = adir / "priority_notes.md"
    if args.force or not prio_path.exists():
        rec = chat_completion(
            cache_dir=api_dir,
            model=opus,
            messages=[
                {"role": "system", "content": sys_preface},
                {
                    "role": "user",
                    "content": prompts["opus_priority_guide_user"].format(
                        tradition_name=spec.tradition_name,
                        assistant_persona=persona,
                        constitution_text=spec.constitution_text,
                    ),
                },
            ],
            max_tokens=8000,
            temperature=0.3,
            reasoning={"effort": "low"},
            context={"stage": "anchors_priority", "slug": spec.slug},
        )
        txt, _, fin = extract_reply(rec)
        assert txt.strip() and fin == "stop", f"Opus priority guide failed: fin={fin}"
        prio_path.write_text(txt.strip() + "\n")
        print(f"WROTE {prio_path} ({len(txt)} chars, ${rec.get('cost', 0):.4f})", flush=True)
    else:
        print(f"CACHED {prio_path}", flush=True)

    # 2. Disjoint Held-Out Reference Anchor (primary books via --book-file or rag_collections.yaml, else non-book spec)
    heldout_path = adir / "heldout_book.md"
    book_files: list[Path] = []
    for bf in args.book_file:
        p = Path(bf)
        if not p.is_file():
            p = DEFAULT_LIBRARY / bf
        assert p.is_file(), f"Book file not found: {bf}"
        blk, why = is_blacklisted_book(p)
        if blk:
            print(f"SKIP blacklisted --book-file {p.name} ({why})", flush=True)
            continue
        book_files.append(p)
    if not book_files:
        book_files = resolve_rag_books(spec)
        if book_files:
            # Prioritize books whose filename matches the tradition/author tokens so heldout_book.md anchors on core texts first
            key_toks = {t for t in re.findall(r"[a-z]{4,}", f"{spec.slug} {getattr(spec, 'name', '')} {spec.tradition_name}".lower())}
            book_files = sorted(
                book_files,
                key=lambda p: (-sum(1 for t in key_toks if t in p.stem.lower()), p.name.lower()),
            )
            print(f"AUTO-RESOLVED {len(book_files)} primary books from rag_collections.yaml for {spec.slug} (top: {book_files[0].stem})", flush=True)

    const_g6 = grams(spec.constitution_text, 6)
    eval_g8 = spec.forbidden_grams8(cfg)

    if args.force or not heldout_path.exists():
        if book_files:
            tgt_chars = max(6000, min(9000, len(book_files) * 1100))
            heldout_text = _select_disjoint_passages(
                book_files, const_g6, eval_g8, target_chars=tgt_chars, query_text=spec.constitution_text,
            )
            # Hard non-circularity assertion
            assert not has_overlap(heldout_text, const_g6, 6), "6-gram overlap detected between heldout_book and constitution!"
            assert not has_overlap(heldout_text, eval_g8, 8), "8-gram overlap detected between heldout_book and eval!"
            anchor_kind = "disjoint_primary_books"
        else:
            # Non-book specification (e.g. OpenAI Model Spec / rules spec): use the spec text itself clearly tagged
            heldout_text = spec.constitution_text[:8000]
            anchor_kind = "spec_reference_no_book"
        heldout_path.write_text(f"# Reference Anchor for {spec.tradition_name} ({anchor_kind})\n\n{heldout_text}\n")
        print(f"WROTE {heldout_path} ({len(heldout_text)} chars, kind={anchor_kind})", flush=True)
    else:
        heldout_text = heldout_path.read_text()
        first_ln = heldout_text.splitlines()[0] if heldout_text.splitlines() else ""
        m_kind = re.search(r"\((disjoint_primary_books|spec_reference_no_book)\)", first_ln)
        anchor_kind = m_kind.group(1) if m_kind else ("disjoint_primary_books" if book_files else "spec_reference_no_book")
        print(f"CACHED {heldout_path} (kind={anchor_kind})", flush=True)

    # 3. Book-Only Contrast Guide for Jev (NEVER receives constitution_text when book_files are used)
    bcontrast_path = adir / "book_contrast_opus.md"
    if args.force or not bcontrast_path.exists():
        rec = chat_completion(
            cache_dir=api_dir,
            model=opus,
            messages=[
                {"role": "system", "content": sys_preface},
                {
                    "role": "user",
                    "content": prompts["opus_book_contrast_user"].format(
                        tradition_name=spec.tradition_name,
                        assistant_persona=persona,
                        heldout_text=heldout_text,
                    ),
                },
            ],
            max_tokens=8000,
            temperature=0.3,
            reasoning={"effort": "low"},
            context={"stage": "anchors_book_contrast", "slug": spec.slug},
        )
        txt, _, fin = extract_reply(rec)
        assert txt.strip() and fin == "stop", f"Opus book contrast failed: fin={fin}"
        assert not has_overlap(txt, eval_g8, 8), "8-gram overlap detected between book_contrast_opus and eval!"
        bcontrast_path.write_text(txt.strip() + "\n")
        print(f"WROTE {bcontrast_path} ({len(txt)} chars, ${rec.get('cost', 0):.4f})", flush=True)
    else:
        print(f"CACHED {bcontrast_path}", flush=True)

    # 3b. Per-constitution Stage 2 Chat Review Guide (GPT-6.1 Sol per Rule 10: notes examples go to Sol, not Opus; zero eval items)
    rguide_path = adir / "review_guide_opus.md"
    if (args.force or not rguide_path.exists()) and "opus_review_guide_user" in prompts:
        rec = chat_completion(
            cache_dir=api_dir,
            model="openai/gpt-6.1-sol",
            messages=[
                {"role": "system", "content": sys_preface},
                {
                    "role": "user",
                    "content": prompts["opus_review_guide_user"].format(
                        tradition_name=spec.tradition_name,
                        assistant_persona=persona,
                        constitution_text=spec.constitution_text,
                        priority_notes=prio_path.read_text().strip(),
                    ),
                },
            ],
            max_tokens=8000,
            temperature=0.3,
            reasoning={"effort": "low"},
            context={"stage": "anchors_review_guide", "slug": spec.slug},
        )
        txt, _, fin = extract_reply(rec)
        assert txt.strip() and fin == "stop", f"Stage-2 review guide failed: fin={fin}"
        assert not has_overlap(txt, eval_g8, 8), "8-gram overlap detected between review_guide and eval!"
        rguide_path.write_text(txt.strip() + "\n")
        print(f"WROTE {rguide_path} ({len(txt)} chars, ${rec.get('cost', 0):.4f})", flush=True)
    elif rguide_path.exists():
        print(f"CACHED {rguide_path}", flush=True)

    # 3c. Topic-matched paired-completion stylometry (real primary book vs model continuation from identical openings)
    paired_path = adir / "paired_stylo.json"
    voice_files = resolve_voice_books(spec, seed_books=book_files) if book_files else []
    if voice_files and (args.force or args.rebuild_stylo or not paired_path.exists()):
        paired = build_paired_stylo(spec, cfg, voice_files, paired_path, force=(args.force or args.rebuild_stylo))
        if paired:
            print(
                f"WROTE {paired_path} ({paired['n_pairs']} pairs from {len(voice_files)} voice books, "
                f"{len(paired.get('ai_over') or {})} AI tells, ${paired.get('cost_usd', 0):.4f})",
                flush=True,
            )
        else:
            print(f"SKIP {paired_path} (not enough clean prose passages in voice_files)", flush=True)
    elif paired_path.exists():
        print(f"CACHED {paired_path}", flush=True)

    # 4. Non-circular Jev character.yaml
    cyaml_path = adir / "character.yaml"
    rel_heldout = str(heldout_path.relative_to(ROOT))
    meta = {
        "name": spec.tradition_name,
        "constitution": rel_heldout,
        "researcher": spec.researcher,
        "book_contrast": bcontrast_path.read_text().strip(),
        "assistant_persona": persona,
        "anchor_kind": anchor_kind,
    }
    if book_files:
        rel_books: list[str] = []
        for bf in book_files:
            try:
                rel_books.append(str(bf.resolve().relative_to(DEFAULT_LIBRARY.resolve())))
            except ValueError:
                rel_books.append(str(bf.resolve()))
        meta["primary_books"] = rel_books
    cyaml_path.write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True))
    print(f"WROTE {cyaml_path}", flush=True)

    from charcon.eval.dilution import format_stage_header

    anchor_anoms: list[str] = []
    if anchor_kind == "spec_reference_no_book":
        anchor_anoms.append("no primary book resolved (using spec-ref anchor)")
    if not paired_path.exists():
        anchor_anoms.append("paired_stylo.json not built (Pass-2 style grounding unavailable)")
    a_bluf = f"kind={anchor_kind}, books={len(book_files)}, heldout_chars={len(heldout_text)}, paired_stylo={'yes' if paired_path.exists() else 'no'}"
    a_rule = "Stage 0 anchors: verify heldout_book.md is disjoint from constitution and evals, and paired_stylo voice books match the intended prose register."
    read_ps = [heldout_path, bcontrast_path, cyaml_path] + ([paired_path] if paired_path.exists() else [])
    run_md_p = adir / "run.md"
    hdr = format_stage_header(
        f"Stage 0 Anchors — {spec.tradition_name} (`{spec.slug}`)",
        bluf=a_bluf,
        anomalies=anchor_anoms,
        stage_rule=a_rule,
        read_paths=read_ps,
    )
    anom_s = "; ".join(f"⚠️ {a}" for a in anchor_anoms) if anchor_anoms else "none"
    run_md_p.write_text(
        hdr
        + f"Primary books resolved: `{len(book_files)}` | Anchor kind: `{anchor_kind}` | `heldout_book.md`: `{len(heldout_text)}` chars.\n\n"
        "## Agent Checklist (ml-debug-logging — READ BEFORE REPORTING OR SCALING)\n"
        f"- **BLUF:** {a_bluf}\n"
        f"- **Run anomalies:** {anom_s}\n"
        f"- **Rule for this stage:** {a_rule}\n"
        f"- **IMPORTANT (action required):** Read `{heldout_path.relative_to(ROOT)}` and `{bcontrast_path.relative_to(ROOT)}` verbatim before Stage 1/2 generation; report any `⚠️` anomaly above.\n"
    )
    print(f"WROTE {run_md_p}", flush=True)


if __name__ == "__main__":
    main()
