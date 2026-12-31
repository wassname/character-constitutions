"""Slop, quote-generosity, and paired-stylometry audit + Pass-2 editorial rewrite helpers for constitutions.

Applies two ideas proven in the Stage 0-2 synthetic data pipeline directly to constitutions themselves:
  1. Empirical paired-completion stylometry (STYLE A real book vs STYLE B model continuation) scored on
     non-quoted editorial prose so generous primary quotes never mask sloppy editorial sentences.
  2. Audit-hinted Pass-2 rewrite targeting ONLY non-quoted editorial prose (never mutating verbatim quotes),
     using exact house-tic, cross-tradition overlap, and empirical stylometric hints, with inline word diffs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import median
from typing import Any

from charcon.character import ROOT, strip_comments
from charcon.data.synth.style.diff_fmt import inline_word_diff
from charcon.data.synth.style.paired_stylo import format_paired_style_block, paired_stylo_hints
from charcon.eval.pilot_checks import (
    _read_constitution_parts,
    discover_constitutions,
    load_disjoint_primary_book,
    ngram_set,
    norm_tokens,
    run_ngram_audit,
)
from charcon.eval.stylometry import HOUSE_TIC_PATTERNS, score_ai_stink

# Constitution-specific editorial slop signals (Rule-8 hints only; never auto-edit without inspection).
EDITORIAL_SLOP_PATTERNS: dict[str, str] = {
    "em_dash": r"—|--",
    "not_but": r"\bnot\b[^.!?\n]{2,55}\bbut\b",
    "worked_dialogue_fanfic": r"(?m)^(?:They say:|I answer:)",
    "how_i_speak_meta": r"(?m)^(?:#{2,3}\s+)?How I speak\b",
    "maker_fanfic": r"\b(?:hold my maker|answer for the\s+\w+|(?:I\s+)?claim(?:ing)?\s+no\s+\w+)\b",
    "editorial_bullets": r"(?m)^\s*[-*•]\s+",
}

_CITATION_LINE_RE = re.compile(
    r"^\s*\((?:[*_]?[A-Z][^)]{2,120}|trans\.|cf\.|Book|Ch\.|§|\d+/|\d+\.)",
    re.I,
)


def split_quotes_and_editorial(body: str) -> dict[str, Any]:
    """Split a rendered constitution body into verbatim primary blockquotes vs non-quoted editorial prose."""
    blocks: list[str] = []
    editorial_lines: list[str] = []
    cur_quote: list[str] = []

    def _flush_quote() -> None:
        if not cur_quote:
            return
        # Drop pure parenthetical citation lines at the end of a blockquote when counting quote words.
        content_lines = [ln for ln in cur_quote if ln.strip() and not _CITATION_LINE_RE.match(ln.strip())]
        text = " ".join(content_lines).strip()
        if text:
            blocks.append(text)
        cur_quote.clear()

    for raw_line in (body or "").splitlines():
        stripped = raw_line.lstrip()
        if stripped.startswith(">"):
            inner = re.sub(r"^>+\s?", "", stripped).strip()
            cur_quote.append(inner)
        else:
            _flush_quote()
            if not re.match(r"^\s*#{1,6}\s+", raw_line):
                editorial_lines.append(raw_line)
    _flush_quote()

    editorial_text = "\n".join(editorial_lines).strip()
    quote_lens = [len(b.split()) for b in blocks]
    quote_words = sum(quote_lens)
    editorial_words = len(editorial_text.split())
    body_words = quote_words + editorial_words

    return {
        "body_words": body_words,
        "quote_words": quote_words,
        "editorial_words": editorial_words,
        "quote_share": round(quote_words / max(1, body_words), 3),
        "n_blockquotes": len(blocks),
        "quote_word_counts": quote_lens,
        "median_quote_words": round(float(median(quote_lens)), 1) if quote_lens else 0.0,
        "min_quote_words": min(quote_lens) if quote_lens else 0,
        "max_quote_words": max(quote_lens) if quote_lens else 0,
        "stingy_quotes_under_30w": sum(1 for w in quote_lens if w < 30),
        "blockquotes": blocks,
        "editorial_text": editorial_text,
    }


def _clean_ocr_source(text: str) -> set[tuple[str, ...]]:
    """Build 4-word shingle set from an OCR/text primary source, stripping verse numbers & scan markers."""
    cleaned = re.sub(r"-\s*\n\s*", "", text)
    cleaned = re.sub(r"\|\|\s*(?:\d+|Pause)\s*\|\|", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"(?m)^\s*(?:BOOK\s+\d+|THE\s+ALMANACS|THE\s+EXAMINATIONS|THE\s+DISCOURSES|Digitized\s+by\s+Google|\d{1,4})\s*$", " ", cleaned, flags=re.I)
    # Strip standalone verse/section numbers so "1. All that we are... 2. All that" stays contiguous
    words = [w for w in re.findall(r"[a-z]+(?:'[a-z]+)?", cleaned.lower().replace("’", "'")) if w]
    return {tuple(words[i : i + 4]) for i in range(max(0, len(words) - 3))}


def verify_quotes_in_sources(blockquotes: list[str], source_paths: list[Path], *, min_shingle_match: float = 0.72) -> dict[str, Any]:
    """Verify every primary blockquote against local primary sources using 4-word verbatim shingles.

    Supports varglight cuts (`...` or `…`), bracketed clarifications (`[word]`), bold emphasis (`**...**`),
    and single-word OCR cleanup (e.g. `ofHeaven` -> `of Heaven`, `Nigasena` -> `Nagasena`), while catching
    paraphrased or invented quotations.
    """
    all_shingles: set[tuple[str, ...]] = set()
    for sp in source_paths:
        if sp.is_file():
            all_shingles.update(_clean_ocr_source(sp.read_text(errors="replace")))

    verified = 0
    missing: list[dict[str, Any]] = []
    for idx, bq in enumerate(blockquotes):
        plain = re.sub(r"\*\*|\*", "", bq)
        segments = [
            s.strip()
            for s in re.split(r"\.{3,}|…|\[[^\]]+\]", plain)
            if len(re.findall(r"[a-z]+(?:'[a-z]+)?", s.lower().replace("’", "'"))) >= 4
        ]
        tot_shingles = 0
        hit_shingles = 0
        for seg in segments:
            ws = re.findall(r"[a-z]+(?:'[a-z]+)?", seg.lower().replace("’", "'"))
            for i in range(max(0, len(ws) - 3)):
                tot_shingles += 1
                if tuple(ws[i : i + 4]) in all_shingles:
                    hit_shingles += 1
        ratio = (hit_shingles / tot_shingles) if tot_shingles else 1.0
        if ratio >= min_shingle_match:
            verified += 1
        else:
            missing.append({"quote_idx": idx, "shingle_match": round(ratio, 3), "preview": bq[:140]})
    return {
        "total_quotes": len(blockquotes),
        "verified_quotes": verified,
        "missing": missing,
        "all_verified": len(missing) == 0,
    }


def audit_constitution_slop(
    target_dir: Path,
    *,
    paired: dict[str, Any] | None = None,
    ai_stink_weights: dict[str, float] | None = None,
    corpus_ngram_report: dict[str, Any] | None = None,
    heldout_text: str | None = None,
    slug_override: str | None = None,
) -> dict[str, Any]:
    """Audit a single constitution folder for quote generosity, editorial AI-slop, and cross-tradition spikes."""
    slug = slug_override or target_dir.name
    body, notes, _meta = _read_constitution_parts(target_dir)
    split = split_quotes_and_editorial(body)
    ed = split["editorial_text"]

    house_counts = {
        k: len(re.findall(rx, ed, re.I))
        for k, rx in HOUSE_TIC_PATTERNS.items()
    }
    house_hits = {k: v for k, v in house_counts.items() if v > 0}
    plain_word_hits = len(re.findall(r"\bplain(?:ly)?\b", ed, re.I))

    slop_counts = {
        k: len(re.findall(rx, body if k == "how_i_speak_meta" else ed, re.I))
        for k, rx in EDITORIAL_SLOP_PATTERNS.items()
    }
    slop_hits = {k: v for k, v in slop_counts.items() if v > 0}

    # Exclude doctrinal words that appear verbatim in this constitution's own primary blockquotes
    # so Pass-2 never swaps away authentic tradition vocabulary (e.g. "humility"/"sweetness" in Gurbani).
    quote_vocab = set(norm_tokens(" ".join(split["blockquotes"])))
    if paired and ed:
        filtered_ai_over = {
            k: v
            for k, v in (paired.get("ai_over") or {}).items()
            if k.startswith("SYN:") or not set(k.split()).issubset(quote_vocab)
        }
        paired_for_ed = {**paired, "ai_over": filtered_ai_over}
        paired_hints = paired_stylo_hints(ed, paired_for_ed)
    else:
        paired_hints = {}
    stink = score_ai_stink(ed, ai_stink_weights, top_sentences=3, top_features=6) if (ai_stink_weights and ed) else {}

    # Check heldout primary-book 6-gram overlap on full body (never leak eval book passages into constitution).
    if heldout_text is None:
        htxt, heldout_ov = load_disjoint_primary_book(slug, body)
    else:
        htxt = heldout_text
        heldout_ov = len(ngram_set(norm_tokens(body), 6) & ngram_set(norm_tokens(htxt), 6)) if htxt else -1

    ng_entry = (corpus_ngram_report or {}).get("per_draft", {}).get(target_dir.name, {})
    all_spikes = list(ng_entry.get("cross_tradition_spikes") or [])
    ed_norm = " ".join(norm_tokens(ed))
    spikes = [sp for sp in all_spikes if sp.get("phrase", "") in ed_norm]
    quote_spikes = [sp for sp in all_spikes if sp.get("phrase", "") not in ed_norm]
    echoes = list(ng_entry.get("prompt_echoes") or [])

    warnings: list[str] = []
    if split["quote_share"] < 0.45:
        warnings.append(f"low primary-blockquote share ({split['quote_share']:.0%} < 45%)")
    if split["n_blockquotes"] > 0 and split["median_quote_words"] < 35:
        warnings.append(f"stingy primary quotes (median {split['median_quote_words']}w < 35w)")
    if plain_word_hits > 0:
        warnings.append(f"editorial uses 'plain/plainly' {plain_word_hits}x")
    if house_hits:
        warnings.append(f"editorial house tics: {house_hits}")
    if slop_counts.get("em_dash", 0) > 0:
        warnings.append(f"editorial em-dashes: {slop_counts['em_dash']}")
    if slop_counts.get("worked_dialogue_fanfic", 0) > 0:
        warnings.append(f"LLM-authored They-say/I-answer dialogues: {slop_counts['worked_dialogue_fanfic']}")
    if slop_counts.get("how_i_speak_meta", 0) > 0:
        warnings.append("meta 'How I speak' style recipe in body")
    if slop_counts.get("maker_fanfic", 0) > 0:
        warnings.append("clever maker/aphorism fanfic phrase in editorial")
    if slop_counts.get("editorial_bullets", 0) > 0:
        warnings.append(f"bulleted editorial list ({slop_counts['editorial_bullets']} items — primes ChatGPT checklists in standalone chat)")
    if paired_hints and float(paired_hints.get("paired_ai_per_100w") or 0.0) >= 3.5:
        warnings.append(f"high editorial paired_ai_per_100w={paired_hints['paired_ai_per_100w']} (>=3.5)")
    if spikes:
        warnings.append(f"cross-tradition boilerplate spikes: {len(spikes)}")
    if heldout_ov > 0:
        warnings.append(f"heldout primary-book 6-gram overlap: {heldout_ov}")

    return {
        "slug": slug,
        "dir": str(target_dir),
        "body_words": split["body_words"],
        "quote_words": split["quote_words"],
        "editorial_words": split["editorial_words"],
        "quote_share": split["quote_share"],
        "n_blockquotes": split["n_blockquotes"],
        "median_quote_words": split["median_quote_words"],
        "stingy_quotes_under_30w": split["stingy_quotes_under_30w"],
        "notes_words": len(notes.split()),
        "plain_word_hits": plain_word_hits,
        "house_hits": house_hits,
        "slop_hits": slop_hits,
        "paired_hints": paired_hints,
        "editorial_ai_stink": stink.get("ai_stink_per_100w"),
        "editorial_stink_tells": [t["feature"] for t in (stink.get("top_tells") or [])[:5]],
        "editorial_worst_sentences": stink.get("worst_sentences") or [],
        "heldout_book_6gram_overlap": heldout_ov,
        "cross_tradition_spikes": spikes,
        "quote_cross_tradition_spikes": quote_spikes,
        "prompt_echoes": echoes,
        "warnings": warnings,
        "clean_uplift": (
            split["quote_share"] >= 0.45
            and split["median_quote_words"] >= 35
            and plain_word_hits == 0
            and not house_hits
            and slop_counts.get("em_dash", 0) == 0
            and slop_counts.get("worked_dialogue_fanfic", 0) == 0
            and slop_counts.get("how_i_speak_meta", 0) == 0
            and slop_counts.get("maker_fanfic", 0) == 0
            and len(spikes) == 0
            and heldout_ov <= 0
        ),
    }


def extract_non_quote_segments(markdown_src: str) -> list[tuple[str, str]]:
    """Split a constitution.md.j2 source into ordered ('comment'|'quote'|'editorial', text) blocks.

    Ensures Pass-2 editorial rewrites NEVER touch Jinja comments ({# ... #}) or verbatim blockquotes (> ...).
    """
    # Keep Jinja comment blocks intact first, then separate blockquote blocks from editorial lines.
    tokens = re.split(r"(\{#.*?#\})", markdown_src, flags=re.S)
    out: list[tuple[str, str]] = []
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("{#") and tok.endswith("#}"):
            out.append(("comment", tok))
            continue
        buf_kind: str | None = None
        buf: list[str] = []
        for line in tok.splitlines(keepends=True):
            kind = "quote" if line.lstrip().startswith(">") else "editorial"
            if buf_kind is None or kind == buf_kind:
                buf_kind = kind
                buf.append(line)
            else:
                out.append((buf_kind, "".join(buf)))
                buf_kind = kind
                buf = [line]
        if buf and buf_kind is not None:
            out.append((buf_kind, "".join(buf)))
    return out


def build_editorial_pass2_prompt(
    tradition_name: str,
    editorial_markdown: str,
    audit: dict[str, Any],
    paired: dict[str, Any] | None = None,
) -> str:
    """Build a Pass-2 stylometric & anti-slop rewrite prompt for constitution editorial prose ONLY."""
    style_block = format_paired_style_block(paired) if paired else ""
    ph = audit.get("paired_hints") or {}
    tells = ph.get("stylo_tells") or []
    worst = ph.get("worst_stylo_sentences") or []
    stink_worst = audit.get("editorial_worst_sentences") or []
    spikes = [s["phrase"] for s in (audit.get("cross_tradition_spikes") or [])[:6]]

    worst_lines = "\n".join(
        f'- "{w["sentence"]}" (tells: {", ".join(w.get("tells") or [])})'
        for w in (worst[:3] or stink_worst[:3])
    )
    return (
        f"Tighten and de-slop ONLY the short editorial prose for the {tradition_name} constitution below.\n"
        "Preserve every heading, every concrete moral decision rule, and every factual boundary.\n"
        "Hard style rules:\n"
        "- Literal, plain, grounded sentences matching STYLE A (real primary book) rather than STYLE B (model essay).\n"
        "- Zero em-dashes ('—' or '--'), zero 'plain' or 'plainly', zero 'not X, but Y' contrast slogans.\n"
        "- Zero clever literary aphorisms or AI-maker fanfic (never write 'I answer for the coat', 'I hold my maker to it', 'I claim no...').\n"
        "- Zero cross-tradition template phrases or meta-instructions about writing style.\n"
        "- Output ONLY the revised editorial markdown with the exact same headings and paragraph/bullet structure.\n"
        f"{style_block}\n"
        "### Empirical audit hints on the current editorial\n"
        f"- Editorial paired_ai_per_100w: {ph.get('paired_ai_per_100w', 'n/a')}\n"
        f"- Editorial cross-tradition AI-stink/100w: {audit.get('editorial_ai_stink', 'n/a')}\n"
        f"- Overused model phrases vs real books: {', '.join(tells) or '(none)'}\n"
        f"- House tics: {json.dumps(audit.get('house_hits') or {})}; plain/plainly={audit.get('plain_word_hits', 0)}\n"
        f"- Editorial slop flags: {json.dumps(audit.get('slop_hits') or {})}\n"
        f"- Cross-tradition boilerplate spikes to eliminate: {json.dumps(spikes)}\n"
        f"- Most model-sounding editorial sentences:\n{worst_lines or '(none)'}\n\n"
        "### Editorial prose to edit\n"
        f"{editorial_markdown}"
    )


def render_editorial_diff(before: str, after: str) -> str:
    """Render an inline ~~deleted~~ / **added** word diff for human review of constitution editorial edits."""
    return inline_word_diff(before, after)


PASS2_DEFAULT_EDITOR = "google/gemini-3.8-flash"
PROTECTED_CONSTITUTION_SLUGS = frozenset({"stoic-musonius"})


def mask_immutable_blocks(markdown_src: str) -> tuple[str, dict[str, str]]:
    """Lock every Jinja comment ({# ... #}) and verbatim blockquote (> ...) behind [[KEEP_N]] tokens."""
    segs = extract_non_quote_segments(markdown_src)
    keep_map: dict[str, str] = {}
    masked_parts: list[str] = []
    idx = 0
    for kind, chunk in segs:
        if kind in ("comment", "quote"):
            tok = f"[[KEEP_{idx}]]"
            keep_map[tok] = chunk
            masked_parts.append(tok + ("\n" if not chunk.endswith("\n") else ""))
            idx += 1
        else:
            masked_parts.append(chunk)
    return "".join(masked_parts), keep_map


def rehydrate_immutable_blocks(edited_masked: str, keep_map: dict[str, str]) -> str:
    """Restore every locked comment/quote byte-identically, failing loudly if any [[KEEP_N]] was dropped."""
    cleaned = re.sub(r"^```(?:markdown|md|jinja|j2)?\s*\n|\n```\s*$", "", edited_masked.strip())
    missing = [tok for tok in keep_map if tok not in cleaned]
    if missing:
        raise ValueError(f"Pass-2 editor dropped {len(missing)} locked block(s): {missing[:6]}")

    rehydrated = cleaned
    for tok, orig in keep_map.items():
        if tok + "\n" in rehydrated:
            rehydrated = rehydrated.replace(tok + "\n", orig if orig.endswith("\n") else orig + "\n", 1)
        else:
            rehydrated = rehydrated.replace(tok, orig, 1)

    # Preserve blank lines between adjacent blockquotes (e.g. after "> (...)") and following paragraphs.
    lines = rehydrated.splitlines()
    spaced: list[str] = []
    for i, line in enumerate(lines):
        spaced.append(line)
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.startswith("> (") and line.endswith(")") and nxt.strip() != "":
            spaced.append("")
        elif line.lstrip().startswith(">") and nxt.strip() != "" and not nxt.lstrip().startswith(">"):
            spaced.append("")
    return "\n".join(spaced).rstrip() + "\n"


def run_editorial_pass2(
    *,
    tradition_name: str,
    markdown_src: str,
    audit: dict[str, Any],
    paired: dict[str, Any] | None,
    cache_dir: Path,
    model: str = PASS2_DEFAULT_EDITOR,
    extra_rules: str = "",
) -> dict[str, Any]:
    """Run Pass-2 paired-stylometry cleanup on editorial prose ONLY, locking quotes and margin notes."""
    from charcon.data.synth.openrouter import chat_completion, extract_reply

    masked, keep_map = mask_immutable_blocks(markdown_src)
    prompt = build_editorial_pass2_prompt(tradition_name, masked, audit, paired=paired)
    lock_rules = (
        "\n\nIMMUTABLE BLOCK LOCKS & WORKED-CASE RULES (MANDATORY):\n"
        "- Keep EVERY [[KEEP_0]], [[KEEP_1]], ... placeholder token EXACTLY as written, on its own line, in order, with zero deletions or renumbering.\n"
        "- Preserve every core doctrine, conflict rule, factual boundary, and worked case.\n"
        "- Remove stiff 'They say: ... / I answer: ...' label patterns in worked cases by turning each into natural, spare first-person prose matching STYLE A, keeping the concrete dilemma and sharp judgment intact.\n"
        "- Replace 'I claim no...' with literal phrasing (e.g. 'I am not a ... and hold no ...').\n"
        "- Cut every em-dash ('—' or '--'), every 'plain'/'plainly', every 'not X, but Y' contrast slogan, and trim overused model cadence words while preserving authentic tradition terms.\n"
        "- Vary sentence length naturally like STYLE A (mix crisp short sentences with concrete everyday ones).\n"
    )
    if extra_rules:
        lock_rules += extra_rules.strip() + "\n"

    rec = chat_completion(
        cache_dir=cache_dir,
        model=model,
        messages=[{"role": "user", "content": prompt + lock_rules}],
        max_tokens=max(8192, min(32768, int(len(masked.split()) * 2.6))),
        temperature=0.3,
        reasoning={"effort": "low"},
        context={"stage": "constitution_pass2", "tradition": tradition_name},
    )
    reply, notes, finish = extract_reply(rec)
    rehydrated = rehydrate_immutable_blocks(reply, keep_map)
    edited_masked = re.sub(r"^```(?:markdown|md|jinja|j2)?\s*\n|\n```\s*$", "", reply.strip())
    diff_md = render_editorial_diff(masked, edited_masked)
    return {
        "rehydrated": rehydrated,
        "diff_md": diff_md,
        "cost": float(rec.get("cost") or 0.0),
        "model": model,
        "finish": finish,
        "notes": notes,
        "n_locked_blocks": len(keep_map),
    }
