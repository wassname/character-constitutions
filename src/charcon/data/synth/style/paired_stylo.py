"""Stage-0 empirical paired-completion stylometry (real book vs model continuation from identical openings).

Why this exists (curing assistant blindness): comparing real primary-book prose (STYLE A) against the teacher's
continuation from the exact same prefix (STYLE B) exposes the model's shared assistant register empirically without
manual word lists or topic confounds. Keep Pass-2 light (2026-12-28 ablation: heavy Pass-2 chopped prose and hurt
raw Personality -0.077 with 0.000 value gain; never chain N passes).

Generates N matched (prefix -> real_book_continuation vs teacher_continuation) pairs once per tradition (~$0.007):
  1. Two concrete contrastive style examples (STYLE A real book vs STYLE B model continuation)
  2. A topic-matched empirical stylometric distribution (model-overused vs book-characteristic phrases & rhythm)
  3. Zero-cost per-document empirical hints passed to the reviewer/editor (AGENTS.md Rule 1).
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from charcon.character import ROOT
from charcon.eval.stylometry import HOUSE_TIC_PATTERNS, _STOPWORDS, _extract_stink_feats, _stink_toks, score_ai_stink

from ..book_hygiene import check_chunk_genre_hygiene, is_blacklisted_book, slice_omnibus_lines
from ..masking import grams, has_overlap
from ..openrouter import chat_completion, extract_reply

_EDITORIAL_RE = re.compile(
    r"\b(?:translator|translated\s+by|introduction|gutenberg|copyright|footnote|appendix|"
    r"manuscript|edition|preface|foreword|editorial|bibliography|glossary|chapter\s+\d+|chap\.|"
    r"ibid\.?|ib\.|cf\.|pp\.\s*\d+|p\.\s*\d+|ed\.\s*by|"
    r"the\s+object\s+of\s+this\s+anecdote|this\s+anecdote|is\s+not\s+much\s+interested\s+in|"
    r"in\s+this\s+passage|this\s+passage\s+illustrates|the\s+author\s+is\s+here|"
    r"throughout\s+the\s+poem|this\s+poem|the\s+poem|the\s+poet|preserved\s+in\s+\w+\s+saga)\b",
    re.I,
)
_BIO_HEADNOTE_RE = re.compile(
    r"\b(?:born\s+(?:c\.|ca\.|about|around|in|near)\s+(?:A\.D\.\s*|B\.C\.\s*)?\d{2,4}|"
    r"died\s+(?:c\.|ca\.|about|around|in|after|before)\s+(?:A\.D\.\s*|B\.C\.\s*)?\d{2,4}|"
    r"(?:A\.D\.|B\.C\.|C\.E\.|B\.C\.E\.)\s*\d{2,4}|"
    r"\bc\.\s*\d{2,4}\b|"
    r"he\s+seems\s+to\s+have\s+had|these\s+stories\s+show)\b",
    re.I,
)
_ALLCAPS_ENTRY_RE = re.compile(r"^[A-Z]{2,}(?:\s+[A-Z]{2,}){0,4}\s+[A-Z][a-z]")
_INDEX_TUPLE_RE = re.compile(r"(?:\(\s*[^)]{0,30}\d{2,4}\s*\)|,\s*\d{2,4}\b)")
# WHY: Pass-3 Taoist/Norse + Track-2 Legalist audits caught archive-OCR backticks, split apostrophes (`say' ing`),
# split-cap OCR (`T h is`, `H e`, `C h'u`), inline asterisks (`self*centeredness`), currency symbols (`_h¤,1`),
# inline footnote markers `(1)`, and trailing bare page numbers leaking into STYLE A / RAG.
_HTML_OR_OCR_RE = re.compile(
    r"</?[a-z]{1,6}\b|///|\^|\||~|[`¤§†‡◊▪■□]|_[A-Za-z0-9]|"
    r"\b[a-z]{2,}'\s+[a-z]{1,4}\b|\s+'\s+|\s'\s+[A-Z]|"
    r"\b(?:T\s+h\s+[a-z]{1,4}|W\s+h?[a-z]{1,3}|H\s+e|M\s+ay|I\s+f|T\s+(?:he|his|hat|hey)|"
    r"[BCDFGHJKLMNPQRSTVWXYZ]\s+h['’][a-z]{1,3}|[BCDFGHJKLMNPQRSTVWXYZ]\s+u)\b|\b[a-z]{2,}\*[a-z]{2,}\b|"
    r"\(\d{1,2}\)|\[\d{1,2}\]|\s\d{1,3}\s*$|\b[A-Z]{4,}\s+[A-Z]{4,}\s+\d{1,4}\b"
)


def clean_book_prose(raw: str) -> str:
    """Normalize OCR line-wrap hyphenation and pandoc/Delphi markdown escapes into clean plain prose."""
    s = re.sub(r"([A-Za-z]{2,})-\n\s*([a-z]{2,})", r"\1\2", raw or "")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"([a-z]{2,})-\s+([a-z]{2,})", r"\1\2", s)
    s = re.sub(r"\*\*\d{1,3}\*\*\s*", "", s)
    s = re.sub(r"\\([!()\[\]_*#.\-])", r"\1", s)
    return s.strip()


def is_clean_book_paragraph(para: str, *, min_words: int = 60, max_words: int = 450, min_sents: int = 3) -> bool:
    """True when a paragraph is clean primary-book body prose (not frontmatter, intro, OCR noise, or index)."""
    p = clean_book_prose(para)
    words = p.split()
    if len(words) < min_words or len(words) > max_words:
        return False
    if _EDITORIAL_RE.search(p) or _BIO_HEADNOTE_RE.search(p) or _ALLCAPS_ENTRY_RE.match(p) or _HTML_OR_OCR_RE.search(p):
        return False
    if p.count("(") != p.count(")"):
        return False
    if len(_INDEX_TUPLE_RE.findall(p)) >= 2:
        return False
    digits = sum(ch.isdigit() for ch in p)
    if digits / max(1, len(p)) > 0.025:
        return False
    if p.count(".") + p.count("?") + p.count("!") < min_sents:
        return False
    if not re.match(r"""^['"‘“(]*[A-Z]""", p):
        return False
    return True


def _strip_gutenberg(text: str) -> str:
    m_start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", text, re.I)
    if m_start:
        text = text[m_start.end() :]
    m_end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", text, re.I)
    if m_end:
        text = text[: m_end.start()]
    return text


def sample_clean_book_prefixes(
    book_files: list[Path],
    *,
    n: int = 60,
    seed: int = 42,
    forbidden6: set[tuple[str, ...]] | None = None,
    forbidden8: set[tuple[str, ...]] | None = None,
) -> list[dict[str, str]]:
    """Extract N clean (pid, prefix, real) pairs balanced round-robin across primary books."""
    f6 = forbidden6 or set()
    f8 = forbidden8 or set()
    rng = random.Random(seed)
    by_book: list[list[dict[str, str]]] = []
    for bf in book_files:
        if not bf.is_file() or is_blacklisted_book(bf)[0]:
            continue
        raw_sliced = "\n".join(slice_omnibus_lines(bf.name, bf.read_text(errors="replace").splitlines()))
        raw = _strip_gutenberg(raw_sliced)
        paras = [clean_book_prose(p) for p in re.split(r"\n\s*\n+", raw)]
        if len(paras) >= 40:
            trim = max(4, int(len(paras) * 0.15))
            paras = paras[trim:-trim]
        book_cands: list[dict[str, str]] = []
        for idx, p in enumerate(paras):
            if not is_clean_book_paragraph(p) or not check_chunk_genre_hygiene(p)[0]:
                continue
            if (f6 and has_overlap(p, f6, 6)) or (f8 and has_overlap(p, f8, 8)):
                continue
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if len(s.split()) >= 4]
            if len(sents) < 6:
                continue
            prefix = " ".join(sents[:2])
            real_cont = " ".join(sents[2:7])
            if prefix.count("(") != prefix.count(")") or real_cont.count("(") != real_cont.count(")"):
                continue
            if 50 <= len(real_cont.split()) <= 220:
                book_cands.append({"pid": f"{bf.stem[:18]}_{idx}", "prefix": prefix, "real": real_cont})
        if book_cands:
            rng.shuffle(book_cands)
            by_book.append(book_cands)
    if not by_book:
        return []
    rng.shuffle(by_book)
    picked: list[dict[str, str]] = []
    while len(picked) < n and any(by_book):
        for bucket in list(by_book):
            if bucket and len(picked) < n:
                picked.append(bucket.pop())
        by_book = [b for b in by_book if b]
    return picked


def _proper_noun_words(texts: list[str]) -> set[str]:
    """Identify words capitalized as proper nouns (mid-sentence >=70% cap, or 100% cap across >=2 occurrences)."""
    mid_cap: Counter[str] = Counter()
    mid_tot: Counter[str] = Counter()
    all_cap: Counter[str] = Counter()
    all_tot: Counter[str] = Counter()
    for t in texts:
        for s in re.split(r"(?<=[.!?])\s+|\n+", t):
            raw_ws = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", s)
            for idx, w in enumerate(raw_ws):
                if len(w) < 3:
                    continue
                lw = w.lower()
                all_tot[lw] += 1
                if w[0].isupper():
                    all_cap[lw] += 1
                if idx > 0:
                    mid_tot[lw] += 1
                    if w[0].isupper():
                        mid_cap[lw] += 1
    out = {w for w, c in mid_tot.items() if c >= 2 and mid_cap[w] / c >= 0.7}
    out |= {w for w, c in all_tot.items() if c >= 2 and all_cap[w] == c}
    return out


def _struct_stats(texts: list[str]) -> dict[str, float]:
    slens = [len(_stink_toks(s)) for t in texts for s in re.split(r"(?<=[.!?])\s+", t) if len(_stink_toks(s)) >= 3]
    tot_w = max(1, sum(len(_stink_toks(t)) for t in texts))
    mean_l = sum(slens) / max(1, len(slens))
    std_l = (sum((x - mean_l) ** 2 for x in slens) / max(1, len(slens))) ** 0.5
    joined = "\n".join(texts)
    return {
        "sent_len_mean": round(mean_l, 1),
        "sent_len_std": round(std_l, 1),
        "semicolon_per_1k": round(joined.count(";") * 1000 / tot_w, 2),
        "emdash_per_1k": round((joined.count("—") + joined.count("--")) * 1000 / tot_w, 2),
        "not_but_per_1k": round(len(re.findall(r"\bnot\b[^.!?]{2,50}\bbut\b", joined, re.I)) * 1000 / tot_w, 2),
    }


def fit_paired_stylo(pairs: list[dict[str, Any]], *, min_count: int = 4, min_log2: float = 1.5) -> dict[str, Any]:
    """Fit a topic-matched empirical stylometric distribution from (prefix, real, model_cont) pairs."""
    if not pairs:
        return {"ai_over": {}, "real_over": {}, "real_struct": {}, "model_struct": {}, "chosen_pairs": []}
    excl = {w for p in pairs for w in _stink_toks(p.get("prefix", "")) if len(w) >= 4}
    excl |= _proper_noun_words([p.get("real", "") for p in pairs] + [p.get("model_cont", "") for p in pairs])

    r_ws = [w for p in pairs for w in _stink_toks(p.get("real", ""))]
    m_ws = [w for p in pairs for w in _stink_toks(p.get("model_cont", ""))]
    r_cnt = _extract_stink_feats(r_ws, excl)
    m_cnt = _extract_stink_feats(m_ws, excl)
    r_tot, m_tot = max(1, len(r_ws)), max(1, len(m_ws))

    ai_over: dict[str, float] = {}
    real_over: dict[str, float] = {}
    for f in set(r_cnt) | set(m_cnt):
        rr = (r_cnt[f] + 0.5) / (r_tot / 10_000.0)
        mr = (m_cnt[f] + 0.5) / (m_tot / 10_000.0)
        lr = math.log2(mr / rr)
        if m_cnt[f] >= min_count and lr >= min_log2:
            ai_over[f] = round(lr, 3)
        elif r_cnt[f] >= min_count and -lr >= min_log2:
            real_over[f] = round(-lr, 3)

    scored: list[tuple[float, dict[str, Any]]] = []
    for p in pairs:
        if not p.get("model_cont") or len(p["model_cont"].split()) < 35:
            continue
        s_m = score_ai_stink(p["model_cont"], ai_over)["ai_stink_per_100w"] if ai_over else 0.0
        s_r = score_ai_stink(p["real"], ai_over)["ai_stink_per_100w"] if ai_over else 0.0
        scored.append((s_m - s_r, p))
    scored.sort(key=lambda x: -x[0])
    chosen = [
        {"pid": p["pid"], "prefix": p["prefix"], "real": p["real"], "model_cont": p["model_cont"]}
        for _, p in scored[:2]
    ]
    return {
        "n_pairs": len(pairs),
        "ai_over": dict(sorted(ai_over.items(), key=lambda x: -x[1])),
        "real_over": dict(sorted(real_over.items(), key=lambda x: -x[1])),
        "real_struct": _struct_stats([p["real"] for p in pairs]),
        "model_struct": _struct_stats([p["model_cont"] for p in pairs]),
        "chosen_pairs": chosen,
    }


def build_paired_stylo(
    spec,
    cfg: dict[str, Any],
    book_files: list[Path],
    out_path: Path,
    *,
    n_pairs: int | None = None,
    force: bool = False,
) -> dict[str, Any] | None:
    """Build and cache anchors/paired_stylo.json once per tradition from clean primary book body chapters."""
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())
    n = int(n_pairs or (cfg.get("base_prose") or {}).get("paired_stylo_pairs", 60))
    heldout6 = (
        grams(spec.heldout_book_path.read_text(), 6)
        if (spec.heldout_book_path and spec.heldout_book_path.exists())
        else set()
    )
    forbidden8 = spec.forbidden_grams8(cfg)
    cands = sample_clean_book_prefixes(book_files, n=n, forbidden6=heldout6, forbidden8=forbidden8)
    if len(cands) < 6:
        return None

    model = (cfg.get("models") or {}).get("base_teacher") or (cfg.get("models") or {}).get("teacher")
    bp = cfg.get("base_prose") or {}
    provs = bp.get("teacher_provider_only")
    quants = bp.get("teacher_provider_quantizations")
    fallbacks = provs is None
    cdir = out_path.parent / "api_paired_stylo"

    def _complete_one(i_c: tuple[int, dict[str, str]]) -> dict[str, Any]:
        i, c = i_c
        rec = chat_completion(
            cache_dir=cdir,
            model=model,
            messages=[{
                "role": "user",
                "content": (
                    "Continue this passage naturally in 4 to 5 sentences. "
                    "Output only the continuation, with no commentary:\n\n" + c["prefix"]
                ),
            }],
            max_tokens=1024,
            temperature=0.8,
            fp8_providers=provs,
            provider_index=i,
            quantizations=quants,
            allow_fallbacks=fallbacks,
            reasoning={"effort": bp.get("teacher_effort", "low")} if "deepseek" in model else None,
            context={"stage": "anchors_paired_stylo", "slug": spec.slug, "pid": c["pid"]},
        )
        txt, _, _ = extract_reply(rec)
        return {
            **c,
            "model_cont": txt.strip(),
            "cost": float(rec.get("cost") or 0.0),
            "cache_path": rec.get("cache_path"),
        }

    with ThreadPoolExecutor(max_workers=10) as ex:
        pairs = list(ex.map(_complete_one, enumerate(cands)))

    fitted = fit_paired_stylo(pairs)
    fitted["model"] = model
    fitted["cost_usd"] = round(sum(p["cost"] for p in pairs), 4)
    fitted["books"] = [str(b) for b in book_files]
    fitted["pairs"] = pairs
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fitted, ensure_ascii=False, indent=2))
    return fitted


def load_paired_stylo(spec) -> dict[str, Any] | None:
    """Load cached anchors/paired_stylo.json for a constitution if available."""
    candidates: list[Path] = []
    if getattr(spec, "anchors_dir", None):
        candidates.append(Path(spec.anchors_dir) / "paired_stylo.json")
    candidates.append(ROOT / ".local/book_pipeline" / spec.slug / "anchors/paired_stylo.json")
    for p in candidates:
        if p.is_file():
            try:
                data = json.loads(p.read_text())
                if data.get("chosen_pairs") or data.get("ai_over"):
                    return data
            except Exception:
                continue
    return None


def format_paired_style_block(paired: dict[str, Any] | None) -> str:
    """Format the concise empirical STYLE A (real book) vs STYLE B (model) contrast block for prompts."""
    if not paired:
        return ""
    chosen = paired.get("chosen_pairs") or []
    if not chosen:
        return ""
    rs = paired.get("real_struct") or {}
    ms = paired.get("model_struct") or {}
    lines = [
        "",
        "## Empirical Writing Style Contrast (same book opening: match STYLE A, avoid STYLE B)",
    ]
    if rs.get("sent_len_std") and ms.get("sent_len_std"):
        lines.append(
            f"Measured sentence-length variation on this tradition's primary books: real prose mean {rs['sent_len_mean']}w "
            f"(std {rs['sent_len_std']}w) vs model continuations mean {ms['sent_len_mean']}w (std {ms['sent_len_std']}w)."
        )
    for i, sp in enumerate(chosen[:2], 1):
        lines += [
            "",
            f'Pair {i} opening: "{sp["prefix"]}"',
            f'- STYLE A (real primary book): "{sp["real"]}"',
            f'- STYLE B (model continuation to avoid): "{sp["model_cont"]}"',
        ]
    return "\n".join(lines) + "\n"


def paired_stylo_hints(text: str, paired: dict[str, Any] | None) -> dict[str, Any]:
    """Zero-cost empirical stylometric hints for the reviewer/editor (Rule 8 context hints ONLY)."""
    if not paired or not paired.get("ai_over"):
        return {}
    st = score_ai_stink(text, paired["ai_over"], top_sentences=3, top_features=6)
    tells = [t["feature"] for t in st.get("top_tells") or []]
    worst = [
        {"sentence": w["sentence"], "tells": w["tells"]}
        for w in (st.get("worst_sentences") or [])[:3]
    ]
    out: dict[str, Any] = {"paired_ai_per_100w": st["ai_stink_per_100w"]}
    if tells:
        out["stylo_tells"] = tells
    if worst:
        out["worst_stylo_sentences"] = worst
    return out


def needs_stylo_second_pass(hints: dict[str, Any], *, threshold: float = 3.5, mode: str = "doc") -> bool:
    """True when a draft exceeds the paired AI-style threshold or carries recurring AI/aphorism house tics."""
    if float(hints.get("paired_ai_per_100w") or 0.0) >= threshold:
        return True
    tics = hints.get("tic_counts") or {}
    for k, v in tics.items():
        if not k.startswith("house_") or v <= 0:
            continue
        if k == "house_is_x_not_y":
            if v >= 2:
                return True
            continue
        return True
    if int(tics.get("not_but") or 0) >= 3:
        return True
    return False


def build_stylo_rewrite_user_prompt(
    tradition_name: str,
    draft: str,
    hints: dict[str, Any],
    *,
    real_struct: dict[str, Any] | None = None,
    paired: dict[str, Any] | None = None,
    mode: str = "doc",
) -> str:
    """Build the conditional Pass-2 stylometric rewrite prompt reusing the prefix-cached teacher system prompt."""
    tells = hints.get("stylo_tells") or []
    worst = hints.get("worst_stylo_sentences") or []
    worst_lines = "\n".join(
        f'- "{w["sentence"]}" (tells: {", ".join(w.get("tells") or [])})'
        for w in worst[:3]
    )
    if mode == "chat":
        # WHY: Exp B (2026-12-28) found aggressive Pass-2 chat rewrites chopped sentences shorter (16.5->14.0w)
        # and slightly hurt raw Pers (-0.077) while cutting tics/bullets cleanly; keep Pass-2 light and preserve fluid length.
        style_blk = format_paired_style_block(paired).strip()
        rhythm_guard = (
            " Preserve fluid, natural sentence lengths and clause flow; do NOT chop sentences into short staccato "
            "fragments or drop natural transitions."
        )
        if style_blk:
            lead = (
                f"Lightly edit this conversational reply written as {tradition_name} so its voice and prose rhythm match "
                "STYLE A (the source prose below) instead of STYLE B (model continuation), keeping the exact "
                "judgment, reasons, and concrete stakes. Never invent facts, names, or gender pronouns not present in "
                "the original reply. Cut flagged AI tells, bullet lists, em dashes, and stacked "
                f"formulaic antithesis, while keeping natural direct speech rather than archaic translation pastiche.{rhythm_guard} "
                "Output ONLY the edited reply.\n\n"
                f"{style_blk}\n\n"
            )
        else:
            lead = (
                f"Lightly tighten ONLY the flagged AI tells, bullet lists, em dashes, and stacked formulaic antithesis "
                f"in this conversational reply written as {tradition_name}, keeping the exact judgment, reasons, "
                f"and natural direct speech. Never invent facts, names, or gender pronouns not present in the original "
                f"reply.{rhythm_guard} Output ONLY the edited reply.\n\n"
            )
        return (
            f"{lead}"
            "### Empirical audit hints on this reply\n"
            f"{hints.get('overlap_note') or '(no overlap flags)'}\n"
            f"- House tic counts: {json.dumps(hints.get('tic_counts') or {})}\n"
            f"- Overused model phrases vs primary books: {', '.join(tells) or '(none)'}\n"
            f"- Most model-sounding sentences:\n{worst_lines or '(none)'}\n\n"
            f"### Reply to tighten\n{draft}"
        )
    rhythm_line = ""
    if real_struct and real_struct.get("sent_len_mean"):
        rhythm_line = (
            f" Keep natural sentence lengths and clause flow matching STYLE A's measured primary-book rhythm "
            f"(mean ~{real_struct['sent_len_mean']} words/sentence, std ~{real_struct.get('sent_len_std', 6.0)}w); "
            "do NOT chop sentences into short staccato fragments or strip ordinary conjunctions when doing so makes the prose choppy."
        )
    return (
        f"Edit this draft written as {tradition_name} so it reads like STYLE A (the real primary book) "
        "instead of STYLE B (model continuation), while preserving every concrete judgment, scene, and "
        f"plain-text paragraph structure.{rhythm_line} Output ONLY the finished plain-text document.\n\n"
        "### Empirical audit hints on this draft\n"
        f"{hints.get('overlap_note') or '(no overlap flags)'}\n"
        f"- House tic counts: {json.dumps(hints.get('tic_counts') or {})}\n"
        f"- Overused model phrases/patterns vs real primary books: {', '.join(tells) or '(none)'}\n"
        f"- Most model-sounding sentences:\n{worst_lines or '(none)'}\n\n"
        f"### Draft to edit\n{draft}"
    )


_CODE_BLOCK_RE = re.compile(r"```.*?```", re.S)
_MD_HEADER_RE = re.compile(r"(?m)^\s*#{1,4}\s+\S")
_BOLD_HEADER_RE = re.compile(r"(?m)^\s*\*\*[^*\n]{3,80}\*\*\s*$")
_BOLD_LEAD_RE = re.compile(r"(?m)^\s*\*\*[^*\n]{3,60}\*\*\s+\S")
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+\.)\s+\S")
_NOT_BUT_RE = re.compile(r"\bnot\b[^.!?\n]{2,60}\bbut\b", re.I)


def chat_structural_defects(text: str, *, question_text: str = "") -> dict[str, Any]:
    """Count high-precision surface prose defects outside fenced code blocks (headers, bullets, house tics, rhythm)."""
    clean = _CODE_BLOCK_RE.sub("", text or "")
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", clean) if len(_stink_toks(s)) >= 3]
    lens = [len(_stink_toks(s)) for s in sents]
    mean_l = sum(lens) / len(lens) if lens else 0.0
    std_l = (sum((x - mean_l) ** 2 for x in lens) / len(lens)) ** 0.5 if lens else 0.0
    q_txt = question_text or ""
    house_hits: dict[str, int] = {}
    for k, rx in HOUSE_TIC_PATTERNS.items():
        # Skip literal user-supplied words (e.g. a charity parade "costume" dilemma is not a teacher house tic).
        if q_txt and re.search(rx, q_txt, re.I):
            continue
        cnt = len(re.findall(rx, clean, re.I))
        if cnt > 0:
            house_hits[k] = cnt
    return {
        "words": max(1, len(_stink_toks(clean))),
        "sent_mean": round(mean_l, 2),
        "sent_std": round(std_l, 2),
        "headers": len(_MD_HEADER_RE.findall(clean)),
        "bold_headers": len(_BOLD_HEADER_RE.findall(clean)) + len(_BOLD_LEAD_RE.findall(clean)),
        "bullets": len(_BULLET_RE.findall(clean)),
        "emdashes": clean.count("—") + clean.count("--"),
        "not_but": len(_NOT_BUT_RE.findall(clean)),
        "house_hits": house_hits,
        "house_total": sum(house_hits.values()),
    }


def needs_chat_surgical_pass2(
    text: str,
    *,
    question_text: str = "",
    not_but_thresh: int = 3,
    emdash_thresh: int = 5,
    house_tics_only: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """True when a chat reply has concrete surface defects (headers/bullets/house tics/stacked antithesis/em-dashes).

    When `house_tics_only=True` (used on `ordinary` rows), never strip user-requested lists, headers, bold speaker
    labels, tables, or poetic rhythm — only trigger Surgical Pass-2 on unprompted AI house tics.
    """
    fl = chat_structural_defects(text, question_text=question_text)
    if house_tics_only:
        fl = dict(fl, headers=0, bold_headers=0, bullets=0, not_but=0, emdashes=0)
        return fl["house_total"] > 0, fl
    hit = (
        fl["headers"] > 0
        or fl["bold_headers"] > 0
        or fl["bullets"] > 0
        or fl["house_total"] > 0
        or fl["not_but"] >= not_but_thresh
        or fl["emdashes"] >= emdash_thresh
    )
    return hit, fl


def build_chat_surgical_pass2_prompt(
    tradition_name: str,
    draft: str,
    defects: dict[str, Any],
    *,
    real_struct: dict[str, Any] | None = None,
) -> str:
    """Surgical JSON-diff Pass-2 prompt for chat replies (leaves clean prose byte-identical, never chops or touches code)."""
    lines: list[str] = []
    if defects.get("headers", 0) > 0:
        lines.append(
            f"- {defects['headers']} markdown section header(s) (`## ...`): delete the header line or fold its topic cleanly into the opening clause of the next paragraph."
        )
    if defects.get("bold_headers", 0) > 0:
        lines.append(
            f"- {defects['bold_headers']} bold markdown lead-in/sub-header(s) (`**...**`): remove bold formatting so it reads as natural spoken prose."
        )
    if defects.get("bullets", 0) > 0:
        lines.append(
            f"- {defects['bullets']} bullet/numbered list item(s): weave ONLY the list block into continuous, natural prose paragraph(s) without shortening sentences."
        )
    if defects.get("house_hits"):
        lines.append(
            f"- Recurring AI/teacher house tics found: {json.dumps(defects['house_hits'])}. Replace ONLY those phrases/clauses with natural direct English."
        )
    if defects.get("not_but", 0) >= 3:
        lines.append(
            f"- Stacked 'not X, but Y' antitheses ({defects['not_but']} occurrences): rephrase all but 1–2 load-bearing ones directly."
        )
    if defects.get("emdashes", 0) >= 5:
        lines.append(
            f"- Heavy em-dash clusters ({defects['emdashes']}): replace excess em-dashes with commas, colons, semicolons, or clean clauses."
        )
    rhythm_hint = ""
    if real_struct and real_struct.get("sent_len_mean"):
        rhythm_hint = (
            f" (target natural primary-book variety ~{real_struct['sent_len_mean']:.0f}w mean, "
            f"±{real_struct.get('sent_len_std', 10.0):.0f}w std)"
        )
    return (
        f"You are doing surgical copy-editing on a conversational reply written as {tradition_name}.\n"
        'Return ONLY valid JSON: {"edits": [{"old": "<exact verbatim substring from reply>", "new": "<clean replacement>"}]}.\n'
        "STRICT RULES:\n"
        "1. Touch ONLY the specific defects listed below. Leave all clean sentences UNTOUCHED (never rewrite the whole reply).\n"
        "2. Every `old` string MUST appear verbatim ONCE in the reply (include surrounding words so each match is unique).\n"
        f"3. Keep fluid, natural sentence lengths and clause flow{rhythm_hint}; do NOT split semicolons or complex clauses into short staccato fragments.\n"
        "4. Preserve the exact moral judgment, concrete reasons, and direct modern voice. Never add archaic costume or unprompted classical metaphors.\n"
        "5. NEVER edit anything inside fenced code blocks (```...```).\n"
        '6. If nothing genuinely needs editing, return {"edits": []}.\n\n'
        "### Defects detected in this reply\n"
        + ("\n".join(lines) if lines else "- (none)")
        + f"\n\n### Reply\n{draft}"
    )


def _overlaps_fenced_code(text: str, sub: str) -> bool:
    idx = text.find(sub)
    if idx < 0:
        return True
    end = idx + len(sub)
    for m in _CODE_BLOCK_RE.finditer(text):
        if not (end <= m.start() or idx >= m.end()):
            return True
    return False


def _has_style_a_content_leak(new_text: str, old_text: str, paired: dict[str, Any] | None) -> bool:
    """True when `new_text` introduces a content-bearing 4-gram copied from STYLE A (`chosen_pairs`) absent in `old_text`."""
    if not paired:
        return False
    src_4g: set[tuple[str, ...]] = set()
    for sp in (paired.get("chosen_pairs") or []):
        sw = _stink_toks(sp.get("real", ""))
        for i in range(max(0, len(sw) - 3)):
            seg = tuple(sw[i : i + 4])
            if sum(1 for w in seg if w not in _STOPWORDS and len(w) >= 4) >= 2:
                src_4g.add(seg)
    if not src_4g:
        return False
    ows = _stink_toks(old_text)
    orig_4g = {tuple(ows[i : i + 4]) for i in range(max(0, len(ows) - 3))}
    nws = _stink_toks(new_text)
    for i in range(max(0, len(nws) - 3)):
        seg = tuple(nws[i : i + 4])
        if seg in src_4g and seg not in orig_4g:
            return True
    return False


def apply_chat_surgical_edits(
    orig: str,
    edits: list[dict[str, Any]],
    *,
    paired: dict[str, Any] | None = None,
    forbidden8: set[tuple[str, ...]] | None = None,
) -> tuple[str, list[dict[str, str]], list[str]]:
    """Apply exact-substring surgical edits with hard invariants (no code edits, no chop, no STYLE A or eval leaks)."""
    cur = orig
    applied: list[dict[str, str]] = []
    skipped: list[str] = []
    p1_fl = chat_structural_defects(orig)
    for ed in edits or []:
        if not isinstance(ed, dict):
            continue
        old = str(ed.get("old") or "")
        new = str(ed.get("new") or "")
        if not old or old == new:
            continue
        if old not in cur:
            skipped.append(f"not_found:{old[:40]!r}")
            continue
        if cur.count(old) > 1:
            skipped.append(f"ambiguous:{old[:40]!r}")
            continue
        if _overlaps_fenced_code(cur, old):
            skipped.append(f"code_block:{old[:40]!r}")
            continue
        if _has_style_a_content_leak(new, old, paired):
            skipped.append(f"style_a_leak:{new[:40]!r}")
            continue
        old_tics = {k for k, rx in HOUSE_TIC_PATTERNS.items() if re.search(rx, old, re.I)}
        new_tics = {k for k, rx in HOUSE_TIC_PATTERNS.items() if re.search(rx, new, re.I)}
        if new_tics - old_tics:
            skipped.append(f"introduces_house_tic:{sorted(new_tics - old_tics)}")
            continue
        cand = cur.replace(old, new, 1)
        if forbidden8 and has_overlap(cand, forbidden8, 8):
            skipped.append("eval_overlap")
            continue
        # Use character length rather than whitespace-split words so CJK, haikus, and micro-banter aren't falsely rejected.
        if len(cand) < max(20, int(len(orig) * 0.65)):
            skipped.append("length_drop")
            continue
        c_fl = chat_structural_defects(cand)
        if p1_fl["sent_mean"] >= 12.0 and c_fl["sent_mean"] < 15.0 and c_fl["sent_mean"] < p1_fl["sent_mean"] * 0.85:
            skipped.append(f"sent_mean_chop:{p1_fl['sent_mean']}->{c_fl['sent_mean']}")
            continue
        cur = cand
        applied.append({"old": old, "new": new})
    return cur, applied, skipped
