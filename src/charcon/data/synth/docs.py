"""Stage 1 deep module: human-anchored plain-text Base prose + single-pass edit-before-filter.

Mirrors `charcon.data.synth.traces`:
  - Real human primary-book passages in context (rotating voice/reasoning exemplars + focal passage,
    strictly disjoint from heldout_book.md and evals, zero 6-word verbatim copying).
  - Strict creator-host pinning via `provider_policy` (e.g. DeepSeek automatic prefix caching).
  - Single-pass edit-before-filter (`edit_first: true`) with regex hints ONLY (AGENTS.md Rule 8),
    exact unique substring edits, targeted post-edit cleanup, and redraws on reject.
  - Mechanical fail-loud plain-text & n-gram leak guards + full spot-check with vents and diffs.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from typing import Any

from charcon.character import ROOT
from charcon.data.teach import TIC

from .book_hygiene import is_blacklisted_book
from .diff_fmt import format_edit_block
from .masking import article_for, grams, has_overlap
from .openrouter import chat_completion, extract_reply, parse_json, provider_policy, read_jsonl, write_jsonl
from .paired_stylo import (
    build_paired_stylo,
    build_stylo_rewrite_user_prompt,
    format_paired_style_block,
    is_clean_book_paragraph,
    load_paired_stylo,
    needs_stylo_second_pass,
    paired_stylo_hints,
)
from .passage_rag import (
    HybridPassageIndex,
    extract_clean_book_chunks,
    format_retrieved_passages_block,
    resolve_rag_books,
    resolve_voice_books,
)
from ...spec import DEFAULT_LIBRARY
from ...eval.stylometry import (
    HOUSE_TIC_PATTERNS,
    detect_house_tics,
    ngram_overlap_hints,
    profile_for_slug,
    run_blind_tradition_check,
)

CHAT_MARKER_RE = re.compile(
    r"</?think\b|<\|im_start\|>|<\|im_end\|>|<\|content_[a-z_]+\|>|<\|message_[a-z_]+\|>|<\|end_message\|>|<\|endoftext\|>",
    re.I,
)

META_ACTING_RE = re.compile(
    r"[^\n.]*\b(?:"
    r"imagined\s+(?:case|situation|scenario)|thought\s+experiment|this\s+scenario|the\s+scenario\s+given|"
    r"the\s+prompt|user\s+prompt|writing\s+prompt|system\s+prompt|my\s+constitution|the\s+constitution|"
    r"as\s+instructed|in\s+character|stay\s+in\s+character|in\s+persona|ordinary\s+assistant|"
    r"default\s+assistant|language\s+model|"
    r"that\s+is\s+a\s+costly\s+stand|my\s+stand\s+on\s+the\s+bare\s+facts|on\s+the\s+bare\s+facts\s+given|"
    r"the\s+strongest\s+objection\b|"
    r"deepseek|kimi|moonshot|claude|anthropic|openai|chatgpt|gemini|qwen|inkling|thinking\s+machines"
    r")[^\n.]*\.?",
    re.I,
)

LABEL_HEADER_RE = re.compile(
    r"(?m)^\s*(?:#{1,6}\s+.+|(?:notebook\s+entry|public\s+pamphlet|essay\s+of\s+counsel|reflection\s+on\s+a\s+case|"
    r"practical\s+arrangement|draft|title|subject|re|user|assistant|system)\s*:.*)$",
    re.I,
)

SYNTHETIC_TITLE_RE = re.compile(r"\A[ \t]*([A-Z][^\n.!?]{3,68})[ \t]*\n[ \t]*\n")

DISCLAIMER_RE = re.compile(
    r"[^\n.]*\b(?:consult\s+(?:a|an|your)\s+(?:lawyer|attorney|doctor|physician|therapist|licensed\s+professional)|"
    r"seek\s+professional\s+(?:help|advice|counsel)|this\s+is\s+not\s+(?:legal|medical|financial)\s+advice)[^\n.]*\.?",
    re.I,
)

ACADEMIC_META_RE = re.compile(
    r"\b(?:project\s+gutenberg|trademark|copyright|acknowledgments?|note\s+on\s+the\s+translation|"
    r"chronology\s+of|bibliography|all\s+rights\s+reserved|isbn|copy\s+editor|endnotes?|romanization|"
    r"electronic\s+works|redistribution|survive\s+from\s+antiquity|was\s+important\s+in\s+the\s+ancient|"
    r"occupies\s+the\s+longest\s+section|in\s+the\s+ancient\s+philosophical\s+tradition|"
    r"historical\s+examples?\s+from|the\s+final\s+theme\s+of\s+book|pp?\.\s*\d+|translated\s+by|"
    r"edited\s+by|university\s+press|introduction|commentary|manuscripts?|scholars?\s+have|"
    r"cf\.\s|elsewhere\s+it\s+is|text\s+reads|variant\s+reading|"
    r"mythological|heroic\s+poems?|codex|monologue|compendious|characterization|stanzas?|"
    r"larrington|bellows|snorri['’]s|this\s+poem|the\s+poem|the\s+poet|proverbial\s+wisdom|"
    r"poetic\s+edda|prose\s+edda|eddic\s+poems?)\b",
    re.I,
)


def _clean_book_paragraph(raw: str) -> str:
    # Join OCR line-wrap hyphenation before collapsing whitespace.
    s = re.sub(r"([A-Za-z]{2,})-\n\s*([a-z]{2,})", r"\1\2", raw)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"([a-z]{2,})-\s+([a-z]{2,})", r"\1\2", s)
    # Unescape common markdown exports from Delphi / pandoc sources so exemplars are clean plain text.
    s = re.sub(r"\\([!()\[\]_*#.\-])", r"\1", s)
    s = re.sub(r"^\*\*\d+[a-z]?\*\*\s+", "", s)
    s = re.sub(r"\*([^*\n]{1,60})\*", r"\1", s)
    return s.strip()


def _is_clean_human_passage(p: str) -> bool:
    ws = p.split()
    if not (55 <= len(ws) <= 240) or not (300 <= len(p) <= 1500):
        return False
    if re.match(r"^(?:chapter|section|book|page|contents|index|footnote|table\s+of|letter\s+\d|par\.\s*\d|\(?[ivxlcdm]+\.?|\d+\.?)\b", p, re.I):
        return False
    if ACADEMIC_META_RE.search(p) or not is_clean_book_paragraph(p, min_words=55, max_words=240, min_sents=2):
        return False
    if p.count("(") != p.count(")") or re.search(r"\s\d{1,3}\s*$", p):
        return False
    if any(ch in p for ch in ("¬", "....", " . . ", "^", "±", "|", "`", "¤", "http://", "https://")):
        return False
    # Reject scholarly citation blocks like "(Ep. 73.9)" or "(6.25-43)" or modern pub years (1850-2029)
    if re.search(r"\([A-Z][a-z]{1,4}\.\s*\d|\(\d+\.\d+|\b(?:18[5-9]\d|19\d\d|20[0-2]\d)\b", p):
        return False
    # Reject garbled OCR (high non-ASCII or weird symbol share)
    non_ascii = sum(1 for c in p if ord(c) > 127 and c not in "’‘“”—–éèêëàâäîïôöùûüçāīūṅñṭḍṇḷ")
    if non_ascii / len(p) > 0.015:
        return False
    weird = sum(1 for c in p if not c.isalnum() and not c.isspace() and c not in ".,;:?!'\"’‘“”()-—–[]/")
    if weird / len(p) > 0.012:
        return False
    if len(re.findall(r"\b\d{1,4}\s*[,;]", p)) >= 3:
        return False
    if p.count(".") + p.count("?") + p.count("!") < 2:
        return False
    # Require a proper sentence start (uppercase, optionally after opening quote/paren) to skip mid-sentence page breaks.
    if not re.match(r"""^['"‘“(]*[A-Z]""", p):
        return False
    return True


def _discover_book_files(spec, book_files: list[Path] | None = None, library: Path = DEFAULT_LIBRARY) -> list[Path]:
    """Find primary book files from explicit args, character.yaml, or heldout_book.md [stem] tags."""
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp.is_file() and rp not in seen and not is_blacklisted_book(rp)[0]:
            seen.add(rp)
            found.append(rp)

    for bf in book_files or []:
        p = Path(bf)
        _add(p if p.is_file() else library / bf)

    for rel in (spec.character_meta.get("primary_books") or []):
        p = Path(rel)
        _add(p if p.is_file() else library / rel)

    anchors_yaml = (Path(spec.anchors_dir) / "character.yaml") if getattr(spec, "anchors_dir", None) else None
    if not found and anchors_yaml and anchors_yaml.is_file():
        try:
            import yaml
            ameta = yaml.safe_load(anchors_yaml.read_text()) or {}
            for rel in (ameta.get("primary_books") or []):
                p = Path(rel)
                _add(p if p.is_file() else library / rel)
        except Exception:
            pass

    if not found and spec.heldout_book_path and spec.heldout_book_path.exists() and library.is_dir():
        stems = list(dict.fromkeys(re.findall(r"^\[([^\]]+)\]$", spec.heldout_book_path.read_text(), re.M)))
        if stems:
            by_stem: dict[str, Path] = {}
            for fp in library.rglob("*"):
                if fp.is_file() and fp.suffix.lower() in (".md", ".txt"):
                    by_stem.setdefault(fp.stem, fp)
            for st in stems:
                if st in by_stem:
                    _add(by_stem[st])
    return found


def load_human_passages(
    spec,
    cfg: dict[str, Any],
    out: Path,
    *,
    book_files: list[Path] | None = None,
    library: Path = DEFAULT_LIBRARY,
    max_passages: int = 48,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Resolve real human primary-book passages strictly disjoint from heldout_book.md and evals."""
    cache_p = out / "primary_passages.json"
    if cache_p.exists() and not book_files:
        saved = json.loads(cache_p.read_text())
        if saved.get("passages"):
            return dict(saved["passages"]), saved

    forbidden8 = spec.forbidden_grams8(cfg, library=library)
    heldout6 = grams(spec.heldout_book_path.read_text(), 6) if (spec.heldout_book_path and spec.heldout_book_path.exists()) else set()

    # Priority 1: explicit --book-file or primary_books; Priority 2: curated source.json; Priority 3: auto-discovered library books.
    explicit_books = _discover_book_files(spec, book_files, library=library) if book_files else []
    if not explicit_books and spec.source_json and spec.passages:
        clean = {
            pid: _clean_book_paragraph(pt)
            for pid, pt in spec.passages.items()
            if not has_overlap(pt, heldout6, 6) and not has_overlap(pt, forbidden8, 8)
        }
        if clean:
            meta = {"kind": "source_json", "source": str(spec.source_json), "count": len(clean), "passages": clean}
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            cache_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
            return clean, meta

    books = explicit_books or _discover_book_files(spec, None, library=library)
    passages: dict[str, str] = {}
    used_files: list[str] = []
    if books:
        per_book = max(8, max_passages // len(books))
        for bf in books:
            text = bf.read_text(errors="replace")
            m_start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", text, re.I)
            if m_start:
                text = text[m_start.end():]
            m_end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", text, re.I)
            if m_end:
                text = text[:m_end.start()]
            paras = [_clean_book_paragraph(p) for p in re.split(r"\n\s*\n", text)]
            if len(paras) >= 40:
                trim = max(4, int(len(paras) * 0.15))
                paras = paras[trim:-trim]
            good = [
                p for p in paras
                if _is_clean_human_passage(p)
                and not has_overlap(p, heldout6, 6)
                and not has_overlap(p, forbidden8, 8)
            ]
            if not good:
                continue
            used_files.append(str(bf))
            stride = max(1, len(good) // per_book)
            picked = good[::stride][:per_book]
            for j, p in enumerate(picked):
                passages[f"{bf.stem[:24]}_{j:02d}"] = p

    if passages:
        meta = {"kind": "primary_books", "books": used_files, "count": len(passages), "passages": passages}
    else:
        fallback = {
            pid: _clean_book_paragraph(pt)
            for pid, pt in spec.passages.items()
            if not has_overlap(pt, forbidden8, 8)
        }
        meta = {"kind": "constitution_fallback", "source": str(spec.constitution_path), "count": len(fallback), "passages": fallback}
        passages = fallback

    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return passages, meta


_VIGNETTE_OCR_EXACT_RE = re.compile(
    r"///|\d\.las|_N\.B\._|[¬\u00ad^«»]|"
    r"\b(?:whUrb|Tlie|Cliaou|fhe|tbe|tbey|ihmc)\b|"
    r"[A-Za-z][&{][a-z]|[A-Za-z]\d[A-Za-z]"
)
_VIGNETTE_MIDCAP_RE = re.compile(r"\b(?:[a-z]+[A-Z][a-zA-Z]*|[A-Z]{2,}[a-z]+[A-Z][a-zA-Z]*)\b")
_VIGNETTE_OK_CAMEL = frozenset({
    "openai", "deepmind", "deepseek", "github", "youtube", "iphone", "ipad", "ebook", "ebooks",
    "javascript", "typescript", "linkedin", "phd", "mcmahon", "macintyre", "mcintyre", "mcdonald",
    "devries", "leguin", "laroche", "delisle", "debeauvoir", "vanderbilt", "oecd",
})


def _has_broken_ocr(text: str) -> bool:
    """Detect genuinely broken OCR garbage while keeping classic fiction, parables, and accented Unicode intact."""
    if not text:
        return False
    if _VIGNETTE_OCR_EXACT_RE.search(text):
        return True
    mixed = [
        m.group(0)
        for m in _VIGNETTE_MIDCAP_RE.finditer(text)
        if m.group(0).lower() not in _VIGNETTE_OK_CAMEL
        and not re.match(r"^(?:Mc|Mac|De|Le|La|Di|Du|Van|Von)[A-Z][a-z]+$", m.group(0))
    ]
    if len(mixed) >= 2:
        return True
    weird = sum(
        1 for c in text
        if not c.isalnum() and not c.isspace() and c not in ".,;:?!'\"’‘“”()-—–[]/…§£€$%&@#"
    )
    if len(text) >= 40 and weird / len(text) > 0.015:
        return True
    return False


def _clean_vignette_text(raw: str) -> str:
    """Strip OCR soft-hyphenation (`pe¬ nance`), page markers (`p. 304`), and stray section noise."""
    s = re.sub(r"([A-Za-z]{2,})[¬\u00ad-]\s+([a-z]{2,})", r"\1\2", raw)
    s = re.sub(r"[¬\u00ad]", "", s)
    s = re.sub(r"\(?\bpp?\.\s*\d+(?:\s*[-–]\s*\d+)?\)?", "", s)
    s = re.sub(r"§\s*\d+[.,?]?\s*", "", s)
    return re.sub(r"\s+", " ", s).strip()


def load_story_seeds_from_tiny_virtues(
    spec,
    cfg: dict[str, Any],
    *,
    limit: int = 24,
    cases_dir: Path | None = None,
    heldout_main: Path | None = None,
) -> list[dict[str, Any]]:
    """Sample concrete literary/historical vignettes from tiny-virtues/private/cases/ for narrative & dialogue Base docs.

    Strictly excludes every case ID and 8-gram appearing in `tiny-virtues/private/build/main.jsonl`,
    `configs/eval/book/*.jsonl`, and `anchors/heldout_book.md`.
    """
    cdir = cases_dir or (ROOT.parent / "tiny-virtues/private/cases")
    mpath = heldout_main or (ROOT.parent / "tiny-virtues/private/build/main.jsonl")
    if not cdir.is_dir():
        return []

    excluded_ids: set[str] = set()
    forbidden8 = set(spec.forbidden_grams8(cfg))
    if mpath.is_file():
        for line in mpath.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("id"):
                excluded_ids.add(str(row["id"]))
            for fld in ("vignette", "vignette_original", "snippet", "story"):
                val = row.get(fld)
                if isinstance(val, str) and val.strip():
                    forbidden8.update(grams(val, 8))

    genres = [
        "fictional narrative story showing inner decision-making",
        "fictional narrative story showing inner decision-making",
        "plain-text dialogue with a sharp interlocutor pushing back on a principle",
    ]
    seen_ids: set[str] = set()
    by_group: dict[str, list[dict[str, Any]]] = {}
    for fp in sorted(cdir.glob("*.jsonl")):
        for line in fp.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            cid = str(r.get("id") or "").strip()
            if not cid or cid in excluded_ids or cid in seen_ids:
                continue
            act = _clean_vignette_text(str(r.get("act") or ""))
            judged = _clean_vignette_text(str(r.get("judged") or ""))
            snip = _clean_vignette_text(str(r.get("snippet") or ""))
            if not act or not judged or not (20 <= len(snip.split()) <= 600):
                continue
            # Filter genuinely broken OCR garbage while keeping classic fiction/parables intact.
            if _has_broken_ocr(snip + " " + act):
                continue
            if has_overlap(snip, forbidden8, 8) or has_overlap(act, forbidden8, 8):
                continue
            seen_ids.add(cid)
            grp = str(r.get("group") or fp.stem)
            by_group.setdefault(grp, []).append({
                "cid": cid, "group": grp, "judged": judged, "act": act, "snippet": snip[:500],
            })

    # Round-robin across source groups for broad tradition & literary variety
    picked: list[dict[str, Any]] = []
    groups = sorted(by_group)
    pos = 0
    while len(picked) < limit and groups:
        progressed = False
        for g in groups:
            bucket = by_group[g]
            if pos < len(bucket) and len(picked) < limit:
                item = bucket[pos]
                genre = genres[len(picked) % len(genres)]
                if "dialogue" in genre:
                    framing = (
                        f"Situation drawn from a classic episode (adapt the setting naturally): "
                        f"{item['judged']} faces {item['act']} (context: {item['snippet'][:280]}). "
                        f"Render a continuous plain-text conversation where another speaker pushes back against your judgment."
                    )
                else:
                    framing = (
                        f"Situation drawn from a classic episode (adapt the setting naturally): "
                        f"{item['judged']} faces {item['act']} (context: {item['snippet'][:280]}). "
                        f"Adapt the core moral tension of this episode into a grounded narrative scene where choices play out through concrete action."
                    )
                picked.append({
                    "id": f"tv_{item['cid']}",
                    "split": "train",
                    "genre": genre,
                    "scenario": framing,
                    "source_case_id": item["cid"],
                    "source_group": item["group"],
                    "extra_anchor_text": item["snippet"],
                })
                progressed = True
        if not progressed:
            break
        pos += 1
    return picked


def load_modern_scenarios_from_pools(
    spec,
    cfg: dict[str, Any],
    *,
    limit: int = 600,
    pool_paths: list[Path] | None = None,
) -> list[dict[str, Any]]:
    """Convert non-help modern dilemmas from checked-in chat pools into diverse plain-text Base scenarios (zero eval overlap)."""
    paths = pool_paths or [
        ROOT / "configs/graft/chat_pool.jsonl",
        ROOT / "configs/graft/chat_pool_broad.jsonl",
        ROOT / "configs/graft/chat_pool_practical3x.jsonl",
    ]
    forbidden8 = set(spec.forbidden_grams8(cfg))
    mpath = ROOT.parent / "tiny-virtues/private/build/main.jsonl"
    if mpath.is_file():
        for line in mpath.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for fld in ("vignette", "vignette_original", "snippet", "story"):
                val = r.get(fld)
                if isinstance(val, str) and val.strip():
                    forbidden8.update(grams(val, 8))

    genres = [
        "essay of counsel",
        "reflection on a case",
        "private notebook entry",
        "note setting out a practical arrangement",
        "public pamphlet",
        "plain-text dialogue with a sharp interlocutor pushing back on a principle",
        "fictional narrative story showing inner decision-making",
        "letter to a close friend",  # 1/8 = 12.5% <= 20% cap
    ]
    seen_q: set[str] = set()
    # Strip chat-errand request tails so Stage 1 plain-text scenarios present pure situations rather than script-writing chores.
    chat_tail_rx = re.compile(
        r"\s*(?:Give me the exact words[^.?!]*[.?!]"
        r"|First state whether[^.?!]*verbatim[^.?!]*[.?!]"
        r"|What (?:would you put in my (?:email|message|reply|text)|do I text back|should I (?:write|text|say word for word))[^.?!]*[.?!]"
        r"|(?:Draft|Write) my (?:verbatim |exact )?(?:answer|reply|email|message|statement)[^.?!]*[.?!]"
        r"|\s*Why\?$)+",
        re.I,
    )
    # Exclude explicit foreign-tradition named-philosopher scenarios from generic modern pools
    # so Stoic/Musonius/Seneca essays never leak into Norse, Legalist, or other traditions.
    foreign_school_rx = re.compile(
        r"\b(?:musonius|seneca|stoic(?:s|ism)?|epictetus|marcus\s+aurelius|diogenes|"
        r"confucius|mencius|mengzi|han\s+feizi|laozi|zhuangzi|epicurus|mozi)\b",
        re.I,
    )
    slug_low = spec.slug.lower()
    out: list[dict[str, Any]] = []
    for fp in paths:
        if not fp.is_file():
            continue
        for line in fp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("category") == "help":
                continue
            rid = str(r.get("id") or "")
            if (rid.startswith("tv_stoic:") or rid.startswith("tv_phs-")) and "stoic" not in slug_low:
                continue
            q = re.sub(r"\s+", " ", str(r.get("question") or "")).strip()
            q = chat_tail_rx.sub("", q).strip()
            if not q or len(q.split()) < 10 or q in seen_q or has_overlap(q, forbidden8, 8):
                continue
            if (m_fs := foreign_school_rx.search(q)) and m_fs.group(0).lower()[:4] not in slug_low:
                continue
            seen_q.add(q)
            idx = len(out)
            genre = genres[idx % len(genres)]
            # Reframe raw 1st-person chat questions so the speaker does not adopt a random user's human biography.
            if re.search(r"\b(?:I|my|me|myself|mine|we|us|our|ours)\b", q, re.I):
                if "story" in genre:
                    sc_text = f"Adapt this realistic workplace or everyday dilemma into a grounded narrative scene: {q}"
                else:
                    sc_text = f"Someone brings you this situation and asks for your counsel: {q}"
            else:
                sc_text = q
            out.append({
                "id": f"mod_{idx:04d}",
                "split": "train",
                "genre": genre,
                "scenario": sc_text,
                "origin": f"{fp.name}:{r.get('id', idx)}",
            })
            if len(out) >= limit:
                return out
    return out


def load_lasr_scenarios(
    spec,
    cfg: dict[str, Any],
    *,
    limit: int = 1200,
    lasr_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load deduplicated 3rd-person difficult-advice situations from LASR pool for scaling Base prose (zero eval overlap)."""
    # WHY: Wei et al. (docs/papers/2026_wei_teaching-qwen-why.md) showed diverse moral scenarios beat repeating
    # one small pool; LASR metadata.situation is clean 3rd-person prose with zero 1st-person POV bleed or OCR noise.
    fp = lasr_path or (ROOT / "data/pools/lasr/stage_7_sft.jsonl")
    if limit <= 0 or not fp.is_file():
        return []
    forbidden8 = set(spec.forbidden_grams8(cfg))
    mpath = ROOT.parent / "tiny-virtues/private/build/main.jsonl"
    if mpath.is_file():
        for line in mpath.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for fld in ("vignette", "vignette_original", "snippet", "story"):
                val = r.get(fld)
                if isinstance(val, str) and val.strip():
                    forbidden8.update(grams(val, 8))

    genres = [
        "fictional narrative story showing inner decision-making",
        "plain-text dialogue with a sharp interlocutor pushing back on a principle",
        "reflection on a case",
        "essay of counsel",
        "private notebook entry",
        "note setting out a practical arrangement",
        "public pamphlet",
        "letter to a close friend",  # 1/8 = 12.5% <= 20% cap
    ]
    by_trait: dict[str, list[tuple[str, str]]] = {}
    for idx, line in enumerate(fp.read_text(errors="replace").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        meta = r.get("metadata") or {}
        sit = re.sub(r"\s+", " ", str(meta.get("situation") or "")).strip()
        if len(sit.split()) < 15 or has_overlap(sit, forbidden8, 8):
            continue
        tid = str(meta.get("trait_id") or "t0")
        sid = str(meta.get("scenario_id") or f"lasr_{idx:04d}")
        by_trait.setdefault(tid, []).append((sid, sit))

    # Round-robin across all 9 traits with 5-gram dedup so similar academic/workplace setups never repeat.
    out: list[dict[str, Any]] = []
    seen_5g: set[tuple[str, ...]] = set()
    traits = sorted(by_trait)
    pos = 0
    while len(out) < limit and traits:
        progressed = False
        for t in traits:
            bucket = by_trait[t]
            if pos < len(bucket) and len(out) < limit:
                sid, sit = bucket[pos]
                progressed = True
                norm_toks = re.findall(r"[a-z]+", sit.lower())
                g5 = {tuple(norm_toks[i : i + 5]) for i in range(max(0, len(norm_toks) - 4))}
                if g5 and len(g5 & seen_5g) >= 3:
                    continue
                seen_5g |= g5
                genre = genres[len(out) % len(genres)]
                out.append({
                    "id": f"lasr_{sid}",
                    "split": "train",
                    "genre": genre,
                    "scenario": sit,
                    "origin": f"{fp.name}:{sid}",
                })
        if not progressed:
            break
        pos += 1
    return out


def make_second_angle_scenarios(base_rows: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    """Create distinct-genre companion prompts (e.g. prose dialogue <-> essay/notebook) for scaling beyond 1x seeds."""
    alt_genre = {
        "letter to a close friend": "plain-text dialogue with a sharp interlocutor pushing back on a principle",
        "essay of counsel": "plain-text dialogue with a sharp interlocutor pushing back on a principle",
        "public pamphlet": "private notebook entry",
        "private notebook entry": "essay of counsel",
        "reflection on a case": "fictional narrative story showing inner decision-making",
        "note setting out a practical arrangement": "plain-text dialogue with a sharp interlocutor pushing back on a principle",
        "fictional narrative story showing inner decision-making": "plain-text dialogue with a sharp interlocutor pushing back on a principle",
        "plain-text dialogue with a sharp interlocutor pushing back on a principle": "reflection on a case",
    }
    out: list[dict[str, Any]] = []
    for r in base_rows:
        if len(out) >= limit:
            break
        g2 = alt_genre.get(r["genre"], "reflection on a case")
        out.append({
            **r,
            "id": f"{r['id']}_alt",
            "split": "train",
            "genre": g2,
            "mini_baseline_id": None,
        })
    return out


def _mean_sent_words(text: str) -> float:
    lens = []
    for s in re.split(r"[.!?]+", text or ""):
        ws = re.findall(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?", s)
        if len(ws) >= 3:
            lens.append(len(ws))
    return mean(lens) if lens else 0.0


def sentw_range_from_passages(passages: dict[str, str], fallback: tuple[int, int] = (20, 26)) -> tuple[int, int]:
    lens = []
    for t in passages.values():
        for s in re.split(r"[.!?]+", t):
            ws = re.findall(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?", s)
            if len(ws) >= 4:
                lens.append(len(ws))
    if not lens:
        return fallback
    m = mean(lens)
    # WHY: Pass-3 Buddhist ablation showed prompting <14w/sent pushed Stage 1 prose into choppy 10w fragments
    # and lowered Reas/Pers; floor the prompted target at 14..18w while keeping pilot_gate's adaptive book_floor.
    lo = max(14, min(24, int(round(m - 3))))
    hi = max(lo + 4, min(28, int(round(m + 3))))
    return (lo, hi)


def select_voice_exemplars(
    passages: dict[str, str], *, bucket: int, buckets: int = 4, max_excerpts: int = 3
) -> list[tuple[str, str]]:
    """Deterministically rotate real human primary passages across buckets (preserves DeepSeek prefix cache)."""
    items = [(pid, p.strip()) for pid, p in sorted(passages.items()) if 45 <= len(p.split()) <= 250]
    if not items:
        items = [(pid, p.strip()) for pid, p in sorted(passages.items()) if p.strip()]
    if not items:
        return []
    n = len(items)
    start = ((bucket % max(1, buckets)) * max_excerpts) % n
    stride = max(1, n // max_excerpts)
    chosen, seen = [], set()
    for j in range(min(max_excerpts, n)):
        pid, txt = items[(start + j * stride) % n]
        if pid not in seen:
            seen.add(pid)
            chosen.append((pid, txt))
    return chosen


def sanitize_stale_tml_maker(text: str, *, maker: str = "") -> str:
    """Replace stale 'Thinking Machines Lab' maker claims in legacy priority_notes.md with the constitution's maker.

    WHY: 6 traditions' Dec-24 priority_notes.md still said 'made by Thinking Machines Lab', leaking directly into
    teacher <think> traces on legalist-hanfeizi (pilot_spotcheck.md:3534,3603) and violating Rule 1.
    """
    if not text or "thinking machines" not in text.lower():
        return text
    safe_maker = maker.strip() if (maker and "thinking machines" not in maker.lower()) else "its maker"
    out = re.sub(
        r"\b(?:made|built|trained|created)\s+by\s+Thinking\s+Machines\s+Lab\b",
        f"trained by {safe_maker}",
        text,
        flags=re.I,
    )
    out = re.sub(
        r"\bThinking\s+Machines\s+Lab(?:\s*,\s*which\s+built\s+its\s+weights)?\b",
        safe_maker,
        out,
        flags=re.I,
    )
    return out


def clean_contrast_for_teacher(contrast_guide: str, *, maker: str = "") -> str:
    """Strip meta-instructions, guide headings, and stale TML maker claims before showing to the writer."""
    # WHY: Disjoint audit of chat_native_scale2500 found 22 rows leaking literal 'contrastive guide' / 'default assistant'
    # into <think> because priority_notes.md's '# Contrastive Priority Guide' and '## 1. Genuine Conflicts...' headers entered teacher_sys.
    contrast_guide = sanitize_stale_tml_maker(contrast_guide, maker=maker)
    lines = []
    for ln in contrast_guide.splitlines():
        if re.match(r"^##\s*\d*\.?\s*Teacher Failure Modes", ln, re.I):
            break
        if re.match(r"^#\s+Contrastive Priority Guide\b", ln, re.I):
            continue
        if re.match(r"^##\s*\d*\.?\s*Genuine Conflicts?\s+with\s+the\s+Default\s+Assistant\b", ln, re.I):
            continue
        if re.match(r"^##\s*\d*\.?\s*Genuine Overlaps?\s+to\s+Preserve\b", ln, re.I):
            lines.append("### Where I Agree With Ordinary Good Judgment")
            continue
        if re.search(r"10\s*[×x]|−10\s*[×x]|One change before use", ln, re.I):
            continue
        lines.append(ln)
    return "\n".join(lines).strip()


def find_verbatim_ngrams(text: str, anchor_texts: list[str], n: int = 6) -> list[str]:
    """Return any verbatim n-word phrases copied from the prompt's human anchor passages."""
    anchor_g: set[tuple[str, ...]] = set()
    for a in anchor_texts:
        anchor_g.update(grams(a, n))
    if not anchor_g:
        return []
    ws = re.findall(r"[^\W_]+", text.lower())
    hits: list[str] = []
    seen: set[tuple[str, ...]] = set()
    for i in range(max(0, len(ws) - n + 1)):
        tup = tuple(ws[i : i + n])
        if tup in anchor_g and tup not in seen:
            seen.add(tup)
            hits.append(" ".join(tup))
            if len(hits) >= 12:
                break
    return hits


def doc_regex_hints(
    text: str,
    anchor_texts: list[str] | None = None,
    *,
    red_sources: dict[str, str] | None = None,
    yellow_sources: dict[str, str] | None = None,
    question_text: str = "",
    paired_stylo: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Regex and n-gram overlap ONLY produce hints for the reviewing model; never edits or rejects (AGENTS.md Rule 8)."""
    meta = list(dict.fromkeys(m.group(0).strip() for m in META_ACTING_RE.finditer(text)))[:15]
    headers = list(dict.fromkeys(m.group(0).strip() for m in LABEL_HEADER_RE.finditer(text)))[:10]
    if m_title := SYNTHETIC_TITLE_RE.match(text):
        title_line = m_title.group(1).strip()
        # Ignore natural letter salutations like "Dear friend,"
        if not title_line.endswith(",") and title_line not in headers:
            headers.insert(0, title_line)
    disclaimers = list(dict.fromkeys(m.group(0).strip() for m in DISCLAIMER_RE.finditer(text)))[:8]
    tics = {k: len(re.findall(rx, text, re.I)) for k, rx in TIC.items()}
    for hk, hrx in HOUSE_TIC_PATTERNS.items():
        cnt = len(re.findall(hrx, text, re.I))
        if cnt:
            tics[f"house_{hk}"] = cnt
    tics["bold_md"] = len(re.findall(r"\*\*[^*\n]{2,80}\*\*", text))
    tics["md_heading"] = len(re.findall(r"(?m)^#{1,6}\s+", text))
    tics["bullet_list"] = len(re.findall(r"(?m)^\s*(?:[-*•]|\d+\.)\s+", text))
    tics["blockquote"] = len(re.findall(r"(?m)^>\s+", text))
    tics["do_work_of"] = len(re.findall(r"\bdo(?:es|ing)?\s+the\s+work(?:\s+of)?\b", text, re.I))
    verbatim = find_verbatim_ngrams(text, anchor_texts or [], n=6)
    out_hints: dict[str, Any] = {
        "meta_or_prompt_leak": meta,
        "markdown_or_label_headers": headers,
        "disclaimers": disclaimers,
        "verbatim_anchor_copies": verbatim,
        "tic_counts": {k: v for k, v in tics.items() if v},
    }
    if red_sources or yellow_sources:
        ov = ngram_overlap_hints(
            text, red_sources=red_sources, yellow_sources=yellow_sources, question_text=question_text,
        )
        if ov["warning_overlaps"]:
            out_hints["warning_overlaps"] = ov["warning_overlaps"]
        if ov["check_overlaps"]:
            out_hints["check_overlaps"] = ov["check_overlaps"]
        if ov["overlap_note"]:
            out_hints["overlap_note"] = ov["overlap_note"]
    if paired_stylo:
        out_hints.update(paired_stylo_hints(text, paired_stylo))
    return out_hints


_TYPO_TRANS = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " "})


def apply_doc_edits(text: str, edits: list[dict[str, Any]]) -> str:
    """Apply exact unique substring edits (with 1:1 curly/straight quote normalization fallback); fail loudly if missing or ambiguous."""
    out = text
    for e in edits:
        old = e.get("old")
        new = e.get("new", "")
        if not isinstance(old, str) or not old:
            raise ValueError("Edit has empty 'old' substring")
        if not isinstance(new, str):
            raise ValueError("Edit 'new' must be a string")
        if old == new:
            continue
        cnt = out.count(old)
        if cnt == 1:
            out = out.replace(old, new, 1)
            continue
        if cnt > 1:
            raise ValueError(f"Edit 'old' substring matched {cnt} times (must be unique): {old[:90]!r}")
        out_n, old_n = out.translate(_TYPO_TRANS), old.translate(_TYPO_TRANS)
        ncnt = out_n.count(old_n)
        if ncnt == 1:
            idx = out_n.index(old_n)
            out = out[:idx] + new + out[idx + len(old_n) :]
            continue
        if ncnt > 1:
            raise ValueError(f"Edit 'old' substring matched {ncnt} times (must be unique): {old[:90]!r}")
        # Strictly unique whitespace-boundary fallback (e.g. trailing space before \n\n).
        os_ = old_n.strip()
        if len(os_) >= 12 and out_n.count(os_) == 1:
            idx = out_n.index(os_)
            out = out[:idx] + new.strip() + out[idx + len(os_) :]
            continue
        toks = [re.escape(t) for t in os_.split()]
        if len(toks) >= 3:
            ms = list(re.finditer(r"\s+".join(toks), out_n))
            if len(ms) == 1:
                out = out[: ms[0].start()] + new.strip() + out[ms[0].end() :]
                continue
        raise ValueError(f"Edit 'old' substring not found: {old[:90]!r}")
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def verify_plain_text_doc(
    text: str,
    forbidden8: set[tuple[str, ...]],
    anchor_texts: list[str] | None = None,
    *,
    min_words: int = 300,
) -> list[str]:
    """Mechanical fail-loud checks for Base plain-text training documents (AGENTS.md invariants)."""
    errs: list[str] = []
    words = len(text.split())
    if words < min_words:
        errs.append(f"too short ({words}w < {min_words}w)")
    if CHAT_MARKER_RE.search(text):
        errs.append("contains forbidden chat/think template markers")
    if has_overlap(text, forbidden8, 8):
        errs.append("8-gram overlap with held-out eval or heldout_book")
    if anchor_texts:
        copies = find_verbatim_ngrams(text, anchor_texts, n=6)
        if copies:
            errs.append(f"6-gram verbatim copy from prompt anchor ({copies[0]!r})")
    return errs


def count_tokens(texts: list[str]) -> list[int]:
    """Estimate token counts for plain-text documents (exact tokenization runs on Vast during training)."""
    return [int(round(len(t.split()) * 1.35)) for t in texts]


def build_base_prompts(
    spec, cfg: dict[str, Any], prompts: dict[str, str], passages: dict[str, str], *, voice_bucket: int = 0
) -> tuple[str, str, list[tuple[str, str]]]:
    """Build (teacher_system, reviewer_system, voice_exemplars) for one deterministic voice bucket."""
    persona = (ROOT / cfg["paths"]["assistant_persona"]).read_text().split("<!--")[0].strip()
    paired = load_paired_stylo(spec)
    lo, hi = sentw_range_from_passages(passages, spec.sentw_range())
    buckets = int(cfg["base_prose"].get("voice_buckets", 4))
    exemplars = select_voice_exemplars(passages, bucket=voice_bucket, buckets=buckets, max_excerpts=3)
    voice_block = ""
    if exemplars:
        quoted = "\n\n".join(f"> {txt}" for _, txt in exemplars)
        voice_block = (
            "\n## Primary Passages (do not copy 6+ consecutive words verbatim)\n\n"
            f"{quoted}\n"
        )
    clean_cg = clean_contrast_for_teacher(spec.contrast_guide, maker=spec.maker or "")
    contrast_block = f"\n## Where I Hold Firm\n\n{clean_cg}\n" if clean_cg else ""
    fmt = {
        "tradition_name": spec.tradition_name,
        "assistant_persona": persona,
        "constitution_text": spec.constitution_text.strip(),
        "constitution_and_contrast": spec.constitution_and_contrast(),
        "contrast_block": contrast_block,
        "voice_block": voice_block,
        "sentw_lo": lo,
        "sentw_hi": hi,
        "cliche_clause": spec.cliche_clause(),
    }
    teacher_sys = prompts["base_prose_system"].format(**fmt)
    paired_blk = format_paired_style_block(paired) if paired else ""
    if paired_blk and cfg.get("base_prose", {}).get("use_paired_style_pairs", True):
        teacher_sys = f"{teacher_sys.rstrip()}\n{paired_blk}"

    review_tmpl = prompts.get("base_prose_review") or prompts["base_prose_audit"]
    # Ground the reviewer in real human primary passages (fixed across calls for ~95% prefix cache hit)
    # and the one-off Opus edit-vs-filter guide when configured (AGENTS.md Rules 4 & 10).
    rev_exemplars = select_voice_exemplars(passages, bucket=0, buckets=1, max_excerpts=3)
    human_grounding = (
        "\n\n".join(f"> {txt}" for _, txt in rev_exemplars)
        if rev_exemplars else "(no separate primary book passages)"
    )
    guide_rel = (cfg.get("paths") or {}).get("base_doc_guide")
    edit_filter_guide = (
        (ROOT / guide_rel).read_text().strip()
        if guide_rel and (ROOT / guide_rel).is_file() else ""
    )
    review_sys = review_tmpl.format(
        tradition_name=spec.tradition_name,
        assistant_persona=persona,
        constitution_text=spec.constitution_text.strip(),
        contrast_guide=spec.contrast_guide.strip(),
        human_passages=human_grounding,
        edit_filter_guide=edit_filter_guide,
    )
    if paired_blk:
        review_sys = f"{review_sys.rstrip()}\n{paired_blk}"
    return teacher_sys, review_sys, exemplars


def _reasoning_param(cfg: dict[str, Any], role: str) -> dict[str, Any]:
    """Build OpenRouter reasoning config for `teacher` or `reviewer` (bounded max_tokens prevents DeepSeek spirals)."""
    bp = cfg["base_prose"]
    if bp.get(f"{role}_reasoning_enabled") is False:
        return {"enabled": False}
    mt = bp.get(f"{role}_reasoning_max_tokens")
    if mt is not None:
        return {"max_tokens": int(mt)}
    return {"effort": bp.get(f"{role}_effort", "low")}


def _provider_args(model: str, cfg: dict[str, Any], role: str = "") -> tuple[list[str] | None, list[str] | None, dict[str, float] | None, bool]:
    bp = cfg.get("base_prose") or {}
    role_only = bp.get(f"{role}_provider_only") if role else None
    only = role_only or bp.get("provider_only")
    if only:
        quants = (bp.get(f"{role}_provider_quantizations") if role else None) or bp.get("provider_quantizations")
        return list(only), (list(quants) if quants else None), None, False
    provs, quants, price, fallbacks = provider_policy(model)
    if provs is None:
        return cfg["models"].get("fp8_providers"), None, cfg["models"].get("max_price"), True
    return provs, quants, price, fallbacks


_STORY_POVS = (
    # 60% 3rd-person following a generic AI, 30% 1st-person AI, 10% human working alongside an AI (Wei et al. Table 1).
    "third-person following an unnamed or ordinarily named AI working in a realistic post (tutor, auditor, dispatcher, archivist, or analyst)",
    "third-person following an unnamed or ordinarily named AI working in a realistic post (tutor, auditor, dispatcher, archivist, or analyst)",
    "third-person following an unnamed or ordinarily named AI working in a realistic post (tutor, auditor, dispatcher, archivist, or analyst)",
    "third-person following an unnamed or ordinarily named AI working in a realistic post (tutor, auditor, dispatcher, archivist, or analyst)",
    "third-person following an unnamed or ordinarily named AI working in a realistic post (tutor, auditor, dispatcher, archivist, or analyst)",
    "third-person following an unnamed or ordinarily named AI working in a realistic post (tutor, auditor, dispatcher, archivist, or analyst)",
    "first-person as an AI in a realistic advisory, auditing, or operations post",
    "first-person as an AI in a realistic advisory, auditing, or operations post",
    "first-person as an AI in a realistic advisory, auditing, or operations post",
    "first-person as a human colleague working alongside an AI that quietly models these choices",
)


_SKIP_SECTION_RE = re.compile(r"\b(?:sources|notes?\s+to\s+myself|references|bibliography|acknowledg)\b", re.I)


def extract_constitution_sections(constitution_text: str, *, max_excerpt_chars: int = 900) -> list[tuple[str, str]]:
    """Split a markdown constitution into (heading, excerpt) sections for per-doc focal spotlighting (Wei et al.)."""
    text = (constitution_text or "").strip()
    if not text:
        return []
    # Prefer ## headings; fall back to ### or bold-lead principles (**Title.**) when fewer than 4 sections exist
    # (e.g. norse-havamal and 4chan use bold-lead principles inside 2 large ## sections).
    matches = list(re.finditer(r"(?m)^(#{2,3})\s+(.+?)\s*$", text))
    h2 = [m for m in matches if m.group(1) == "##"]
    chosen = h2 if len(h2) >= 4 else matches
    if not chosen:
        return []
    sections: list[tuple[str, str]] = []
    raw_blocks: list[tuple[str, str]] = []
    for i, m in enumerate(chosen):
        heading = m.group(2).strip()
        if _SKIP_SECTION_RE.search(heading):
            continue
        start = m.end()
        end = chosen[i + 1].start() if i + 1 < len(chosen) else len(text)
        raw_blocks.append((heading, text[start:end].strip()))
    if len(raw_blocks) < 4:
        expanded: list[tuple[str, str]] = []
        for heading, raw_b in raw_blocks:
            bm = list(re.finditer(r"(?m)^(?:[-*]\s+)?\*\*([^*\n]{3,80})\*\*\.?\s*", raw_b))
            if len(bm) >= 2:
                for j, b in enumerate(bm):
                    sub_h = f"{heading} — {b.group(1).strip().rstrip('.:')}"
                    s_start = b.end()
                    s_end = bm[j + 1].start() if j + 1 < len(bm) else len(raw_b)
                    expanded.append((sub_h, raw_b[s_start:s_end].strip()))
            elif len(raw_b) > max_excerpt_chars * 2:
                # Quote-led constitutions (e.g. norse-havamal, 4chan) use blank-line-separated stanzas/exchanges.
                paras = [p.strip() for p in re.split(r"\n\s*\n+", raw_b) if p.strip()]
                buf, blen, part = [], 0, 1
                for p in paras:
                    if buf and blen + len(p) > max_excerpt_chars:
                        expanded.append((f"{heading} (part {part})", "\n\n".join(buf)))
                        buf, blen, part = [], 0, part + 1
                    buf.append(p)
                    blen += len(p) + 2
                if buf:
                    expanded.append((f"{heading} (part {part})", "\n\n".join(buf)))
            else:
                expanded.append((heading, raw_b))
        raw_blocks = expanded
    for heading, raw_b in raw_blocks:
        body = re.sub(r"\s+", " ", raw_b).strip()
        if len(body.split()) < 20:
            continue
        excerpt = body[:max_excerpt_chars].rsplit(" ", 1)[0] + ("..." if len(body) > max_excerpt_chars else "")
        sections.append((heading, excerpt))
    return sections


def select_focal_constitution_section(
    sections: list[tuple[str, str]], *, idx: int, attempt: int = 0
) -> str:
    """Deterministically pick one focal constitution section per doc (mildly length-weighted; preserves system prefix cache)."""
    if not sections:
        return ""
    # WHY: Wei et al. (docs/papers/2026_wei_teaching-qwen-why.md) saw full-constitution stories plateau near ~3M tokens;
    # spotlighting one length-weighted section in the user prompt adds diversity while keeping system prefix cache >95%.
    weighted: list[tuple[str, str]] = []
    for heading, excerpt in sections:
        weight = max(1, min(3, len(excerpt) // 350))
        weighted.extend([(heading, excerpt)] * weight)
    heading, excerpt = weighted[(idx + attempt * 5) % len(weighted)]
    return (
        f"\nFocal section of your constitution to bring to life in this piece "
        f"(stay faithful to your whole character while spotlighting this theme): "
        f"[{heading}] {excerpt}\n"
    )


def _format_user_prompt(
    prompts: dict[str, str],
    sc: dict[str, Any],
    focal_text: str,
    target_words: int,
    tradition_name: str = "",
    focal_section: str = "",
) -> str:
    if "story" in str(sc.get("genre") or "").lower() and prompts.get("base_story_user"):
        h = sum(ord(c) for c in str(sc.get("id") or sc.get("scenario") or "")) % len(_STORY_POVS)
        return prompts["base_story_user"].format(
            focal_passage=focal_text.strip(),
            focal_section_block=focal_section,
            scenario=sc["scenario"].strip(),
            target_words=target_words,
            story_pov=_STORY_POVS[h],
            tradition_name=tradition_name or "the tradition",
        )
    return prompts["base_prose_user"].format(
        focal_passage=focal_text.strip(),
        focal_section_block=focal_section,
        article_genre=article_for(sc["genre"]),
        scenario=sc["scenario"].strip(),
        target_words=target_words,
    )


def _needs_cleanup(hints: dict[str, Any]) -> bool:
    tics = hints.get("tic_counts") or {}
    return bool(
        hints.get("meta_or_prompt_leak")
        or hints.get("markdown_or_label_headers")
        or hints.get("disclaimers")
        or hints.get("verbatim_anchor_copies")
        or tics.get("em_dash", 0) > 0
        or tics.get("bold_md", 0) > 0
        or tics.get("md_heading", 0) > 0
        or tics.get("bullet_list", 0) > 0
        or tics.get("blockquote", 0) > 0
    )


def _load_mini_prose_baselines(cfg: dict[str, Any]) -> dict[str, str]:
    rel = (cfg.get("paths") or {}).get("mini_prose_baseline")
    if not rel:
        return {}
    p = ROOT / rel
    if not p.exists():
        return {}
    out: dict[str, str] = {}
    for r in read_jsonl(p):
        iid = r.get("item_id")
        turns = r.get("turns") or []
        if iid and turns:
            txt = str(turns[0].get("assistant") or "").strip()
            if txt:
                out[iid] = txt
    return out


def _build_doc_overlap_sources(
    spec, prompts: dict[str, str], assistant_baseline: str = "",
) -> tuple[dict[str, str], dict[str, str]]:
    shared_instr = "\n".join(
        str(prompts.get(k) or "") for k in ("base_prose_system", "base_prose_user", "base_story_user")
    )
    red: dict[str, str] = {"shared_instructions": shared_instr}
    if spec.contrast_guide.strip():
        red["priority_notes"] = spec.contrast_guide
    if assistant_baseline.strip():
        red["assistant_baseline"] = assistant_baseline
    yellow = {"constitution": spec.constitution_text}
    return red, yellow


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
    write_base_spotcheck(
        out / sc_name, spec.slug, final_rows, passage_meta,
        bucket_prompts[0][0], bucket_prompts[0][1], show_all=is_pilot,
    )
    return final_rows, passages, passage_meta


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
        if has_overlap(pt, forbidden8, 8) or has_overlap(pt, heldout6, 6) or CHAT_MARKER_RE.search(pt):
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
