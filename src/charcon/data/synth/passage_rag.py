"""Hybrid BM25 + cached dense-embedding retrieval for multi-passage book seeding.

Why this exists: seeding every synthetic doc/chat with diverse, non-repeating primary passages (strictly disjoint
from held-out eval books via 8-gram masking) injects authentic imagery and arguments without leaking test passages
or letting one repeated quote become a >20% student frequency reflex (McDougall 2026).

Pulls k (default 2-3) relevant, non-redundant primary-book passages per scenario/prompt
using Reciprocal Rank Fusion (BM25 lexical + OpenRouter embeddings cosine similarity)
with a usage-count diversity penalty, distinct-book preference, and a relevance floor
that falls back to voice-rhythm excerpts on unrelated modern/practical prompts.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import sqlite3
import threading
import urllib.request
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import yaml

from charcon.character import ROOT
from ...spec import DEFAULT_LIBRARY
from .masking import grams, has_overlap
from .book_hygiene import BOOK_HEADING, check_chunk_genre_hygiene, is_blacklisted_book, slice_omnibus_lines
from .openrouter import ensure_api_keys, ssl_context
from .style.paired_stylo import clean_book_prose, is_clean_book_paragraph

EMBEDDINGS_ENDPOINT = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_EMBED_MODEL = "openai/text-embedding-3-small"

_STOP = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "him", "his",
    "i", "if", "in", "into", "is", "it", "its", "me", "my", "no", "not", "of", "on", "one",
    "or", "our", "out", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "too", "up", "us",
    "was", "we", "were", "what", "when", "which", "who", "will", "with", "would", "you", "your",
})
_TOK_RE = re.compile(r"[a-z]{2,}")
_MD_LINK_RE = re.compile(r"\[([^\]]{1,120})\]\([^)]+\)")
_RAG_NOISE_RE = re.compile(
    r"\b(?:project gutenberg|trademark|copyright|acknowledgments?|note on the translations?|"
    r"translated here from|this translation is concerned|verba seniorum|"
    r"penguin classics|i dedicate this book|chronology of|bibliography|all rights reserved|"
    r"isbn|copy editor|endnotes?|romanization|electronic works|foundation|redistribution|"
    r"manuscript|introductory note|introductory stanzas?|prose\s+links|translator|scholars?|"
    r"commentary|edition|interpolat|stanzas?\s+\d+|cf\.|addenda|hagiographer|"
    r"utilized by the author|first century\s+c\.?e\.?|second century\s+c\.?e\.?|"
    r"third century\s+c\.?e\.?|fourth century\s+c\.?e\.?|banned in iceland|"
    r"mythological|heroic poems|eddic|redaction|in its context in|warring states|dynasty|"
    r"etymology|codex(?:\s+regius)?|m[üu]llenhoff|monologue|thematically arranged|compendious|"
    r"portrays moral progress|the final theme of book|theorizing and advising|"
    r"in one of the letters to|by will durant|the story of civilization|"
    r"this post examines|lesswrong wiki|i encourage you|not as an expert|"
    r"heavily influenced by his teacher|table\s+\d+\.\d+|in later chapters|"
    r"school of names|paucity of sources|philosophical connotations|conventional religion and morality|"
    r"the object of this anecdote|this anecdote|is not much interested in|in this passage|this passage illustrates|"
    r"throughout the poem|this poem|the poem|the poet|preserved in \w+ saga|chap\.|"
    r"oxford world'?s classics|loeb classical|university press|published by|edited by)\b"
    r"|\bvv?\.\s*\d|\b(?:18[5-9]\d|19\d\d|20[0-2]\d)\b|INTRO\s*D\s*UCTIO|\.html#",
    re.I,
)
_OCR_GARBLE_EXACT_RE = re.compile(
    r"\b(?:[A-Za-z]+[0-9:«»¬][A-Za-z]+|[a-z]{1,4}\.{2,}[a-z]{2,}|[a-z]{2,}[A-Z]{2,}[a-zA-Z]*|"
    r"T\s+h\s+[a-z]{1,4}|W\s+h?[a-z]{1,3}|H\s+e|M\s+ay|I\s+f|T\s+(?:he|his|hat|hey)|"
    r"[BCDFGHJKLMNPQRSTVWXYZ]\s+h['’][a-z]{1,3}|[BCDFGHJKLMNPQRSTVWXYZ]\s+u|"
    r"W\s+ay|fhe|tbe|tbey|ihmc)\b|\b[a-z]{2,}\*[a-z]{2,}\b"
)
_OCR_MIXED_CASE_RE = re.compile(r"\b(?:[a-z]{1,}[A-Z][a-zA-Z]*|[A-Z]{2,}[a-z]+[A-Z][a-zA-Z]*)\b")
_OK_CAMEL = frozenset({
    "openai", "deepmind", "deepseek", "github", "youtube", "iphone", "ipad", "ebook", "ebooks",
    "javascript", "typescript", "linkedin", "phd", "mcmahon", "macintyre", "mcintyre", "mcdonald",
    "devries", "leguin", "laroche", "delisle", "debeauvoir", "vanderbilt", "oecd",
})


def _tokenize(text: str) -> list[str]:
    return [w for w in _TOK_RE.findall((text or "").lower()) if w not in _STOP]


_SUTTA_PREFIX_RE = re.compile(r"^[a-z][a-z0-9._-]*:[0-9a-z._-]+:\s*")
_LEADING_SAYING_NUM_RE = re.compile(r"^(?:\d{1,4}(?:\s*,\s*\d{1,4})*)\.\s+(?=[A-Z'\"‘“])")


def _clean_rag_prose(raw: str) -> str:
    s = re.sub(r"\u00ad\s*", "", raw or "")
    s = re.sub(r"\|\|\s*\d+\s*\|\|", "", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = re.sub(r"https?://\S+", "", s)
    # Normalize raw TeX/ASCII triple-dash ('problem---how') and drop horizontal rule lines.
    s = re.sub(r"(?m)^\s*-{3,}\s*$", "", s)
    s = re.sub(r"(?<=\S)\s*---\s*(?=\S)", ", ", s)
    s = _SUTTA_PREFIX_RE.sub("", s.strip())
    s = _LEADING_SAYING_NUM_RE.sub("", s)
    return clean_book_prose(s)


def _split_long_paragraph(p: str, target_words: int = 240, max_words: int = 400) -> list[str]:
    """Split oversized prose blocks (>400w) cleanly on sentence boundaries so multi-page files are not dropped."""
    words = p.split()
    if len(words) <= max_words:
        return [p]
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
    if len(sents) < 2:
        return [p]
    out: list[str] = []
    buf: list[str] = []
    bw = 0
    for s in sents:
        sw = len(s.split())
        if buf and bw + sw > target_words and bw >= 60:
            out.append(" ".join(buf))
            buf, bw = [], 0
        buf.append(s)
        bw += sw
    if buf:
        out.append(" ".join(buf))
    return out


def _has_ocr_garble(p: str) -> bool:
    if any(ch in p for ch in ("¬", "....", " . . ", "^", "±", "`", "¤", "§", "†", "‡", "◊")):
        return True
    if re.search(r"_[A-Za-z0-9]|\b[a-z]{2,}'\s+[a-z]{1,4}\b|\s+'\s+|\s'\s+[A-Z]|\s\d{1,3}\s*$", p):
        return True
    weird = sum(1 for c in p if not c.isalnum() and not c.isspace() and c not in ".,;:?!'\"’‘“”()-—–[]/")
    if weird / max(1, len(p)) > 0.012:
        return True
    if _OCR_GARBLE_EXACT_RE.search(p):
        return True
    mixed = [
        m.group(0)
        for m in _OCR_MIXED_CASE_RE.finditer(p)
        if m.group(0).lower() not in _OK_CAMEL and not re.match(r"^(?:Mc|Mac|De|Le|La|Di|Du|Van|Von)[A-Z][a-z]+$", m.group(0))
    ]
    return len(mixed) >= 2


def is_clean_rag_chunk(p: str) -> bool:
    """True when a primary-book chunk is clean body prose/saying (no translator intros, OCR garbles, or indexes)."""
    if not is_clean_book_paragraph(p, min_words=45, max_words=450, min_sents=2):
        return False
    if not (p[0].isupper() or p[0] in "'\"‘“"):
        return False
    if BOOK_HEADING.match(p) or p.lower().startswith("comment:"):
        return False
    # WHY: Disjoint audit of base_prose_scale6m caught textbook figure callouts, markdown headers, and truncated parens in primary chunks.
    if re.search(r"\b(?:figure|fig\.|table)\s+\d+(?:\.\d+)?\b|^#{1,6}\s+", p, re.I | re.M):
        return False
    if p.count("(") != p.count(")"):
        return False
    if _RAG_NOISE_RE.search(p) or _has_ocr_garble(p):
        return False
    if len(re.findall(r"\b\d{1,4}\s*[,;]", p)) >= 3 or re.search(r"\bpp?\.\s*\d+", p):
        return False
    return True


def _coalesce_short_blocks(raw_paras: list[str]) -> list[str]:
    """Coalesce short blank-line-separated verses/sayings/suttas (e.g. Dhammapada, Desert Fathers, Edda) into 350-900 char blocks."""
    non_empty = [p for p in raw_paras if p]
    if not non_empty:
        return []
    short_frac = sum(1 for p in non_empty if 8 <= len(p) < 260) / len(non_empty)
    if short_frac <= 0.55:
        return non_empty
    out: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for p in raw_paras:
        if not p or re.fullmatch(r"(?:\d{1,4}\.?|[IVXLCDM]{1,6}\.?|#+.*)", p):
            if buf_len >= 340:
                out.append(" ".join(buf))
                buf, buf_len = [], 0
            continue
        if len(p) >= 260:
            if buf_len >= 300:
                out.append(" ".join(buf))
            buf, buf_len = [], 0
            out.append(p)
            continue
        buf.append(p)
        buf_len += len(p) + 1
        if buf_len >= 620:
            out.append(" ".join(buf))
            buf, buf_len = [], 0
    if buf_len >= 300:
        out.append(" ".join(buf))
    return out


def extract_clean_book_chunks(
    book_files: list[Path],
    *,
    heldout6: set[tuple[str, ...]] | None = None,
    forbidden8: set[tuple[str, ...]] | None = None,
    max_per_book: int = 1500,
    max_total_chunks: int = 25000,
) -> list[dict[str, str]]:
    """Extract ALL clean, body-only primary book paragraphs strictly disjoint from heldout_book and evals.

    Coalesces short verse/saying traditions (Dhammapada, Desert Fathers, Edda), strips translator intros
    and OCR garbles, deduplicates across editions, and scales across 10-100 book collections.
    """
    chunks: list[dict[str, str]] = []
    h6 = heldout6 or set()
    f8 = forbidden8 or set()
    existing = [bf for bf in book_files if bf.is_file()]
    if not existing:
        return chunks
    seen_text_sha: set[str] = set()
    eff_per_book = min(max_per_book, max(60, max_total_chunks // len(existing)))
    for bf in existing:
        blocked, _ = is_blacklisted_book(bf)
        if blocked:
            continue
        raw_lines = bf.read_text(errors="replace").splitlines()
        raw = "\n".join(slice_omnibus_lines(bf.name, raw_lines))
        m_start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", raw, re.I)
        if m_start:
            raw = raw[m_start.end():]
        m_end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", raw, re.I)
        if m_end:
            raw = raw[:m_end.start()]
        # Drop SuttaCentral file-marker lines ("@@ ud1.1_translation-en-sujato.json") and per-line segment prefixes
        raw = re.sub(r"(?m)^@@[^\n]*\n?", "\n\n", raw)
        raw = re.sub(r"(?m)^[a-z][a-z0-9._-]*:[0-9a-z._-]+:\s*", "", raw)
        # Split on blank lines first; fall back to single newlines when files are single-newline separated
        blocks = re.split(r"\n\s*\n", raw)
        if len(blocks) < max(8, len(raw) // 6000) and raw.count("\n") >= 15:
            blocks = raw.splitlines()
        raw_paras: list[str] = []
        for b in blocks:
            cp = _clean_rag_prose(b)
            if not cp:
                continue
            raw_paras.extend(_split_long_paragraph(cp))
        paras = _coalesce_short_blocks(raw_paras)
        # Also reject Benedicta Ward / translator intro lines mentioning "translated here from Latin"
        if len(paras) >= 80:
            trim = max(8, int(len(paras) * 0.15))
            paras = paras[trim:-trim]
        elif len(paras) >= 40:
            trim = max(4, int(len(paras) * 0.10))
            paras = paras[trim:-trim]
        elif len(paras) >= 20:
            paras = paras[2:-2]
        good = [
            p for p in paras
            if is_clean_rag_chunk(p)
            and check_chunk_genre_hygiene(p)[0]
            and not (h6 and has_overlap(p, h6, 6))
            and not (f8 and has_overlap(p, f8, 8))
        ]
        if not good:
            continue
        stride = max(1, len(good) // eff_per_book)
        for j, p in enumerate(good[::stride][:eff_per_book]):
            norm_key = re.sub(r"\W+", "", p.lower())[:240]
            sig = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()[:16]
            if sig in seen_text_sha:
                continue
            seen_text_sha.add(sig)
            chunks.append({
                "id": f"{bf.stem[:28]}_{j:04d}",
                "source": bf.stem,
                "text": p,
            })
            if len(chunks) >= max_total_chunks:
                return chunks
    return chunks


def _matches_any(name: str, globs: list[str]) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatch(low, g.lower()) for g in globs)


_EXCERPT_DIR = ROOT / ".local/rag_excerpts"


def _materialize_excerpts(entry: dict, library: Path, excl: list[str]) -> dict[Path, Path]:
    """Map each pinned original to a private, provenance-recorded replacement for Path consumers."""
    excerpts = entry.get("excerpts", [])
    if not isinstance(excerpts, list):
        raise ValueError("RAG excerpts must be a list")
    replacements: dict[Path, Path] = {}
    for item in excerpts:
        if not isinstance(item, dict) or not isinstance(item.get("file"), str):
            raise ValueError("Each RAG excerpt requires a file, lines and sha256")
        path = Path(item["file"])
        source = (path if path.is_file() else library / path).resolve(strict=True)
        if source in replacements:
            raise ValueError(f"Combine all excerpt ranges for {source} in one entry")
        if source.suffix.lower() not in (".txt", ".md") or _matches_any(source.name, excl) or is_blacklisted_book(source)[0]:
            raise ValueError(f"Excluded RAG excerpt source: {source}")
        raw = source.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        if item.get("sha256") != checksum:
            raise ValueError(f"Missing or stale sha256 for RAG excerpt: {source}")
        ranges = item.get("lines")
        if not isinstance(ranges, list) or not ranges:
            raise ValueError(f"Expected non-empty excerpt lines for {source}")
        # Count physical lines, not PDF form feeds. Keep original coordinates for omnibus hygiene.
        lines = StringIO(raw.decode("utf-8"), newline=None).readlines()
        selected = [""] * len(lines)
        previous = 0
        for span in ranges:
            if not (
                isinstance(span, list) and len(span) == 2 and all(type(n) is int for n in span)
                and previous < span[0] <= span[1] <= len(lines)
            ):
                raise ValueError(f"Invalid excerpt lines {span!r} for {source} ({len(lines)} lines)")
            start, end = span
            if previous and start > previous + 1:
                selected[previous] = "\n"  # Separate non-contiguous passages.
            selected[start - 1:end] = lines[start - 1:end]
            previous = end
        text = "".join(slice_omnibus_lines(source.name, selected)).rstrip("\n") + "\n"
        if not text.strip():
            raise ValueError(f"Empty RAG excerpt after book hygiene: {source}")
        provenance = json.dumps({
            "file": str(source), "lines": ranges, "sha256": checksum,
            "selected_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }, indent=2) + "\n"
        digest = hashlib.sha256(provenance.encode()).hexdigest()[:16]
        dest = _EXCERPT_DIR / f"{digest}_{source.name}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        for target, content in ((dest.with_suffix(".json"), provenance), (dest, text)):
            if target.is_file() and target.read_bytes() == content.encode():
                continue
            with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                tmp.write(content.encode())
            Path(tmp.name).replace(target)
        replacements[source] = dest
    return replacements


def _collection_book(path: Path, excerpts: dict[Path, Path], excl: list[str]) -> Path | None:
    source = path.resolve()
    # An earlier anchor's primary_books may still point at a superseded selection.
    if source.is_relative_to(_EXCERPT_DIR):
        return source if source in excerpts.values() else None
    if not source.is_file() or source.suffix.lower() not in (".txt", ".md"):
        return None
    if _matches_any(source.name, excl) or is_blacklisted_book(source)[0]:
        return None
    return excerpts.get(source, source)


def resolve_rag_books(
    spec,
    *,
    seed_books: list[Path] | None = None,
    collections_path: Path | None = None,
    library: Path = DEFAULT_LIBRARY,
    max_books: int = 100,
) -> list[Path]:
    """Resolve a wide 10-100 book RAG collection from configs/graft/rag_collections.yaml (with sibling fallback)."""
    cpath = collections_path or (ROOT / "configs/graft/rag_collections.yaml")
    cfg_data = yaml.safe_load(cpath.read_text()) if cpath.is_file() else {}
    default_excl = list((cfg_data or {}).get("default_exclude_globs") or [])
    entry = ((cfg_data or {}).get("collections") or {}).get(spec.slug)

    if not entry:
        return expand_rag_book_collection(list(seed_books or []), library=library, max_books=max_books)

    excl = default_excl + list(entry.get("exclude_globs") or [])
    excerpts = _materialize_excerpts(entry, library, excl)
    out: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = _collection_book(p, excerpts, excl)
        if rp is not None and rp not in seen and len(out) < max_books:
            seen.add(rp)
            out.append(rp)

    for source in excerpts:
        _add(source)
    for rel in (entry.get("files") or []):
        p = Path(rel)
        _add(p if p.is_file() else library / rel)
    for rel_dir in (entry.get("dirs") or []):
        d = Path(rel_dir)
        d = d if d.is_dir() else (library / rel_dir)
        if not d.is_dir():
            continue
        for fp in sorted(d.rglob("*")):
            _add(fp)
    for sb in (seed_books or []):
        _add(sb)
    return out


def resolve_voice_books(
    spec,
    *,
    seed_books: list[Path] | None = None,
    collections_path: Path | None = None,
    library: Path = DEFAULT_LIBRARY,
    max_books: int = 50,
) -> list[Path]:
    """Resolve dedicated prose-voice books (`voice_books`) for paired stylometry when configured, else RAG books."""
    cpath = collections_path or (ROOT / "configs/graft/rag_collections.yaml")
    cfg_data = yaml.safe_load(cpath.read_text()) if cpath.is_file() else {}
    default_excl = list((cfg_data or {}).get("default_exclude_globs") or [])
    entry = ((cfg_data or {}).get("collections") or {}).get(spec.slug)
    vspec = list((entry or {}).get("voice_books") or [])
    if not vspec:
        return resolve_rag_books(spec, seed_books=seed_books, collections_path=collections_path, library=library, max_books=max_books)

    excl = default_excl + list((entry or {}).get("exclude_globs") or [])
    excerpts = _materialize_excerpts(entry, library, excl)
    out: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = _collection_book(p, excerpts, excl)
        if rp is not None and rp not in seen and len(out) < max_books:
            seen.add(rp)
            out.append(rp)

    for rel in vspec:
        p = Path(rel)
        cand = p if p.exists() else (library / rel)
        if cand.is_dir():
            for fp in sorted(cand.rglob("*")):
                _add(fp)
        elif cand.is_file():
            _add(cand)
    return out or resolve_rag_books(spec, seed_books=seed_books, collections_path=collections_path, library=library, max_books=max_books)


def expand_rag_book_collection(
    seed_books: list[Path],
    *,
    extra_dirs: list[Path] | None = None,
    library: Path = DEFAULT_LIBRARY,
    max_books: int = 100,
) -> list[Path]:
    """Expand seed primary books into a wider 10-100 book tradition RAG collection from tiny-virtues folders."""
    out: list[Path] = []
    seen: set[Path] = set()

    def _add_file(p: Path) -> None:
        rp = p.resolve()
        if (
            rp.is_file()
            and rp.suffix.lower() in (".txt", ".md")
            and not is_blacklisted_book(rp)[0]
            and rp not in seen
            and len(out) < max_books
        ):
            seen.add(rp)
            out.append(rp)

    for bf in seed_books:
        _add_file(bf)

    # Expand sibling files from each seed book's top-level tradition directory under tiny-virtues/private/sources
    lib_res = library.resolve() if library.is_dir() else None
    dirs_to_scan: list[Path] = []
    seen_dirs: set[Path] = set()
    for d in extra_dirs or []:
        rd = (d if d.is_dir() else (library / d)).resolve()
        if rd.is_dir() and rd not in seen_dirs:
            seen_dirs.add(rd)
            dirs_to_scan.append(rd)
    if lib_res is not None:
        for bf in seed_books:
            try:
                rel = bf.resolve().relative_to(lib_res)
            except ValueError:
                continue
            if rel.parts and not rel.parts[0].startswith("_"):
                trad_dir = (lib_res / rel.parts[0]).resolve()
                if trad_dir.is_dir() and trad_dir not in seen_dirs:
                    seen_dirs.add(trad_dir)
                    dirs_to_scan.append(trad_dir)

    for d in dirs_to_scan:
        for fp in sorted(d.rglob("*")):
            if fp.name.lower() in ("readme.md", "manifest.json", "index.md"):
                continue
            _add_file(fp)
            if len(out) >= max_books:
                break
    return out


def fetch_embeddings(
    texts: list[str],
    *,
    model: str = DEFAULT_EMBED_MODEL,
    batch_size: int = 128,
    timeout: int = 45,
) -> np.ndarray | None:
    """Batch-fetch L2-normalized dense embeddings via OpenRouter; returns None cleanly if unavailable."""
    if not texts:
        return None
    ensure_api_keys()
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        return None
    vecs: list[list[float]] = []
    try:
        for i in range(0, len(texts), batch_size):
            batch = [t[:2000] if t.strip() else "empty" for t in texts[i : i + batch_size]]
            req = urllib.request.Request(
                EMBEDDINGS_ENDPOINT,
                data=json.dumps({"model": model, "input": batch}).encode("utf-8"),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_context()) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rows = sorted(data["data"], key=lambda x: int(x.get("index", 0)))
            vecs.extend(r["embedding"] for r in rows)
    except Exception:
        return None
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


class HybridPassageIndex:
    """Thread-safe hybrid BM25 + dense-embedding retriever with diversity-capped multi-passage selection."""

    def __init__(
        self,
        chunks: list[dict[str, str]],
        *,
        embeddings: np.ndarray | None = None,
        cache_path: Path | None = None,
        embed_model: str = DEFAULT_EMBED_MODEL,
        use_embeddings: bool = True,
    ) -> None:
        self.chunks = list(chunks)
        self.embed_model = embed_model
        self._lock = threading.Lock()
        self.usage_counts: list[int] = [0] * len(self.chunks)
        self._query_vecs: dict[str, np.ndarray] = {}

        self._n = len(self.chunks)
        # In-memory SQLite FTS5 index with Porter stemming (same BM25 engine as tobi/qmd, zero subprocesses)
        self._fts = sqlite3.connect(":memory:", check_same_thread=False)
        self._fts.execute("CREATE VIRTUAL TABLE chunks USING fts5(text, tokenize='porter unicode61')")
        if self.chunks:
            self._fts.executemany(
                "INSERT INTO chunks(rowid, text) VALUES (?, ?)",
                [(i, ch["text"]) for i, ch in enumerate(self.chunks)],
            )

        # Dense embeddings (optional, cached on disk keyed by exact chunk fingerprint)
        self.embeddings: np.ndarray | None = None
        if embeddings is not None and len(embeddings) == self._n:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            self.embeddings = (embeddings / np.where(norms > 1e-12, norms, 1.0)).astype(np.float32)
        elif use_embeddings and self._n > 0:
            self.embeddings = self._load_or_build_embeddings(cache_path)

    def _chunks_sha(self) -> str:
        h = hashlib.sha256()
        h.update(self.embed_model.encode("utf-8"))
        for ch in self.chunks:
            h.update(ch["id"].encode("utf-8"))
            h.update(b"\0")
            h.update(ch["text"].encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()

    def _load_or_build_embeddings(self, cache_path: Path | None) -> np.ndarray | None:
        sig = self._chunks_sha()
        if cache_path and cache_path.is_file():
            try:
                npz = np.load(cache_path, allow_pickle=False)
                if str(npz["sha"].item()) == sig and npz["vecs"].shape[0] == self._n:
                    return npz["vecs"].astype(np.float32)
            except Exception:
                pass
        vecs = fetch_embeddings([c["text"] for c in self.chunks], model=self.embed_model)
        if vecs is not None and cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, sha=np.array(sig), vecs=vecs)
        return vecs

    def precompute_queries(self, queries: list[str], *, cache_path: Path | None = None) -> int:
        """Batch-embed unique queries once before parallel generation (~$0.001 per 1k queries)."""
        if self.embeddings is None or not queries:
            return 0
        uniq = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
        # Load cached query vectors if present
        if cache_path and cache_path.is_file():
            try:
                npz = np.load(cache_path, allow_pickle=False)
                keys = list(npz["keys"])
                vecs = npz["vecs"].astype(np.float32)
                for k, v in zip(keys, vecs):
                    self._query_vecs[str(k)] = v
            except Exception:
                pass
        missing = [q for q in uniq if hashlib.sha256(q.encode("utf-8")).hexdigest() not in self._query_vecs]
        if missing:
            vecs = fetch_embeddings(missing, model=self.embed_model)
            if vecs is not None:
                for q, v in zip(missing, vecs):
                    self._query_vecs[hashlib.sha256(q.encode("utf-8")).hexdigest()] = v
                if cache_path is not None and self._query_vecs:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    ks = list(self._query_vecs.keys())
                    vs = np.stack([self._query_vecs[k] for k in ks], axis=0).astype(np.float32)
                    np.savez_compressed(cache_path, keys=np.array(ks), vecs=vs)
        return len(self._query_vecs)

    def _bm25_scores(self, query: str) -> tuple[np.ndarray, list[str]]:
        qtoks = list(dict.fromkeys(_tokenize(query)))[:32]
        scores = np.zeros(self._n, dtype=np.float32)
        if not qtoks or self._n == 0:
            return scores, qtoks
        match_expr = " OR ".join(f'"{t}"' for t in qtoks)
        with self._lock:
            rows = self._fts.execute(
                "SELECT rowid, -bm25(chunks) FROM chunks WHERE chunks MATCH ?",
                (match_expr,),
            ).fetchall()
        for rid, score in rows:
            if 0 <= rid < self._n and score > 0:
                scores[rid] = float(score)
        return scores, qtoks

    def _matched_term_count(self, idx: int, qtoks: list[str]) -> int:
        if not qtoks or idx < 0 or idx >= self._n:
            return 0
        # Prefix-stem match (4+ chars) so Porter-stemmed FTS5 hits count accurately
        ctoks = set(_tokenize(self.chunks[idx]["text"]))
        cstems = {t[:5] for t in ctoks if len(t) >= 5}
        hits = 0
        for q in qtoks:
            if q in ctoks or (len(q) >= 5 and q[:5] in cstems):
                hits += 1
        return hits

    def retrieve(
        self,
        query: str,
        *,
        k: int | None = None,
        n_embed: int = 2,
        n_bm25: int = 2,
        n_least_used: int = 2,
        candidate_pool: int = 12,
        usage_penalty: float = 0.65,
        min_bm25: float | None = None,
        min_cosine: float = 0.30,
        query_vec: np.ndarray | None = None,
    ) -> tuple[list[dict[str, str]], str]:
        """Return (selected_chunks, mode) via slot-based hybrid search: 2 embed + 2 BM25 + 2 least-used.

        When `k` is passed explicitly, returns at most `k` passages; otherwise returns up to
        `n_embed + n_bm25 + n_least_used` (default 6) unique passages with usage-count hub dampening,
        distinct-source preference, and a relevance floor that falls back to least-used voice excerpts.
        """
        target = min(self._n, k if k is not None else (n_embed + n_bm25 + n_least_used))
        if self._n == 0 or target <= 0:
            return [], "empty"
        bm25, qtoks = self._bm25_scores(query)
        top_bm25_idx = int(np.argmax(bm25)) if self._n else -1
        top_bm25 = float(bm25[top_bm25_idx]) if top_bm25_idx >= 0 else 0.0
        eff_min_bm25 = float(min_bm25) if min_bm25 is not None else (5.5 if self._n >= 100 else 1.2)
        # One shared word like “error” is weak evidence even in a small book collection.
        min_terms = 2 if len(qtoks) >= 3 else 1

        cos: np.ndarray | None = None
        top_cos = 0.0
        if self.embeddings is not None:
            qv = query_vec
            if qv is None and query.strip():
                qh = hashlib.sha256(query.strip().encode("utf-8")).hexdigest()
                qv = self._query_vecs.get(qh)
            if qv is not None:
                qn = float(np.linalg.norm(qv))
                if qn > 1e-12:
                    cos = self.embeddings @ (qv / qn).astype(np.float32)
                    top_cos = float(cos.max())

        has_embed_hit = cos is not None and top_cos >= min_cosine
        has_bm25_hit = (
            top_bm25 >= eff_min_bm25
            and self._matched_term_count(top_bm25_idx, qtoks) >= min_terms
        )

        def _pick_ranked(scores: np.ndarray, count: int, picked: list[tuple[int, str]], used_sources: set[str], positive_only: bool, slot_label: str) -> None:
            if count <= 0:
                return
            picked_ids = {i for i, _ in picked}
            pool = [int(i) for i in np.argsort(-scores)[: max(candidate_pool, target * 4)] if (not positive_only or scores[i] > 0)]
            for _ in range(count):
                if len(picked) >= target:
                    break
                best_idx = None
                best_val = -1e9
                for idx in pool:
                    if idx in picked_ids:
                        continue
                    val = float(scores[idx]) / (1.0 + usage_penalty * self.usage_counts[idx])
                    if self.chunks[idx]["source"] in used_sources:
                        val *= 0.7
                    if val > best_val:
                        best_val = val
                        best_idx = idx
                if best_idx is None:
                    break
                picked.append((best_idx, slot_label))
                picked_ids.add(best_idx)
                used_sources.add(self.chunks[best_idx]["source"])

        def _pick_least_used(count: int, picked: list[tuple[int, str]], used_sources: set[str], slot_label: str) -> None:
            if count <= 0 or len(picked) >= target:
                return
            picked_ids = {i for i, _ in picked}
            book_use: dict[str, int] = {}
            for i, ch in enumerate(self.chunks):
                src = ch["source"]
                book_use[src] = book_use.get(src, 0) + self.usage_counts[i]
            # Strictly prefer lowest chunk usage FIRST, breaking ties by least-used book and books not yet in this result
            for _ in range(count):
                if len(picked) >= target:
                    return
                best_idx = None
                best_key = None
                for idx in range(self._n):
                    if idx in picked_ids:
                        continue
                    src = self.chunks[idx]["source"]
                    key = (self.usage_counts[idx], 1 if src in used_sources else 0, book_use.get(src, 0), idx)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_idx = idx
                if best_idx is None:
                    return
                picked.append((best_idx, slot_label))
                picked_ids.add(best_idx)
                src = self.chunks[best_idx]["source"]
                used_sources.add(src)
                book_use[src] = book_use.get(src, 0) + 1

        with self._lock:
            picked: list[tuple[int, str]] = []
            used_sources: set[str] = set()
            if not has_embed_hit and not has_bm25_hit:
                _pick_least_used(target, picked, used_sources, "voice_fallback")
                for idx, _ in picked:
                    self.usage_counts[idx] += 1
                return [{**self.chunks[idx], "slot": sl} for idx, sl in picked], "voice_fallback"

            # Scale slots proportionally when caller asks for a smaller explicit k
            if k is not None and k < (n_embed + n_bm25 + n_least_used):
                q_embed = min(n_embed, max(1, k // 2)) if has_embed_hit else 0
                q_bm25 = min(n_bm25, max(1, k - q_embed - (1 if k >= 3 else 0))) if has_bm25_hit else 0
                q_least = max(0, k - q_embed - q_bm25)
            else:
                q_embed = n_embed if has_embed_hit else 0
                q_bm25 = n_bm25 if has_bm25_hit else 0
                q_least = n_least_used

            if cos is not None and q_embed > 0:
                _pick_ranked(cos, q_embed, picked, used_sources, positive_only=False, slot_label="embed")
            if q_bm25 > 0:
                _pick_ranked(bm25, q_bm25, picked, used_sources, positive_only=True, slot_label="bm25")
            # Fill least-used diversity slots (and any unfilled slots up to target)
            _pick_least_used(max(q_least, target - len(picked)), picked, used_sources, "least_used")

            for idx, _ in picked:
                self.usage_counts[idx] += 1
            mode = "hybrid_rag" if (has_embed_hit and has_bm25_hit) else ("embed_rag" if has_embed_hit else "bm25_rag")
            return [{**self.chunks[idx], "slot": sl} for idx, sl in picked], mode


def format_retrieved_passages_block(passages: list[dict[str, str]], mode: str) -> str:
    """Format 2-3 retrieved passages cleanly for Stage 1 or Stage 2 seeding without quote-parroting."""
    if not passages:
        return ""
    if mode == "voice_fallback":
        hdr = "PRIMARY-BOOK VOICE EXCERPTS (voice rhythm reference only; ignore unrelated topics and write in your own words):"
    else:
        hdr = "RELEVANT PRIMARY-SOURCE EXCERPTS (let their mode of argument and rhythm inform your thinking where they fit; synthesize in your own words rather than pasting paragraphs or repeating one favorite quote):"
    lines = [hdr]
    for p in passages:
        lines.append(f"> [{p['source']}] {p['text']}")
    return "\n\n".join(lines)
