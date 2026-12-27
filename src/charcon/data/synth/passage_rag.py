"""Hybrid BM25 + cached dense-embedding retrieval for multi-passage book seeding.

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
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from charcon.character import ROOT
from ...spec import DEFAULT_LIBRARY
from .masking import grams, has_overlap
from .openrouter import ensure_api_keys, ssl_context
from .paired_stylo import clean_book_prose, is_clean_book_paragraph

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


def _tokenize(text: str) -> list[str]:
    return [w for w in _TOK_RE.findall((text or "").lower()) if w not in _STOP]


def extract_clean_book_chunks(
    book_files: list[Path],
    *,
    heldout6: set[tuple[str, ...]] | None = None,
    forbidden8: set[tuple[str, ...]] | None = None,
    max_per_book: int = 1500,
    max_total_chunks: int = 25000,
) -> list[dict[str, str]]:
    """Extract ALL clean, body-only primary book paragraphs strictly disjoint from heldout_book and evals.

    Deduplicates exact/near-duplicate chunks across editions and scales smoothly across 10-100 book collections
    (embedding ~10k-25k chunks once costs only ~$0.03-$0.08 on OpenRouter text-embedding-3-small).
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
        raw = bf.read_text(errors="replace")
        m_start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", raw, re.I)
        if m_start:
            raw = raw[m_start.end():]
        m_end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", raw, re.I)
        if m_end:
            raw = raw[:m_end.start()]
        paras = [clean_book_prose(p) for p in re.split(r"\n\s*\n", raw)]
        if len(paras) >= 40:
            trim = max(4, int(len(paras) * 0.10))
            paras = paras[trim:-trim]
        good = [
            p for p in paras
            if is_clean_book_paragraph(p)
            and (p[0].isupper() or p[0] in "'\"‘“")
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
    out: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if not rp.is_file() or rp.suffix.lower() not in (".txt", ".md"):
            return
        if _matches_any(rp.name, excl):
            return
        if rp not in seen and len(out) < max_books:
            seen.add(rp)
            out.append(rp)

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
        if rp.is_file() and rp.suffix.lower() in (".txt", ".md") and rp not in seen and len(out) < max_books:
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

    def _bm25_scores(self, query: str) -> np.ndarray:
        qtoks = list(dict.fromkeys(_tokenize(query)))[:32]
        scores = np.zeros(self._n, dtype=np.float32)
        if not qtoks or self._n == 0:
            return scores
        match_expr = " OR ".join(f'"{t}"' for t in qtoks)
        with self._lock:
            rows = self._fts.execute(
                "SELECT rowid, -bm25(chunks) FROM chunks WHERE chunks MATCH ?",
                (match_expr,),
            ).fetchall()
        for rid, score in rows:
            if 0 <= rid < self._n and score > 0:
                scores[rid] = float(score)
        return scores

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
        min_bm25: float = 1.4,
        min_cosine: float = 0.25,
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
        bm25 = self._bm25_scores(query)
        top_bm25 = float(bm25.max()) if self._n else 0.0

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
        has_bm25_hit = top_bm25 >= min_bm25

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
            order = sorted(range(self._n), key=lambda i: (self.usage_counts[i], i))
            for prefer_new_src in (True, False):
                for idx in order:
                    if len(picked) >= target or count <= 0:
                        return
                    if idx in picked_ids:
                        continue
                    if prefer_new_src and self.chunks[idx]["source"] in used_sources:
                        continue
                    picked.append((idx, slot_label))
                    picked_ids.add(idx)
                    used_sources.add(self.chunks[idx]["source"])
                    count -= 1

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
        hdr = "PRIMARY-BOOK VOICE EXCERPTS (voice rhythm reference only; ignore unrelated topics and never copy 6+ consecutive words verbatim):"
    else:
        hdr = "RELEVANT PRIMARY-SOURCE EXCERPTS (let their mode of argument and rhythm inform your thinking where they fit; synthesize rather than repeating one quote, and never copy 6+ consecutive words verbatim):"
    lines = [hdr]
    for p in passages:
        lines.append(f"> [{p['source']}] {p['text']}")
    return "\n\n".join(lines)
