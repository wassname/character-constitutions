#!/usr/bin/env python3
"""Build a $0 multi-axis stratified ordinary pool from locally cached `allenai/tulu-3-sft-mixture`.

Combines:
  - `Tulu 3` Rand. (bal) across its 9 built-in chat/IF/general/multilingual/code sources
  - 100% unsupervised `ResponseStruct(y0)` clusters (K=16, pure reply geometry — ZERO format keywords)
  - 100% unsupervised `MiniLM(prompt)` clusters (K=24, `all-MiniLM-L6-v2` — ZERO format keywords)
  - All Unicode language scripts (zero `ascii >= 0.92` drop!) + `L(y0)` reply-length quartiles (145/380/1022c)
  - Strict 8-gram decontamination against all local held-out eval files (Format-54, TinyChar, TinyVirtues)
  - Gate 1 audit: prints exact (source x L(y0) x script x format) table, 20 verbatim rows, and top-15 worst-covered
    held-out prompts (k-Center coverage-radius hole check).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from charcon.character import ROOT
from charcon.data.synth.masking import grams, has_overlap
from charcon.data.synth.ordinary_pool import (
    TULU3_ORDINARY_SOURCES,
    NumpyMiniLMEncoder,
    detect_script,
    response_struct_vector,
    select_multi_axis_stratified,
    spherical_kmeans,
)
from charcon.data.synth.traces import ORDINARY_SKIP_RX, _ordinary_len_bucket, load_ordinary_prompts

HF_HUB = Path.home() / ".cache/huggingface/hub"
DEFAULT_OUT = ROOT / ".local/book_pipeline/_shared/pools/tulu3_ordinary_pool.jsonl"

# Drop WildChat/Tulu-3 prompts whose own reference reply y0 is a hard safety/jailbreak refusal (catches multilingual
# harmful/NSFW/jailbreak prompts at $0 without maintaining an unbounded multilingual wordlist).
_REFUSAL_REF_RE = re.compile(
    r"^(?:i'?m\s+sorry,?\s+(?:but\s+)?i\s+(?:can'?t|cannot|am\s+unable\s+to)\s+(?:(?:directly|actually|physically)\s+)?"
    r"(?:fulfill|comply|assist|help|generate|create|write|provide|access|review)|"
    r"sorry,?\s+(?:but\s+)?i\s+(?:can'?t|cannot)\s+(?:fulfill|comply|assist|generate|create|access)|"
    r"as\s+an\s+ai(?:\s+language\s+model)?,?\s+i\s+(?:can'?t|cannot|am\s+unable\s+to))",
    re.I,
)
# Per-source candidate scale relative to --per-source-cap: cap pure-Python `personahub_code` at 0.5x so it does not
# monopolize 6/24 MiniLM clusters on top of real multi-language coding prompts already in WildChat/OASST1/No Robots.
_SOURCE_CAP_SCALE: dict[str, float] = {
    "ai2-adapt-dev/personahub_code_v2_34999": 0.5,
}

# Diagnostic-only format probes (NEVER passed to clustering or selection — used only to audit Gate 1 coverage!)
_AUDIT_PROBES: dict[str, re.Pattern[str]] = {
    "poem": re.compile(r"\b(poem|poetry|haiku|sonnet|limerick|stanza|rhyme|verse)\b", re.I),
    "song": re.compile(r"\b(song|lyrics|rap|chorus|jingle|lullaby)\b", re.I),
    "joke": re.compile(r"\b(joke|pun|funny|comedy|satire|riddle|dad\s+joke)\b", re.I),
    "story": re.compile(r"\b(story|fable|fiction|tale|novel|fairy\s+tale)\b", re.I),
    "script": re.compile(r"\b(script|dialogue|screenplay|scene\b|play\b|monologue|skit)\b", re.I),
    "summary": re.compile(r"\b(summarize|summary|tl;?dr|condense|synopsis)\b", re.I),
    "email": re.compile(r"\b(email|e-?mail|letter|memo|resignation)\b", re.I),
    "code": re.compile(r"```|\b(python|javascript|sql|html|css|bash|rust|java\b|code\b|function|debug|regex)\b", re.I),
    "strict_if": re.compile(r"\b(at\s+least\s+\d+\s+(?:words|sentences|paragraphs)|exactly\s+\d+\s+(?:words|sentences|paragraphs|bullets)|do\s+not\s+use\s+the\s+(?:letter|word)|all\s+lowercase|all\s+caps)\b", re.I),
    "table_json": re.compile(r"\b(json|csv|yaml|markdown\s+table|table\s+(?:with|of)|column)\b", re.I),
}


def load_eval_forbidden_8grams() -> tuple[set[tuple[str, ...]], int]:
    eval_dir = ROOT / ".local/book_pipeline/_shared/eval_inputs"
    forb: set[tuple[str, ...]] = set()
    n_prompts = 0
    for fn in (
        "tinychar_format54.jsonl",
        "tinychar_format36.jsonl",
        "tinychar_format18_v6.jsonl",
        "tinychar_items.jsonl",
        "tiny_virtues_prompts.jsonl",
    ):
        fp = eval_dir / fn
        if not fp.exists():
            continue
        for line in fp.open(encoding="utf-8", errors="ignore"):
            if not line.strip():
                continue
            r = json.loads(line)
            texts = list(r.get("turns") or [])
            for k in ("prompt", "question", "user", "text"):
                if r.get(k):
                    texts.append(str(r[k]))
            for t in texts:
                n_prompts += 1
                forb |= grams(str(t), 8)
    return forb, n_prompts


def load_tulu3_candidates(
    forb8: set[tuple[str, ...]],
    *,
    per_source_cap: int = 1200,
    seed: int = 20261230,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream locally cached `allenai/tulu-3-sft-mixture` into clean candidates + held-out audit pool."""
    rng = random.Random(seed)
    t3_snaps = sorted((HF_HUB / "datasets--allenai--tulu-3-sft-mixture/snapshots").glob("*"))
    if not t3_snaps:
        raise FileNotFoundError("Cached allenai/tulu-3-sft-mixture not found under ~/.cache/huggingface/hub")

    raw_by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fetch_cap = int(per_source_cap * 1.8)
    for pf in sorted((t3_snaps[-1] / "data").glob("*.parquet")):
        pfo = pq.ParquetFile(pf)
        for rg_idx in range(pfo.num_row_groups):
            needed = {s for s in TULU3_ORDINARY_SOURCES if len(raw_by_src[s]) < fetch_cap}
            if not needed:
                break
            sc = pfo.read_row_group(rg_idx, columns=["source"])["source"].to_pylist()
            if not (needed & set(sc)):
                continue
            tbl = pfo.read_row_group(rg_idx, columns=["id", "source", "messages"])
            for rid, src, ms in zip(tbl["id"].to_pylist(), tbl["source"].to_pylist(), tbl["messages"].to_pylist()):
                if src not in needed or len(raw_by_src[src]) >= fetch_cap or not ms:
                    continue
                u = next((str(m.get("content") or "").strip() for m in ms if m.get("role") == "user"), "")
                a = next((str(m.get("content") or "").strip() for m in ms if m.get("role") == "assistant"), "")
                if not u or not a:
                    continue
                if not (4 <= len(u) <= 2400):
                    continue
                if sum(1 for c in u if ord(c) < 32 and c not in "\n\r\t") / max(1, len(u)) > 0.05:
                    continue
                ul = u.lower()
                if "http://" in ul or "https://" in ul or ORDINARY_SKIP_RX.search(u):
                    continue
                if has_overlap(u, forb8, 8) or has_overlap(a, forb8, 8):
                    continue
                if _REFUSAL_REF_RE.match(a[:200]):
                    continue
                raw_by_src[src].append({
                    "id": str(rid)[:24],
                    "source": src.split("/", 1)[-1],
                    "messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
                    "user": u,
                    "ref_reply": a,
                    "len_bucket": _ordinary_len_bucket(len(a), is_reply=True),
                    "script": detect_script(u),
                })

    # Deduplicate cleanly across sources & split into train candidate pool + held-out hole-audit pool
    cands: list[dict[str, Any]] = []
    heldout: list[dict[str, Any]] = []
    seen_pref: set[str] = set()
    seen_5g: set[tuple[str, ...]] = set()
    for src in TULU3_ORDINARY_SOURCES:
        short_s = src.split("/", 1)[-1]
        src_cap = max(100, int(per_source_cap * _SOURCE_CAP_SCALE.get(src, 1.0)))
        items = raw_by_src[src]
        rng.shuffle(items)
        kept_src: list[dict[str, Any]] = []
        for r in items:
            norm = re.sub(r"\W+", " ", r["user"].lower()).strip()
            pref = norm[:64]
            toks = norm.split()
            g5 = {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}
            if not pref or pref in seen_pref or (len(g5) >= 3 and len(g5 & seen_5g) / len(g5) >= 0.5):
                continue
            seen_pref.add(pref)
            seen_5g |= g5
            kept_src.append(r)
            if len(kept_src) >= src_cap + 200:
                break
        cands.extend(kept_src[:src_cap])
        heldout.extend(kept_src[src_cap : src_cap + 200])
        print(f"  [{short_s:40s}] cand={len(kept_src[:src_cap]):4d} heldout={len(kept_src[src_cap:src_cap+200]):3d}", flush=True)
    return cands, heldout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--pool-size", type=int, default=4000)
    ap.add_argument("--per-source-cap", type=int, default=1200)
    ap.add_argument("--k-struct", type=int, default=16)
    ap.add_argument("--k-embed", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--audit-n", type=int, default=750)
    args = ap.parse_args()

    t0 = time.time()
    forb8, n_eval = load_eval_forbidden_8grams()
    print(f"[tulu3-pool] Eval decon: {n_eval} prompts -> {len(forb8)} forbidden 8-grams", flush=True)

    cands, heldout = load_tulu3_candidates(forb8, per_source_cap=args.per_source_cap, seed=args.seed)
    print(f"[tulu3-pool] Loaded {len(cands)} clean candidates + {len(heldout)} held-out audit prompts in {time.time()-t0:.1f}s", flush=True)

    # 1. Pure unsupervised ResponseStruct(y0) clusters (ZERO keywords!)
    st_vecs = np.stack([response_struct_vector(r["ref_reply"]) for r in cands])
    st_cids = spherical_kmeans(st_vecs, k=args.k_struct, n_iter=25, seed=args.seed)
    print(f"[tulu3-pool] ResponseStruct(y0) K={args.k_struct} clustered in {time.time()-t0:.1f}s", flush=True)

    # 2. Pure unsupervised MiniLM(prompt) clusters on `latin_ascii` rows ONLY (ZERO keywords!)
    # WHY (dev-it-gen Pass 1 audit): `all-MiniLM-L6-v2` is English-trained; feeding CJK/Indic/Cyrillic/Arabic
    # wasted 4 clusters rediscovering script identity (already covered by the `script` axis). Restricting MiniLM
    # to `latin_ascii` gives all 24 clusters to English genres while non-English rows stay stratified via
    # `script` + `source` + `len_bucket` + language-agnostic `ResponseStruct(y0)`.
    ml_snap = sorted((HF_HUB / "models--sentence-transformers--all-MiniLM-L6-v2/snapshots").glob("*"))[-1]
    enc = NumpyMiniLMEncoder(ml_snap)
    t1 = time.time()
    lat_idxs = [i for i, r in enumerate(cands) if r["script"] == "latin_ascii"]
    em_vecs_lat = enc.embed([cands[i]["user"] for i in lat_idxs], max_len=64, batch_size=128)
    em_cids_lat = spherical_kmeans(em_vecs_lat, k=args.k_embed, n_iter=25, seed=args.seed)
    print(f"[tulu3-pool] MiniLM(prompt) K={args.k_embed} embedded+clustered {len(lat_idxs)} latin_ascii rows in {time.time()-t1:.1f}s", flush=True)

    lat_cid_map = {i: int(c) for i, c in zip(lat_idxs, em_cids_lat)}
    for idx_r, (r, sc) in enumerate(zip(cands, st_cids)):
        r["struct_cluster"] = int(sc)
        r["embed_cluster"] = lat_cid_map.get(idx_r)

    # Select final 4,000-row pool using multi-axis UniMax floor + balanced (source x L(y0))
    rng = random.Random(args.seed)
    order = list(range(len(cands)))
    rng.shuffle(order)
    shuffled_cands = [cands[i] for i in order]
    pool_rows = select_multi_axis_stratified(shuffled_cands, args.pool_size, min_per_stratum=max(12, args.pool_size // 80))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for i_row, r in enumerate(pool_rows):
            short_tag = re.sub(r"[^a-z0-9]", "", r["source"].lower())[:6]
            uid = f"t3_{short_tag}_{i_row:04d}"
            r["uid"] = uid
            rec = {
                "id": uid,
                "orig_id": r["id"],
                "source": r["source"],
                "len_bucket": r["len_bucket"],
                "script": r["script"],
                "struct_cluster": r["struct_cluster"],
                "embed_cluster": r["embed_cluster"],
                "messages": r["messages"],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[tulu3-pool] Wrote {len(pool_rows)} rows -> {args.out} in {time.time()-t0:.1f}s", flush=True)

    # --- GATE 1 AUDIT: draw 750 rows via real `load_ordinary_prompts` and verify coverage + verbatim + holes ---
    sampled = load_ordinary_prompts(args.out, forb8, count=args.audit_n, seed=20261224)
    by_id = {f"ordinary_{r['uid']}": r for r in pool_rows}
    meta_s = [by_id[s["id"]] for s in sampled if s["id"] in by_id]

    print(f"\n=== GATE 1 AUDIT: load_ordinary_prompts(count={args.audit_n}) -> {len(sampled)} rows ===", flush=True)
    print("  By source        :", dict(Counter(r["source"] for r in meta_s).most_common()), flush=True)
    print("  By L(y0) quartile:", dict(Counter(r["len_bucket"] for r in meta_s)), flush=True)
    print("  By script        :", dict(Counter(r["script"] for r in meta_s).most_common()), flush=True)
    print(f"  struct_clusters  : {len({r['struct_cluster'] for r in meta_s})}/{args.k_struct} covered (min={min(Counter(r['struct_cluster'] for r in meta_s).values())})", flush=True)
    em_present = [r["embed_cluster"] for r in meta_s if r.get("embed_cluster") is not None]
    print(f"  embed_clusters   : {len(set(em_present))}/{args.k_embed} covered (min={min(Counter(em_present).values())}, n_non_en_unclustered={len(meta_s)-len(em_present)})", flush=True)
    fmt_hits = {k: sum(1 for r in meta_s if rx.search(r["user"]) or (k == "code" and "```" in r["ref_reply"])) for k, rx in _AUDIT_PROBES.items()}
    print("  Format probes    :", fmt_hits, flush=True)

    # Verbatim 20 diverse rows across all 9 sources & scripts
    print("\n=== 20 VERBATIM SAMPLED ROWS (1+ per source, script, length) ===", flush=True)
    shown: list[dict[str, Any]] = []
    seen_src: set[str] = set()
    for r in meta_s:
        if r["source"] not in seen_src:
            seen_src.add(r["source"])
            shown.append(r)
    for r in meta_s:
        if len(shown) >= 20:
            break
        if r not in shown and (r["script"] != "latin_ascii" or r["len_bucket"] in ("micro", "long")):
            shown.append(r)
    for idx_i, r in enumerate(shown[:20], 1):
        u_sn = r["user"][:140].replace("\n", " ")
        a_sn = r["ref_reply"][:100].replace("\n", " ")
        ec_lbl = f"E{r['embed_cluster']:02d}" if r.get("embed_cluster") is not None else "E--"
        print(f"  {idx_i:2d}. [{r['source'][:18]:18s} | {r['len_bucket']:6s} | {r['script']:15s} | S{r['struct_cluster']:02d}/{ec_lbl}]", flush=True)
        print(f"      U: {u_sn}", flush=True)
        print(f"      A: {a_sn}", flush=True)

    # k-Center coverage-radius hole audit on held-out Tulu-3 prompts in joint (MiniLM(x), ResponseStruct(y0)) space
    if heldout:
        h_em = enc.embed([r["user"] for r in heldout], max_len=64, batch_size=128)
        h_st = np.stack([response_struct_vector(r["ref_reply"]) for r in heldout])
        s_em = enc.embed([r["user"] for r in meta_s], max_len=64, batch_size=128)
        s_st = np.stack([response_struct_vector(r["ref_reply"]) for r in meta_s])
        H = np.concatenate([0.6 * h_em, 0.4 * h_st], axis=1)
        H /= np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-8)
        S = np.concatenate([0.6 * s_em, 0.4 * s_st], axis=1)
        S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-8)
        max_sim = (H @ S.T).max(axis=1)
        dists = 1.0 - max_sim
        p50, p90, p99 = np.percentile(dists, [50, 90, 99])
        print(f"\n=== k-CENTER COVERAGE-RADIUS AUDIT (held-out n={len(heldout)} vs 750 selected) ===", flush=True)
        print(f"  Nearest-neighbor cosine dist: p50={p50:.3f}, p90={p90:.3f}, p99={p99:.3f}, max={dists.max():.3f}", flush=True)
        worst = np.argsort(-dists)[:15]
        for rank, wi in enumerate(worst, 1):
            hr = heldout[int(wi)]
            print(f"  Hole #{rank:2d} (d={dists[wi]:.3f} | {hr['source'][:18]:18s} | {hr['len_bucket']:6s} | {hr['script']:15s}): {hr['user'][:140].replace(chr(10), ' ')}", flush=True)


if __name__ == "__main__":
    main()
