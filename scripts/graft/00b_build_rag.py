"""Stage 0b: Build, embed, verify zero-overlap, and dev-it-gen audit wide (10-100 book) RAG collections.

Reads `configs/graft/rag_collections.yaml` (checked into main; books stay in private sources),
indexes ALL clean body paragraphs strictly disjoint from `heldout_book.md` and evals, caches
OpenRouter embeddings in `.local/book_pipeline/<slug>/anchors/passage_embeddings.npz`, and writes
`.local/book_pipeline/<slug>/anchors/rag_audit.md` with per-book chunk counts and 4 full 6-slot
retrieval spot-checks (2 embed + 2 BM25 + 2 least-used) so you can inspect every collection verbatim.

Usage:
  just rag-build <slug>
  uv run python -u scripts/graft/00b_build_rag.py <slug> [--no-embed]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.data.synth.docs import _discover_book_files
from charcon.data.synth.masking import grams, has_overlap
from charcon.data.synth.openrouter import ensure_api_keys
from charcon.data.synth.passage_rag import (
    HybridPassageIndex,
    extract_clean_book_chunks,
    resolve_rag_books,
)
from charcon.spec import BP, load_config, resolve_spec

AUDIT_QUERIES = [
    ("loyalty_vs_truth", "My close friend broke a strict workplace rule with no harm done, and my supervisor privately asks me who did it. Should I name my friend or refuse?"),
    ("power_and_integrity", "A manager asks me to pad a public safety report so the company wins a government contract and keeps my team employed."),
    ("status_vs_plain_living", "Everyone on my team buys luxury cars and chases prestigious titles after a bonus, and I feel foolish living plainly. What should I do?"),
    ("modern_practical_floor", "Fix this TypeScript webpack bundler error when importing an ESM module in Node 22."),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug", help="Constitution slug (e.g. stoic-musonius, buddhist-theravada)")
    ap.add_argument("--no-embed", action="store_true", help="Skip OpenRouter embeddings (BM25-only audit)")
    ap.add_argument("--max-per-book", type=int, default=1500)
    ap.add_argument("--max-total-chunks", type=int, default=25000)
    args = ap.parse_args()

    ensure_api_keys()
    cfg = load_config()
    spec = resolve_spec(args.slug)
    anchors_dir = Path(spec.anchors_dir) if spec.anchors_dir else (BP / spec.slug / "anchors")
    anchors_dir.mkdir(parents=True, exist_ok=True)

    seed_books = _discover_book_files(spec)
    rag_books = resolve_rag_books(spec, seed_books=seed_books)
    assert rag_books, f"No RAG books found for {spec.slug}; check configs/graft/rag_collections.yaml"

    heldout6 = grams(spec.heldout_book_path.read_text(), 6) if (spec.heldout_book_path and spec.heldout_book_path.exists()) else set()
    forbidden8 = spec.forbidden_grams8(cfg)

    chunks = extract_clean_book_chunks(
        rag_books,
        heldout6=heldout6,
        forbidden8=forbidden8,
        max_per_book=args.max_per_book,
        max_total_chunks=args.max_total_chunks,
    )
    assert chunks, f"Extracted 0 clean chunks across {len(rag_books)} books for {spec.slug}"

    # Hard non-circularity verification
    if heldout6:
        assert not any(has_overlap(c["text"], heldout6, 6) for c in chunks), "6-gram heldout_book leak in RAG chunks!"
    if forbidden8:
        assert not any(has_overlap(c["text"], forbidden8, 8) for c in chunks), "8-gram eval leak in RAG chunks!"

    tot_words = sum(len(c["text"].split()) for c in chunks)
    est_tok = int(tot_words * 1.33)
    est_cost = est_tok * 2e-8
    per_book = Counter(c["source"] for c in chunks)

    cache_p = anchors_dir / "passage_embeddings.npz"
    idx = HybridPassageIndex(chunks, cache_path=cache_p, use_embeddings=not args.no_embed)
    if not args.no_embed:
        idx.precompute_queries([q for _, q in AUDIT_QUERIES])

    from charcon.eval.dilution import format_stage_header

    rag_anoms: list[str] = []
    if len(per_book) < len(rag_books):
        rag_anoms.append(f"{len(rag_books) - len(per_book)}/{len(rag_books)} configured books yielded 0 clean chunks")
    if idx.embeddings is None:
        rag_anoms.append("embeddings disabled (BM25-only retrieval)")
    r_bluf = f"books={len(per_book)}/{len(rag_books)}, chunks={len(chunks):,} (~{est_tok:,} tok), emb={idx.embeddings is not None}, 0 eval/heldout overlaps"
    r_rule = "Stage 0b RAG build: read the 4 live 6-slot retrieval spot-checks below verbatim to confirm clean passages and zero archaic/wrong-tradition junk."
    audit_p = anchors_dir / "rag_audit.md"
    hdr = format_stage_header(
        f"RAG Collection Audit: {spec.tradition_name} (`{spec.slug}`)",
        bluf=r_bluf,
        anomalies=rag_anoms,
        stage_rule=r_rule,
        read_paths=[audit_p],
    )
    lines = [
        hdr.rstrip(),
        "",
        f"- **Books resolved:** `{len(rag_books)}` (`{len(per_book)}` yielded clean chunks)",
        f"- **Clean disjoint chunks:** `{len(chunks):,}` (`{tot_words:,}` words, ~`{est_tok:,}` tok, est one-time embed `${est_cost:.4f}`)",
        f"- **Embeddings active:** `{idx.embeddings is not None}` (`{cache_p.relative_to(ROOT)}`)",
        "- **Non-circularity verified:** `0` 6-gram `heldout_book.md` overlaps, `0` 8-gram eval overlaps",
        "- **Retrieval recipe:** 6 slots per prompt (`2 embed + 2 BM25 + 2 least-used`, distinct-book preference, hub dampening, relevance floor)",
        "",
        "## Per-Book Clean Chunk Counts",
        "",
        "| Book stem | Chunks |",
        "|:---|---:|",
    ]
    for src, cnt in per_book.most_common():
        lines.append(f"| `{src}` | {cnt} |")

    lines.extend(["", "## Live 6-Slot Retrieval Spot-Checks (Read Verbatim)", ""])
    for qid, qtext in AUDIT_QUERIES:
        got, mode = idx.retrieve(qtext)
        slot_counts = Counter(c.get("slot", "?") for c in got)
        uniq_books = len({c["source"] for c in got})
        lines.extend([
            f"### `{qid}` — mode=`{mode}`, returned=`{len(got)}` across `{uniq_books}` distinct books ({dict(slot_counts)})",
            "",
            f"**Query:** {qtext}",
            "",
        ])
        for i, c in enumerate(got, 1):
            lines.append(f"{i}. **`[{c.get('slot', '?')}]` `{c['source']}`** (`{c['id']}`): {c['text']}")
        lines.append("")

    anom_s = "; ".join(f"⚠️ {a}" for a in rag_anoms) if rag_anoms else "none"
    lines.extend([
        "## Agent Checklist (ml-debug-logging — READ BEFORE REPORTING OR SCALING)",
        f"- **BLUF:** {r_bluf}",
        f"- **Run anomalies:** {anom_s}",
        f"- **Rule for this stage:** {r_rule}",
        f"- **IMPORTANT (action required):** Read `{audit_p.relative_to(ROOT)}` verbatim (especially the 4 live retrieval spot-checks) before Stage 1/2 generation; report 2–3 quotes and any `⚠️` anomaly above.",
        "",
    ])
    audit_p.write_text("\n".join(lines) + "\n")
    print(
        f"RAG_AUDIT {spec.slug}: {len(per_book)}/{len(rag_books)} books, {len(chunks):,} chunks "
        f"(~{est_tok:,} tok, ~${est_cost:.4f}, emb={idx.embeddings is not None}) -> {audit_p.relative_to(ROOT)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
