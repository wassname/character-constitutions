#!/usr/bin/env python3
"""Audit constitutions for quote generosity, editorial AI-slop, paired-stylo tells, and cross-tradition spikes.

Usage:
  uv run --offline --no-sync python scripts/data/audit_constitution.py constitutions/norse-havamal
  uv run --offline --no-sync python scripts/data/audit_constitution.py --all
  uv run --offline --no-sync python scripts/data/audit_constitution.py slop/constitution_uplift_20261226/lushi-chunqiu --paired slop/constitution_uplift_20261226/lushi-chunqiu/paired_stylo.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from charcon.data.synth.style.paired_stylo import load_paired_stylo
from charcon.eval.constitution_audit import audit_constitution_slop
from charcon.eval.pilot_checks import discover_constitutions, run_ngram_audit
from charcon.spec import resolve_spec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("targets", nargs="*", help="Constitution directories or slugs")
    ap.add_argument("--all", action="store_true", help="Audit every promoted and draft constitution")
    ap.add_argument("--paired", type=Path, default=None, help="Optional explicit paired_stylo.json path")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    all_corpus = discover_constitutions()
    if args.all:
        target_dirs = all_corpus
    else:
        if not args.targets:
            ap.error("Provide at least one target directory/slug or pass --all")
        target_dirs = []
        for t in args.targets:
            p = Path(t)
            target_dirs.append(p.resolve() if p.is_dir() else resolve_spec(t).root_dir)

    ng = run_ngram_audit(target_dirs=target_dirs, corpus_dirs=all_corpus, n=6)
    reports = []
    for d in target_dirs:
        paired = None
        if args.paired and args.paired.is_file():
            paired = json.loads(args.paired.read_text())
        else:
            try:
                paired = load_paired_stylo(resolve_spec(str(d)))
            except Exception:
                paired = None
        rep = audit_constitution_slop(d, paired=paired, corpus_ngram_report=ng)
        reports.append(rep)

    print(
        f"{'slug':26s} {'words':>5s} {'q%':>5s} {'medQ':>5s} {'edW':>5s} "
        f"{'pAI':>5s} {'pln':>3s} {'em':>3s} {'spik':>4s} {'hOv':>3s} {'ok':>4s}"
    )
    print("-" * 82)
    for r in reports:
        pai = r["paired_hints"].get("paired_ai_per_100w")
        pai_s = f"{pai:5.2f}" if pai is not None else "  n/a"
        print(
            f"{r['slug']:26s} {r['body_words']:5d} {r['quote_share']*100:4.0f}% {r['median_quote_words']:5.0f} "
            f"{r['editorial_words']:5d} {pai_s} {r['plain_word_hits']:3d} "
            f"{r['slop_hits'].get('em_dash', 0):3d} {len(r['cross_tradition_spikes']):4d} "
            f"{r['heldout_book_6gram_overlap']:3d} {'PASS' if r['clean_uplift'] else 'WARN':>4s}"
        )
        if not args.all and r["warnings"]:
            for w in r["warnings"]:
                print(f"    - {w}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
