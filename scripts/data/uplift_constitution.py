"""Locked Pass-2 paired-stylometry editorial cleanup CLI for constitutions.

Never edits primary-book blockquotes (> ...) or Jinja comments ({#note: ... #}).
Never touches protected baseline constitutions (constitutions/stoic-musonius).

Usage:
  uv run --offline --no-sync python scripts/data/uplift_constitution.py buddhist-theravada \
      --paired slop/constitution_uplift_20261226/deep_buddhist_v7/paired_stylo.json \
      --out slop/uplift/buddhist-theravada [--apply]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.eval.constitution_audit import (
    PASS2_DEFAULT_EDITOR,
    PROTECTED_CONSTITUTION_SLUGS,
    audit_constitution_slop,
    run_editorial_pass2,
)
from charcon.eval.pilot_checks import load_disjoint_primary_book


def resolve_constitution_dir(slug_or_path: str) -> Path:
    p = Path(slug_or_path)
    if p.is_dir() and (p / "constitution.md.j2").is_file():
        return p
    for base in (ROOT / "constitutions", ROOT / "constitutions/drafts"):
        cand = base / slug_or_path
        if cand.is_dir() and (cand / "constitution.md.j2").is_file():
            return cand
    raise FileNotFoundError(f"Could not find constitution directory for {slug_or_path!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run locked Pass-2 paired-stylometry editorial cleanup on a constitution.")
    ap.add_argument("target", help="Constitution slug or directory path")
    ap.add_argument("--paired", type=Path, default=None, help="Path to paired_stylo.json (auto-discovered if omitted)")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for candidate, audit, and inline diff")
    ap.add_argument("--model", default=PASS2_DEFAULT_EDITOR, help=f"Pass-2 editor model (default: {PASS2_DEFAULT_EDITOR})")
    ap.add_argument("--tradition", default=None, help="Display name for tradition (default: directory name)")
    ap.add_argument("--apply", action="store_true", help="Overwrite target constitution.md.j2 after verification")
    args = ap.parse_args()

    tdir = resolve_constitution_dir(args.target)
    slug = tdir.name
    if args.apply and slug in PROTECTED_CONSTITUTION_SLUGS:
        raise SystemExit(f"Refusing to overwrite protected baseline constitution: {slug}")

    paired_path = args.paired
    if paired_path is None:
        for cand in (
            ROOT / ".local/book_pipeline" / slug / "anchors/paired_stylo.json",
            ROOT / "slop/constitution_uplift_20261226" / slug / "paired_stylo.json",
        ):
            if cand.is_file():
                paired_path = cand
                break
    paired = json.loads(paired_path.read_text()) if (paired_path and paired_path.is_file()) else None

    heldout_p = ROOT / ".local/book_pipeline" / slug / "anchors/heldout_book.md"
    heldout_txt = heldout_p.read_text() if heldout_p.is_file() else load_disjoint_primary_book(slug, "")[0]

    before_src = (tdir / "constitution.md.j2").read_text()
    before_audit = audit_constitution_slop(tdir, paired=paired, heldout_text=heldout_txt, slug_override=slug)

    args.out.mkdir(parents=True, exist_ok=True)
    res = run_editorial_pass2(
        tradition_name=args.tradition or slug,
        markdown_src=before_src,
        audit=before_audit,
        paired=paired,
        cache_dir=args.out / "api_pass2",
        model=args.model,
    )

    cand_dir = args.out / "candidate"
    cand_dir.mkdir(parents=True, exist_ok=True)
    (cand_dir / "constitution.md.j2").write_text(res["rehydrated"])
    if (tdir / "meta.yaml").is_file():
        shutil.copy(tdir / "meta.yaml", cand_dir / "meta.yaml")

    after_audit = audit_constitution_slop(cand_dir, paired=paired, heldout_text=heldout_txt, slug_override=slug)

    diff_header = (
        f"# Pass-2 Editorial Cleanup Diff: `{slug}`\n\n"
        f"- Editor: `{res['model']}` (`${res['cost']:.5f}`, locked `{res['n_locked_blocks']}` quotes/notes)\n"
        f"- Quote share: `{before_audit['quote_share']:.1%}` -> `{after_audit['quote_share']:.1%}`\n"
        f"- Editorial paired_ai/100w: `{before_audit['paired_hints'].get('paired_ai_per_100w')}` -> `{after_audit['paired_hints'].get('paired_ai_per_100w')}`\n"
        f"- Plain/plainly: `{before_audit['plain_word_hits']}` -> `{after_audit['plain_word_hits']}`; "
        f"em-dashes: `{before_audit['slop_hits'].get('em_dash', 0)}` -> `{after_audit['slop_hits'].get('em_dash', 0)}`\n"
        f"- Held-out 6-gram overlap: `{after_audit['heldout_book_6gram_overlap']}`\n"
        f"- Warnings: `{before_audit['warnings']}` -> `{after_audit['warnings']}`\n\n---\n\n"
    )
    (args.out / "pass2_diff.md").write_text(diff_header + res["diff_md"] + "\n")
    (args.out / "audit.json").write_text(
        json.dumps({"before": before_audit, "after": after_audit, "cost": res["cost"], "model": res["model"]}, indent=2) + "\n"
    )

    if args.apply:
        (tdir / "constitution.md.j2").write_text(res["rehydrated"])
        print(f"Applied Pass-2 editorial cleanup to {tdir / 'constitution.md.j2'}")
    print(diff_header.strip())


if __name__ == "__main__":
    main()
