"""Render the full lifecycle of synthetic teaching traces (Stage 1 base docs or Stage 2 chat traces) into readable Markdown.

Shows for each trace:
  1. Everything the teacher saw, dissected by source file/section with subheadings & provenance notes
  2. Raw teacher hidden notes (<think>) and raw reply/document (plus Step-6 critique/redraw if used)
  3. Everything the editor/reviewer saw (Rule-8 red/yellow overlap hints, baseline assistant, reviewer <think> & verdict)
  4. Inline word-level diff (~~deleted~~ and **added**, separating punctuation) for both <think> and reply/document
  5. Final trained payload (explicitly marking which fields carry training loss)

Usage:
  uv run --offline --no-sync python scripts/data/trace_lifecycle.py <run_dir_or_json> [--ids id1,id2] [--limit 4] [--out review.md]"""
import argparse
from pathlib import Path
from charcon.data.synth.lifecycle import render_lifecycle_markdown


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", type=Path, help="Stage 1/2 run directory (with attempt_*), single attempt JSON, or JSONL")
    ap.add_argument("--ids", default="", help="Comma-separated item IDs to render (default: smart mix of edited/rejected/kept)")
    ap.add_argument("--limit", type=int, default=4, help="Max traces to render when --ids is omitted (0 = all)")
    ap.add_argument("--full-system", action="store_true", help="Repeat full dissected system prompts on every row")
    ap.add_argument("--out", type=Path, default=None, help="Output Markdown path (default: <target>/lifecycle_review.md)")
    args = ap.parse_args()

    ids = [x.strip() for x in args.ids.split(",") if x.strip()] or None
    md = render_lifecycle_markdown(args.target, ids=ids, limit=args.limit, full_system_every_row=args.full_system)
    out = args.out or (args.target / "lifecycle_review.md" if args.target.is_dir() else args.target.with_suffix(".lifecycle.md"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(f"WROTE {out} ({len(md):,} chars)")


if __name__ == "__main__":
    main()
