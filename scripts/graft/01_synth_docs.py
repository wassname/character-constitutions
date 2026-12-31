"""Stage 1 CLI: thin argument wrapper executing `charcon.main.base_docs_pipeline()`."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.data.synth.openrouter import ensure_api_keys
from charcon.main import BaseState, base_docs_pipeline
from charcon.spec import load_config, load_prompts, resolve_spec


def main() -> None:
    os.umask(0o077)
    ensure_api_keys()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug", help="Constitution slug (e.g. epicurus, hanfei, stoic-musonius) or path")
    ap.add_argument("cmd", choices=["pilot", "generate", "audit", "export", "all"])
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--book-file", action="append", default=[], help="Optional primary book file(s) for human passages")
    ap.add_argument("--teacher", default=None, help="Override base prose teacher model id")
    ap.add_argument("--reviewer", default=None, help="Override base prose reviewer/editor model id")
    ap.add_argument("--max-redraws", type=int, default=None)
    ap.add_argument("--slice", default=None, help="Optional start:end slice of base_scenarios for disjoint pilot verification (e.g. 12:24)")
    ap.add_argument("--story-seeds", type=int, default=None, help="Append N narrative/dialogue story seeds from tiny-virtues/private/cases")
    ap.add_argument("--modern-seeds", type=int, default=None, help="Append N unique modern dilemma scenarios from checked-in chat pools")
    ap.add_argument("--lasr-seeds", type=int, default=None, help="Append N deduplicated 3rd-person moral situations from data/pools/lasr/stage_7_sft.jsonl")
    ap.add_argument("--second-angle", type=int, default=0, help="Append N distinct-genre companion prompts across the loaded scenarios")
    ap.add_argument("--target-tokens", type=int, default=None, help="Override base_prose.target_tokens for scaling runs (e.g. 6000000)")
    ap.add_argument("--max-budget", type=float, default=None, help="Hard USD spend cap for run_base_pool")
    ap.add_argument("--concurrency", type=int, default=None, help="Override worker concurrency")
    ap.add_argument("--max-passages", type=int, default=48, help="Max disjoint primary book passages to load")
    ap.add_argument("--no-gate", action="store_true", help="Do not abort if pilot gate thresholds miss")
    ap.add_argument("--fast-dev-run", action="store_true", help="Single-path smoke scale: 4 real OpenRouter scenarios, 1 redraw, direct pool+export")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.concurrency:
        cfg["base_prose"]["concurrency"] = args.concurrency
    prompts = load_prompts(cfg)
    spec = resolve_spec(args.slug)
    out = args.out or (ROOT / ".local/book_pipeline" / spec.slug / "base_prose")
    out.mkdir(parents=True, exist_ok=True)
    book_files = [Path(b) for b in args.book_file] if args.book_file else None

    stylo_thresh = float(cfg["base_prose"].get("stylo_second_pass_threshold", 6.0)) if cfg["base_prose"].get("stylo_second_pass", True) else None
    pipe = base_docs_pipeline(
        teacher=args.teacher or cfg["models"].get("base_teacher", cfg["models"]["teacher"]),
        reviewer=args.reviewer or cfg["models"].get("base_reviewer", cfg["models"]["teacher"]),
        modern_seeds=args.modern_seeds,
        story_seeds=args.story_seeds,
        lasr_seeds=args.lasr_seeds,
        second_angle=args.second_angle,
        slice_spec=args.slice,
        enforce_pilot_gate=not args.no_gate,
        max_redraws=args.max_redraws,
        stylo_pass2_threshold=stylo_thresh,
        target_tokens=args.target_tokens,
        max_budget_usd=args.max_budget,
        max_passages=args.max_passages,
        run_pilot_stage=args.cmd in ("pilot", "all"),
        run_pool_stage=args.cmd != "pilot",
        run_export_stage=args.cmd in ("export", "all"),
        fast_dev_run=args.fast_dev_run,
    )
    pipe.run(BaseState(spec=spec, cfg=cfg, prompts=prompts, out=out, book_files=book_files))


if __name__ == "__main__":
    main()
