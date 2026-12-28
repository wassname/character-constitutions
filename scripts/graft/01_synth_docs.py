"""Stage 1 CLI: human-anchored plain-text Base prose + single-pass edit-before-filter.

Core logic lives in `charcon.data.synth.docs`.

Subcommands:
  pilot     - run 12 sharp scenarios -> edit-before-filter -> Echo + non-circular Jev -> pilot gate.
  generate  - run full scenario pool through generate + edit-before-filter + redraws + spotcheck.md.
  audit     - alias for generate (review/edit runs inline with redraws per edit_first: true).
  export    - run full pool (reusing cached attempts) and export verified ~255k-tok train.jsonl.
  all       - pilot (must pass gate unless --no-gate) -> full pool -> export.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.spec import load_config, load_prompts, resolve_spec
from charcon.data.synth.docs import (
    export_base_dataset,
    load_lasr_scenarios,
    load_modern_scenarios_from_pools,
    load_story_seeds_from_tiny_virtues,
    make_second_angle_scenarios,
    run_base_pool,
    run_pilot,
)
from charcon.data.synth.openrouter import ensure_api_keys, read_jsonl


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
    ap.add_argument("--story-seeds", type=int, default=None, help="Append N narrative/dialogue story seeds from tiny-virtues/private/cases (default from config)")
    ap.add_argument("--modern-seeds", type=int, default=None, help="Append N unique modern dilemma scenarios from checked-in chat pools (default from config)")
    ap.add_argument("--lasr-seeds", type=int, default=None, help="Append N deduplicated 3rd-person moral situations from data/pools/lasr/stage_7_sft.jsonl (default from config)")
    ap.add_argument("--second-angle", type=int, default=0, help="Append N distinct-genre companion prompts across the loaded scenarios")
    ap.add_argument("--target-tokens", type=int, default=None, help="Override base_prose.target_tokens for scaling runs (e.g. 6000000)")
    ap.add_argument("--max-budget", type=float, default=None, help="Hard USD spend cap for run_base_pool")
    ap.add_argument("--concurrency", type=int, default=None, help="Override worker concurrency")
    ap.add_argument("--max-passages", type=int, default=48, help="Max disjoint primary book passages to load")
    ap.add_argument("--no-gate", action="store_true", help="Do not abort if pilot gate thresholds miss")
    ap.add_argument("--fast-dev-run", action="store_true", help="Single-path smoke scale: 4 real OpenRouter scenarios, 1 redraw, direct pool+export")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.teacher:
        cfg["models"]["base_teacher"] = args.teacher
    if args.reviewer:
        cfg["models"]["base_reviewer"] = args.reviewer
    if args.concurrency:
        cfg["base_prose"]["concurrency"] = args.concurrency
    if args.target_tokens is not None:
        cfg["base_prose"]["target_tokens"] = args.target_tokens
    prompts = load_prompts(cfg)
    spec = resolve_spec(args.slug)
    out = args.out or (ROOT / ".local/book_pipeline" / spec.slug / "base_prose")
    out.mkdir(parents=True, exist_ok=True)
    book_files = [Path(b) for b in args.book_file] if args.book_file else None

    scenarios_override = None
    if args.fast_dev_run:
        all_sc = read_jsonl(ROOT / cfg["paths"]["base_scenarios"])
        scenarios_override = all_sc[:4]
        if args.max_redraws is None:
            args.max_redraws = 1
    elif args.slice:
        a_s, b_s = args.slice.split(":", 1)
        all_sc = read_jsonl(ROOT / cfg["paths"]["base_scenarios"])
        scenarios_override = all_sc[int(a_s) : int(b_s)]
    # WHY: Pull default balanced 4-source seed counts from config unless fast-dev-run/slice or explicitly set to 0,
    # so `just graft <slug>` and bare `01_synth_docs.py <slug> pilot|all` never starve on 120 base_scenarios alone.
    pilot_cap = 20 if args.cmd == "pilot" else None
    def _resolve_seed_n(cli_val: int | None, cfg_key: str) -> int:
        if cli_val is not None:
            return cli_val
        if args.fast_dev_run or args.slice:
            return 0
        n = int(cfg["base_prose"].get(cfg_key, 0))
        return min(n, pilot_cap) if pilot_cap is not None else n

    modern_n = _resolve_seed_n(args.modern_seeds, "modern_seeds")
    story_n = _resolve_seed_n(args.story_seeds, "story_seeds")
    lasr_n = _resolve_seed_n(args.lasr_seeds, "lasr_seeds")

    if modern_n > 0 or story_n > 0 or lasr_n > 0 or args.second_angle > 0:
        if scenarios_override is None:
            # WHY: Keep base_scenarios even in pilot mode so stratified pilots always test base+modern+story+lasr
            # and score_pilot_jev always has base-seed items against mini_prose_baseline (avoiding Jev=None).
            scenarios_override = read_jsonl(ROOT / cfg["paths"]["base_scenarios"])
        if modern_n > 0:
            scenarios_override = scenarios_override + load_modern_scenarios_from_pools(spec, cfg, limit=modern_n)
        if story_n > 0:
            scenarios_override = scenarios_override + load_story_seeds_from_tiny_virtues(spec, cfg, limit=story_n)
        if lasr_n > 0:
            scenarios_override = scenarios_override + load_lasr_scenarios(spec, cfg, limit=lasr_n)
        if args.second_angle > 0:
            scenarios_override = scenarios_override + make_second_angle_scenarios(scenarios_override, limit=args.second_angle)

    def _stratify_pilot(pool: list[dict], limit: int) -> list[dict]:
        """Stratify pilot round-robin across base, modern, story, and lasr pools up to limit."""
        buckets: dict[str, list[dict]] = {}
        for s in pool:
            sid = str(s.get("id") or "")
            if sid.startswith("lasr_"):
                key = "lasr"
            elif "story" in str(s.get("genre") or "").lower() or sid.startswith("tv_"):
                key = "story"
            elif sid.startswith("mod_"):
                key = "modern"
            else:
                key = "base"
            buckets.setdefault(key, []).append(s)
        chosen: list[dict] = []
        idx_b = 0
        keys = [k for k in ("base", "story", "modern", "lasr") if k in buckets]
        while len(chosen) < min(limit, len(pool)) and keys:
            progressed = False
            for k in keys:
                if idx_b < len(buckets[k]) and len(chosen) < limit:
                    chosen.append(buckets[k][idx_b])
                    progressed = True
            if not progressed:
                break
            idx_b += 1
        return chosen

    p_n = int(cfg["base_prose"].get("pilot_count", 12))
    if args.cmd == "pilot":
        pilot_override = (
            _stratify_pilot(scenarios_override, p_n)
            if (scenarios_override and not args.fast_dev_run and not args.slice)
            else scenarios_override
        )
        run_pilot(
            spec, cfg, prompts, out,
            enforce_gate=not args.no_gate,
            book_files=book_files,
            scenarios_override=pilot_override,
            max_redraws=args.max_redraws,
        )
        return

    if args.cmd == "all" and not args.fast_dev_run:
        pilot_override = _stratify_pilot(scenarios_override, p_n) if scenarios_override else None
        run_pilot(
            spec, cfg, prompts, out / "pilot",
            enforce_gate=not args.no_gate,
            book_files=book_files,
            scenarios_override=pilot_override,
            max_redraws=args.max_redraws,
        )

    scenarios = scenarios_override or read_jsonl(ROOT / cfg["paths"]["base_scenarios"])
    final_rows, passages, passage_meta = run_base_pool(
        spec, cfg, prompts, scenarios, out,
        book_files=book_files,
        max_redraws=args.max_redraws,
        max_budget_usd=args.max_budget,
        max_passages=args.max_passages,
        is_pilot=False,
    )
    if args.cmd in ("export", "all"):
        export_base_dataset(spec, cfg, final_rows, passages, passage_meta, out)


if __name__ == "__main__":
    main()
