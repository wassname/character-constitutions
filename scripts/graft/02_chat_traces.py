"""Stage 2 CLI: thin argument wrapper executing `charcon.main.chat_traces_pipeline()`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.data.synth.openrouter import ensure_api_keys
from charcon.main import ChatState, chat_traces_pipeline
from charcon.spec import load_config, load_prompts, resolve_spec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug")
    ap.add_argument("cmd", choices=["prepare", "pilot", "all"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-redraws", type=int, default=None)
    ap.add_argument("--teacher", default=None, help="Override chat_teacher model id")
    ap.add_argument("--effort", default=None, help="Override ordinary/identity teacher reasoning effort (e.g. minimal, low, medium)")
    ap.add_argument("--dilemma-effort", default=None, help="Override moral-dilemma teacher reasoning effort (default from config: medium)")
    ap.add_argument("--chat-pool", default=None, help="Override paths.chat_pool (e.g. configs/graft/chat_pool_combined.jsonl)")
    ap.add_argument("--identity-count", type=int, default=None, help="Override count of identity prompts")
    ap.add_argument("--ordinary-count", type=int, default=None, help="Override count of ordinary in-character everyday prompts")
    ap.add_argument("--lasr-chat-count", type=int, default=None, help="Override count of non-refusal boundary LASR prompts (default from config: 20, ~5% share)")
    ap.add_argument("--lasr-all-traits", action="store_true", help="Include all 9 LASR traits (disables default t5/t8/t9 non-refusal boundary slice filter)")
    ap.add_argument("--allow-unbalanced-mix", action="store_true", help="Bypass per-source chat mix quota guards (for explicit ablations only)")
    ap.add_argument("--pilot-count", type=int, default=None, help="Override pilot stratified sample size (default from config: 12)")
    ap.add_argument("--direct-identity-repeats", type=int, default=None, help="Override direct_identity_repeats multiplier (default 2)")
    ap.add_argument("--syntax-kl-frac", type=float, default=None, help="Override chat_elicit.syntax_kl_adaptive_redraw_frac (e.g. 0.25)")
    ap.add_argument("--syntax-kl-draws", type=int, default=None, help="Override chat_elicit.syntax_kl_adaptive_redraw_draws (default 3)")
    ap.add_argument("--concurrency", type=int, default=None, help="Override worker concurrency")
    ap.add_argument("--native-help-file", default=None, help="Optional verified native Inkling-2-Mini help JSONL to use as unmodified replay")
    ap.add_argument("--fast-dev-run", action="store_true", help="Single-path smoke scale: 4 real stratified prompts + 4 native help rows")
    args = ap.parse_args()

    ensure_api_keys()
    cfg = load_config(Path(args.config) if args.config else None)
    if args.chat_pool:
        cfg["paths"]["chat_pool"] = args.chat_pool
    if args.concurrency is not None:
        cfg["chat_elicit"]["concurrency"] = args.concurrency
    prompts = load_prompts(cfg)
    spec = resolve_spec(args.slug)
    out = Path(args.out) if args.out else (ROOT / ".local/book_pipeline" / spec.slug / "chat_native")
    out.mkdir(parents=True, exist_ok=True)

    stylo_thresh = float(cfg["chat_elicit"].get("stylo_second_pass_threshold", 6.0)) if cfg["chat_elicit"].get("stylo_second_pass", True) else None
    pipe = chat_traces_pipeline(
        teacher=args.teacher or cfg["models"]["chat_teacher"],
        reviewer=cfg["models"].get("reviewer"),
        dilemma_effort=args.dilemma_effort or cfg["chat_elicit"].get("dilemma_teacher_effort", "medium"),
        ordinary_effort=args.effort or cfg["chat_elicit"]["teacher_effort"],
        ordinary_count=int(cfg["chat_elicit"].get("ordinary_count", 180)) if args.ordinary_count is None else args.ordinary_count,
        identity_count=args.identity_count,
        lasr_chat_count=0 if args.fast_dev_run else (int(cfg["chat_elicit"].get("lasr_chat_count", 20)) if args.lasr_chat_count is None else args.lasr_chat_count),
        lasr_all_traits=args.lasr_all_traits,
        allow_unbalanced_mix=args.allow_unbalanced_mix,
        native_help_file=args.native_help_file,
        max_redraws=int(cfg["chat_elicit"]["max_redraws"]) if args.max_redraws is None else args.max_redraws,
        critique_redraw=bool(cfg["chat_elicit"].get("rewrite_enabled", True)),
        syntax_kl_frac=args.syntax_kl_frac if args.syntax_kl_frac is not None else float(cfg["chat_elicit"].get("syntax_kl_adaptive_redraw_frac", 0.0)),
        syntax_kl_draws=args.syntax_kl_draws if args.syntax_kl_draws is not None else int(cfg["chat_elicit"].get("syntax_kl_adaptive_redraw_draws", 3)),
        stylo_pass2_threshold=stylo_thresh,
        mention_share=float(cfg["chat_elicit"].get("mention_share", 0.15)),
        direct_identity_repeats=args.direct_identity_repeats,
        pilot_only=(args.cmd == "pilot"),
        pilot_count=args.pilot_count,
        prepare_only=(args.cmd == "prepare"),
        fast_dev_run=args.fast_dev_run,
    )
    pipe.run(ChatState(spec=spec, cfg=cfg, prompts=prompts, out=out))


if __name__ == "__main__":
    main()
