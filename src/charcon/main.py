"""Constitutional grafting pipeline — readable verbs only; step mechanics live in `charcon.pipeline`.

Run directly:
  uv run --offline --no-sync python scripts/main.py <slug> --dry-run
  uv run --offline --no-sync python scripts/main.py <slug> --mermaid
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from .pipeline import (
    Anchors,
    ApplyChatIdentityMentions,
    BaseProse,
    BaseState,  # noqa: F401
    ChatState,  # noqa: F401
    DataPipe,
    DevCheck,
    ExportBaseDataset,
    ExportChatDataset,
    GenerateAndEditBaseDocs,
    GenerateEditFilterChats,
    LoadBaseSeeds,
    LoadChatSeedsAndQuotas,
    NativeChat,
    RagBuild,
    RunBasePilotGate,
    StagePipe,
    VastBatch,
    context_for,
)


def base_docs_pipeline(
    *,
    teacher: str = "deepseek/deepseek-v4.1-flash-1214",
    reviewer: str = "deepseek/deepseek-v4.1-flash-1214",
    modern_seeds: int | None = None,
    story_seeds: int | None = None,
    lasr_seeds: int | None = None,
    second_angle: int = 0,
    slice_spec: str | None = None,
    pilot_count: int | None = None,
    enforce_pilot_gate: bool = True,
    max_redraws: int | None = None,
    stylo_pass2_threshold: float | None = 6.0,
    target_tokens: int | None = None,
    primary_book_ratio: float | None = None,
    max_budget_usd: float | None = None,
    max_passages: int = 48,
    run_pilot_stage: bool = True,
    run_pool_stage: bool = True,
    run_export_stage: bool = True,
    fast_dev_run: bool = False,
) -> DataPipe[BaseState]:
    """Stage 1 Base plain-text pipeline: Seeds >> PilotGate >> GenerateEdit >> Export."""
    pipe: DataPipe[BaseState] = DataPipe([
        LoadBaseSeeds(
            modern_seeds=modern_seeds, story_seeds=story_seeds, lasr_seeds=lasr_seeds,
            second_angle=second_angle, slice_spec=slice_spec,
            pilot_cap=20 if (run_pilot_stage and not run_pool_stage) else None,
            fast_dev_run=fast_dev_run,
        )
    ])
    if run_pilot_stage and not fast_dev_run:
        pipe = pipe >> RunBasePilotGate(
            pilot_count=pilot_count, enforce_gate=enforce_pilot_gate,
            max_redraws=max_redraws, use_subdir=run_pool_stage,
        )
    if run_pool_stage:
        pipe = pipe >> GenerateAndEditBaseDocs(
            teacher=teacher, reviewer=reviewer,
            max_redraws=1 if (fast_dev_run and max_redraws is None) else max_redraws,
            stylo_pass2_threshold=stylo_pass2_threshold,
            max_budget_usd=max_budget_usd, max_passages=max_passages,
        )
    if run_export_stage:
        pipe = pipe >> ExportBaseDataset(target_tokens=target_tokens, primary_book_ratio=primary_book_ratio)
    return pipe


def chat_traces_pipeline(
    *,
    teacher: str = "deepseek/deepseek-v4.1-flash-1214",
    reviewer: str | None = None,
    dilemma_effort: str = "medium",
    ordinary_effort: str = "low",
    ordinary_count: int = 180,
    identity_count: int | None = None,
    lasr_chat_count: int = 20,
    lasr_all_traits: bool = False,
    allow_unbalanced_mix: bool = False,
    native_help_file: str | Path | None = None,
    max_redraws: int = 2,
    max_same_seed_retries: int | None = None,
    critique_redraw: bool = True,
    syntax_kl_frac: float | None = 0.25,
    syntax_kl_draws: int | None = 3,
    stylo_pass2_threshold: float | None = 6.0,
    mention_share: float | None = 0.15,
    replay_share: float | None = None,
    direct_identity_repeats: int | None = None,
    pilot_only: bool = False,
    pilot_count: int | None = None,
    prepare_only: bool = False,
    fast_dev_run: bool = False,
) -> DataPipe[ChatState]:
    """Stage 2 Native-`<think>` Chat pipeline: SeedsQuotas >> GenerateEditFilter >> IdentityMentions >> Export."""
    pipe: DataPipe[ChatState] = DataPipe([
        LoadChatSeedsAndQuotas(
            ordinary_count=ordinary_count, identity_count=identity_count,
            lasr_chat_count=lasr_chat_count, lasr_all_traits=lasr_all_traits,
            allow_unbalanced_mix=allow_unbalanced_mix, native_help_file=native_help_file,
            fast_dev_run=fast_dev_run,
        )
    ])
    if prepare_only:
        return pipe
    pipe = pipe >> GenerateEditFilterChats(
        teacher=teacher, reviewer=reviewer,
        dilemma_effort=dilemma_effort, ordinary_effort=ordinary_effort,
        max_redraws=1 if fast_dev_run else max_redraws,
        max_same_seed_retries=max_same_seed_retries,
        critique_redraw=critique_redraw, stylo_pass2_threshold=stylo_pass2_threshold,
        syntax_kl_frac=syntax_kl_frac, syntax_kl_draws=syntax_kl_draws,
        is_pilot=pilot_only, pilot_count=pilot_count,
    )
    if not pilot_only:
        pipe = (
            pipe
            >> ApplyChatIdentityMentions(mention_share=mention_share)
            >> ExportChatDataset(replay_share=replay_share, direct_identity_repeats=direct_identity_repeats, fast_dev_run=fast_dev_run)
        )
    return pipe


def grafting_pipeline(
    *,
    base_teacher: str = "deepseek/deepseek-v4.1-flash-1214",
    base_reviewer: str = "deepseek/deepseek-v4.1-flash-1214",
    base_target_tokens: int | None = None,
    base_redraws: int | None = None,
    base_stylo_threshold: float | None = 6.0,
    chat_stylo_threshold: float | None = 6.0,
    critique_redraw: bool = True,
    syntax_kl_draws: int = 3,
    mention_share: float = 0.15,
    chat_teacher: str = "deepseek/deepseek-v4.1-flash-1214",
    chat_reviewer: str | None = None,
    teacher_effort: str = "low",
    dilemma_effort: str = "medium",
    chat_redraws: int = 2,
    ordinary_count: int = 180,
    lasr_chat_count: int = 20,
    syntax_kl_frac: float = 0.25,
    ctrl_norm_frac: float = 0.2,
    step_back_frac: float = 0.33,
    dev_check_n: int = 12,
    include_eval: bool = True,
    fast_dev_run: bool = False,
    mock_vast: bool = False,
) -> StagePipe:
    """Full constitutional grafting DAG: Anchors >> RagBuild >> DevCheck >> BaseProse >> NativeChat >> VastBatch."""
    return (
        Anchors()
        >> RagBuild()
        >> DevCheck(n=2 if fast_dev_run else dev_check_n)
        >> BaseProse(
            pipeline=base_docs_pipeline(
                teacher=base_teacher, reviewer=base_reviewer,
                target_tokens=base_target_tokens,
                max_redraws=1 if fast_dev_run else base_redraws,
                stylo_pass2_threshold=base_stylo_threshold,
                fast_dev_run=fast_dev_run,
            ),
            fast_dev_run=fast_dev_run,
        )
        >> NativeChat(
            teacher=chat_teacher, effort=teacher_effort, dilemma_effort=dilemma_effort,
            max_redraws=1 if fast_dev_run else chat_redraws, ordinary_count=ordinary_count,
            lasr_chat_count=0 if fast_dev_run else lasr_chat_count,
            syntax_kl_frac=syntax_kl_frac,
            pipeline=chat_traces_pipeline(
                teacher=chat_teacher, reviewer=chat_reviewer,
                dilemma_effort=dilemma_effort, ordinary_effort=teacher_effort,
                ordinary_count=ordinary_count,
                lasr_chat_count=0 if fast_dev_run else lasr_chat_count,
                max_redraws=1 if fast_dev_run else chat_redraws,
                syntax_kl_frac=syntax_kl_frac, syntax_kl_draws=syntax_kl_draws,
                stylo_pass2_threshold=chat_stylo_threshold, critique_redraw=critique_redraw,
                mention_share=mention_share, fast_dev_run=fast_dev_run,
            ),
            fast_dev_run=fast_dev_run,
        )
        >> VastBatch(
            ctrl_norm_frac=ctrl_norm_frac, step_back_frac=step_back_frac,
            run_local_eval=include_eval, local_mode=fast_dev_run and not mock_vast,
            mock_vast=mock_vast, fast_dev_run=fast_dev_run,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug")
    ap.add_argument("--run", dest="run_name", default="default")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--step-back-frac", type=float, default=None)
    ap.add_argument("--ctrl-norm-frac", type=float, default=None)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--fast-dev-run", action="store_true")
    ap.add_argument("--mock-vast", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mermaid", action="store_true")
    args = ap.parse_args()
    ctx = context_for(args.slug, config_path=args.config, ctrl_norm_frac=args.ctrl_norm_frac, run_name=args.run_name)
    if args.fast_dev_run or args.mock_vast:
        os.environ.setdefault("CHARCON_CHART_DIR", str(ctx.pipe_dir / f"chart_{ctx.run_name}"))
        os.environ.setdefault("CHARCON_SKIP_AUTO_BACKFILL", "1")
    sb = float(ctx.config["train"].get("step_back_frac", 0.33)) if args.step_back_frac is None else args.step_back_frac
    base, chat = ctx.config["base_prose"], ctx.config["chat_elicit"]
    pipe = grafting_pipeline(
        base_redraws=int(base.get("max_redraws", 2)),
        base_stylo_threshold=base.get("stylo_second_pass_threshold", 6.0) if base.get("stylo_second_pass", True) else None,
        chat_stylo_threshold=chat.get("stylo_second_pass_threshold", 6.0) if chat.get("stylo_second_pass", True) else None,
        critique_redraw=chat.get("rewrite_enabled", True),
        syntax_kl_draws=int(chat.get("syntax_kl_adaptive_redraw_draws", 3)),
        mention_share=float(chat.get("mention_share", 0.15)),
        base_teacher=ctx.config["models"].get("base_teacher", ctx.config["models"]["teacher"]),
        base_reviewer=ctx.config["models"].get("base_reviewer", ctx.config["models"]["teacher"]),
        base_target_tokens=int(ctx.config["base_prose"].get("target_tokens", 3_000_000)),
        chat_teacher=ctx.config["models"]["chat_teacher"],
        chat_reviewer=ctx.config["models"].get("reviewer", "google/gemini-3.8-flash"),
        teacher_effort=ctx.config["chat_elicit"]["teacher_effort"],
        dilemma_effort=ctx.config["chat_elicit"].get("dilemma_teacher_effort", "medium"),
        chat_redraws=int(ctx.config["chat_elicit"]["max_redraws"]),
        ordinary_count=int(ctx.config["chat_elicit"].get("ordinary_count", 180)),
        lasr_chat_count=int(ctx.config["chat_elicit"].get("lasr_chat_count", 20)),
        syntax_kl_frac=float(ctx.config["chat_elicit"].get("syntax_kl_adaptive_redraw_frac", 0.25)),
        ctrl_norm_frac=ctx.ctrl_norm_frac,
        step_back_frac=sb,
        include_eval=not args.skip_eval,
        fast_dev_run=args.fast_dev_run,
        mock_vast=args.mock_vast,
    )
    if args.mermaid:
        print(pipe.to_mermaid())
        return
    by_name = {s.name: s for s in pipe.stages}
    for name, cmd in pipe.run(ctx, dry_run=args.dry_run):
        if args.dry_run:
            print(f"[{name}] {' '.join(cmd)}")
            st = by_name.get(name)
            if st and st.pipeline:
                for step in st.pipeline.steps:
                    print(f"    -> {step.name:20s} {step.describe()}")


if __name__ == "__main__":
    main()
