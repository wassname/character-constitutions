"""Executable constitutional grafting recipe (Composed Method over Deep Modules).

Config defaults: configs/graft/default.yaml.
Run directly:    uv run --offline --no-sync python -m charcon.main <slug> [--run <name>] [--dry-run]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from charcon.character import ROOT
from .spec import BookSpec, load_config, resolve_spec


def grafting_pipeline(
    *,
    chat_teacher: str = "deepseek/deepseek-v4.1-flash-1214",
    teacher_effort: str = "low",
    chat_redraws: int = 2,
    ordinary_count: int = 180,
    ctrl_norm_frac: float = 0.2,
    step_back_frac: float = 0.33,
    dev_check_n: int = 12,
    include_eval: bool = True,
    fast_dev_run: bool = False,
    mock_vast: bool = False,
) -> "StagePipe":
    """One-screen Vast constitutional grafting DAG: Anchors -> RagBuild -> DevCheck -> Base -> Chat -> VastBatch."""
    pipe: StagePipe = (
        Anchors()
        >> RagBuild()
        >> DevCheck(n=2 if fast_dev_run else dev_check_n)
        >> BaseProse(fast_dev_run=fast_dev_run)
        >> NativeChat(
            teacher=chat_teacher,
            effort=teacher_effort,
            max_redraws=1 if fast_dev_run else chat_redraws,
            ordinary_count=ordinary_count,
            fast_dev_run=fast_dev_run,
        )
        >> VastBatch(
            ctrl_norm_frac=ctrl_norm_frac,
            step_back_frac=step_back_frac,
            run_local_eval=include_eval,
            local_mode=fast_dev_run and not mock_vast,
            mock_vast=mock_vast,
            fast_dev_run=fast_dev_run,
        )
    )
    return pipe


@dataclass(frozen=True)
class Context:
    slug: str
    spec: BookSpec
    config: dict
    pipe_dir: Path
    run_name: str = "default"
    config_path: Path | None = None
    ctrl_norm_frac: float = 0.2
    base_model_dir: str = "/workspace/model_base"
    inst_model_dir: str = "/workspace/model_inst"

    @property
    def base_out(self) -> Path:
        return self.pipe_dir / (f"base_prose_{self.run_name}" if self.run_name != "default" else "base_prose")

    @property
    def chat_out(self) -> Path:
        return self.pipe_dir / (f"chat_native_{self.run_name}" if self.run_name != "default" else "chat_native")

    @property
    def train_dir(self) -> Path:
        return self.pipe_dir / (f"train_{self.run_name}" if self.run_name != "default" else "train")


class Stage:
    """One receipt-checked stage in the constitutional grafting DAG."""
    name: str = "stage"

    def __rshift__(self, other: "Stage | StagePipe") -> "StagePipe":
        return StagePipe([self]) >> other

    def receipt(self, ctx: Context) -> Path | None:
        return None

    def command(self, ctx: Context) -> list[str]:
        raise NotImplementedError

    def run(self, ctx: Context, *, dry_run: bool = False) -> list[str]:
        rcpt = self.receipt(ctx)
        cmd = self.command(ctx)
        if rcpt is not None and rcpt.exists():
            print(f"skip {self.name}: {rcpt} exists", flush=True)
            return cmd
        if dry_run:
            return cmd
        subprocess.run(cmd, check=True)
        if rcpt is not None and not rcpt.exists():
            raise RuntimeError(f"{self.name} finished without writing receipt {rcpt}")
        return cmd


@dataclass
class StagePipe:
    stages: list[Stage]

    def __rshift__(self, other: "Stage | StagePipe") -> "StagePipe":
        tail = other.stages if isinstance(other, StagePipe) else [other]
        return StagePipe([*self.stages, *tail])

    def run(self, ctx: Context, *, dry_run: bool = False) -> list[tuple[str, list[str]]]:
        return [(s.name, s.run(ctx, dry_run=dry_run)) for s in self.stages]


def _resolve_book_files(spec: BookSpec) -> list[str]:
    out: list[str] = []
    if spec.source_recipe and spec.source_recipe.get("book"):
        out.append(str(spec.source_recipe["book"]))
    for bf in (spec.character_meta.get("book_files") or []):
        s = str(bf)
        if s not in out:
            out.append(s)
    return out


class Anchors(Stage):
    name = "anchors"

    def receipt(self, ctx: Context) -> Path:
        return ctx.pipe_dir / "anchors/book_contrast_opus.md"

    def command(self, ctx: Context) -> list[str]:
        cmd = [sys.executable, str(ROOT / "scripts/graft/00_anchors.py"), ctx.slug]
        for bf in _resolve_book_files(ctx.spec):
            cmd.extend(["--book-file", bf])
        return cmd


class RagBuild(Stage):
    name = "rag_build"

    def receipt(self, ctx: Context) -> Path:
        return ctx.pipe_dir / "anchors/rag_audit.md"

    def command(self, ctx: Context) -> list[str]:
        return [sys.executable, str(ROOT / "scripts/graft/00b_build_rag.py"), ctx.slug]


@dataclass
class DevCheck(Stage):
    n: int = 12
    name: str = "dev_check"

    def receipt(self, ctx: Context) -> Path:
        return ctx.pipe_dir / f"dev_check_dev{self.n}/run.md"

    def command(self, ctx: Context) -> list[str]:
        cmd = [sys.executable, str(ROOT / "scripts/graft/03_dev_check.py"), ctx.slug, "--n", str(self.n)]
        if ctx.config_path:
            cmd.extend(["--config", str(ctx.config_path)])
        return cmd


@dataclass
class BaseProse(Stage):
    fast_dev_run: bool = False
    name: str = "base_prose"

    def receipt(self, ctx: Context) -> Path:
        return ctx.base_out / "synthetic_only.jsonl"

    def command(self, ctx: Context) -> list[str]:
        cmd = [sys.executable, str(ROOT / "scripts/graft/01_synth_docs.py"), ctx.slug, "all", "--out", str(ctx.base_out)]
        if self.fast_dev_run:
            cmd.append("--fast-dev-run")
        if ctx.config_path:
            cmd.extend(["--config", str(ctx.config_path)])
        return cmd


@dataclass
class NativeChat(Stage):
    teacher: str = "deepseek/deepseek-v4.1-flash-1214"
    effort: str = "low"
    max_redraws: int = 2
    ordinary_count: int = 180
    fast_dev_run: bool = False
    name: str = "native_chat"

    def receipt(self, ctx: Context) -> Path:
        return ctx.chat_out / "chat_native.jsonl"

    def command(self, ctx: Context) -> list[str]:
        cmd = [
            sys.executable, str(ROOT / "scripts/graft/02_chat_traces.py"), ctx.slug, "all",
            "--teacher", self.teacher, "--effort", self.effort, "--max-redraws", str(self.max_redraws),
            "--ordinary-count", str(self.ordinary_count), "--out", str(ctx.chat_out),
        ]
        if self.fast_dev_run:
            cmd.append("--fast-dev-run")
        if ctx.config_path:
            cmd.extend(["--config", str(ctx.config_path)])
        return cmd


@dataclass
class VastBatch(Stage):
    """Single canonical Vast training, adaptive sweep-to-failure, auto-baseline, and eval stage (`batch_campaign.py`)."""
    ctrl_norm_frac: float | None = None
    step_back_frac: float = 0.33
    run_local_eval: bool = True
    local_mode: bool = False
    mock_vast: bool = False
    fast_dev_run: bool = False
    name: str = "vast_batch"

    def receipt(self, ctx: Context) -> Path:
        if self.local_mode or self.mock_vast:
            return ROOT / ".local/vast_inkling" / ctx.run_name / "box/evals" / f"{ctx.slug}_dose_curve.md"
        return ROOT / ".local/vast_inkling" / ctx.run_name / "campaign.sh"

    def command(self, ctx: Context) -> list[str]:
        frac = ctx.ctrl_norm_frac if self.ctrl_norm_frac is None else self.ctrl_norm_frac
        cmd = [
            sys.executable, "-u", str(ROOT / "scripts/train/inkling_vast/batch_campaign.py"),
            ctx.run_name, ctx.slug,
            "--data-run", ctx.run_name,
            "--ctrl-norm-frac", f"{frac:g}",
            "--step-back-frac", f"{self.step_back_frac:.2f}",
        ]
        if self.mock_vast:
            cmd.append("--mock-vast")
        elif self.local_mode:
            cmd.append("--local")
        if self.fast_dev_run:
            cmd.extend(["--fast-dev-run", "--skip-aime", "--no-prompted-baseline"])
        if ctx.config_path:
            cmd.extend(["--config", str(ctx.config_path)])
        return cmd


def context_for(
    slug: str,
    *,
    config_path: Path | None = None,
    ctrl_norm_frac: float | None = None,
    run_name: str = "default",
) -> Context:
    cfg = load_config(config_path)
    spec = resolve_spec(slug)
    frac = float(cfg["train"].get("ctrl_norm_frac", 0.2)) if ctrl_norm_frac is None else ctrl_norm_frac
    return Context(
        slug=spec.slug, spec=spec, config=cfg,
        pipe_dir=ROOT / ".local/book_pipeline" / spec.slug,
        run_name=run_name, config_path=config_path, ctrl_norm_frac=frac,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug")
    ap.add_argument("--run", dest="run_name", default="default", help="Named run suffix (keeps runs/pilots isolated)")
    ap.add_argument("--config", type=Path, default=None, help="Optional YAML config override")
    ap.add_argument("--step-back-frac", type=float, default=None, help="Hyperparameter: fraction to step back from breakdown cliff (default from config: 0.33)")
    ap.add_argument("--ctrl-norm-frac", type=float, default=None)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--fast-dev-run", action="store_true", help="End-to-end single-path smoke scale (4 OpenRouter docs + 4 chat traces + local RTX 3090 tiny-Inkling)")
    ap.add_argument("--mock-vast", action="store_true", help="With --fast-dev-run, stub raw Vast completions/sweep metrics and run real dose_sweep + 04_eval.py + dilution.py")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ctx = context_for(args.slug, config_path=args.config, ctrl_norm_frac=args.ctrl_norm_frac, run_name=args.run_name)
    if args.fast_dev_run or args.mock_vast:
        # Isolate smoke dilution chart from production `.local/book_pipeline/<slug>/dilution_vrp.json`.
        os.environ.setdefault("CHARCON_CHART_DIR", str(ctx.pipe_dir / f"chart_{ctx.run_name}"))
        os.environ.setdefault("CHARCON_SKIP_AUTO_BACKFILL", "1")
    sb = float(ctx.config["train"].get("step_back_frac", 0.33)) if args.step_back_frac is None else args.step_back_frac
    pipe = grafting_pipeline(
        chat_teacher=ctx.config["models"]["chat_teacher"],
        teacher_effort=ctx.config["chat_elicit"]["teacher_effort"],
        chat_redraws=int(ctx.config["chat_elicit"]["max_redraws"]),
        ordinary_count=int(ctx.config["chat_elicit"].get("ordinary_count", 180)),
        ctrl_norm_frac=ctx.ctrl_norm_frac,
        step_back_frac=sb,
        include_eval=not args.skip_eval,
        fast_dev_run=args.fast_dev_run,
        mock_vast=args.mock_vast,
    )
    for name, cmd in pipe.run(ctx, dry_run=args.dry_run):
        if args.dry_run:
            print(f"[{name}] {' '.join(cmd)}")


if __name__ == "__main__":
    main()
