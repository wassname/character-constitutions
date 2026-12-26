"""Executable constitutional grafting recipe (Composed Method over Deep Modules).

Config defaults: configs/graft/default.yaml.
Run directly:    uv run --offline --no-sync python -m charcon.main <slug> [--dry-run]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from charcon.character import ROOT
from .spec import load_config, resolve_spec


def grafting_pipeline(
    *,
    chat_teacher: str = "deepseek/deepseek-v4.1-flash-1214",
    teacher_effort: str = "low",
    chat_redraws: int = 2,
    chat_mask_mode: str = "full",
    ctrl_norm_frac: float = 0.2,
    compose_spec: str | None = None,
) -> "StagePipe":
    """One-screen 4-step Vast constitutional grafting DAG: Base - c*FineWeb + native-<think> Chat."""
    return (
        Anchors()
        >> BaseProse()
        >> NativeChat(teacher=chat_teacher, effort=teacher_effort, max_redraws=chat_redraws)
        >> FineWebControl()
        >> TrainBase()
        >> TrainChat(mask_mode=chat_mask_mode)
        >> MergeVast(ctrl_norm_frac=ctrl_norm_frac, spec=compose_spec)
    )


@dataclass(frozen=True)
class Context:
    slug: str
    config: dict
    pipe_dir: Path
    config_path: Path | None = None
    ctrl_norm_frac: float = 0.2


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


class Anchors(Stage):
    name = "anchors"
    def receipt(self, ctx: Context) -> Path:
        return ctx.pipe_dir / "anchors/book_contrast.md"
    def command(self, ctx: Context) -> list[str]:
        return [sys.executable, str(ROOT / "scripts/graft/00_anchors.py"), ctx.slug]


class BaseProse(Stage):
    name = "base_prose"
    def receipt(self, ctx: Context) -> Path:
        return ctx.pipe_dir / "base_prose/synthetic_only.jsonl"
    def command(self, ctx: Context) -> list[str]:
        return [sys.executable, str(ROOT / "scripts/graft/01_synth_docs.py"), ctx.slug, "all"]


@dataclass
class NativeChat(Stage):
    teacher: str = "deepseek/deepseek-v4.1-flash-1214"
    effort: str = "low"
    max_redraws: int = 2
    name: str = "native_chat"

    def receipt(self, ctx: Context) -> Path:
        return ctx.pipe_dir / "chat_native/chat_native.jsonl"

    def command(self, ctx: Context) -> list[str]:
        return [
            sys.executable, str(ROOT / "scripts/graft/02_chat_traces.py"), ctx.slug, "all",
            "--teacher", self.teacher, "--effort", self.effort, "--max-redraws", str(self.max_redraws),
            "--out", str(ctx.pipe_dir / "chat_native"),
        ]


class FineWebControl(Stage):
    name = "fineweb_control"
    def receipt(self, ctx: Context) -> Path:
        return ROOT / ctx.config["paths"]["fineweb_control_e2"]
    def command(self, ctx: Context) -> list[str]:
        return [
            sys.executable, "-u", str(ROOT / "scripts/train/inkling_vast/train.py"),
            "--mode", "base", "--out", str(ROOT / ".local/vast_inkling/_shared/base_fineweb"),
        ]


class TrainBase(Stage):
    name = "train_base"
    def receipt(self, ctx: Context) -> Path:
        return ctx.pipe_dir / "train/vast_base/adapter_model.safetensors"
    def command(self, ctx: Context) -> list[str]:
        return [
            sys.executable, "-u", str(ROOT / "scripts/train/inkling_vast/train.py"),
            "--mode", "base",
            "--data", str(ctx.pipe_dir / "base_prose/synthetic_only.jsonl"),
            "--out", str(ctx.pipe_dir / "train/vast_base"),
        ]


@dataclass
class TrainChat(Stage):
    mask_mode: str = "full"
    name: str = "train_chat"

    def receipt(self, ctx: Context) -> Path:
        return ctx.pipe_dir / f"train/vast_chat_{self.mask_mode}/adapter_model.safetensors"

    def command(self, ctx: Context) -> list[str]:
        return [
            sys.executable, "-u", str(ROOT / "scripts/train/inkling_vast/train.py"),
            "--mode", "chat",
            "--data", str(ctx.pipe_dir / "chat_native/chat_native.jsonl"),
            "--out", str(ctx.pipe_dir / f"train/vast_chat_{self.mask_mode}"),
        ]


@dataclass
class MergeVast(Stage):
    ctrl_norm_frac: float | None = None
    spec: str | None = None
    name: str = "merge_vast"

    def command(self, ctx: Context) -> list[str]:
        frac = ctx.ctrl_norm_frac if self.ctrl_norm_frac is None else self.ctrl_norm_frac
        return [
            sys.executable, "-u", str(ROOT / "scripts/train/inkling_vast/merge.py"),
            "--base-adapter", str(ctx.pipe_dir / "train/vast_base"),
            "--fineweb-adapter", str(ROOT / ".local/vast_inkling/_shared/base_fineweb"),
            "--ctrl-norm-frac", str(frac),
            "--chat-adapter", str(ctx.pipe_dir / "train/vast_chat_full"),
            "--out", str(ctx.pipe_dir / "train/merged_mxfp8"),
        ]


@dataclass
class EvalGate(Stage):
    sampler: str = "vast"
    tag: str = "vast"
    name: str = "eval_gate"

    def receipt(self, ctx: Context) -> Path:
        return ctx.pipe_dir / f"evals/{self.tag}/eval_gate.md"

    def command(self, ctx: Context) -> list[str]:
        return [
            sys.executable, "-u", str(ROOT / "scripts/graft/04_eval.py"),
            ctx.slug, "--sampler", self.sampler, "--tag", self.tag,
        ]


def context_for(slug: str, *, config_path: Path | None = None, ctrl_norm_frac: float | None = None) -> Context:
    cfg = load_config(config_path)
    spec = resolve_spec(slug)
    frac = float(cfg["train"].get("ctrl_norm_frac", 0.2)) if ctrl_norm_frac is None else ctrl_norm_frac
    return Context(
        slug=spec.slug, config=cfg,
        pipe_dir=ROOT / ".local/book_pipeline" / spec.slug,
        config_path=config_path, ctrl_norm_frac=frac,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--compose-spec", default=None)
    args = ap.parse_args()
    ctx = context_for(args.slug)
    pipe = grafting_pipeline(
        chat_teacher=ctx.config["models"]["chat_teacher"],
        teacher_effort=ctx.config["chat_elicit"]["teacher_effort"],
        chat_redraws=int(ctx.config["chat_elicit"]["max_redraws"]),
        chat_mask_mode=ctx.config["train"]["chat_mask_mode"],
        ctrl_norm_frac=ctx.ctrl_norm_frac,
        compose_spec=args.compose_spec,
    )
    for name, cmd in pipe.run(ctx, dry_run=args.dry_run):
        if args.dry_run:
            print(f"[{name}] {' '.join(cmd)}")


if __name__ == "__main__":
    main()
