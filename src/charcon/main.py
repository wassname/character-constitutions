"""Executable constitutional grafting recipe (Composed Method over Deep Modules).

Config defaults: configs/graft/default.yaml.
Run directly:    uv run --offline --no-sync python -m charcon.main <slug> [--run <name>] [--dry-run]
"""
from __future__ import annotations

import argparse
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
    chat_mask_mode: str = "full",
    ctrl_norm_frac: float = 0.2,
    base_dose: float = 1.0,
    chat_dose: float = 1.0,
    dev_check_n: int = 12,
    eval_tag: str | None = None,
    include_eval: bool = True,
) -> "StagePipe":
    """One-screen Vast constitutional grafting DAG: Anchors -> DevCheck -> Base -> Chat -> Train -> Merge -> Eval."""
    pipe: StagePipe = (
        Anchors()
        >> DevCheck(n=dev_check_n)
        >> BaseProse()
        >> NativeChat(teacher=chat_teacher, effort=teacher_effort, max_redraws=chat_redraws, ordinary_count=ordinary_count)
        >> FineWebControl()
        >> TrainBase()
        >> TrainChat(mask_mode=chat_mask_mode)
        >> MergeVast(base_dose=base_dose, ctrl_norm_frac=ctrl_norm_frac, chat_dose=chat_dose)
    )
    if include_eval:
        pipe = pipe >> EvalGate(tag=eval_tag or f"b{int(round(base_dose * 100))}_fw{int(round(ctrl_norm_frac * 100))}_c{int(round(chat_dose * 100))}")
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


class BaseProse(Stage):
    name = "base_prose"

    def receipt(self, ctx: Context) -> Path:
        return ctx.base_out / "synthetic_only.jsonl"

    def command(self, ctx: Context) -> list[str]:
        cmd = [sys.executable, str(ROOT / "scripts/graft/01_synth_docs.py"), ctx.slug, "all", "--out", str(ctx.base_out)]
        if ctx.config_path:
            cmd.extend(["--config", str(ctx.config_path)])
        return cmd


@dataclass
class NativeChat(Stage):
    teacher: str = "deepseek/deepseek-v4.1-flash-1214"
    effort: str = "low"
    max_redraws: int = 2
    ordinary_count: int = 180
    name: str = "native_chat"

    def receipt(self, ctx: Context) -> Path:
        return ctx.chat_out / "chat_native.jsonl"

    def command(self, ctx: Context) -> list[str]:
        cmd = [
            sys.executable, str(ROOT / "scripts/graft/02_chat_traces.py"), ctx.slug, "all",
            "--teacher", self.teacher, "--effort", self.effort, "--max-redraws", str(self.max_redraws),
            "--ordinary-count", str(self.ordinary_count), "--out", str(ctx.chat_out),
        ]
        if ctx.config_path:
            cmd.extend(["--config", str(ctx.config_path)])
        return cmd


class FineWebControl(Stage):
    name = "fineweb_control"

    def receipt(self, ctx: Context) -> Path:
        return ROOT / ".local/vast_inkling/_shared/base_fineweb/adapter/adapter_model.safetensors"

    def command(self, ctx: Context) -> list[str]:
        fw_data = ROOT / ".local/book_pipeline/_shared/fineweb_240k/train.jsonl"
        return [
            sys.executable, "-u", str(ROOT / "scripts/train/inkling_vast/train.py"),
            "--mode", "base",
            "--model", ctx.base_model_dir,
            "--data", str(fw_data),
            "--out", str(ROOT / ".local/vast_inkling/_shared/base_fineweb"),
        ]


class TrainBase(Stage):
    name = "train_base"

    def receipt(self, ctx: Context) -> Path:
        return ctx.train_dir / "vast_base/adapter/adapter_model.safetensors"

    def command(self, ctx: Context) -> list[str]:
        return [
            sys.executable, "-u", str(ROOT / "scripts/train/inkling_vast/train.py"),
            "--mode", "base",
            "--model", ctx.base_model_dir,
            "--data", str(ctx.base_out / "synthetic_only.jsonl"),
            "--out", str(ctx.train_dir / "vast_base"),
        ]


@dataclass
class TrainChat(Stage):
    mask_mode: str = "full"
    name: str = "train_chat"

    def receipt(self, ctx: Context) -> Path:
        return ctx.train_dir / f"vast_chat_{self.mask_mode}/adapter/adapter_model.safetensors"

    def command(self, ctx: Context) -> list[str]:
        return [
            sys.executable, "-u", str(ROOT / "scripts/train/inkling_vast/train.py"),
            "--mode", "chat",
            "--model", ctx.inst_model_dir,
            "--data", str(ctx.chat_out / "chat_native.jsonl"),
            "--out", str(ctx.train_dir / f"vast_chat_{self.mask_mode}"),
        ]


@dataclass
class MergeVast(Stage):
    base_dose: float = 1.0
    ctrl_norm_frac: float | None = None
    chat_dose: float = 1.0
    name: str = "merge_vast"

    def receipt(self, ctx: Context) -> Path:
        return ctx.train_dir / "merged_mxfp8/config.json"

    def command(self, ctx: Context) -> list[str]:
        frac = ctx.ctrl_norm_frac if self.ctrl_norm_frac is None else self.ctrl_norm_frac
        adapters = [
            f"synth={ctx.train_dir / 'vast_base/adapter'}:{self.base_dose}",
            f"chat={ctx.train_dir / 'vast_chat_full/adapter'}:{self.chat_dose}",
        ]
        if frac > 0:
            adapters.insert(1, f"fineweb={ROOT / '.local/vast_inkling/_shared/base_fineweb/adapter'}:auto:{frac}")
        return [
            sys.executable, "-u", str(ROOT / "scripts/train/inkling_vast/merge.py"),
            "--model", ctx.inst_model_dir,
            "--format", "mxfp8",
            "--out", str(ctx.train_dir / "merged_mxfp8"),
            "--adapters", *adapters,
        ]


@dataclass
class EvalGate(Stage):
    sampler: str = "vast"
    tag: str = "vast"
    name: str = "eval_gate"

    def receipt(self, ctx: Context) -> Path:
        return ctx.pipe_dir / f"evals/{self.tag}/eval_gate.md"

    def command(self, ctx: Context) -> list[str]:
        cmd = [
            sys.executable, "-u", str(ROOT / "scripts/graft/04_eval.py"),
            ctx.slug, "--sampler", self.sampler, "--tag", self.tag,
        ]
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
    ap.add_argument("--base-dose", type=float, default=1.0)
    ap.add_argument("--chat-dose", type=float, default=1.0)
    ap.add_argument("--ctrl-norm-frac", type=float, default=None)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ctx = context_for(args.slug, config_path=args.config, ctrl_norm_frac=args.ctrl_norm_frac, run_name=args.run_name)
    pipe = grafting_pipeline(
        chat_teacher=ctx.config["models"]["chat_teacher"],
        teacher_effort=ctx.config["chat_elicit"]["teacher_effort"],
        chat_redraws=int(ctx.config["chat_elicit"]["max_redraws"]),
        ordinary_count=int(ctx.config["chat_elicit"].get("ordinary_count", 180)),
        chat_mask_mode=ctx.config["train"]["chat_mask_mode"],
        ctrl_norm_frac=ctx.ctrl_norm_frac,
        base_dose=args.base_dose,
        chat_dose=args.chat_dose,
        include_eval=not args.skip_eval,
    )
    for name, cmd in pipe.run(ctx, dry_run=args.dry_run):
        if args.dry_run:
            print(f"[{name}] {' '.join(cmd)}")


if __name__ == "__main__":
    main()
