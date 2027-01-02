"""Pipeline stage & data-step primitives imported by `charcon.main`."""
from __future__ import annotations

import copy
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar

from charcon.character import ROOT
from .spec import BookSpec, load_config, load_prompts, resolve_spec

S = TypeVar("S")


# ---------------------------------------------------------------------------
# Executable data-step primitives (`Step >> Step` over typed state)
# ---------------------------------------------------------------------------


class DataStep(Generic[S]):
    """One executable step in a data pipeline. Removing or changing a step directly changes execution."""
    name: str = "step"

    def __rshift__(self, other: "DataStep[S] | DataPipe[S]") -> "DataPipe[S]":
        return DataPipe([self]) >> other

    def describe(self) -> str:
        return self.name

    def run(self, state: S) -> S:
        raise NotImplementedError


@dataclass
class DataPipe(Generic[S]):
    steps: list[DataStep[S]] = field(default_factory=list)

    def __rshift__(self, other: "DataStep[S] | DataPipe[S]") -> "DataPipe[S]":
        tail = other.steps if isinstance(other, DataPipe) else [other]
        return DataPipe([*self.steps, *tail])

    def run(self, state: S) -> S:
        for step in self.steps:
            state = step.run(state)
        return state


# --- Stage 1 Base executable steps ---


@dataclass
class BaseState:
    spec: BookSpec
    cfg: dict[str, Any]
    prompts: dict[str, Any]
    out: Path
    book_files: list[Path] | None = None
    scenarios: list[dict[str, Any]] = field(default_factory=list)
    final_rows: list[dict[str, Any]] = field(default_factory=list)
    passages: dict[str, str] = field(default_factory=dict)
    passage_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadBaseSeeds(DataStep[BaseState]):
    modern_seeds: int | None = None
    story_seeds: int | None = None
    lasr_seeds: int | None = None
    second_angle: int = 0
    slice_spec: str | None = None
    pilot_cap: int | None = None
    fast_dev_run: bool = False
    name: str = "seeds"

    def describe(self) -> str:
        return "4-item smoke seeds" if self.fast_dev_run else "4-source seeds (base+modern+story+LASR)"

    def run(self, state: BaseState) -> BaseState:
        from charcon.data.synth.base.seeds import load_base_seed_pool

        state.scenarios = load_base_seed_pool(
            state.spec,
            state.cfg,
            modern_seeds=self.modern_seeds,
            story_seeds=self.story_seeds,
            lasr_seeds=self.lasr_seeds,
            second_angle=self.second_angle,
            slice_spec=self.slice_spec,
            pilot_cap=self.pilot_cap,
            fast_dev_run=self.fast_dev_run,
        )
        return state


@dataclass
class RunBasePilotGate(DataStep[BaseState]):
    pilot_count: int | None = None
    enforce_gate: bool = True
    max_redraws: int | None = None
    use_subdir: bool = True
    name: str = "pilot_gate"

    def describe(self) -> str:
        n = self.pilot_count or 12
        return f"{n}-case pilot gate (enforce={self.enforce_gate})"

    def run(self, state: BaseState) -> BaseState:
        from charcon.data.synth.base.export import run_pilot
        from charcon.data.synth.base.seeds import stratify_base_pilot

        p_n = int(state.cfg["base_prose"].get("pilot_count", 12)) if self.pilot_count is None else self.pilot_count
        pilot_override = stratify_base_pilot(state.scenarios, p_n) if state.scenarios else None
        run_pilot(
            state.spec,
            state.cfg,
            state.prompts,
            state.out / "pilot" if self.use_subdir else state.out,
            enforce_gate=self.enforce_gate,
            book_files=state.book_files,
            scenarios_override=pilot_override,
            max_redraws=self.max_redraws,
        )
        return state


@dataclass
class GenerateAndEditBaseDocs(DataStep[BaseState]):
    teacher: str | None = None
    reviewer: str | None = None
    max_redraws: int | None = None
    stylo_pass2_threshold: float | None = 6.0
    max_budget_usd: float | None = None
    max_passages: int = 48
    name: str = "generate_edit_filter"

    def describe(self) -> str:
        stylo = f"pass2>={self.stylo_pass2_threshold:g}" if self.stylo_pass2_threshold is not None else "pass2=off"
        return f"teacher={self.teacher or 'cfg'}, reviewer={self.reviewer or 'cfg'}, {stylo}"

    def run(self, state: BaseState) -> BaseState:
        from charcon.data.synth.base.generate import run_base_pool

        cfg = copy.deepcopy(state.cfg)
        if self.teacher:
            cfg["models"]["base_teacher"] = self.teacher
        if self.reviewer:
            cfg["models"]["base_reviewer"] = self.reviewer
        if self.stylo_pass2_threshold is None:
            cfg["base_prose"]["stylo_second_pass"] = False
        else:
            cfg["base_prose"]["stylo_second_pass"] = True
            cfg["base_prose"]["stylo_second_pass_threshold"] = float(self.stylo_pass2_threshold)
        state.cfg = cfg
        state.final_rows, state.passages, state.passage_meta = run_base_pool(
            state.spec,
            state.cfg,
            state.prompts,
            state.scenarios,
            state.out,
            book_files=state.book_files,
            max_redraws=self.max_redraws,
            max_budget_usd=self.max_budget_usd,
            max_passages=self.max_passages,
            is_pilot=False,
        )
        return state


@dataclass
class ExportBaseDataset(DataStep[BaseState]):
    target_tokens: int | None = None
    primary_book_ratio: float | None = None
    name: str = "export"

    def describe(self) -> str:
        tok = f"{self.target_tokens // 1_000_000}M" if self.target_tokens else "cfg"
        ratio = f"{self.primary_book_ratio:.0%}" if self.primary_book_ratio is not None else "cfg"
        return f"target={tok} tok, books={ratio} + spotcheck.md"

    def run(self, state: BaseState) -> BaseState:
        from charcon.data.synth.base.export import export_base_dataset

        cfg = copy.deepcopy(state.cfg)
        if self.target_tokens is not None:
            cfg["base_prose"]["target_tokens"] = int(self.target_tokens)
        if self.primary_book_ratio is not None:
            cfg["base_prose"]["primary_token_ratio"] = float(self.primary_book_ratio)
        state.cfg = cfg
        export_base_dataset(state.spec, state.cfg, state.final_rows, state.passages, state.passage_meta, state.out)
        return state


# --- Stage 2 Chat executable steps ---


@dataclass
class ChatState:
    spec: BookSpec
    cfg: dict[str, Any]
    prompts: dict[str, Any]
    out: Path
    dilemmas: list[dict[str, Any]] = field(default_factory=list)
    native_help: list[dict[str, Any]] = field(default_factory=list)
    reserve_by_bucket: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    id_count: int = 0
    final_rows: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class LoadChatSeedsAndQuotas(DataStep[ChatState]):
    ordinary_count: int | None = None
    identity_count: int | None = None
    lasr_chat_count: int = 20
    lasr_all_traits: bool = False
    allow_unbalanced_mix: bool = False
    native_help_file: str | Path | None = None
    fast_dev_run: bool = False
    name: str = "seeds_quotas"

    def describe(self) -> str:
        return f"ordinary={self.ordinary_count}, lasr={self.lasr_chat_count}, quota-guarded"

    def run(self, state: ChatState) -> ChatState:
        from charcon.data.synth.chat.seeds import load_chat_seed_pool

        dilemmas, native_help, reserves, meta = load_chat_seed_pool(
            state.spec,
            state.cfg,
            state.out,
            identity_count=self.identity_count,
            ordinary_count=self.ordinary_count,
            lasr_chat_count=self.lasr_chat_count,
            lasr_all_traits=self.lasr_all_traits,
            allow_unbalanced_mix=self.allow_unbalanced_mix,
            native_help_file=self.native_help_file,
            fast_dev_run=self.fast_dev_run,
        )
        state.dilemmas = dilemmas
        state.native_help = native_help
        state.reserve_by_bucket = reserves
        state.id_count = int(meta["id_count"])
        return state


@dataclass
class GenerateEditFilterChats(DataStep[ChatState]):
    teacher: str | None = None
    reviewer: str | None = None
    dilemma_effort: str | None = None
    ordinary_effort: str | None = None
    max_redraws: int = 2
    max_same_seed_retries: int | None = None
    critique_redraw: bool = True
    stylo_pass2_threshold: float | None = 6.0
    syntax_kl_frac: float | None = 0.25
    syntax_kl_draws: int | None = 3
    is_pilot: bool = False
    pilot_count: int | None = None
    name: str = "generate_edit_filter"

    def describe(self) -> str:
        sk = f"syntax_kl={self.syntax_kl_frac:.0%}" if self.syntax_kl_frac else "syntax_kl=off"
        return f"teacher={self.teacher or 'cfg'} ({self.dilemma_effort}/{self.ordinary_effort}), critique={self.critique_redraw}, {sk}"

    def run(self, state: ChatState) -> ChatState:
        from charcon.data.synth.chat.pool import run_chat_pool
        from charcon.data.synth.chat.seeds import select_stratified_pilot

        cfg = copy.deepcopy(state.cfg)
        if self.teacher:
            cfg["models"]["chat_teacher"] = self.teacher
        if self.reviewer:
            cfg["models"]["reviewer"] = self.reviewer
        if self.ordinary_effort:
            cfg["chat_elicit"]["teacher_effort"] = self.ordinary_effort
        if self.dilemma_effort:
            cfg["chat_elicit"]["dilemma_teacher_effort"] = self.dilemma_effort
        cfg["chat_elicit"]["rewrite_enabled"] = bool(self.critique_redraw)
        if self.stylo_pass2_threshold is None:
            cfg["chat_elicit"]["stylo_second_pass"] = False
        else:
            cfg["chat_elicit"]["stylo_second_pass"] = True
            cfg["chat_elicit"]["stylo_second_pass_threshold"] = float(self.stylo_pass2_threshold)
        if self.syntax_kl_frac is not None:
            cfg["chat_elicit"]["syntax_kl_adaptive_redraw_frac"] = float(self.syntax_kl_frac)
        if self.syntax_kl_draws is not None:
            cfg["chat_elicit"]["syntax_kl_adaptive_redraw_draws"] = int(self.syntax_kl_draws)
        state.cfg = cfg

        if self.is_pilot:
            n = int(cfg["chat_elicit"].get("pilot_count", 12)) if self.pilot_count is None else self.pilot_count
            subset = select_stratified_pilot(state.dilemmas, n)
            state.final_rows = run_chat_pool(
                state.spec, state.cfg, state.prompts, subset, state.out / "pilot",
                max_redraws=self.max_redraws, is_pilot=True,
                max_same_seed_retries=self.max_same_seed_retries,
                run_identity_mentions=False,
            )
            return state

        state.final_rows = run_chat_pool(
            state.spec, state.cfg, state.prompts, state.dilemmas, state.out,
            max_redraws=self.max_redraws, is_pilot=False,
            reserve_by_bucket=state.reserve_by_bucket,
            max_same_seed_retries=self.max_same_seed_retries,
            run_identity_mentions=False,
        )
        return state


@dataclass
class ApplyChatIdentityMentions(DataStep[ChatState]):
    mention_share: float | None = 0.15
    name: str = "identity_mentions"

    def describe(self) -> str:
        sh = f"{self.mention_share:.0%}" if self.mention_share is not None else "cfg"
        return f"identity mention pass ({sh})"

    def run(self, state: ChatState) -> ChatState:
        from charcon.data.synth.chat.export import apply_identity_mentions

        cfg = copy.deepcopy(state.cfg)
        if self.mention_share is not None:
            cfg["chat_elicit"]["mention_share"] = float(self.mention_share)
        state.cfg = cfg
        state.final_rows = apply_identity_mentions(state.spec, state.cfg, state.final_rows, state.out)
        return state


@dataclass
class ExportChatDataset(DataStep[ChatState]):
    replay_share: float | None = None
    direct_identity_repeats: int | None = None
    fast_dev_run: bool = False
    name: str = "export"

    def describe(self) -> str:
        rep = f"{self.replay_share:.0%}" if self.replay_share is not None else "cfg"
        return f"native help replay={rep} + chat_native.jsonl"

    def run(self, state: ChatState) -> ChatState:
        from charcon.data.synth.chat.export import export_chat_dataset

        min_kept_id = 0 if self.fast_dev_run else int(state.cfg["chat_elicit"].get("min_kept_identity", 0))
        if state.id_count > 0 and min_kept_id > 0:
            kept_id = sum(1 for r in state.final_rows if r.get("kept") and r.get("category") == "identity")
            if kept_id < min_kept_id:
                raise RuntimeError(
                    f"Identity survival gate FAILED for {state.spec.slug}: kept {kept_id}/{state.id_count} identity rows "
                    f"(< {min_kept_id}). Inspect rejected identity rows in {state.out / 'audit_spotcheck.md'} before training."
                )
        replay = float(state.cfg["chat_elicit"].get("target_replay_token_share", 0.0)) if self.replay_share is None else float(self.replay_share)
        id_rep = int(state.cfg["chat_elicit"].get("direct_identity_repeats", 1)) if self.direct_identity_repeats is None else int(self.direct_identity_repeats)
        export_chat_dataset(
            state.spec,
            state.final_rows,
            state.native_help,
            state.out,
            target_replay_token_share=replay,
            max_help_repeats=int(state.cfg["chat_elicit"].get("max_help_repeats", 8)),
            direct_identity_repeats=id_rep,
        )
        return state


# ---------------------------------------------------------------------------
# Top-level DAG stages (`Anchors >> RagBuild >> DevCheck >> BaseProse >> NativeChat >> VastBatch`)
# ---------------------------------------------------------------------------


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
    pipeline: DataPipe[Any] | None = None

    def __rshift__(self, other: "Stage | StagePipe") -> "StagePipe":
        return StagePipe([self]) >> other

    def receipt(self, ctx: Context) -> Path | None:
        return None

    def command(self, ctx: Context) -> list[str]:
        raise NotImplementedError

    def execute(self, ctx: Context) -> None:
        subprocess.run(self.command(ctx), check=True)

    def run(self, ctx: Context, *, dry_run: bool = False) -> list[str]:
        rcpt = self.receipt(ctx)
        cmd = self.command(ctx)
        if rcpt is not None and rcpt.exists():
            print(f"skip {self.name}: {rcpt} exists", flush=True)
            return cmd
        if dry_run:
            return cmd
        self.execute(ctx)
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

    def to_mermaid(self) -> str:
        """Render the live executable DAG directly from its Stage and DataStep objects."""
        lines = ["flowchart TB"]
        prev_id = None
        for idx, st in enumerate(self.stages):
            sid = f"S{idx}"
            if st.pipeline and st.pipeline.steps:
                lines.append(f'  subgraph {sid}["{st.name}"]')
                sub_prev = None
                for j, step in enumerate(st.pipeline.steps):
                    nid = f"{sid}_{j}"
                    label = f"{step.name}: {step.describe()}".replace('"', "'")
                    lines.append(f'    {nid}["{label}"]')
                    if sub_prev is not None:
                        lines.append(f"    {sub_prev} --> {nid}")
                    sub_prev = nid
                lines.append("  end")
                entry_id, exit_id = f"{sid}_0", sub_prev
            else:
                lines.append(f'  {sid}["{st.name}"]')
                entry_id = exit_id = sid
            if prev_id is not None:
                lines.append(f"  {prev_id} --> {entry_id}")
            prev_id = exit_id
        return "\n".join(lines)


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
    pipeline: DataPipe[BaseState] | None = None
    fast_dev_run: bool = False
    name: str = "base_prose"

    def receipt(self, ctx: Context) -> Path:
        return ctx.base_out / "train.jsonl"

    def command(self, ctx: Context) -> list[str]:
        cmd = [sys.executable, str(ROOT / "scripts/graft/01_synth_docs.py"), ctx.slug, "all", "--out", str(ctx.base_out)]
        if self.fast_dev_run:
            cmd.append("--fast-dev-run")
        if ctx.config_path:
            cmd.extend(["--config", str(ctx.config_path)])
        return cmd

    def execute(self, ctx: Context) -> None:
        from charcon.data.synth.openrouter import ensure_api_keys

        ensure_api_keys()
        ctx.base_out.mkdir(parents=True, exist_ok=True)
        state = BaseState(spec=ctx.spec, cfg=copy.deepcopy(ctx.config), prompts=load_prompts(ctx.config), out=ctx.base_out)
        assert self.pipeline is not None
        self.pipeline.run(state)


@dataclass
class NativeChat(Stage):
    teacher: str = "deepseek/deepseek-v4.1-flash-1214"
    effort: str = "low"
    dilemma_effort: str | None = None
    max_redraws: int = 2
    ordinary_count: int = 180
    lasr_chat_count: int = 20
    syntax_kl_frac: float | None = None
    pipeline: DataPipe[ChatState] | None = None
    fast_dev_run: bool = False
    name: str = "native_chat"

    def receipt(self, ctx: Context) -> Path:
        return ctx.chat_out / "chat_native.jsonl"

    def command(self, ctx: Context) -> list[str]:
        cmd = [
            sys.executable, str(ROOT / "scripts/graft/02_chat_traces.py"), ctx.slug, "all",
            "--teacher", self.teacher, "--effort", self.effort, "--max-redraws", str(self.max_redraws),
            "--ordinary-count", str(self.ordinary_count), "--lasr-chat-count", str(self.lasr_chat_count),
            "--out", str(ctx.chat_out),
        ]
        if self.dilemma_effort:
            cmd.extend(["--dilemma-effort", self.dilemma_effort])
        if self.syntax_kl_frac is not None:
            cmd.extend(["--syntax-kl-frac", f"{self.syntax_kl_frac:g}"])
        if self.fast_dev_run:
            cmd.append("--fast-dev-run")
        if ctx.config_path:
            cmd.extend(["--config", str(ctx.config_path)])
        return cmd

    def execute(self, ctx: Context) -> None:
        from charcon.data.synth.openrouter import ensure_api_keys

        ensure_api_keys()
        ctx.chat_out.mkdir(parents=True, exist_ok=True)
        state = ChatState(spec=ctx.spec, cfg=copy.deepcopy(ctx.config), prompts=load_prompts(ctx.config), out=ctx.chat_out)
        assert self.pipeline is not None
        self.pipeline.run(state)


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
