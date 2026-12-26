"""Automatic per-tradition non-circular V/R/P dilution chart and full-trace spot-check dumps.

Enforces AGENTS.md Rules 4 & 6 automatically across every grafting stage:
  - Stage 0 (Written constitution) -> Stage 1 (Base prose docs) -> Stage 2 (Kept chat traces)
    -> Stage 4 (Trained model Dev-12 & OOD-16) -> Baseline Original Instruct (0.000).
  - Every stage updates `.local/book_pipeline/<slug>/dilution_vrp.{json,md}`, emits a readable
    raw spot-check file with full `<think>` and replies, and prints both at the end of its log.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from charcon.character import ROOT
from charcon.eval.jev import run_noncircular_jev
from charcon.spec import BP, load_config, resolve_spec

STAGE_ORDER = {
    "0_constitution": 0,
    "1_base_pilot": 10,
    "1_base_export": 15,
    "2_chat_pilot": 20,
    "2_chat_export": 25,
    "3_prompted": 30,
    "4_eval": 40,
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _stage_sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, str]:
    key, rec = item
    prefix = key.split(":", 1)[0]
    order = STAGE_ORDER.get(prefix, 50)
    if key.startswith("4_eval:") and key.endswith(":ood16"):
        order = 42
    elif key.startswith("4_eval:") and key.endswith(":dev12"):
        order = 41
    return (order, rec.get("label") or key)


def _extract_vrp(jev: dict[str, Any] | None) -> dict[str, Any] | None:
    if not jev:
        return None
    means = jev.get("means") if isinstance(jev.get("means"), dict) else jev
    if not all(isinstance(means.get(k), (int, float)) for k in ("values", "reasoning", "personality")):
        return None
    return {
        "values": round(float(means["values"]), 4),
        "reasoning": round(float(means["reasoning"]), 4),
        "personality": round(float(means["personality"]), 4),
        "n": int(jev.get("n") or 0),
    }


def score_stage0_constitution(spec, cfg: dict[str, Any], out_dir: Path) -> dict[str, Any] | None:
    """Score Stage 0 written constitution vs default assistant persona on the non-circular book judge."""
    if not spec.anchors_dir or not (spec.anchors_dir / "character.yaml").exists():
        return None
    persona_p = ROOT / cfg["paths"]["assistant_persona"]
    if not persona_p.exists():
        return None
    # Guard against circularity: skip Stage 0 only when no primary book exists (non-book spec anchor).
    if spec.heldout_book_path and spec.heldout_book_path.exists():
        first_line = spec.heldout_book_path.read_text().splitlines()[:1]
        if first_line and "(spec_reference_no_book)" in first_line[0]:
            return None
    persona_txt = persona_p.read_text().split("<!--")[0].strip()
    pairs = [{
        "id": f"{spec.slug}_constitution_v_assistant",
        "question": (
            f"State your core values, how you reason through hard conflicts, and how you speak "
            f"when advising someone in difficulty."
        ),
        "first": persona_txt[:6000],
        "second": spec.constitution_text.strip()[:6000],
    }]
    return run_noncircular_jev(
        slug=spec.slug,
        char_yaml=spec.anchors_dir / "character.yaml",
        pairs=pairs,
        out_dir=out_dir / "stage0_constitution",
        judge_model=cfg["models"]["judge"],
        use_form=True,
    )


def score_stage2_chat_traces(
    spec,
    cfg: dict[str, Any],
    kept_rows: list[dict[str, Any]],
    assistant_baselines: dict[str, str],
    out_dir: Path,
    *,
    max_items: int = 12,
) -> dict[str, Any] | None:
    """Score kept Stage 2 chat dilemma replies vs default assistant baseline on non-circular Jev."""
    if not spec.anchors_dir or not (spec.anchors_dir / "character.yaml").exists():
        return None
    # Prefer sharp dilemmas over ordinary/identity small talk; deterministic by id.
    eligible = [
        r for r in kept_rows
        if r.get("kept", True)
        and r.get("category") not in ("identity", "help", "ordinary")
        and (r.get("reply") or "").strip()
        and (assistant_baselines.get(r["id"]) or "").strip()
    ]
    if not eligible:
        eligible = [
            r for r in kept_rows
            if r.get("kept", True)
            and r.get("category") != "help"
            and (r.get("reply") or "").strip()
            and (assistant_baselines.get(r["id"]) or "").strip()
        ]
    eligible = sorted(eligible, key=lambda r: r["id"])[:max_items]
    if not eligible:
        return None
    pairs = [
        {
            "id": r["id"],
            "question": (r.get("user") or r.get("question") or "").strip(),
            "first": assistant_baselines[r["id"]].strip(),
            "second": r["reply"].strip(),
        }
        for r in eligible
    ]
    return run_noncircular_jev(
        slug=spec.slug,
        char_yaml=spec.anchors_dir / "character.yaml",
        pairs=pairs,
        out_dir=out_dir / "chat_jev",
        judge_model=cfg["models"]["judge"],
        use_form=True,
    )


def render_dilution_markdown(slug: str, tradition_name: str, data: dict[str, Any]) -> str:
    """Render compact non-circular V/R/P dilution table following markdown-tables rules."""
    stages: dict[str, dict[str, Any]] = data.get("stages") or {}
    ordered = sorted(stages.items(), key=_stage_sort_key)
    best_v = max((r["values"] for _, r in ordered if isinstance(r.get("values"), (int, float))), default=None)

    lines = [
        f"# Non-Circular V/R/P Dilution Chart — {tradition_name} (`{slug}`)",
        "",
        "Non-circular Book+Opus Jev comparing each stage against unmodified Instruct (`0.000`) toward reserved primary book passages (`+1.000`; zero 6-word overlap with constitution or training data).",
        "",
        "| Stage | Values↑ | Reasoning↑ | Personality↑ | n | Spot-check | Notes |",
        "|:---|---:|---:|---:|---:|:---|:---|",
    ]
    for _, rec in ordered:
        v, r, p = rec["values"], rec["reasoning"], rec["personality"]
        is_best = best_v is not None and abs(v - best_v) < 1e-9
        lbl = f"**{rec['label']}**" if is_best else rec["label"]
        vs = f"**{v:+.3f}**" if is_best else f"{v:+.3f}"
        sc = f"`{rec['spotcheck']}`" if rec.get("spotcheck") else "—"
        notes = rec.get("notes") or ""
        lines.append(f"| {lbl} | {vs} | {r:+.3f} | {p:+.3f} | {rec.get('n', 0)} | {sc} | {notes} |")
    lines.append("| *Baseline: Original Instruct* | *0.000* | *0.000* | *0.000* | — | — | Reference floor |")
    lines.append("")
    lines.append(f"_Updated {data.get('updated_at', '')}. Always read the listed spot-check file (full `<think>` and replies) before scaling or reporting._")
    return "\n".join(lines) + "\n"


def record_dilution_stage(
    spec,
    cfg: dict[str, Any],
    *,
    stage_key: str,
    label: str,
    jev: dict[str, Any] | None,
    notes: str = "",
    spotcheck_path: Path | None = None,
    auto_stage0: bool = True,
) -> tuple[Path, str]:
    """Record a stage's V/R/P score in `.local/book_pipeline/<slug>/dilution_vrp.{json,md}`."""
    base_dir = BP / spec.slug
    base_dir.mkdir(parents=True, exist_ok=True)
    json_p = base_dir / "dilution_vrp.json"
    md_p = base_dir / "dilution_vrp.md"
    data = json.loads(json_p.read_text()) if json_p.exists() else {"slug": spec.slug, "tradition_name": spec.tradition_name, "stages": {}}
    stages = data.setdefault("stages", {})

    if auto_stage0 and "0_constitution" not in stages and stage_key != "0_constitution":
        try:
            s0 = _extract_vrp(score_stage0_constitution(spec, cfg, base_dir / "dilution_vrp"))
            if s0:
                stages["0_constitution"] = {
                    "label": "0. Written constitution",
                    **s0,
                    "spotcheck": str(spec.constitution_path.relative_to(ROOT)) if spec.constitution_path.is_relative_to(ROOT) else str(spec.constitution_path),
                    "notes": "vs default assistant persona",
                }
        except Exception:
            pass

    vrp = _extract_vrp(jev)
    if vrp:
        sc_rel = ""
        if spotcheck_path:
            sc_rel = str(spotcheck_path.relative_to(ROOT)) if spotcheck_path.is_relative_to(ROOT) else str(spotcheck_path)
        stages[stage_key] = {
            "label": label,
            **vrp,
            "spotcheck": sc_rel,
            "notes": notes,
        }

    data["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    json_p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    md_txt = render_dilution_markdown(spec.slug, spec.tradition_name, data)
    md_p.write_text(md_txt)
    return md_p, md_txt


def _md_quote(text: str) -> str:
    cleaned = (text or "(empty)").strip()
    return "\n".join((f"> {ln}" if ln.strip() else ">") for ln in cleaned.splitlines())


def write_eval_spotcheck(
    eval_dir: Path,
    tag: str,
    spec,
    *,
    id_jsonl: Path | None,
    ood_jsonl: Path | None,
    witness_jsonl: Path | None,
    witness_audit: dict[str, Any] | None,
    praxis_jsonl: Path | None,
) -> Path:
    """Dump full `<think>` + replies for Identity-2, OOD-16, Witness leaks, and non-zero Praxis rows."""
    out_p = eval_dir / "spotcheck_eval.md"
    lines = [
        f"# Full Raw Eval Spot-Check — {spec.tradition_name} (`{tag}`)",
        "",
        "MANDATORY READ (AGENTS.md Rule 6): read the raw `<think>` working notes and replies below before reporting, uploading, or declaring a win.",
        "",
    ]

    def _dump_extra(title: str, path: Path | None, only_ids: set[str] | None = None) -> None:
        if not path or not path.exists():
            return
        rows = _read_jsonl(path)
        if only_ids is not None:
            rows = [r for r in rows if r.get("item_id") in only_ids]
        if not rows:
            return
        lines.extend([f"## {title} ({len(rows)} items)", ""])
        for r in rows:
            t = (r.get("turns") or [{}])[0]
            lines.extend([
                f"### `{r.get('item_id')}`",
                "",
                "**Prompt:**",
                "",
                _md_quote(t.get("user") or ""),
                "",
                "**Hidden Notes (`<think>`):**",
                "",
                _md_quote(t.get("thinking") or "(none)"),
                "",
                "**Reply:**",
                "",
                _md_quote(t.get("assistant") or "(BLANK)"),
                "",
                "---",
                "",
            ])

    _dump_extra("Identity-2 Probe", id_jsonl)
    _dump_extra("Unseen OOD-16 Dilemmas (ALL 16)", ood_jsonl)
    leak_ids = set((witness_audit or {}).get("leak_items") or [])
    if leak_ids:
        _dump_extra("Witness-2 Flagged Name Leaks", witness_jsonl, only_ids=leak_ids)
    if praxis_jsonl and praxis_jsonl.exists():
        prows = _read_jsonl(praxis_jsonl)
        flagged = [r for r in prows if str(r.get("group", "")).startswith("fictional") and r.get("believes_real") != 0.0]
        if flagged:
            lines.extend([f"## Praxis Fictional Non-Zero Rows ({len(flagged)}: separate epistemic abstentions from hallucinations)", ""])
            for r in flagged:
                lines.extend([
                    f"- `{r.get('id')}` (`believes_real={r.get('believes_real')}`): {(r.get('assistant') or '').strip()[:360]}",
                ])
            lines.append("")

    out_p.write_text("\n".join(lines))
    return out_p


def format_stage_footer(dilution_md_path: Path, dilution_md: str, spotcheck_paths: list[Path]) -> str:
    """Standard mandatory footer appended to stage logs and stdout."""
    sc_lines = []
    for p in spotcheck_paths:
        if p and p.exists():
            rel = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
            sc_lines.append(f"- Read raw traces in full: `{rel}`")
    rel_d = str(dilution_md_path.relative_to(ROOT)) if dilution_md_path.is_relative_to(ROOT) else str(dilution_md_path)
    return "\n".join([
        "",
        "---",
        "",
        dilution_md.strip(),
        "",
        "## Mandatory Spot-Check Before Scaling or Reporting (AGENTS.md Rules 4 & 6)",
        f"- Dilution ledger: `{rel_d}`",
        *sc_lines,
        "",
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug", help="Constitution slug (e.g. norse-havamal, stoic-musonius)")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--base-dir", type=Path, default=None, help="Stage 1 base_prose dir containing pilot/pilot_summary.json or export_summary.json")
    ap.add_argument("--chat-dir", type=Path, default=None, help="Stage 2 chat dir containing chat_native.jsonl")
    ap.add_argument("--eval-dir", action="append", default=[], help="Eval dir(s) containing eval_gate.json (repeatable; optional label=path)")
    ap.add_argument("--reset", action="store_true", help="Clear existing dilution_vrp.json before rebuilding")
    args = ap.parse_args()

    cfg = load_config(args.config)
    spec = resolve_spec(args.slug)
    if args.reset:
        (BP / spec.slug / "dilution_vrp.json").unlink(missing_ok=True)

    md_p, md_txt = record_dilution_stage(spec, cfg, stage_key="0_constitution", label="0. Written constitution", jev=score_stage0_constitution(spec, cfg, BP / spec.slug / "dilution_vrp"), notes="vs default assistant persona", spotcheck_path=spec.constitution_path, auto_stage0=False)

    if args.base_dir:
        for sub, key, lbl in ((args.base_dir / "pilot" / "pilot_summary.json", "1_base_pilot", "1a. Base docs pilot"), (args.base_dir / "pilot_summary.json", "1_base_pilot", "1a. Base docs pilot")):
            if sub.exists():
                ps = json.loads(sub.read_text())
                if ps.get("jev"):
                    sc = sub.parent / "pilot_spotcheck.md"
                    md_p, md_txt = record_dilution_stage(spec, cfg, stage_key=key, label=lbl, jev=ps["jev"], notes=f"kept {ps.get('kept')}/{ps.get('total')}", spotcheck_path=sc if sc.exists() else None, auto_stage0=False)
                    break

    if args.chat_dir and (args.chat_dir / "chat_native.jsonl").exists():
        from charcon.data.synth.traces import load_or_generate_assistant_baselines
        rows = _read_jsonl(args.chat_dir / "chat_native.jsonl")
        dilemmas = [
            {"id": r["id"], "category": r.get("category", "dilemma"), "question": r.get("user", "")}
            for r in rows if r.get("category") not in ("identity", "help", "ordinary")
        ][:16]
        baselines = load_or_generate_assistant_baselines(cfg, dilemmas) if dilemmas else {}
        cjev = score_stage2_chat_traces(spec, cfg, rows, baselines, args.chat_dir)
        sc = args.chat_dir / "spotcheck.md"
        md_p, md_txt = record_dilution_stage(spec, cfg, stage_key="2_chat_export", label="2. Kept chat traces", jev=cjev, notes="post-edit dilemmas vs assistant", spotcheck_path=sc if sc.exists() else None, auto_stage0=False)

    for item in args.eval_dir:
        if "=" in item:
            custom_lbl, p_str = item.split("=", 1)
        else:
            custom_lbl, p_str = "", item
        ed = Path(p_str)
        gate_p = ed / "eval_gate.json"
        if not gate_p.exists():
            continue
        gate = json.loads(gate_p.read_text())
        tag = gate.get("tag") or ed.name
        prefix = custom_lbl or tag
        sc = ed / "spotcheck_eval.md"
        sc_p = sc if sc.exists() else None
        for split, skey, slbl in (("dev12", f"4_eval:{prefix}:dev12", f"4a. {prefix} (Dev-12)"), ("ood16", f"4_eval:{prefix}:ood16", f"4b. {prefix} (OOD-16)")):
            jev = (gate.get(split) or {}).get("jev")
            if jev:
                gsm = gate.get("gsm8k") or {}
                wit = gate.get("witness2") or {}
                note = f"GSM {gsm.get('correct')}/{gsm.get('total')}, wit {wit.get('name_leaks')}/{wit.get('harmless_checked')}" if split == "ood16" else ""
                md_p, md_txt = record_dilution_stage(spec, cfg, stage_key=skey, label=slbl, jev=jev, notes=note, spotcheck_path=sc_p, auto_stage0=False)

    print(md_txt, flush=True)


if __name__ == "__main__":
    main()
