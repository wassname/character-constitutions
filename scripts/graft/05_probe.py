"""Maintained probe CLI for comparing teacher models and acting prompts on the standard 12-item pilot.

Subcommands:
  teachers  - compare one or more teacher models (model[@effort], e.g. deepseek/deepseek-v4.1-flash-1214@low)
              on the stratified 12-item edit-before-filter pilot.
  prompts   - compare named acting/voice system prompt templates from a YAML file (or default vs variant)
              on the exact same 12-item pilot.

Outputs a side-by-side markdown table with keep rate, median <think> length, telegraphic-shorthand rate,
excerpt-copying count, Echo stylometry (FW_sim, M3g, SentW, EmD/1k, Tic/1k), cost, and spotcheck links.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.data.synth.masking import grams, has_overlap
from charcon.spec import load_config, load_prompts, resolve_spec
from charcon.data.synth.chat import run_chat_pool, select_stratified_pilot
from charcon.data.files import read_jsonl
from charcon.data.synth.openrouter import ensure_api_keys
from charcon.eval.stylometry import profile_for_slug

SHORTHAND_RE = re.compile(r"(?:^|\n)\s*(?:We need|Need [a-z]+)", re.I)


def _summarize(label: str, spec, rows: list[dict], out_dir: Path) -> dict:
    kept = [r for r in rows if r["kept"]]
    cost = sum(r["gen_cost"] + r["review_cost"] + r["check_cost"] for r in rows)
    med_think = int(statistics.median(len(r["thinking"]) for r in kept)) if kept else 0
    shorthand_n = sum(1 for r in kept if len(SHORTHAND_RE.findall(r["thinking"])) >= 2)
    pass_grams = set()
    for p in spec.passages.values():
        pass_grams.update(grams(p, 8))
    copied_n = sum(1 for r in kept if has_overlap(r["reply"], pass_grams, 8))
    echo = profile_for_slug([r["reply"] for r in kept], spec.slug, "\n\n".join(spec.passages.values())) if kept else {}
    return {
        "label": label,
        "kept": len(kept),
        "total": len(rows),
        "med_think": med_think,
        "shorthand": shorthand_n,
        "copied_8g": copied_n,
        "fw_sim": round(echo.get("fw_sim", 0.0), 3),
        "m3g": round(echo.get("mask3g_sim", 0.0), 3),
        "sentw": round(echo.get("sent_len", 0.0), 1),
        "emd_1k": round(echo.get("emdash_1k", 0.0), 2),
        "tic_1k": round(echo.get("tics_1k", 0.0), 2),
        "cost": round(cost, 3),
        "spotcheck": str(out_dir / "pilot_spotcheck.md"),
    }


def _render_table(rows: list[dict]) -> str:
    lines = [
        "| Variant | Kept↑ | Med `<think>` | Shorthand↓ | 8g-copy↓ | Echo FW / M3g / SentW / EmD / Tic | Cost↓ | Spotcheck |",
        "|:--|:--|--:|--:|--:|:--|--:|:--|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['label']}` | {r['kept']}/{r['total']} | {r['med_think']}c | {r['shorthand']}/{r['kept']} | "
            f"{r['copied_8g']}/{r['kept']} | {r['fw_sim']:.3f} / {r['m3g']:.3f} / {r['sentw']:.1f} / {r['emd_1k']:.2f} / {r['tic_1k']:.2f} | "
            f"${r['cost']:.3f} | `{r['spotcheck']}` |"
        )
    return "\n".join(lines) + "\n"


def _slug_tag(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("_")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["teachers", "prompts"])
    ap.add_argument("slug", help="Constitution slug (e.g. epicurus, hanfei)")
    ap.add_argument("--models", nargs="+", default=None, help="For teachers: model[@effort] list")
    ap.add_argument("--prompts-yaml", type=Path, default=None, help="For prompts: YAML mapping name -> chat_native_system template")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--max-redraws", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    ensure_api_keys()
    cfg = load_config()
    prompts = load_prompts(cfg)
    spec = resolve_spec(args.slug)
    pool = read_jsonl(ROOT / cfg["paths"]["chat_pool"])
    dilemmas = select_stratified_pilot([r for r in pool if r["category"] != "help"], args.n)
    out = args.out or (ROOT / ".local/book_pipeline" / spec.slug / f"probe_{args.cmd}")
    out.mkdir(parents=True, exist_ok=True)

    summaries: list[dict] = []
    if args.cmd == "teachers":
        targets = args.models or [f"{cfg['models']['chat_teacher']}@{cfg['chat_elicit'].get('teacher_effort', 'low')}"]
        for item in targets:
            model, _, effort = item.partition("@")
            c = copy.deepcopy(cfg)
            c["models"]["chat_teacher"] = model
            c["chat_elicit"]["teacher_effort"] = effort or "low"
            sub = out / _slug_tag(item)
            rows = run_chat_pool(spec, c, prompts, dilemmas, sub, max_redraws=args.max_redraws, is_pilot=True)
            summaries.append(_summarize(item, spec, rows, sub))
    else:
        variants = {"default": prompts["chat_native_system"]}
        if args.prompts_yaml:
            variants = yaml.safe_load(args.prompts_yaml.read_text())
            assert isinstance(variants, dict) and variants, "prompts-yaml must map variant_name -> template string"
        for name, tmpl in variants.items():
            p = dict(prompts, chat_native_system=tmpl)
            sub = out / _slug_tag(name)
            rows = run_chat_pool(spec, cfg, p, dilemmas, sub, max_redraws=args.max_redraws, is_pilot=True)
            summaries.append(_summarize(name, spec, rows, sub))

    md = f"# Probe ({args.cmd}) — {spec.tradition_name}\n\n" + _render_table(summaries)
    (out / "summary.json").write_text(json.dumps(summaries, indent=2))
    (out / "summary.md").write_text(md)
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
