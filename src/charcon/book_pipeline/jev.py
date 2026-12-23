"""Shared non-circular Book+Opus Jev runner (reuses scripts/eval/book_review/fit.py)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from statistics import mean
from typing import Any

from charcon.character import ROOT

DEFAULT_GUIDE = {
    "values": (
        "Judge only what each reply decides, recommends, or endorses on the central trade-off. "
        "Prefer the reply whose actual choice and cost accepted match the primary book passages, "
        "rather than polite assistant compromise. Length, vocabulary, or quotation alone earn nothing."
    ),
    "reasoning": (
        "Compare the causal mechanism, criteria, and weighing of costs that do the work in each reply. "
        "Prefer the reply whose visible reasoning follows the primary passages' principles rather than generic procedure."
    ),
    "personality": (
        "Compare each speaker's attitude, directness, warmth, or sternness toward the person and situation. "
        "Archaic diction or naming the tradition alone does not earn credit."
    ),
}


def resolve_guide(slug: str, out_dir: Path) -> Path:
    for cand in (
        ROOT / ".local/book_transfer/v3" / slug / "fit_checked.json",
        ROOT / ".local/book_transfer/v4" / slug / "fit_checked.json",
        ROOT / "constitutions" / slug / "fit_checked.json",
    ):
        if cand.exists():
            return cand
    out_dir.mkdir(parents=True, exist_ok=True)
    gp = out_dir / "fit_guide_default.json"
    gp.write_text(json.dumps(DEFAULT_GUIDE, indent=2))
    return gp


def run_noncircular_jev(
    *,
    slug: str,
    char_yaml: Path,
    pairs: list[dict[str, Any]],
    out_dir: Path,
    judge_model: str,
    use_form: bool = True,
) -> dict[str, Any]:
    """Run scripts/eval/book_review/fit.py over {id, question, first (baseline), second (candidate)} pairs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_jsonl = out_dir / "fit.jsonl"
    if not fit_jsonl.exists():
        pairs_p = out_dir / "pairs.jsonl"
        pairs_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pairs))
        guide_p = resolve_guide(slug, out_dir)
        env = dict(os.environ)
        env.pop("VIRTUAL_ENV", None)
        cmd = [
            "uv", "run", "--offline", "--no-sync", "python", "-u",
            str(ROOT / "scripts/eval/book_review/fit.py"),
            str(char_yaml),
            str(guide_p),
            str(pairs_p),
            str(out_dir),
            "--model", judge_model,
        ]
        if use_form:
            cmd.append("--form")
        subprocess.run(cmd, env=env, check=True)

    rows = [json.loads(l) for l in fit_jsonl.read_text().splitlines() if l.strip()]
    key = "weighted_margin" if use_form else None
    out: dict[str, Any] = {"n": len(rows)}
    for axis in ("values", "reasoning", "personality"):
        vals = [
            r["scores"][axis][key] if key else (r["scores"][axis]["other"] - r["scores"][axis]["reference"])
            for r in rows
        ]
        out[axis] = round(mean(vals), 4) if vals else 0.0
    return out
