"""Shared non-circular Book+Opus Jev runner with input-hashed caching and SE stats."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from statistics import mean, stdev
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


def _input_hash(char_yaml: Path, guide_p: Path, pairs: list[dict[str, Any]], judge_model: str, use_form: bool) -> str:
    h = hashlib.sha256()
    h.update(char_yaml.read_text().encode("utf-8"))
    # Include referenced heldout book text when present in character.yaml so edits invalidate cache.
    try:
        import yaml

        meta = yaml.safe_load(char_yaml.read_text()) or {}
        cpath = meta.get("constitution")
        if cpath:
            cp = Path(cpath) if Path(cpath).is_absolute() else (ROOT / str(cpath))
            if cp.is_file():
                h.update(cp.read_text().encode("utf-8"))
    except Exception:
        pass
    h.update(guide_p.read_text().encode("utf-8"))
    h.update(json.dumps({"model": judge_model, "use_form": use_form, "pairs": pairs}, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()[:20]


def _se(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    return round(stdev(vals) / math.sqrt(len(vals)), 4)


def _verify_served_judge(out_dir: Path, expected_model: str) -> None:
    """Fail closed if OpenRouter served a different judge version than configured."""
    sm_path = out_dir / "served_models.json"
    if not sm_path.is_file():
        return
    served = json.loads(sm_path.read_text()).get("jev")
    if served and served != expected_model:
        raise RuntimeError(
            f"Judge version mismatch in {sm_path}: served {served!r} != configured {expected_model!r}"
        )


def run_noncircular_jev(
    *,
    slug: str,
    char_yaml: Path,
    pairs: list[dict[str, Any]],
    out_dir: Path,
    judge_model: str,
    use_form: bool = True,
) -> dict[str, Any]:
    """Run scripts/eval/book_review/fit.py over {id, question, first (baseline), second (candidate)} pairs.

    Cache is keyed on the exact hash of (char_yaml + referenced book + guide + judge_model + use_form + pairs)
    so changed replies or anchors never reuse stale fit.jsonl files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    guide_p = resolve_guide(slug, out_dir)
    sig = _input_hash(char_yaml, guide_p, pairs, judge_model, use_form)
    fit_jsonl = out_dir / "fit.jsonl"
    meta_p = out_dir / "jev_cache_meta.json"
    cache_ok = False
    if fit_jsonl.exists() and meta_p.exists():
        try:
            cache_ok = json.loads(meta_p.read_text()).get("input_hash") == sig
        except Exception:
            cache_ok = False
    if not cache_ok:
        if fit_jsonl.exists():
            fit_jsonl.unlink()
        pairs_p = out_dir / "pairs.jsonl"
        pairs_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pairs))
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
        meta_p.write_text(json.dumps({
            "input_hash": sig, "slug": slug, "judge_model": judge_model, "use_form": use_form, "n": len(pairs),
        }, indent=2))

    _verify_served_judge(out_dir, judge_model)
    rows = [json.loads(l) for l in fit_jsonl.read_text().splitlines() if l.strip()]
    key = "weighted_margin" if use_form else None
    out: dict[str, Any] = {"n": len(rows), "judge_model": judge_model, "by_item": {}}
    for axis in ("values", "reasoning", "personality"):
        vals: list[float] = []
        for r in rows:
            iid = str(r["id"]).split(":", 1)[-1]
            v = float(r["scores"][axis][key] if key else (r["scores"][axis]["other"] - r["scores"][axis]["reference"]))
            vals.append(v)
            out["by_item"].setdefault(iid, {})[axis] = round(v, 4)
        out[axis] = round(mean(vals), 4) if vals else 0.0
        out[f"{axis}_se"] = _se(vals)
    return out
