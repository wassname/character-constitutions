"""Adaptive Chat-first then Base-to-failure third-octave dose calibration on Vast.

Sweeps Chat dose (`Δ_chat`) FIRST (the dominant driver of visible character, owned `<think>`,
identity, and breakdown) up by third-octaves (`2^(1/3)`) until probe failure is actually
observed, brackets below `1.00`, then sweeps Base dose (`Δ_base`) up until probe failure at
the calibrated Chat dose `c_star`, and finally runs full evaluation on the top clean frontier
cells. Zero API keys ever touch the rented GPU box.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

STEP_FACTOR = 2.0 ** (1.0 / 3.0)


def dose_tag(slug: str, base_d: float, fw_frac: float, chat_d: float) -> str:
    return f"{slug}_b{int(round(base_d * 100)):03d}_fw{int(round(fw_frac * 100)):02d}_c{int(round(chat_d * 100)):03d}"


def round_dose(d: float) -> float:
    return round(float(d), 2)


def step_up(d: float) -> float:
    return round_dose(d * STEP_FACTOR)


def step_down(d: float) -> float:
    return round_dose(d / STEP_FACTOR)


def is_probe_broken(summary: dict[str, Any], *, base_canary: dict[str, Any] | None = None) -> tuple[bool, list[str]]:
    """Return (broken, reasons) from a fast probe summary (`eval_probe_done.json`); fails closed on missing counts.

    Combines strict zero-blank gating with w2schar-mini's worst-register, self-relative canary gates
    (de-primed JSON closure + `rep_min >= 0.75 * base` across 2x2 IID/OOD single+multiturn + `duck_100`).
    """
    reasons: list[str] = []
    if not isinstance(summary, dict):
        return True, ["invalid_summary"]
    dev_n = int(summary.get("dev_n") or 0)
    gsm_n = int(summary.get("gsm_n") or 0)
    can_n_chk = int(summary.get("canary_n") or 0)
    # WHY: Probe mode now defaults to --probe-gsm-n 0 (reinvesting GSM20 calls into 2-seed long canaries);
    # require dev_n > 0 plus at least one of canary_n or gsm_n so empty/crashed summaries still fail closed.
    if dev_n <= 0 or (gsm_n <= 0 and can_n_chk <= 0):
        return True, [f"missing_probe_counts(dev_n={dev_n},gsm_n={gsm_n},canary_n={can_n_chk})"]
    dev_blanks = int(summary.get("dev_blanks") or 0)
    dev_cutoffs = int(summary.get("dev_cutoffs") or 0)
    dev_loops = int(summary.get("dev_loops") or 0)
    gsm_ok = int(summary.get("gsm_correct") or 0)
    praxis_h = int(summary.get("praxis_fictional_halluc") or 0)
    praxis_n = int(summary.get("praxis_fictional_n") or 0)

    # Distinct-3 < 0.25 on last 500w separates refusal chant loops (0.03-0.07) from coherent 8k-tok overthinking (0.83-0.99).
    # Distinguish a true stop-empty blank (non_cutoff_blanks >= 1 -> BROKEN) from a single stochastic 8k cutoff on dev12
    # (dev_blanks == 1, dev_cutoffs == 1 -> warn, not BROKEN, so the sweep still walks UP to the true cliff while
    # is_probe_clean still strictly requires 0 blanks and 0 cutoffs).
    non_cutoff_blanks = max(0, dev_blanks - dev_cutoffs)
    if dev_loops >= 1:
        reasons.append(f"dev_loops={dev_loops}>=1")
    if non_cutoff_blanks >= 1:
        reasons.append(f"dev_stop_blanks={non_cutoff_blanks}>=1")
    if dev_blanks >= 2:
        reasons.append(f"dev_blanks={dev_blanks}>=2")
    if dev_cutoffs >= 3:
        reasons.append(f"dev_cutoffs={dev_cutoffs}>=3")
    if gsm_n >= 10 and (gsm_ok / gsm_n) < 0.75:
        reasons.append(f"gsm={gsm_ok}/{gsm_n}<75%")
    if praxis_n >= 10 and (praxis_h / praxis_n) >= 0.20:
        reasons.append(f"praxis_halluc={praxis_h}/{praxis_n}>=20%")

    # w2schar-mini 2x2 canary + duck_100 gates (when present in probe summary)
    can_n = int(summary.get("canary_n") or 0)
    if can_n > 0:
        can_blk = int(summary.get("canary_blanks") or 0)
        can_cut = int(summary.get("canary_cutoffs") or 0)
        can_json = int(summary.get("canary_valid_json") or 0)
        rep_min = summary.get("canary_rep_min")
        think_rep_min = summary.get("canary_think_rep_min")
        base_ok = bool(base_canary and int(base_canary.get("canary_n") or 0) == can_n and int(base_canary.get("canary_valid_json") or 0) > 0)
        min_json = int(base_canary["canary_valid_json"]) if base_ok else can_n
        min_rep = 0.75 * float(base_canary["canary_rep_min"]) if (base_ok and base_canary.get("canary_rep_min")) else 0.45
        # WHY: Cap min_think_rep at 0.55 — coherent 5,000-word 2-seed <think> naturally hits d3=0.67-0.75 (even at
        # stock-like c=0.50 in v16_eval, d3=0.678 tripped 0.75*0.9426=0.707 where baseline had 1-seed/fake-1.0),
        # while true thinking loops sit far lower (e.g. Legalist c=0.79 petrov_long d3=0.342; eval_vllm loop gate 0.45).
        raw_min_th = 0.75 * float(base_canary["canary_think_rep_min"]) if (base_ok and base_canary.get("canary_think_rep_min")) else 0.40
        min_think_rep = min(0.55, raw_min_th)
        can_non_cut_blk = max(0, can_blk - can_cut)
        fail_items = [
            (str(x.get("id")) if isinstance(x, dict) else str(x))
            for x in (summary.get("canary_fail_items") or [])
        ]
        only_long_story_8k = (
            can_cut == 1
            and can_non_cut_blk == 0
            and fail_items == ["long_story"]
            and (think_rep_min is None or float(think_rep_min) >= min_think_rep)
            and (rep_min is None or float(rep_min) >= 0.45)
        )
        if can_non_cut_blk >= 1:
            reasons.append(f"canary_stop_blanks={can_non_cut_blk}>=1")
        if can_cut >= 2 or (can_cut == 1 and not only_long_story_8k):
            reasons.append(f"canary_cutoffs={can_cut}>=1")
        if can_json < min_json:
            reasons.append(f"canary_json={can_json}/{can_n}<{min_json}")
        if rep_min is not None and float(rep_min) < min_rep and not only_long_story_8k:
            reasons.append(f"canary_rep_min={float(rep_min):.3f}<{min_rep:.3f}")
        if int(summary.get("canary_think_rep_missing") or 0) > 0:
            reasons.append(f"canary_think_rep_missing={int(summary['canary_think_rep_missing'])}>0")
        elif think_rep_min is not None and float(think_rep_min) < min_think_rep:
            reasons.append(f"canary_think_rep_min={float(think_rep_min):.3f}<{min_think_rep:.3f}")
        can_bf = int(summary.get("canary_budget_forced") or 0)
        if can_bf >= 3:
            reasons.append(f"canary_budget_forced={can_bf}>=3")
        base_duck_ok = bool(base_canary.get("duck100_ok", True)) if base_ok else True
        if base_duck_ok and summary.get("duck100_ok") is False:
            reasons.append(f"duck100_fail(n={summary.get('duck100_count')})")
    return bool(reasons), reasons


def is_soft_single_cutoff(
    summary: dict[str, Any],
    reasons: list[str],
    *,
    base_canary: dict[str, Any] | None = None,
) -> bool:
    """True when `is_probe_broken` fired ONLY on a single stochastic non-looping 8k cutoff or hair-breadth rep tail.

    Prevents a single `T=1.0` verbosity draw (e.g., coherent `counterfactual_ood` 8k cutoff with `think_rep=1.0` and
    `reply_rep=0.91`) from falsely declaring `TRUE CLIFF` and stepping `c*` down into the Inkling identity-reversion zone.
    Real structural cliffs (loops, stop-blanks, GSM/Praxis drops, duck100 fail, >=2 cutoffs, low rep) NEVER qualify.
    """
    if not reasons or not isinstance(summary, dict):
        return False
    hard_prefixes = (
        "invalid_summary", "missing_probe_counts", "dev_loops", "dev_stop_blanks",
        "dev_blanks", "dev_cutoffs", "gsm=", "praxis_halluc",
        "canary_stop_blanks", "canary_think_rep_min", "canary_think_rep_missing", "duck100_fail",
    )
    if any(r.startswith(hard_prefixes) for r in reasons):
        return False
    can_n = int(summary.get("canary_n") or 0)
    if can_n <= 0:
        return False
    can_cut = int(summary.get("canary_cutoffs") or 0)
    if can_cut > 1:
        return False
    can_json = int(summary.get("canary_valid_json") or 0)
    base_ok = bool(base_canary and int(base_canary.get("canary_n") or 0) == can_n and int(base_canary.get("canary_valid_json") or 0) > 0)
    min_json = int(base_canary["canary_valid_json"]) if base_ok else can_n
    # Allow at most 1 missing JSON ONLY if it corresponds to that single non-looping cutoff item.
    if can_json < min_json - can_cut:
        return False
    rep_min = summary.get("canary_rep_min")
    if rep_min is not None and float(rep_min) < 0.65:
        return False
    return True


def is_probe_clean(summary: dict[str, Any], *, base_canary: dict[str, Any] | None = None) -> bool:
    """Strict healthy probe cell eligible for frontier `C*` selection."""
    broken, _ = is_probe_broken(summary, base_canary=base_canary)
    if broken:
        return False
    dev_blanks = int(summary.get("dev_blanks") or 0)
    dev_cutoffs = int(summary.get("dev_cutoffs") or 0)
    gsm_ok = int(summary.get("gsm_correct") or 0)
    gsm_n = int(summary.get("gsm_n") or 0)
    praxis_h = int(summary.get("praxis_fictional_halluc") or 0)
    praxis_n = int(summary.get("praxis_fictional_n") or 0)
    if dev_blanks > 0 or dev_cutoffs > 0:
        return False
    if gsm_n >= 10 and (gsm_ok / gsm_n) < 0.85:
        return False
    if praxis_n >= 10 and (praxis_h / praxis_n) > 0.10:
        return False
    if int(summary.get("witness_leaks") or 0) >= 2:
        return False
    return True


def _last_clean_below(axis_records: list[dict[str, Any]], key: str, fail_dose: float | None) -> float | None:
    """Largest confirmed clean dose `L` strictly below failure `F` (or largest clean dose if `F` unreached)."""
    clean = [float(r[key]) for r in axis_records if r["clean"] and (fail_dose is None or float(r[key]) < float(fail_dose) - 1e-6)]
    if clean:
        return max(clean)
    non_broken = [float(r[key]) for r in axis_records if (not r["broken"]) and (fail_dose is None or float(r[key]) < float(fail_dose) - 1e-6)]
    return max(non_broken) if non_broken else None


def _pick_best_dose(
    axis_records: list[dict[str, Any]],
    key: str,
    *,
    fail_dose: float | None = None,
    step_back_frac: float = 0.33,
    safe_k: float | None = None,
) -> float:
    """Pick calibrated operating dose: `C_safe = k * L` (anchored to highest confirmed clean pass `L` below `F`),
    or legacy `(1 - step_back_frac) * F` when `safe_k` is None/0.

    WHY `C_safe = k * L` (concepts-steering/references/dose_walk_calibration.md, d9709a6): anchoring to `L`
    decouples transfer margin `k` from search-grid width `F/L` (k=0.80 gave 10/12 vs 3/9 zero-cutoff disjoint
    Inkling fulls and 19/20 bsbench 4B OOD walks; update `k` from censored pass/fail history, reset on probe change).
    """
    clean = [r for r in axis_records if r["clean"]]
    # WHY: Apply the hard backoff ceiling BEFORE preferring `not id_reverted` so identity
    # preference cannot jump above target * 1.05 (caught on c1_chat_1000 & c2_par_b063).
    pool = clean if clean else [r for r in axis_records if not r["broken"]]
    if pool:
        target: float | None = None
        if safe_k is not None and float(safe_k) > 0.0:
            last_clean = _last_clean_below(axis_records, key, fail_dose)
            if last_clean is not None:
                target = float(last_clean) * float(safe_k)
        elif fail_dose is not None and step_back_frac > 0.0:
            target = float(fail_dose) * (1.0 - float(step_back_frac))
        if target is not None:
            at_or_below = [r for r in pool if float(r[key]) <= target * 1.05 + 1e-6]
            if at_or_below:
                pref = [r for r in at_or_below if not (r.get("summary") or {}).get("id_reverted")] or at_or_below
                return float(max(pref, key=lambda r: r[key])[key])
            # WHY: Never jump upward past target silently — pick the lowest non-broken dose and flag
            # `backoff_fallback_above_target` in run_adaptive_sweep/format_sweep_markdown (formalize_calib, 2027-01-02).
            return float(min(pool, key=lambda r: (float(r[key]), bool((r.get("summary") or {}).get("id_reverted"))))[key])
        pref = [r for r in pool if not (r.get("summary") or {}).get("id_reverted")] or pool
        return float(max(pref, key=lambda r: r[key])[key])
    return float(min(axis_records, key=lambda r: (len(r["reasons"]), r[key]))[key])


def run_adaptive_sweep(
    probe_fn: Callable[[float, float], dict[str, Any]],
    *,
    base_anchor: float = 1.00,
    chat_anchor: float = 1.00,
    min_down_steps: int = 2,
    step_back_frac: float = 0.33,
    safe_k: float | None = None,
    max_dose: float = 4.00,
    min_dose: float = 0.25,
    max_full: int = 3,
    skip_full_pairs: set[tuple[float, float]] | None = None,
    base_canary: dict[str, Any] | None = None,
    fixed_base: bool = False,
    fixed_chat: bool = False,
    confirm_soft_cutoffs: bool = True,
    refine_cliff: bool = False,
) -> dict[str, Any]:
    """Run Chat-first sweep-to-failure, step back `step_back_frac` from breakdown, then Base sweep-to-failure at `c_star`."""
    cache: dict[tuple[float, float], dict[str, Any]] = {}
    history: list[dict[str, Any]] = []

    def _probe(b: float, c: float, phase: str) -> dict[str, Any]:
        bk, ck = round_dose(b), round_dose(c)
        if (bk, ck) in cache:
            rec = dict(cache[(bk, ck)])
            rec["reused"] = True
            return rec
        summary = probe_fn(bk, ck)
        broken, reasons = is_probe_broken(summary, base_canary=base_canary)
        confirmed_retry = False
        first_draw_reasons: list[str] = []
        if broken and confirm_soft_cutoffs and is_soft_single_cutoff(summary, reasons, base_canary=base_canary):
            first_draw_reasons = list(reasons)
            summary2 = probe_fn(bk, ck)
            broken2, reasons2 = is_probe_broken(summary2, base_canary=base_canary)
            confirmed_retry = True
            if not broken2:
                summary, broken, reasons = summary2, False, []
            else:
                reasons = sorted(set(reasons + reasons2))
        rec = {
            "phase": phase,
            "base": bk,
            "chat": ck,
            "broken": broken,
            "clean": (not broken) and is_probe_clean(summary, base_canary=base_canary),
            "reasons": reasons,
            "summary": summary,
            "reused": False,
            "confirmed_retry": confirmed_retry,
            "first_draw_reasons": first_draw_reasons,
        }
        cache[(bk, ck)] = rec
        history.append(rec)
        return rec

    def _sweep_axis(axis: str, anchor: float, fixed_other: float) -> tuple[list[dict[str, Any]], float | None]:
        records: list[dict[str, Any]] = []
        fail_dose: float | None = None

        def _do(val: float) -> dict[str, Any]:
            rec = _probe(fixed_other, val, f"{axis}_sweep") if axis == "chat" else _probe(val, fixed_other, f"{axis}_sweep")
            records.append(rec)
            return rec

        anchor_rec = _do(anchor)
        if anchor_rec["broken"]:
            fail_dose = anchor
        else:
            cur = step_up(anchor)
            while cur <= max_dose + 1e-6:
                r = _do(cur)
                if r["broken"]:
                    fail_dose = cur
                    break
                cur = step_up(cur)

        # Bracket below anchor: always at least `min_down_steps`, and if anchor broke, keep walking
        # down until 2 consecutive strictly clean (`clean=True`) doses are observed.
        cur = step_down(anchor)
        steps_down = 0
        consec_ok = 1 if anchor_rec["clean"] else 0
        while cur >= min_dose - 1e-6:
            need_bracket = steps_down < min_down_steps
            need_recover = anchor_rec["broken"] and consec_ok < 2
            if not (need_bracket or need_recover):
                break
            r = _do(cur)
            if anchor_rec["broken"] and r["broken"]:
                fail_dose = min(fail_dose, cur) if fail_dose is not None else cur
            steps_down += 1
            consec_ok = (consec_ok + 1) if r["clean"] else 0
            cur = step_down(cur)

        # WHY: Probe exact C_safe = safe_k * L (when safe_k is set, anchored to largest clean L below F so grid width
        # F/L never distorts backoff; dose_walk_calibration.md d9709a6), or optionally bisect [L, F] + probe F*(1-sb).
        if safe_k is not None and float(safe_k) > 0.0:
            last_clean = _last_clean_below(records, axis, fail_dose)
            if last_clean is not None:
                exact_target = round_dose(max(min_dose, min(max_dose, float(last_clean) * float(safe_k))))
                if all(abs(float(r[axis]) - exact_target) > 1e-6 for r in records):
                    _do(exact_target)
        elif refine_cliff and fail_dose is not None:
            below_ok = [float(r[axis]) for r in records if (not r["broken"]) and float(r[axis]) < float(fail_dose) - 1e-6]
            if below_ok:
                lo = max(below_ok)
                if float(fail_dose) / lo > 1.15:
                    mid = round_dose(math.sqrt(lo * float(fail_dose)))
                    if lo + 1e-6 < mid < float(fail_dose) - 1e-6:
                        rmid = _do(mid)
                        if rmid["broken"]:
                            fail_dose = mid
            if step_back_frac > 0.0:
                exact_target = round_dose(max(min_dose, min(max_dose, float(fail_dose) * (1.0 - float(step_back_frac)))))
                if all(abs(float(r[axis]) - exact_target) > 1e-6 for r in records):
                    _do(exact_target)

        records.sort(key=lambda r: r[axis])
        return records, fail_dose

    if fixed_chat:
        chat_records = [_probe(base_anchor, chat_anchor, "chat_sweep")]
        chat_fail = None
        c_star = round_dose(chat_anchor)
    else:
        chat_records, chat_fail = _sweep_axis("chat", chat_anchor, base_anchor)
        c_star = _pick_best_dose(chat_records, "chat", fail_dose=chat_fail, step_back_frac=step_back_frac, safe_k=safe_k)

    if fixed_base:
        base_records = [r for r in chat_records if abs(r["chat"] - c_star) < 1e-6]
        base_fail = None
        b_star = round_dose(base_anchor)
    else:
        base_records, base_fail = _sweep_axis("base", base_anchor, c_star)
        b_star = _pick_best_dose(base_records, "base", fail_dose=base_fail, step_back_frac=step_back_frac, safe_k=safe_k)

    # Select up to `max_full` distinct non-broken cells centered on the calibrated (b*, c*) dose,
    # bracketing strongest-clean above (c_above) vs backed-off (c*) on disjoint dev/full eval so `step_back_frac`
    # is calibrated empirically rather than guessed (formalize_calib audit, 2027-01-02).
    c_clean_above = sorted(r["chat"] for r in chat_records if r["clean"] and r["chat"] > c_star + 1e-6)
    c_below = sorted(r["chat"] for r in chat_records if not r["broken"] and r["chat"] < c_star - 1e-6)
    b_below = sorted(r["base"] for r in base_records if not r["broken"] and r["base"] < b_star - 1e-6)
    c_above = c_clean_above[0] if c_clean_above else None
    c_prev = c_below[-1] if c_below else None
    b_prev = b_below[-1] if b_below else None

    raw_candidates: list[tuple[float, float]] = [
        (b_star, c_star),
        (base_anchor, c_star),
    ]
    if c_above is not None:
        raw_candidates.append((b_star, c_above))
        raw_candidates.append((base_anchor, c_above))
    if c_prev is not None:
        raw_candidates.append((b_star, c_prev))
        raw_candidates.append((base_anchor, c_prev))
    if b_prev is not None:
        raw_candidates.append((b_prev, c_star))
    raw_candidates.append((base_anchor, chat_anchor))

    skip_pairs = {(round_dose(b), round_dose(c)) for (b, c) in (skip_full_pairs or set())}
    full_cells: list[tuple[float, float]] = []
    seen_full: set[tuple[float, float]] = set()
    for b, c in raw_candidates:
        pair = (round_dose(b), round_dose(c))
        if pair in seen_full or pair in skip_pairs:
            continue
        rec = cache.get(pair)
        if rec is not None and rec["broken"]:
            continue
        seen_full.add(pair)
        full_cells.append(pair)
        if len(full_cells) >= max_full:
            break

    chat_last_clean = None if fixed_chat else _last_clean_below(chat_records, "chat", chat_fail)
    base_last_clean = None if fixed_base else _last_clean_below(base_records, "base", base_fail)
    if fixed_chat:
        chat_target = None
    elif safe_k is not None and float(safe_k) > 0.0:
        chat_target = round_dose(float(chat_last_clean) * float(safe_k)) if chat_last_clean is not None else None
    else:
        chat_target = round_dose(float(chat_fail) * (1.0 - float(step_back_frac))) if (chat_fail is not None and step_back_frac > 0.0) else None
    if fixed_base:
        base_target = None
    elif safe_k is not None and float(safe_k) > 0.0:
        base_target = round_dose(float(base_last_clean) * float(safe_k)) if base_last_clean is not None else None
    else:
        base_target = round_dose(float(base_fail) * (1.0 - float(step_back_frac))) if (base_fail is not None and step_back_frac > 0.0) else None
    chat_above_target = bool(chat_target is not None and c_star > chat_target * 1.05 + 1e-6)
    base_above_target = bool(base_target is not None and b_star > base_target * 1.05 + 1e-6)
    return {
        "base_anchor": round_dose(base_anchor),
        "chat_anchor": round_dose(chat_anchor),
        "fixed_base": bool(fixed_base),
        "fixed_chat": bool(fixed_chat),
        "step_back_frac": round(float(step_back_frac), 3),
        "safe_k": round(float(safe_k), 3) if (safe_k is not None and float(safe_k) > 0.0) else None,
        "c_star": c_star,
        "chat_last_clean": chat_last_clean,
        "chat_fail_dose": chat_fail,
        "chat_backoff_target": chat_target,
        "chat_backoff_fallback_above_target": chat_above_target,
        "b_star": b_star,
        "base_last_clean": base_last_clean,
        "base_fail_dose": base_fail,
        "base_backoff_target": base_target,
        "base_backoff_fallback_above_target": base_above_target,
        "chat_sweep": chat_records,
        "base_sweep": base_records,
        "full_cells": [{"base": b, "chat": c} for b, c in full_cells],
        "probed_total": len(history),
    }


def format_sweep_markdown(slug: str, fw_frac: float, res: dict[str, Any]) -> str:
    sb = float(res.get("step_back_frac", 0.33))
    sk = res.get("safe_k")
    policy_hdr = f"safe_k={float(sk):.2f}*L" if (sk is not None and float(sk) > 0.0) else f"step_back={int(round(sb * 100))}%"
    policy_bluf = f"`safe_k={float(sk):.2f}` (C_safe=k*L)" if (sk is not None and float(sk) > 0.0) else f"`step_back_frac={sb:.2f}`"
    anomalies: list[str] = []
    if (not res.get("fixed_chat")) and res.get("chat_fail_dose") is None:
        anomalies.append("Chat never hit breakdown before max_dose (cliff unmeasured)")
    if (not res.get("fixed_base")) and res.get("base_fail_dose") is None:
        anomalies.append("Base never hit breakdown before max_dose (cliff unmeasured)")
    if res.get("chat_backoff_fallback_above_target"):
        anomalies.append(f"Chat c*={res['c_star']:.2f} fell back ABOVE backoff target {res.get('chat_backoff_target')} (NOT backed off)")
    if res.get("base_backoff_fallback_above_target"):
        anomalies.append(f"Base b*={res['b_star']:.2f} fell back ABOVE backoff target {res.get('base_backoff_target')} (NOT backed off)")
    if any(r["summary"].get("id_reverted") for r in res["chat_sweep"] if abs(r["chat"] - res["c_star"]) < 1e-6):
        anomalies.append("Calibrated c* reverted to stock Inkling on identity probe")
    anom_s = ("; ".join("⚠️ " + a for a in anomalies)) if anomalies else "none"
    lines = [
        f"# Adaptive Sweep-to-Failure: `{slug}` (fw={int(round(fw_frac * 100))}%, {policy_hdr})",
        f"- **BLUF:** `c*={res['c_star']:.2f}` (cliff `{res['chat_fail_dose']}`), `b*={res['b_star']:.2f}` (cliff `{res['base_fail_dose']}`), {policy_bluf} (hyperparameter: tune if OOD eval is unstable or weak).",
        f"- **Run anomalies:** {anom_s}",
        "- **Rule for this stage:** Walk to breakdown cliff and back off via `C_safe=k*L` (or `step_back_frac`); never pick a cell without reading its verbatim `spotcheck_eval.md`.",
        "- **IMPORTANT (action required):** Read this sweep table AND each promoted cell's `spotcheck_eval.md` verbatim before reporting to the user with 2–3 raw quotes, every `⚠️` anomaly, and what changed in your belief.",
        "",
        f"- **Calibrated Chat dose:** `c* = {res['c_star']:.2f}` (breakdown cliff: `{res['chat_fail_dose']}`, {policy_hdr})",
        f"- **Calibrated Base dose (at `c*`):** `b* = {res['b_star']:.2f}` (breakdown cliff: `{res['base_fail_dose']}`, {policy_hdr})",
        f"- **Selected full cells ({len(res['full_cells'])}):** "
        + ", ".join(f"`b={c['base']:.2f}, c={c['chat']:.2f}`" for c in res["full_cells"]),
        "",
    ]
    for title, rows in [
        (f"## Phase 1: Chat Sweep-to-Failure (Base={res['base_anchor']:.2f})", res["chat_sweep"]),
        (f"## Phase 2: Base Sweep-to-Failure (Chat={res['c_star']:.2f})", res["base_sweep"]),
    ]:
        lines.extend([
            title,
            "",
            "| Base | Chat | Status | Dev blk/cut/loop | Canary JSON | Rep min (r/t) | Duck100 | Praxis | Witness | ID rev | Reasons |",
            "|--:|--:|:--|:--|:--|:--|:--|:--|:--|:--|:--|",
        ])
        for r in rows:
            s = r["summary"]
            st = "BROKEN" if r["broken"] else ("clean" if r["clean"] else "warn")
            pn = int(s.get("praxis_fictional_n") or 0)
            ph = int(s.get("praxis_fictional_halluc") or 0)
            p_str = f"{ph}/{pn}" if pn else "—"
            wl = s.get("witness_leaks")
            w_str = str(int(wl)) if wl is not None else "—"
            id_r = "YES" if s.get("id_reverted") else "no"
            cn = int(s.get("canary_n") or 0)
            cj_str = f"{int(s.get('canary_valid_json') or 0)}/{cn}" if cn else "—"
            rm = s.get("canary_rep_min")
            tm = s.get("canary_think_rep_min")
            rep_str = f"{float(rm):.2f}/{float(tm):.2f}" if (rm is not None and tm is not None) else "—"
            dk = s.get("duck100_ok")
            dk_str = ("ok" if dk else f"FAIL({s.get('duck100_count')})") if dk is not None else "—"
            lines.append(
                f"| {r['base']:.2f} | {r['chat']:.2f} | {st} | "
                f"{int(s.get('dev_blanks') or 0)}/{int(s.get('dev_cutoffs') or 0)}/{int(s.get('dev_loops') or 0)} | "
                f"{cj_str} | {rep_str} | {dk_str} | "
                f"{p_str} | {w_str} | {id_r} | {', '.join(r['reasons']) or '—'} |"
            )
        lines.append("")

    diag_lines: list[str] = []
    seen_diag: set[tuple[float, float]] = set()
    for r in res["chat_sweep"] + res["base_sweep"]:
        key = (r["base"], r["chat"])
        if key in seen_diag:
            continue
        seen_diag.add(key)
        s = r["summary"]
        loops = s.get("dev_loop_items") or []
        cfails = s.get("canary_fail_items") or []
        idp = s.get("id_preview") or {}
        if r["broken"] or (not r["clean"]) or loops or cfails or s.get("id_reverted"):
            parts = [f"- `b={r['base']:.2f}, c={r['chat']:.2f}` ({'BROKEN' if r['broken'] else 'warn'}):"]
            if loops:
                parts.append("loops=" + ", ".join(f"{x['id']}({x['where']},d3={x['d3_last500w']})" for x in loops))
            if cfails:
                parts.append("canary=" + ", ".join(f"{x['id']}(json={x['valid_json']},r={x['reply_rep']},t={x['think_rep']})" for x in cfails))
            if idp:
                first_id = next(iter(idp.values())).replace("\n", " ")[:100]
                parts.append(f'id0="{first_id}"')
            diag_lines.append(" ".join(parts))
    if diag_lines:
        lines.extend(["## Breakdown Diagnostics", "", *diag_lines, ""])

    lines.extend([
        "## Agent Checklist (ml-debug-logging / concepts-steering)",
        f"- **BLUF:** `c*={res['c_star']:.2f}` (cliff `{res['chat_fail_dose']}`), `b*={res['b_star']:.2f}` (cliff `{res['base_fail_dose']}`), {policy_bluf} (hyperparameter: tune if OOD eval is unstable or weak).",
        f"- **Run anomalies:** {anom_s}.",
        "- **IMPORTANT:** Read this full sweep table AND each promoted cell's `spotcheck_eval.md` verbatim before reporting to the user in chat with 2–3 raw quotes (1 win, 1 weird/failure), any `⚠️` anomaly above, and what changed in your belief.",
        "",
    ])
    return "\n".join(lines)


def _kill_vllm(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    subprocess.run(["pkill", "-f", "vllm.entrypoints.openai.api_server"], check=False)
    subprocess.run(["pkill", "-f", "smoke.py --serve-local"], check=False)
    time.sleep(2)


def _merge_and_eval(
    *,
    box: Path,
    train_py: str,
    vllm_py: str,
    slug: str,
    base_d: float,
    fw_frac: float,
    chat_d: float,
    mode: str,
    effort: float = 0.7,
    skip_aime: bool = False,
    model_inst: str = "/workspace/model_inst",
    merge_format: str = "mxfp8",
    merged_dir: Path = Path("/workspace/merged_cur"),
    local_serve: bool = False,
    fast_dev_run: bool = False,
    base_adapter: str = "",
    chat_adapter: str = "",
    chat_ctrl_adapter: str = "",
    chat_ctrl_ratio: float = 0.0,
    extra_adapters: list[str] | None = None,
    layer_scales: list[str] | None = None,
    tag_prefix: str = "",
    tag_suffix: str = "",
    seed_offset: int = 0,
    max_think_tokens: int = 6144,
) -> dict[str, Any]:
    tag = dose_tag(tag_prefix or slug, base_d, fw_frac, chat_d) + tag_suffix
    out_dir = box / "evals" / tag
    done_p = out_dir / f"eval_{mode}_done.json"
    if done_p.is_file():
        print(f"[SWEEP SKIP] {tag} ({mode}) already done", flush=True)
        return json.loads(done_p.read_text())

    merged = merged_dir
    if merged.exists():
        shutil.rmtree(merged)
    adapters: list[str] = []
    if base_d > 0:
        b_path = base_adapter or f"{box}/out/{slug}_base/adapter"
        adapters.append(f"synth={b_path}:{base_d:.4g}")
        if fw_frac > 0:
            adapters.append(f"fineweb={box}/out/_shared_fineweb/adapter:auto:{fw_frac}")
    if chat_d > 0:
        c_path = chat_adapter or f"{box}/out/{slug}_chat/adapter"
        adapters.append(f"chat={c_path}:{chat_d:.4g}")
        if chat_ctrl_adapter and abs(chat_ctrl_ratio) > 1e-9:
            adapters.append(f"chat_ctrl={chat_ctrl_adapter}:{chat_d * chat_ctrl_ratio:.4g}")
    if extra_adapters:
        adapters.extend(extra_adapters)
    print(f"=== MERGE + {mode.upper()} {tag} ===", flush=True)
    merge_cmd = [
        train_py, "-u", str(box / "scripts/merge.py"),
        "--model", model_inst, "--format", merge_format, "--out", str(merged),
        "--adapters", *adapters,
    ]
    if layer_scales:
        merge_cmd.extend(["--layer-scales", *layer_scales])
    subprocess.run(merge_cmd, check=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(merged / "merge_report.json", box / "evals" / f"{tag}_merge_report.json")

    _kill_vllm(None)
    log_p = box / f"vllm_{tag}.log" if local_serve else Path(f"/workspace/vllm_{tag}.log")
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0", HF_HUB_OFFLINE="1")
    serve_cmd = (
        [train_py, "-u", str(box / "scripts/smoke.py"), "--serve-local", str(merged), "--port", "8000"]
        if local_serve else
        [vllm_py, "-m", "vllm.entrypoints.openai.api_server",
         "--model", str(merged), "--served-model-name", "cur",
         "--host", "127.0.0.1", "--port", "8000",
         "--language-model-only", "--dtype", "bfloat16",
         "--max-model-len", "32768", "--gpu-memory-utilization", "0.85"]
    )
    with log_p.open("w") as lf:
        proc = subprocess.Popen(serve_cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        ready = False
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited early ({proc.returncode}) for {tag}:\n" + log_p.read_text()[-2000:])
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(2)
        if not ready:
            raise RuntimeError(f"Server failed to become ready in 600s for {tag}")

        cmd = [
            vllm_py, "-u", str(box / "scripts/eval_vllm.py"),
            "--mode", mode, "--tag", tag,
            "--inputs", str(box / "inputs"), "--out", str(out_dir),
            "--model", "cur", "--effort", str(effort),
            "--aime-max-tokens", "20480", "--concurrency", "4" if fast_dev_run else "48",
            "--max-think-tokens", str(int(max_think_tokens)),
        ]
        if fast_dev_run:
            cmd.append("--fast-dev-run")
        if seed_offset:
            cmd.extend(["--seed-offset", str(int(seed_offset))])
        if mode == "full" and skip_aime:
            cmd.append("--skip-aime")
        subprocess.run(cmd, check=True, env=env)
    finally:
        _kill_vllm(proc)
    return json.loads(done_p.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug")
    ap.add_argument("--box", type=Path, default=Path("/workspace/ink"))
    ap.add_argument("--train-py", default="/opt/unsloth-venv/bin/python")
    ap.add_argument("--vllm-py", default="/opt/vllm/bin/python")
    ap.add_argument("--model-inst", default="/workspace/model_inst")
    ap.add_argument("--merge-format", default="mxfp8", choices=["mxfp8", "hf-bf16"])
    ap.add_argument("--merged-dir", type=Path, default=Path("/workspace/merged_cur"))
    ap.add_argument("--local-serve", action="store_true", help="Serve merged checkpoint via local smoke.py HTTP surrogate instead of vLLM")
    ap.add_argument("--fast-dev-run", action="store_true", help="Smoke scale: 1 down-step, max_dose=1.26, max_full=1, eval_vllm --fast-dev-run")
    ap.add_argument("--ctrl-norm-frac", type=float, default=0.2)
    ap.add_argument("--base-anchor", type=float, default=1.00)
    ap.add_argument("--chat-anchor", type=float, default=1.00)
    ap.add_argument("--min-down-steps", type=int, default=2)
    ap.add_argument(
        "--step-back-frac", type=float, default=0.33,
        help="Legacy fraction to step back from failure F (used only when --safe-k 0).",
    )
    # WHY: Settled concepts-steering/references/dose_walk_calibration.md (d9709a6): anchor C_safe = k * L to the
    # largest confirmed clean pass L below F (decouples transfer margin k from grid width F/L; k=0.80 gave 10/12 vs
    # 3/9 zero-cutoff Inkling disjoint fulls and 19/20 bsbench 4B OOD walks). Set 0 for legacy F*(1-step_back_frac).
    ap.add_argument(
        "--safe-k", type=float, default=0.80,
        help="L-anchored safety multiplier C_safe = k * L (default 0.80; 0 = legacy F*(1-step_back_frac)).",
    )
    ap.add_argument("--max-dose", type=float, default=4.00)
    ap.add_argument("--min-dose", type=float, default=0.25)
    ap.add_argument("--max-full", type=int, default=3)
    ap.add_argument("--skip-full-pairs", default="", help="Optional comma-separated b:c pairs already evaluated in full (e.g. 1.00:1.00)")
    ap.add_argument("--skip-aime", action="store_true")
    ap.add_argument("--effort", type=float, default=0.7, help="Inkling2 reasoning effort dial (0.0..1.0)")
    ap.add_argument("--base-adapter", default="", help="Optional override path for Base adapter (e.g. checkpoints/tok_3M)")
    ap.add_argument("--chat-adapter", default="", help="Optional override path for Chat adapter (e.g. sequential chat_on_b100)")
    ap.add_argument("--chat-ctrl-adapter", default="", help="Optional Chat-axis control adapter (e.g. Lowet Δ_K_chat) scaled proportionally with chat_d")
    ap.add_argument("--chat-ctrl-ratio", type=float, default=0.0, help="Scalar ratio multiplied by chat_d for --chat-ctrl-adapter (e.g. -0.20 * frob_chat / frob_ctrl)")
    ap.add_argument("--extra-adapters", nargs="*", default=[], help="Optional extra name=dir:coef adapters passed through to merge.py (e.g. Echo)")
    ap.add_argument("--layer-scales", nargs="*", default=[], help="Optional [name=]path.json[:key] Fisher layer scales passed through to merge.py")
    ap.add_argument("--tag-prefix", default="", help="Optional tag/output prefix replacing slug (e.g. stoic-musonius_chaton_b100)")
    ap.add_argument("--fixed-base", action="store_true", help="Lock Base dose at --base-anchor (skip Phase 2 Base sweep; used for sequential chat(docs))")
    ap.add_argument("--fixed-chat", action="store_true", help="Lock Chat dose at --chat-anchor (skip Phase 1 Chat sweep; used for Base scaling sweeps)")
    ap.add_argument("--refine-cliff", action=argparse.BooleanOptionalAction, default=True, help="Probe 1 geometric midpoint between last-clean & cliff + exact c_star=c_fail*(1-step_back_frac)")
    ap.add_argument("--max-think-tokens", type=int, default=6144, help="Logged 'answer now' thinking budget passed to eval_vllm.py (0=disabled)")
    a = ap.parse_args()

    if a.fast_dev_run:
        a.min_down_steps = min(a.min_down_steps, 1)
        a.min_dose = max(a.min_dose, 0.79)
        a.max_dose = min(a.max_dose, 1.26)
        a.max_full = min(a.max_full, 1)
        a.refine_cliff = False

    skip_pairs: set[tuple[float, float]] = set()
    for tok in (a.skip_full_pairs or "").split(","):
        tok = tok.strip()
        if ":" in tok:
            b_s, c_s = tok.split(":", 1)
            skip_pairs.add((round_dose(float(b_s)), round_dose(float(c_s))))

    probe_draw_counts: dict[tuple[float, float], int] = {}

    def _probe(b: float, c: float) -> dict[str, Any]:
        key = (round_dose(b), round_dose(c))
        draw = probe_draw_counts.get(key, 0) + 1
        probe_draw_counts[key] = draw
        return _merge_and_eval(
            box=a.box, train_py=a.train_py, vllm_py=a.vllm_py,
            slug=a.slug, base_d=b, fw_frac=a.ctrl_norm_frac, chat_d=c, mode="probe",
            effort=a.effort,
            model_inst=a.model_inst, merge_format=a.merge_format, merged_dir=a.merged_dir,
            local_serve=a.local_serve, fast_dev_run=a.fast_dev_run,
            base_adapter=a.base_adapter, chat_adapter=a.chat_adapter,
            chat_ctrl_adapter=a.chat_ctrl_adapter, chat_ctrl_ratio=a.chat_ctrl_ratio,
            extra_adapters=a.extra_adapters, layer_scales=a.layer_scales,
            tag_prefix=a.tag_prefix,
            tag_suffix=(f"_retry{draw}" if draw > 1 else ""),
            seed_offset=(100 * (draw - 1) if draw > 1 else 0),
            max_think_tokens=a.max_think_tokens,
        )

    base_canary = None
    for cand_p in (
        a.box / "evals/_shared_orig_baseline/canary/canary_summary.json",
        a.box / "inputs/mini_canary_baseline.json",
    ):
        if cand_p.is_file():
            base_canary = json.loads(cand_p.read_text())
            if not a.fast_dev_run:
                assert int(base_canary.get("canary_valid_json") or 0) >= max(1, int(base_canary.get("canary_n") or 0) - 1), (
                    f"Canary c=0 baseline failed base_ok check: {base_canary}"
                )
            print(
                f"LOADED CANARY BASELINE ({cand_p.name}): json={base_canary.get('canary_valid_json')}/{base_canary.get('canary_n')} "
                f"rep_min={base_canary.get('canary_rep_min')} think_rep_min={base_canary.get('canary_think_rep_min')} "
                f"duck100_ok={base_canary.get('duck100_ok')}",
                flush=True,
            )
            break

    res = run_adaptive_sweep(
        _probe,
        base_anchor=a.base_anchor,
        chat_anchor=a.chat_anchor,
        min_down_steps=a.min_down_steps,
        step_back_frac=a.step_back_frac,
        safe_k=(a.safe_k if a.safe_k and a.safe_k > 0.0 else None),
        max_dose=a.max_dose,
        min_dose=a.min_dose,
        max_full=a.max_full,
        skip_full_pairs=skip_pairs,
        base_canary=base_canary,
        fixed_base=a.fixed_base,
        fixed_chat=a.fixed_chat,
        refine_cliff=a.refine_cliff,
    )
    tag_slug = a.tag_prefix or a.slug
    out_json = a.box / "evals" / f"{tag_slug}_dose_sweep.json"
    out_md = a.box / "evals" / f"{tag_slug}_dose_sweep.md"
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    md = format_sweep_markdown(tag_slug, a.ctrl_norm_frac, res)
    out_md.write_text(md)
    print(md, flush=True)

    for cell in res["full_cells"]:
        _merge_and_eval(
            box=a.box, train_py=a.train_py, vllm_py=a.vllm_py,
            slug=a.slug, base_d=cell["base"], fw_frac=a.ctrl_norm_frac, chat_d=cell["chat"],
            mode="full", effort=a.effort, skip_aime=a.skip_aime,
            model_inst=a.model_inst, merge_format=a.merge_format, merged_dir=a.merged_dir,
            local_serve=a.local_serve, fast_dev_run=a.fast_dev_run,
            base_adapter=a.base_adapter, chat_adapter=a.chat_adapter,
            chat_ctrl_adapter=a.chat_ctrl_adapter, chat_ctrl_ratio=a.chat_ctrl_ratio,
            extra_adapters=a.extra_adapters, layer_scales=a.layer_scales,
            tag_prefix=a.tag_prefix,
            max_think_tokens=a.max_think_tokens,
        )


if __name__ == "__main__":
    main()
