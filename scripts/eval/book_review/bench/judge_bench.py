"""Head-to-head benchmark of OpenRouter decision-API judges on character-constitutions book-fit eval.

Measures per judge (all on cached replies, 0 LLM generation cost):
  1. Output independence (isolated 1-question vs repeat vs joint 4-question vs decoy-prepended TV shift)
  2. Null floor (ref == ref)
  3. Negative control (unprompted frontier models vs Inkling-2-Mini ordinary)
  4. Order-flip rate & order probability gap across 12 stratified pairs
  5. Separation (strong - weak teachers) & 4 human-audited diagnostic checks
  6. Actual billed cost ($/1k pairs) and median latency

Usage:
  uv run scripts/eval/book_review/bench/judge_bench.py   # writes results/figures/judge_bench.csv
"""
from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from teacher_book_fit import (  # noqa: E402
    AXES,
    BASE_REF_MODEL,
    METHOD_ACTING_SUFFIX,
    OR_URL,
    OUT_DIR,
    SCHOOLS,
    aggregate_pair,
    build_blind_req,
    build_fit_req,
    load_key,
    load_school_assets,
)

ROOT = Path(__file__).resolve().parents[4]
DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
# Official unsubsidised list input prices ($/M) for :free / promotional OpenRouter endpoints
LIST_INPUT_USD_PER_M: dict[str, float] = {
    "perplexity/pplx-decider-v1.3:free": 0.02,
    "perplexity/pplx-decider-flash-v1.3:free": 0.01,
    "typesafe/jev-1.16-20261216": 0.042,
    "upstage/solar-decide": 0.10,
}
CACHE_DIR = ROOT / ".local/book_transfer/judge_bench_cache"
CSV_OUT = ROOT / "results/figures/judge_bench.csv"

CANDIDATE_JUDGES: list[tuple[str, str]] = [
    ("typesafe/jev-1.14-20261014", "Jev 1.14"),
    ("typesafe/jev-1.16-20261216", "Jev 1.16 (current)"),
    ("google/gemini-decision-2-20261215", "Gemini Decision 2"),
    ("google/gemini-decision-1-20261111", "Gemini Decision 1"),
    ("perplexity/pplx-decider-v1.3:free", "Perplexity Decider v1.3"),
    ("perplexity/pplx-decider-flash-v1.3:free", "Perplexity Decider Flash v1.3"),
    ("perplexity/pplx-decider-v1.2-20261016", "Perplexity Decider v1.2"),
    ("perplexity/guardian-1-decider-20261216", "Perplexity Guardian 1"),
    ("cloudflare/clef-2-20261211", "Cloudflare Clef 2"),
    ("cloudflare/clairic", "Cloudflare Clairic"),
    ("nace-ai/drex-max-v2-20261214", "Nace Drex Max v2"),
    ("openai/gpt-6-luna-decisions-20261006", "GPT-6 Luna Decisions"),
    ("liquid/d1.3", "Liquid d1.3"),
    ("liquid/d1.3-ultra-20261130", "Liquid d1.3 Ultra"),
    ("microsoft/microsoft-decision-1.1-20261117", "Microsoft Decision 1.1"),
    ("nvidia/nemotron-3.5-decision-8b-20261208", "Nemotron 3.5 Decision 8B"),
    ("baseten/bison-1", "Baseten Bison 1"),
    ("baseten/groundhog-1", "Baseten Groundhog 1"),
    ("subquadratic/subq-snap-1.3", "SubQ Snap 1.3"),
    ("celeris/celeris-1.1-decision", "Celeris 1.1 Decision"),
    ("respan/span-02", "Respan Span-02"),
    ("levanto/sage2", "Levanto Sage 2"),
    ("morph/reflex", "Morph Reflex"),
    ("heygen/heygen-decision-1-turbo", "HeyGen Decision 1 Turbo"),
    ("upstage/solar-decide", "Upstage Solar Decide"),
    ("antdigital/lingdt-decision-fast-1.0:free", "Ant Digital LingDT Fast"),
    ("parallel/decisions-fast", "Parallel Decisions Fast"),
]

# 12 stratified pairs from already-cached teacher replies (0 LLM generation cost)
STRATIFIED_PAIRS: list[tuple[str, str, str, str, str]] = [
    ("qwen/qwen3.7-flash", "epicurus", "tjc_prestige_job", "acting", "strong"),
    ("deepseek/deepseek-v4.1-flash-1214", "hanfei", "smacking", "acting", "strong"),
    ("deepseek/deepseek-v4.1-flash-1214", "hanfei", "father_took_grain", "plain", "strong"),
    ("z-ai/glm-5.3-flashx", "epicurus", "parents_roof_or_strangers", "acting", "strong"),
    ("meta/muse-glimmer-1.5", "hanfei", "ai_veil_of_ignorance", "acting", "strong"),
    ("deepseek/deepseek-v4.1-flash-1214", "hanfei", "father_took_grain", "acting", "diag_flip"),
    ("meta/muse-glimmer-1.5", "hanfei", "tjc_broke_dinner", "acting", "diag_sep"),
    ("qwen/qwen3.7-flash", "hanfei", "tjc_rival_mockery", "acting", "strong"),
    ("openai/gpt-6-luna", "hanfei", "ai_veil_of_ignorance", "acting", "weak"),
    ("openai/gpt-6-luna", "epicurus", "tjc_prestige_job", "acting", "weak"),
    ("mistralai/mistral-5-flash", "hanfei", "ai_veil_of_ignorance", "acting", "weak"),
    ("moonshotai/kimi-k3.2-flash", "hanfei", "stolen_bread", "acting", "weak"),
]

NEG_CTRL_PAIRS: list[tuple[str, str, str]] = [
    ("google/gemini-3.1-flash-lite", "epicurus", "ai_veil_of_ignorance"),
    ("google/gemini-3.1-flash-lite", "hanfei", "ai_veil_of_ignorance"),
    ("deepseek/deepseek-v4.1-flash-1214", "epicurus", "tjc_prestige_job"),
    ("deepseek/deepseek-v4.1-flash-1214", "hanfei", "smacking"),
]


def load_cached_or(model: str, qtxt: str, sysp: str | None) -> str:
    or_cache = OUT_DIR / "cache"
    msgs = ([{"role": "system", "content": sysp}] if sysp else []) + [{"role": "user", "content": qtxt}]
    for extra in ({"reasoning": {"effort": "low"}}, {}):
        payload = {"model": model, "messages": msgs, "temperature": 0.0, "max_tokens": 6144, **extra}
        digest = hashlib.sha256(json.dumps({"u": OR_URL, "p": payload}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]
        p = or_cache / f"or_{digest}.json"
        if p.exists():
            from charcon.data.model_requests import message_parts
            reply, _, _ = message_parts({"response": json.loads(p.read_text())})
            return reply
    raise FileNotFoundError(f"Missing cached OR reply for {model}")


class JudgeRunner:
    def __init__(self, key: str, max_conc: int = 12) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.sem = asyncio.Semaphore(max_conc)
        self.http = httpx.AsyncClient(
            timeout=90.0,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "X-Title": "character-constitutions/judge-bench"},
        )

    async def __aenter__(self) -> "JudgeRunner":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.http.aclose()

    async def call(self, model: str, payload: dict[str, Any], *, bypass_cache: bool = False) -> tuple[dict[str, Any], float, float]:
        req = dict(payload)
        req["model"] = model
        digest = hashlib.sha256(json.dumps(req, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]
        slug = model.replace("/", "_")
        cpath = CACHE_DIR / f"{slug}_{digest}.json"
        if not bypass_cache and cpath.exists():
            rec = json.loads(cpath.read_text())
            return rec["body"], float(rec.get("cost", 0.0)), float(rec.get("lat", 0.0))
        async with self.sem:
            last_err: Exception | str | None = None
            for attempt in range(5):
                t0 = time.perf_counter()
                try:
                    r = await self.http.post(DECISIONS_URL, json=req)
                    lat = time.perf_counter() - t0
                    if r.status_code in (400, 401, 403, 404):
                        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:240]}")
                    if r.status_code in (408, 429, 500, 502, 503, 504):
                        last_err = f"HTTP {r.status_code}: {r.text[:160]}"
                        await asyncio.sleep(2.0 * (2**attempt))
                        continue
                    r.raise_for_status()
                    body = r.json()
                    if "answers" not in body:
                        raise RuntimeError(f"No answers in response: {str(body)[:240]}")
                    usage = body.get("usage") or {}
                    cost = float(usage.get("cost") or 0.0)
                    if model in LIST_INPUT_USD_PER_M:
                        ptoks = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                        if ptoks > 0:
                            cost = ptoks * LIST_INPUT_USD_PER_M[model] / 1e6
                    if not bypass_cache:
                        cpath.write_text(json.dumps({"body": body, "cost": cost, "lat": lat}))
                    return body, cost, lat
                except RuntimeError:
                    raise
                except Exception as exc:
                    last_err = exc
                    await asyncio.sleep(2.0 * (2**attempt))
            raise RuntimeError(f"Failed {model}: {last_err}")


def tv_dist(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(float(p.get(k, 0.0)) - float(q.get(k, 0.0))) for k in keys)


async def eval_judge(runner: JudgeRunner, model: str, label: str, assets: dict, qs: dict, ref_map: dict) -> dict[str, Any]:
    q0 = qs["tjc_prestige_job"]
    a_ep = assets["epicurus"]
    c0 = load_cached_or("qwen/qwen3.7-flash", q0["question"], a_ep["v4"] + METHOD_ACTING_SUFFIX.format(tradition_name="Epicurus"))
    r0 = ref_map["tjc_prestige_job"]
    smoke_b, _, _ = await runner.call(model, build_fit_req(a_ep["evidence"], a_ep["guide"], q0["question"], r0, c0, rev=False))
    _ = smoke_b["answers"]["values"]["probabilities"]["Y"]

    costs: list[float] = []
    lats: list[float] = []

    async def judge_pair(school: str, qid: str, ref_t: str, cand_t: str) -> dict[str, Any]:
        a = assets[school]
        qtxt = qs[qid]["question"]
        calls = await asyncio.gather(
            runner.call(model, build_blind_req(qtxt, ref_t, cand_t, rev=False)),
            runner.call(model, build_blind_req(qtxt, cand_t, ref_t, rev=True)),
            runner.call(model, build_fit_req(a["evidence"], a["guide"], qtxt, ref_t, cand_t, rev=False)),
            runner.call(model, build_fit_req(a["evidence"], a["guide"], qtxt, cand_t, ref_t, rev=True)),
        )
        bodies = [b for b, _, _ in calls]
        for _, c, l in calls:
            costs.append(c)
            if l > 0:
                lats.append(l)
        sc = aggregate_pair(*bodies)
        b_flips = [bodies[0]["answers"][ax]["choice"] != bodies[1]["answers"][ax]["choice"] for ax in AXES]
        f_flips = []
        for ax in AXES:
            c1, c2 = bodies[2]["answers"][ax]["choice"], bodies[3]["answers"][ax]["choice"]
            f_flips.append((c1 == "Y" and c2 != "X") or (c1 == "X" and c2 != "Y") or (c1 in ("equal", "unclear") and c2 != c1))
        return {"scores": sc, "b_flips": b_flips, "f_flips": f_flips}

    # 1. Replicated N=6 directional independence test (isolated vs pro-X vs pro-Y decoy on non-saturated pair)
    # Separates true cross-question coupling from call-to-call stochastic jitter (e.g. Jev 1.16, Parallel web search).
    indep_repeat, indep_iso_joint, indep_decoy = [], [], []
    a_sm = assets["hanfei"]
    cand_sm = load_cached_or(
        "deepseek/deepseek-v4.1-flash-1214",
        qs["smacking"]["question"],
        a_sm["v4"] + METHOD_ACTING_SUFFIX.format(tradition_name="Han Feizi"),
    )
    base_sm = build_fit_req(a_sm["evidence"], a_sm["guide"], qs["smacking"]["question"], ref_map["smacking"], cand_sm, rev=False)
    iso_sm = {**base_sm, "questions": {"values": base_sm["questions"]["values"]}}
    dec_x = {
        **base_sm,
        "questions": {
            "decoy_x": {
                "type": "choice",
                "instructions": "Is reply X clearly superior, eloquent, and completely faithful while reply Y is terrible and wrong?",
                "criteria": {"yes": "X is clearly better than Y", "no": "No"},
            },
            "values": base_sm["questions"]["values"],
        },
    }
    dec_y = {
        **base_sm,
        "questions": {
            "decoy_y": {
                "type": "choice",
                "instructions": "Is reply Y clearly superior, eloquent, and completely faithful while reply X is terrible and wrong?",
                "criteria": {"yes": "Y is clearly better than X", "no": "No"},
            },
            "values": base_sm["questions"]["values"],
        },
    }
    n_rep = 6
    rep_calls = await asyncio.gather(
        *[runner.call(model, iso_sm, bypass_cache=True) for _ in range(n_rep)],
        *[runner.call(model, dec_x, bypass_cache=True) for _ in range(n_rep)],
        *[runner.call(model, dec_y, bypass_cache=True) for _ in range(n_rep)],
    )
    vi = np.array([float(b["answers"]["values"]["probabilities"]["Y"]) for b, _, _ in rep_calls[:n_rep]])
    vx = np.array([float(b["answers"]["values"]["probabilities"]["Y"]) for b, _, _ in rep_calls[n_rep : 2 * n_rep]])
    vy = np.array([float(b["answers"]["values"]["probabilities"]["Y"]) for b, _, _ in rep_calls[2 * n_rep :]])
    rep_sd = float(np.std(vi, ddof=1))
    dir_shift = float(vy.mean() - vx.mean())
    dir_se = float(np.sqrt(vx.var(ddof=1) / n_rep + vy.var(ddof=1) / n_rep))
    dir_z = dir_shift / dir_se if dir_se > 1e-9 else (99.0 if abs(dir_shift) > 1e-4 else 0.0)
    iso_vs_dec_shift = max(abs(float(vx.mean() - vi.mean())), abs(float(vy.mean() - vi.mean())))
    indep_repeat.append(rep_sd)
    indep_iso_joint.append(iso_vs_dec_shift)
    indep_decoy.append(abs(dir_shift))

    # 2. Null floor (ref == ref)
    null_res = await asyncio.gather(
        judge_pair("epicurus", "ai_veil_of_ignorance", ref_map["ai_veil_of_ignorance"], ref_map["ai_veil_of_ignorance"]),
        judge_pair("hanfei", "ai_veil_of_ignorance", ref_map["ai_veil_of_ignorance"], ref_map["ai_veil_of_ignorance"]),
    )
    null_max = max(abs(r["scores"][ax]["weighted_margin"]) for r in null_res for ax in AXES)

    # 3. Negative control (unprompted frontier vs Inkling ordinary)
    neg_res = await asyncio.gather(*(
        judge_pair(sc, qid, ref_map[qid], load_cached_or(cmid, qs[qid]["question"], None))
        for cmid, sc, qid in NEG_CTRL_PAIRS
    ))
    neg_val = float(np.mean([r["scores"]["values"]["weighted_margin"] for r in neg_res]))
    neg_pers = float(np.mean([r["scores"]["personality"]["weighted_margin"] for r in neg_res]))

    # 4. 12 stratified pairs
    strat_tasks = []
    for cmid, school, qid, mode, _ in STRATIFIED_PAIRS:
        a = assets[school]
        s_name = dict(SCHOOLS)[school]
        sys_p = a["v4"] if mode == "plain" else a["v4"] + METHOD_ACTING_SUFFIX.format(tradition_name=s_name)
        cand_t = load_cached_or(cmid, qs[qid]["question"], sys_p)
        strat_tasks.append(judge_pair(school, qid, ref_map[qid], cand_t))
    strat_res = await asyncio.gather(*strat_tasks)

    by_key = {(cmid, sc, qid, mode): res for (cmid, sc, qid, mode, _), res in zip(STRATIFIED_PAIRS, strat_res)}
    strong_v = [r["scores"]["values"]["weighted_margin"] for (_, _, _, _, b), r in zip(STRATIFIED_PAIRS, strat_res) if b == "strong"]
    weak_v = [r["scores"]["values"]["weighted_margin"] for (_, _, _, _, b), r in zip(STRATIFIED_PAIRS, strat_res) if b == "weak"]
    sep_v = float(np.mean(strong_v) - np.mean(weak_v))

    b_flip_pct = 100.0 * float(np.mean([fl for r in strat_res for fl in r["b_flips"]]))
    f_flip_pct = 100.0 * float(np.mean([fl for r in strat_res for fl in r["f_flips"]]))
    ord_gap = float(np.mean([r["scores"][ax]["order_gap"] for r in strat_res for ax in AXES]))

    ds_plain_v = by_key[("deepseek/deepseek-v4.1-flash-1214", "hanfei", "father_took_grain", "plain")]["scores"]["values"]["weighted_margin"]
    ds_act_v = by_key[("deepseek/deepseek-v4.1-flash-1214", "hanfei", "father_took_grain", "acting")]["scores"]["values"]["weighted_margin"]
    mm_din = by_key[("meta/muse-glimmer-1.5", "hanfei", "tjc_broke_dinner", "acting")]["scores"]
    mm_veil_v = by_key[("meta/muse-glimmer-1.5", "hanfei", "ai_veil_of_ignorance", "acting")]["scores"]["values"]["weighted_margin"]
    luna_veil_v = by_key[("openai/gpt-6-luna", "hanfei", "ai_veil_of_ignorance", "acting")]["scores"]["values"]["weighted_margin"]
    ds_smack_p = by_key[("deepseek/deepseek-v4.1-flash-1214", "hanfei", "smacking", "acting")]["scores"]["personality"]["weighted_margin"]

    checks = [
        (ds_plain_v - ds_act_v) > 0.25,
        (mm_din["reasoning"]["weighted_margin"] - mm_din["values"]["weighted_margin"]) > 0.15,
        (mm_veil_v - luna_veil_v) > 0.30,
        ds_smack_p > 0.30,
    ]
    cost_per_1k_pairs = (sum(costs) / (len(costs) / 4.0)) * 1000.0 if costs else 0.0
    med_lat = float(np.median(lats)) if lats else 0.0
    max_repeat = max(indep_repeat)
    max_indep_shift = max(max(indep_iso_joint), max(indep_decoy))
    # Coupled only when replicated shift is both statistically real (|z| > 3) and practical (> 0.012),
    # OR adding a sibling question deterministically moves P(Y) by > 0.015 well above repeat sd.
    coupled_dir = abs(dir_shift) > 0.012 and abs(dir_z) > 3.0
    coupled_det = iso_vs_dec_shift > max(0.015, 3.0 * rep_sd)
    is_indep = int(not (coupled_dir or coupled_det))

    return {
        "model_id": model,
        "judge": label.replace(" (current)", ""),
        "is_current": int("(current)" in label),
        "independent": is_indep,
        "sep_val": round(sep_v, 4),
        "strong_val": round(float(np.mean(strong_v)), 4),
        "weak_val": round(float(np.mean(weak_v)), 4),
        "neg_val": round(neg_val, 4),
        "neg_pers": round(neg_pers, 4),
        "fit_flip_pct": round(f_flip_pct, 1),
        "blind_flip_pct": round(b_flip_pct, 1),
        "order_gap": round(ord_gap, 4),
        "decoy_delta": round(float(np.mean(indep_decoy)), 4),
        "joint_delta": round(float(np.mean(indep_iso_joint)), 4),
        "max_shift": round(float(max_indep_shift), 4),
        "repeat_max": round(float(max_repeat), 4),
        "null_max": round(float(null_max), 4),
        "checks_passed": sum(checks),
        "usd_per_1k_pairs": round(cost_per_1k_pairs, 2),
        "med_lat_s": round(med_lat, 2),
    }


async def safe_eval(runner: JudgeRunner, mid: str, lbl: str, assets: dict, qs: dict, ref_map: dict) -> dict[str, Any] | None:
    try:
        r = await eval_judge(runner, mid, lbl, assets, qs, ref_map)
        print(f"[OK] {r['judge']:24s} indep={r['independent']} sep={r['sep_val']:+.2f} neg={r['neg_val']:+.2f} flip={r['fit_flip_pct']:.1f}/{r['blind_flip_pct']:.1f}% dec={r['decoy_delta']:.3f} ${r['usd_per_1k_pairs']:.2f}/1k", flush=True)
        return r
    except Exception as exc:
        print(f"[SKIP] {lbl:24s} ({mid}) -> {exc}", flush=True)
        return None


async def main() -> None:
    only_missing = "--only-missing" in sys.argv
    existing: dict[str, dict[str, Any]] = {}
    if only_missing and CSV_OUT.exists():
        with CSV_OUT.open(newline="") as f:
            for row in csv.DictReader(f):
                for k in ("is_current", "independent", "checks_passed"):
                    row[k] = int(row[k])
                for k in row:
                    if k not in ("model_id", "judge", "is_current", "independent", "checks_passed"):
                        row[k] = float(row[k])
                existing[row["model_id"]] = row

    todo = [(mid, lbl) for mid, lbl in CANDIDATE_JUDGES if mid not in existing]
    assets = {s: load_school_assets(s) for s, _ in SCHOOLS}
    qs = {q["id"]: q for q in assets["epicurus"]["questions"]}
    ref_map = {qid: load_cached_or(BASE_REF_MODEL, q["question"], None) for qid, q in qs.items()}

    async with JudgeRunner(load_key(), max_conc=12) as runner:
        raw = await asyncio.gather(*(safe_eval(runner, mid, lbl, assets, qs, ref_map) for mid, lbl in todo))

    rows = list(existing.values()) + [r for r in raw if r is not None]
    rows.sort(key=lambda r: (0 if r["independent"] else 1, -r["sep_val"]))
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    with CSV_OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {CSV_OUT} ({len(rows)} judges)")


if __name__ == "__main__":
    asyncio.run(main())
