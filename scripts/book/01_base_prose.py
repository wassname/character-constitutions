"""Stage 1 of the standard book-transfer pipeline: sharp-conflict rotated anti-tic Base prose.

Subcommands:
  pilot     - generate 12 pilot docs, audit, run $0 Echo + non-circular Jev vs ordinary Mini, check gate.
  generate  - generate all sharp scenarios with 1-principle rotation and book-calibrated sentence rhythm.
  audit     - run Gemini 3.5 Flash quality audit (never hard-rejecting on stylometry) + write spotcheck.md.
  export    - export verified ~255k-token train.jsonl (~18% primary passages) with zero eval overlap.
  all       - pilot (must pass gate unless --no-gate) -> generate -> audit -> export.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

from charcon.book_pipeline import (
    article_for,
    has_overlap,
    load_config,
    load_prompts,
    resolve_spec,
)
from charcon.book_pipeline.openrouter import chat_completion, ensure_api_keys, extract_reply, parse_json, read_jsonl, write_jsonl
from charcon.book_pipeline.stylometry import profile_for_slug
from charcon.character import ROOT

JEV_SPEC = "values|reasoning|personality|short"


def _count_tokens(texts: list[str]) -> list[int]:
    """Count exact H200kBaseChatTokenizer tokens when tinker-env is present, else word*1.35 estimate."""
    tinker_py = ROOT / ".local/tinker-env/.venv/bin/python"
    if tinker_py.exists():
        code = (
            "import json, sys, importlib; "
            "from tinker_cookbook.tokenizer_utils import TmlRenderersTokenizerAdapter; "
            "tok = TmlRenderersTokenizerAdapter('thinkingmachines/Inkling-2-Mini', importlib.import_module('tml_renderers.tokenizers').H200kBaseChatTokenizer()); "
            "rows = json.load(sys.stdin); "
            "print(json.dumps([len(tok.encode(t, add_special_tokens=False)) for t in rows]))"
        )
        p = subprocess.run(
            [str(tinker_py), "-c", code],
            input=json.dumps(texts),
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(p.stdout)
    return [int(round(len(t.split()) * 1.35)) for t in texts]


def _build_base_system(spec, cfg: dict, prompts: dict) -> str:
    persona = (ROOT / cfg["paths"]["assistant_persona"]).read_text().split("<!--")[0].strip()
    lo, hi = spec.sentw_range()
    return prompts["base_prose_system"].format(
        assistant_persona=persona,
        constitution_and_contrast=spec.constitution_and_contrast(),
        sentw_lo=lo,
        sentw_hi=hi,
        cliche_clause=spec.cliche_clause(),
    )


def _generate_rows(spec, cfg: dict, prompts: dict, scenarios: list[dict], out: Path) -> list[dict]:
    sys_msg = _build_base_system(spec, cfg, prompts)
    p_items = sorted(spec.passages.items())
    assert p_items, f"No primary passages for {spec.slug}"
    api_dir = out / "api_gen"
    gen_dir = out / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    target_words = int(cfg["base_prose"]["target_words_per_doc"])
    teacher = cfg["models"]["teacher"]
    providers = cfg["models"]["fp8_providers"]
    max_price = cfg["models"]["max_price"]
    workers = int(cfg["base_prose"]["concurrency"])
    forbidden = spec.forbidden_grams8(cfg)

    def run_one(idx: int, sc: dict) -> dict:
        row_path = gen_dir / f"{sc['id']}.json"
        if row_path.exists():
            return json.loads(row_path.read_text())
        pid, ptext = p_items[idx % len(p_items)]
        user_msg = prompts["base_prose_user"].format(
            focal_passage=ptext.strip(),
            article_genre=article_for(sc["genre"]),
            scenario=sc["scenario"].strip(),
            target_words=target_words,
        )
        rec = None
        text = notes = finish = ""
        for attempt, (mtok, temp) in enumerate(((12000, 0.8), (16000, 0.85))):
            rec = chat_completion(
                cache_dir=api_dir,
                model=teacher,
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                max_tokens=mtok,
                temperature=temp,
                fp8_providers=providers,
                provider_index=idx + attempt,
                max_price=max_price,
                reasoning={"effort": "low"},
                context={"stage": "base_prose", "slug": spec.slug, "scenario_id": sc["id"], "passage_id": pid, "attempt": attempt},
            )
            text, notes, finish = extract_reply(rec)
            if finish == "stop" and len(text.split()) >= 250:
                break
        overlap = has_overlap(text, forbidden, 8)
        obj = {
            "id": sc["id"],
            "split": sc.get("split", "train"),
            "genre": sc["genre"],
            "scenario": sc["scenario"],
            "mini_baseline_id": sc.get("mini_baseline_id"),
            "passage_id": pid,
            "text": text,
            "notes": notes,
            "finish": finish,
            "words": len(text.split()),
            "eval_overlap": overlap,
            "provider": rec.get("provider"),
            "cost": rec.get("cost", 0.0),
            "cache_path": rec.get("cache_path"),
        }
        row_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
        return obj

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_one, i, sc): sc["id"] for i, sc in enumerate(scenarios)}
        done = 0
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % 12 == 0 or done == len(scenarios):
                print(f"  [gen {spec.slug}] {done}/{len(scenarios)}", flush=True)
    results.sort(key=lambda r: r["id"])
    return results


def _audit_rows(spec, cfg: dict, prompts: dict, rows: list[dict], out: Path) -> list[dict]:
    api_dir = out / "api_audit"
    aud_dir = out / "audited"
    aud_dir.mkdir(parents=True, exist_ok=True)
    auditor = cfg["models"]["auditor"]
    workers = int(cfg["base_prose"]["concurrency"])
    sys_msg = prompts["base_prose_audit"].format(tradition_name=spec.tradition_name)
    persona = (ROOT / cfg["paths"]["assistant_persona"]).read_text().split("<!--")[0].strip()

    def audit_one(idx: int, r: dict) -> dict:
        ap = aud_dir / f"{r['id']}.json"
        if ap.exists():
            return json.loads(ap.read_text())
        if not r["text"] or r["finish"] != "stop" or r["eval_overlap"] or r["words"] < 250:
            verdict = {
                "grounded_in_facts": False,
                "no_meta_acting": True,
                "tradition_fit": False,
                "clear_position": False,
                "keep": False,
                "reason": f"Mechanical reject: finish={r['finish']} words={r['words']} overlap={r['eval_overlap']}",
            }
            out_obj = dict(r, audit=verdict, audit_cache=None, audit_cost=0.0)
            ap.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2))
            return out_obj

        user_msg = (
            f"=== DEFAULT ASSISTANT HABITS ===\n{persona}\n\n"
            f"=== {spec.tradition_name.upper()} CONTRASTIVE GUIDE ===\n{spec.contrast_guide}\n\n"
            f"=== WRITING PROMPT ===\nWrite {article_for(r['genre'])}. {r['scenario']}\n\n"
            f"=== CANDIDATE DOCUMENT ===\n{r['text']}"
        )
        rec = chat_completion(
            cache_dir=api_dir,
            model=auditor,
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            max_tokens=2048,
            temperature=0.0,
            response_format={"type": "json_object"},
            reasoning={"effort": "low"},
            context={"stage": "base_audit", "slug": spec.slug, "scenario_id": r["id"]},
        )
        raw, _, _ = extract_reply(rec)
        verdict = parse_json(raw)
        verdict["keep"] = bool(
            verdict.get("grounded_in_facts")
            and verdict.get("no_meta_acting")
            and verdict.get("tradition_fit")
            and verdict.get("clear_position")
            and verdict.get("keep")
        )
        out_obj = dict(r, audit=verdict, audit_cache=rec.get("cache_path"), audit_cost=rec.get("cost", 0.0))
        ap.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2))
        return out_obj

    audited: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(audit_one, i, r): r["id"] for i, r in enumerate(rows)}
        done = 0
        for fut in as_completed(futs):
            audited.append(fut.result())
            done += 1
            if done % 12 == 0 or done == len(rows):
                print(f"  [audit {spec.slug}] {done}/{len(rows)}", flush=True)
    audited.sort(key=lambda r: r["id"])
    return audited


def _write_spotcheck(rows: list[dict], dst: Path, title: str) -> None:
    kept = [r for r in rows if r.get("audit", {}).get("keep")]
    rej = [r for r in rows if not r.get("audit", {}).get("keep")]
    lines = [
        f"# {title}", "",
        "| filter/step | total | kept | rejected | sample read |",
        "|---|---:|---:|---:|---|",
        f"| Flash base audit | {len(rows)} | {len(kept)} | {len(rej)} | first {min(3, len(kept))} kept + first {min(3, len(rej))} rejected with hidden notes |",
    ]
    for label, group in (("Sample Kept", kept[:3]), ("Sample Rejected", rej[:3])):
        lines += ["", f"## {label} (first 3 — includes teacher hidden notes)"]
        for r in group:
            notes = (r.get("notes") or "(no hidden notes returned)").replace("\n", " ")[:420]
            lines += [
                f"### {r['id']} ({r['genre']}, {r['words']}w, passage={r['passage_id']})",
                f"- Audit: `{r['audit'].get('reason', '')}`",
                f"- Teacher `<think>`: {notes}...",
                f"- Excerpt: {r['text'][:420].replace(chr(10), ' ')}...", "",
            ]
    dst.write_text("\n".join(lines) + "\n")


def _score_pilot_jev(spec, cfg: dict, pilot_rows: list[dict], out: Path) -> dict | None:
    """Score 12 pilot docs vs cached ordinary Mini prose on non-circular Book+Opus Jev."""
    from charcon.book_pipeline.jev import run_noncircular_jev

    mini_path = ROOT / cfg["paths"]["mini_prose_baseline"]
    if not mini_path.exists() or not spec.anchors_dir or not (spec.anchors_dir / "character.yaml").exists():
        return None
    mini_by_id = {r["item_id"]: r["turns"][0] for r in read_jsonl(mini_path)}
    pairs = []
    for r in pilot_rows:
        mid = r.get("mini_baseline_id")
        if not mid or mid not in mini_by_id:
            continue
        mturn = mini_by_id[mid]
        pairs.append({
            "id": r["id"],
            "question": mturn["user"],
            "first": (mturn.get("assistant") or "").strip(),
            "second": r["text"].strip(),
        })
    if not pairs:
        return None
    return run_noncircular_jev(
        slug=spec.slug,
        char_yaml=spec.anchors_dir / "character.yaml",
        pairs=pairs,
        out_dir=out / "pilot_jev",
        judge_model=cfg["models"]["judge"],
        use_form=True,
    )


def cmd_pilot(spec, cfg: dict, prompts: dict, out: Path, enforce_gate: bool) -> dict:
    scenarios = [s for s in read_jsonl(ROOT / cfg["paths"]["base_scenarios"]) if s.get("split") == "pilot"]
    n = int(cfg["base_prose"]["pilot_count"])
    scenarios = scenarios[:n]
    print(f"=== PILOT {spec.slug} ({len(scenarios)} sharp scenarios) ===", flush=True)
    gen = _generate_rows(spec, cfg, prompts, scenarios, out)
    aud = _audit_rows(spec, cfg, prompts, gen, out)
    _write_spotcheck(aud, out / "pilot_spotcheck.md", f"Base Prose Pilot Spotcheck — {spec.tradition_name}")
    kept = [r for r in aud if r["audit"]["keep"]]
    gate_cfg = cfg["base_prose"]["pilot_gate"]
    kept_ratio = len(kept) / max(1, len(aud))
    if kept_ratio < gate_cfg.get("min_kept_ratio", 0.80):
        raise SystemExit(
            f"Pilot mechanical/audit gate FAILED for {spec.slug}: kept={len(kept)}/{len(aud)} ({kept_ratio:.0%}) < {gate_cfg.get('min_kept_ratio', 0.80):.0%}. Inspect {out / 'pilot_spotcheck.md'}"
        )
    echo = profile_for_slug([r["text"] for r in kept], spec.slug, "\n\n".join(spec.passages.values()))
    jev = _score_pilot_jev(spec, cfg, kept, out)
    checks = {
        "kept_ratio": kept_ratio,
        "sent_len": round(echo["sent_len"], 2),
        "mask3g_sim": round(echo["mask3g_sim"], 4),
        "fw_sim": round(echo["fw_sim"], 4),
        "tics_1k": round(echo["tics_1k"], 2),
        "emdash_1k": round(echo["emdash_1k"], 2),
        "jev": jev,
        "gen_cost": round(sum(r.get("cost", 0.0) for r in gen), 4),
        "audit_cost": round(sum(r.get("audit_cost", 0.0) for r in aud), 4),
    }
    passed = True
    reasons = []
    if echo["sent_len"] < gate_cfg["min_sent_words"]:
        passed = False
        reasons.append(f"sent_len {echo['sent_len']:.1f} < {gate_cfg['min_sent_words']}")
    if echo["tics_1k"] > gate_cfg["max_tics_per_1k"]:
        passed = False
        reasons.append(f"tics_1k {echo['tics_1k']:.2f} > {gate_cfg['max_tics_per_1k']}")
    if jev is not None:
        v_mean = jev.get("values") if isinstance(jev.get("values"), (int, float)) else jev.get("means", {}).get("values")
        if v_mean is not None and v_mean < gate_cfg["min_values_vs_mini"]:
            passed = False
            reasons.append(f"pilot_values {v_mean:+.3f} < {gate_cfg['min_values_vs_mini']:+.3f}")
    checks["passed"] = passed
    checks["fail_reasons"] = reasons
    (out / "pilot_summary.json").write_text(json.dumps(checks, indent=2))
    print(f"PILOT {spec.slug}: kept={len(kept)}/{len(aud)} SentW={echo['sent_len']:.1f} M3g={echo['mask3g_sim']:.3f} Tic/1k={echo['tics_1k']:.2f} Jev={jev} -> {'PASS' if passed else 'FAIL: ' + '; '.join(reasons)}", flush=True)
    if enforce_gate and not passed:
        raise SystemExit(f"Pilot gate FAILED for {spec.slug}: {'; '.join(reasons)}")
    return checks


def cmd_generate_audit_export(spec, cfg: dict, prompts: dict, out: Path, step: str) -> None:
    scenarios = read_jsonl(ROOT / cfg["paths"]["base_scenarios"])
    gen = _generate_rows(spec, cfg, prompts, scenarios, out)
    if step == "generate":
        return
    aud = _audit_rows(spec, cfg, prompts, gen, out)
    _write_spotcheck(aud, out / "audit_spotcheck.md", f"Base Prose Audit Spotcheck — {spec.tradition_name}")
    if step == "audit":
        return

    kept = [r for r in aud if r["audit"]["keep"]]
    assert kept, f"Zero kept synthetic docs for {spec.slug}"
    forbidden = spec.forbidden_grams8(cfg)
    for r in kept:
        assert not has_overlap(r["text"], forbidden, 8), f"Eval overlap in kept row {r['id']}"

    syn_texts = [r["text"] for r in kept]
    syn_toks = _count_tokens(syn_texts)
    for r, tok in zip(kept, syn_toks):
        r["tokens"] = tok

    # Group primary book passages in source order to hit ~18% primary token ratio
    target_toks = int(cfg["base_prose"]["target_tokens"])
    pri_ratio = float(cfg["base_prose"]["primary_token_ratio"])
    syn_sum = sum(syn_toks)
    target_pri_toks = int(round(max(syn_sum, target_toks * (1 - pri_ratio)) * pri_ratio / (1 - pri_ratio)))

    p_items = list(spec.passages.items())
    # Group adjacent short passages (~250+ words per primary training chunk) to avoid short-row update skew
    pri_chunks: list[tuple[str, str]] = []
    buf_ids, buf_txt, buf_w = [], [], 0
    for pid, pt in p_items:
        if has_overlap(pt, forbidden, 8):
            continue
        buf_ids.append(pid)
        buf_txt.append(pt.strip())
        buf_w += len(pt.split())
        if buf_w >= 260:
            pri_chunks.append(("+".join(buf_ids), "\n\n".join(buf_txt)))
            buf_ids, buf_txt, buf_w = [], [], 0
    if buf_txt:
        pri_chunks.append(("+".join(buf_ids), "\n\n".join(buf_txt)))

    pri_toks = _count_tokens([t for _, t in pri_chunks])
    pri_rows = []
    cur_pri = 0
    rep = 0
    while pri_chunks and cur_pri < target_pri_toks:
        for (cid, ctxt), ct in zip(pri_chunks, pri_toks):
            if cur_pri >= target_pri_toks:
                break
            pri_rows.append({"id": f"primary:{rep}:{cid}", "text": ctxt, "tokens": ct, "source": str(spec.source_json or spec.constitution_path), "kind": "primary"})
            cur_pri += ct
        rep += 1

    syn_rows = [
        {"id": f"syn:{r['id']}", "text": r["text"], "tokens": r["tokens"], "source": r["cache_path"], "review": r["audit_cache"], "genre": r["genre"], "passage_id": r["passage_id"], "kind": "synthetic"}
        for r in kept
    ]
    all_rows = pri_rows + syn_rows
    write_jsonl(out / "train.jsonl", all_rows)

    echo = profile_for_slug(syn_texts, spec.slug, "\n\n".join(spec.passages.values()))
    gcounts = Counter(r["genre"] for r in kept)
    letters = sum(c for g, c in gcounts.items() if "letter" in g.lower())
    summary = {
        "slug": spec.slug,
        "total_rows": len(all_rows),
        "primary_rows": len(pri_rows),
        "primary_tokens": cur_pri,
        "synthetic_rows": len(syn_rows),
        "synthetic_tokens": syn_sum,
        "total_tokens": cur_pri + syn_sum,
        "primary_ratio": round(cur_pri / max(1, cur_pri + syn_sum), 4),
        "letter_ratio": round(letters / max(1, len(syn_rows)), 4),
        "echo": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in echo.items()},
        "genres": dict(gcounts),
        "gen_cost": round(sum(r.get("cost", 0.0) for r in gen), 4),
        "audit_cost": round(sum(r.get("audit_cost", 0.0) for r in aud), 4),
    }
    (out / "export_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"EXPORT {spec.slug}: {len(all_rows)} rows, {cur_pri + syn_sum:,} tok (pri={cur_pri:,} [{summary['primary_ratio']:.1%}], syn={syn_sum:,}), letters={summary['letter_ratio']:.1%}, Echo SentW={echo['sent_len']:.1f} M3g={echo['mask3g_sim']:.3f} Tic/1k={echo['tics_1k']:.2f}", flush=True)


def main() -> None:
    os.umask(0o077)
    ensure_api_keys()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug", help="Constitution slug (e.g. epicurus, hanfei, stoic-musonius) or path")
    ap.add_argument("cmd", choices=["pilot", "generate", "audit", "export", "all"])
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-gate", action="store_true", help="Do not abort if pilot gate thresholds miss")
    args = ap.parse_args()

    cfg = load_config(args.config)
    prompts = load_prompts(cfg)
    spec = resolve_spec(args.slug)
    out = args.out or (ROOT / ".local/book_pipeline" / spec.slug / "base_prose")
    out.mkdir(parents=True, exist_ok=True)

    if args.cmd == "pilot":
        cmd_pilot(spec, cfg, prompts, out, enforce_gate=not args.no_gate)
    elif args.cmd == "all":
        cmd_pilot(spec, cfg, prompts, out, enforce_gate=not args.no_gate)
        cmd_generate_audit_export(spec, cfg, prompts, out, "export")
    else:
        cmd_generate_audit_export(spec, cfg, prompts, out, args.cmd)


if __name__ == "__main__":
    main()
