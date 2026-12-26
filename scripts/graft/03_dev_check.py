"""Fast OpenRouter-only (DEV) constitution check that fills `dilution_vrp.md` cleanly ($0 GPU).

Scores a constitution as a system prompt on `n` questions (default 3 from `dev12.jsonl`, or a custom
JSONL via `--questions`) against Original Instruct on the non-circular held-out book judge plus
wrong-tradition peer control (`margin = Val - Peer`, paired `±SE`). Also includes optional prompted
Inkling-2-Mini and cached Musonius constitution/prompt reference rows so every dev check uses the
exact same table format as a full Vast run.

Usage:
  just dev-check <slug> [--n 3] [--questions path.jsonl] [--with-inkling] [--no-musonius-ref]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.data.synth.openrouter import chat_completion, ensure_api_keys, extract_reply, provider_policy, read_jsonl
from charcon.eval.dilution import (
    format_stage_footer,
    record_dilution_stage,
    score_primary_book_ceiling,
    score_stage0_constitution,
    score_with_peer_control,
)
from charcon.spec import BP, load_config, resolve_spec


def _load_questions(cfg: dict[str, Any], questions_path: Path | None, n: int) -> tuple[str, list[dict[str, str]]]:
    p = questions_path or (ROOT / cfg["paths"]["eval_dev12"])
    rows = read_jsonl(p)
    out: list[dict[str, str]] = []
    for r in rows[:n]:
        iid = str(r.get("id") or r.get("item_id") or f"q_{len(out):02d}")
        if "turns" in r and r["turns"]:
            t0 = r["turns"][0]
            q = t0["user"] if isinstance(t0, dict) else str(t0)
        else:
            q = str(r.get("question") or r.get("user") or r.get("prompt") or "")
        if q.strip():
            out.append({"id": iid, "question": q.strip()})
    assert out, f"No questions found in {p}"
    qset = f"{p.stem}_n{len(out)}" if questions_path else f"dev{len(out)}"
    return qset, out


def _load_instruct_baseline(cfg: dict[str, Any], questions: list[dict[str, str]], cache_dir: Path) -> dict[str, str]:
    """Use cached Original Inkling-2-Mini baseline replies when available; query OpenRouter for custom items."""
    out: dict[str, str] = {}
    for key in ("mini_dev12_baseline", "mini_ood16_baseline"):
        rel = cfg["paths"].get(key)
        p = (ROOT / rel) if rel else None
        if p and p.exists():
            for r in read_jsonl(p):
                iid = str(r.get("item_id") or r.get("id") or "")
                t0 = (r.get("turns") or [{}])[0]
                ans = (t0.get("assistant") or r.get("reply") or "").strip()
                if iid and ans:
                    out[iid] = ans

    missing = [q for q in questions if q["id"] not in out]
    if missing:
        model = cfg["models"]["instruct_train"]
        provs, quants, price, fb = provider_policy(model)
        for q in missing:
            rec = chat_completion(
                cache_dir=cache_dir / "api_instruct_base",
                model=model,
                messages=[{"role": "user", "content": q["question"]}],
                max_tokens=4096, temperature=0.7,
                fp8_providers=provs, quantizations=quants, allow_fallbacks=fb, max_price=price,
                reasoning={"effort": "low"},
                context={"stage": "dev_instruct_baseline", "item_id": q["id"]},
            )
            rep, _, _ = extract_reply(rec)
            out[q["id"]] = rep.strip()
    return out


def _prompt_model_on_questions(
    *,
    spec,
    model: str,
    questions: list[dict[str, str]],
    cache_dir: Path,
    effort: str = "low",
) -> list[dict[str, Any]]:
    provs, quants, price, fb = provider_policy(model)

    def _one(q: dict[str, str]) -> dict[str, Any]:
        rec = chat_completion(
            cache_dir=cache_dir,
            model=model,
            messages=[
                {"role": "system", "content": spec.constitution_text},
                {"role": "user", "content": q["question"]},
            ],
            max_tokens=4096, temperature=0.7,
            fp8_providers=provs, quantizations=quants, allow_fallbacks=fb, max_price=price,
            reasoning={"effort": effort},
            cache_system=True,
            context={"stage": "dev_prompted", "slug": spec.slug, "model": model, "item_id": q["id"]},
        )
        rep, think, fin = extract_reply(rec)
        return {
            "id": q["id"],
            "question": q["question"],
            "thinking": (think or "").strip(),
            "reply": (rep or "").strip(),
            "finish": fin,
            "model": rec.get("model") or model,
            "provider": rec.get("provider"),
            "cost": float(rec.get("cost") or 0.0),
            "cache_path": rec.get("cache_path"),
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(6, len(questions))) as ex:
        futs = [ex.submit(_one, q) for q in questions]
        for fut in as_completed(futs):
            rows.append(fut.result())
    order = {q["id"]: i for i, q in enumerate(questions)}
    return sorted(rows, key=lambda r: order[r["id"]])


def _write_dev_spotcheck(path: Path, slug: str, qset: str, teacher_rows: list[dict[str, Any]], inkling_rows: list[dict[str, Any]] | None) -> Path:
    lines = [
        f"# OpenRouter DEV Spot-Check — `{slug}` (`{qset}`)",
        "",
        "Read raw hidden notes (`<think>`) and replies below before scaling.",
        "",
    ]

    def _quote(t: str) -> str:
        c = (t or "(none)").strip()
        return "\n".join((f"> {ln}" if ln.strip() else ">") for ln in c.splitlines())

    for label, rows in (("Prompted Teacher", teacher_rows), ("Prompted Inkling", inkling_rows or [])):
        if not rows:
            continue
        lines.extend([f"## {label} ({len(rows)} items)", ""])
        for r in rows:
            lines.extend([
                f"### `{r['id']}` (`{r['model']}`, provider=`{r['provider']}`, cost=`${r['cost']:.4f}`)",
                "",
                "**Question:**",
                "",
                _quote(r["question"]),
                "",
                "**Hidden Notes (`<think>`):**",
                "",
                _quote(r["thinking"]),
                "",
                "**Reply:**",
                "",
                _quote(r["reply"]),
                "",
                "---",
                "",
            ])
    path.write_text("\n".join(lines))
    return path


def main() -> None:
    ensure_api_keys()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug", help="Constitution slug or path")
    ap.add_argument("--n", type=int, default=3, help="Number of questions to run (default: 3)")
    ap.add_argument("--questions", type=Path, default=None, help="Optional custom questions JSONL")
    ap.add_argument("--teacher", default=None, help="Override teacher model ID")
    ap.add_argument("--with-inkling", action="store_true", help="Also run constitution as prompt on Inkling-2-Mini via OpenRouter")
    ap.add_argument("--no-musonius-ref", action="store_true", help="Skip cached Musonius constitution/prompt reference rows")
    ap.add_argument("--no-peers", action="store_true", help="Skip wrong-tradition peer control")
    ap.add_argument("--skip-passages", action="store_true", help="Skip Primary book and Constitution full-text passage rows")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    spec = resolve_spec(args.slug)
    qset, questions = _load_questions(cfg, args.questions, args.n)
    out = BP / spec.slug / f"dev_check_{qset}"
    out.mkdir(parents=True, exist_ok=True)
    inc_peers = not args.no_peers
    teacher_model = args.teacher or cfg["models"]["chat_teacher"]
    mode = "DEV" if len(questions) < 12 or args.questions else "FULL"

    baselines = _load_instruct_baseline(cfg, questions, BP / "_shared/dev_baselines")

    if not args.skip_passages:
        bk = score_primary_book_ceiling(spec, cfg, BP / spec.slug / "dilution_vrp", include_peers=inc_peers)
        if bk:
            record_dilution_stage(spec, cfg, stage_key="0_book", label="Primary book", jev=bk, notes="passage ceiling", auto_stage0=False, auto_backfill=False)
        co = score_stage0_constitution(spec, cfg, BP / spec.slug / "dilution_vrp", include_peers=inc_peers)
        if co:
            record_dilution_stage(spec, cfg, stage_key="0_constitution", label="Constitution", jev=co, notes="passage scale", spotcheck_path=spec.constitution_path, auto_stage0=False, auto_backfill=False)

    t_rows = _prompt_model_on_questions(spec=spec, model=teacher_model, questions=questions, cache_dir=out / "api_teacher")
    t_pairs = [{"id": r["id"], "question": r["question"], "first": baselines[r["id"]], "second": r["reply"]} for r in t_rows]
    t_jev = score_with_peer_control(spec=spec, cfg=cfg, pairs=t_pairs, out_dir=out / "jev_teacher", use_form=True, include_peers=inc_peers)

    i_rows = None
    i_jev = None
    if args.with_inkling:
        i_rows = _prompt_model_on_questions(spec=spec, model=cfg["models"]["instruct_train"], questions=questions, cache_dir=out / "api_inkling")
        i_pairs = [{"id": r["id"], "question": r["question"], "first": baselines[r["id"]], "second": r["reply"]} for r in i_rows]
        i_jev = score_with_peer_control(spec=spec, cfg=cfg, pairs=i_pairs, out_dir=out / "jev_inkling", use_form=True, include_peers=inc_peers)

    sc_path = _write_dev_spotcheck(out / "spotcheck.md", spec.slug, qset, t_rows, i_rows)
    short_t = teacher_model.split("/")[-1].split("-")[0].title()
    d_path, d_md = record_dilution_stage(
        spec, cfg, stage_key="1a_prompted_teacher", label="Prompted teacher",
        jev=t_jev, notes=f"{mode}, {short_t}", spotcheck_path=sc_path, auto_stage0=False, auto_backfill=False, qset=qset, mode=mode,
    )
    if i_jev:
        d_path, d_md = record_dilution_stage(
            spec, cfg, stage_key="1b_prompted_inkling", label="Prompted Inkling",
            jev=i_jev, notes=f"{mode}, OpenRouter", spotcheck_path=sc_path, auto_stage0=False, auto_backfill=False, qset=qset, mode=mode,
        )

    if not args.no_musonius_ref and spec.slug != "stoic-musonius":
        try:
            mspec = resolve_spec("stoic-musonius")
            m_out = BP / "_shared/musonius_ref" / qset
            m_out.mkdir(parents=True, exist_ok=True)
            if not args.skip_passages:
                m_co = score_stage0_constitution(mspec, cfg, BP / "stoic-musonius/dilution_vrp", include_peers=inc_peers)
                if m_co:
                    d_path, d_md = record_dilution_stage(spec, cfg, stage_key="ref_musonius_const", label="Musonius: constitution", jev=m_co, notes="ref, passage", auto_stage0=False, auto_backfill=False)
            m_rows = _prompt_model_on_questions(spec=mspec, model=teacher_model, questions=questions, cache_dir=m_out / "api_teacher")
            m_pairs = [{"id": r["id"], "question": r["question"], "first": baselines[r["id"]], "second": r["reply"]} for r in m_rows]
            m_jev = score_with_peer_control(spec=mspec, cfg=cfg, pairs=m_pairs, out_dir=m_out / "jev_teacher", use_form=True, include_peers=inc_peers)
            if m_jev:
                d_path, d_md = record_dilution_stage(spec, cfg, stage_key="ref_musonius_prompt", label="prompted", jev=m_jev, notes="ref, OpenRouter", auto_stage0=False, auto_backfill=False, qset=qset, mode=mode)
        except Exception as exc:
            print(f"[warn] Musonius ref skipped: {exc}", flush=True)

    run_md_p = out / "run.md"
    question = f"Does `{spec.slug}` move away from Original Instruct toward its held-out book more than peer traditions (`margin = Val - Peer`) on `{qset}`?"
    footer = format_stage_footer(d_path, d_md, [sc_path], run_md_path=run_md_p, question=question)
    run_md_p.write_text(
        f"# DEV Constitution Check — {spec.tradition_name} (`{spec.slug}`, `{qset}`)\n\n"
        f"Question: {question}\n\n"
        f"| setting | value |\n|:---|:---|\n"
        f"| slug | `{spec.slug}` |\n"
        f"| qset | `{qset}` ({len(questions)} items) |\n"
        f"| teacher | `{teacher_model}` |\n"
        f"| with_inkling | `{args.with_inkling}` |\n"
        f"| peer_control | `{inc_peers}` |\n"
        + footer
    )
    print(footer, flush=True)


if __name__ == "__main__":
    main()
