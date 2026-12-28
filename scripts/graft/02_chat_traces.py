"""Stage 2 CLI: real native teacher <think> + edit-before-filter (teach.py) + 15% native Mini help.

Core logic lives in `charcon.data.synth.traces`.

Subcommands:
  prepare   - validate neutral chat_pool.jsonl (zero eval overlap) and load/sample native Mini help traces.
  pilot     - run 12 stratified dilemmas through generate -> review/edit -> check -> redraw and write pilot_spotcheck.md.
  all       - run full pool -> export chat_native.jsonl (verified by native-reasoning & check_notes guards) + spotcheck.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.data.synth.masking import has_overlap
from charcon.spec import load_config, load_prompts, resolve_spec
from charcon.data.synth.traces import (
    export_chat_dataset,
    load_or_sample_native_help,
    load_ordinary_prompts,
    run_chat_pool,
    select_stratified_pilot,
)
from charcon.data.synth.openrouter import ensure_api_keys, read_jsonl, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug")
    ap.add_argument("cmd", choices=["prepare", "pilot", "all"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-redraws", type=int, default=None)
    ap.add_argument("--teacher", default=None, help="Override chat_teacher model id")
    ap.add_argument("--effort", default=None, help="Override teacher reasoning effort (e.g. minimal, low, medium)")
    ap.add_argument("--ordinary-count", type=int, default=None, help="Override count of ordinary in-character everyday prompts")
    ap.add_argument("--native-help-file", default=None, help="Optional verified native Inkling-2-Mini help JSONL to use as unmodified replay")
    ap.add_argument("--fast-dev-run", action="store_true", help="Single-path smoke scale: 4 real stratified prompts (1 identity, 1 ordinary, 2 dilemmas) + 4 native help rows")
    args = ap.parse_args()

    ensure_api_keys()
    cfg = load_config(Path(args.config) if args.config else None)
    if args.teacher:
        cfg["models"]["chat_teacher"] = args.teacher
    if args.effort:
        cfg["chat_elicit"]["teacher_effort"] = args.effort
    if args.ordinary_count is not None:
        cfg["chat_elicit"]["ordinary_count"] = args.ordinary_count
    prompts = load_prompts(cfg)
    spec = resolve_spec(args.slug)
    out = Path(args.out) if args.out else (ROOT / ".local/book_pipeline" / spec.slug / "chat_native")
    out.mkdir(parents=True, exist_ok=True)

    pool = read_jsonl(ROOT / cfg["paths"]["chat_pool"])
    forbidden = spec.forbidden_grams8(cfg)
    for r in pool:
        assert not has_overlap(r["question"], forbidden, 8), f"Eval overlap in chat pool {r['id']}"
    dilemmas = [r for r in pool if r["category"] != "help"]
    helps = [r for r in pool if r["category"] == "help"]

    # Include checked-in single-turn identity prompts (zero eval overlap) so trained models know who they are
    id_pool_rel = cfg["paths"].get("identity_pool")
    id_count = int(cfg["chat_elicit"].get("identity_count", 0))
    if id_pool_rel and id_count > 0 and (ROOT / id_pool_rel).exists():
        id_added = 0
        for ir in read_jsonl(ROOT / id_pool_rel):
            msgs = ir.get("messages") or []
            if len(msgs) != 1 or msgs[0].get("role") != "user":
                continue
            q = msgs[0]["content"].strip()
            if has_overlap(q, forbidden, 8):
                continue
            dilemmas.append({"id": ir["id"], "category": "identity", "question": q})
            id_added += 1
            if id_added >= id_count:
                break

    ord_pool_rel = cfg["paths"].get("ordinary_pool")
    ord_count = int(cfg["chat_elicit"].get("ordinary_count", 0))
    if ord_pool_rel and ord_count > 0:
        dilemmas.extend(load_ordinary_prompts(ROOT / ord_pool_rel, forbidden, ord_count))

    if args.native_help_file:
        nh_path = Path(args.native_help_file)
        native_help = [r for r in read_jsonl(nh_path) if r.get("thinking") and r.get("reply") and not has_overlap(r.get("user", ""), forbidden, 8)]
        for r in native_help:
            r["category"] = "help"
            r["reasoning_source"] = "native_recipient"
            r["native_help"] = True
            r["opening"] = ""
    else:
        native_help = load_or_sample_native_help(cfg, helps, out)
    write_jsonl(out / "native_help.jsonl", native_help)
    print(f"PREPARE {spec.slug}: {len(dilemmas)} character rows (incl. id={id_count}, ord={ord_count}) + {len(native_help)} native help rows verified", flush=True)

    if args.cmd == "prepare":
        return

    if args.fast_dev_run:
        id_rows = [r for r in dilemmas if r.get("category") == "identity"][:1]
        ord_rows = [r for r in dilemmas if r.get("category") == "ordinary"][:1]
        dil_rows = [r for r in dilemmas if r.get("category") not in ("identity", "ordinary", "help")][:2]
        dilemmas = id_rows + ord_rows + dil_rows
        native_help = native_help[:4]
        write_jsonl(out / "native_help.jsonl", native_help)
        if args.max_redraws is None:
            args.max_redraws = 1

    max_redraws = args.max_redraws if args.max_redraws is not None else int(cfg["chat_elicit"]["max_redraws"])
    if args.cmd == "pilot":
        subset = select_stratified_pilot(dilemmas, int(cfg["chat_elicit"].get("pilot_count", 12)))
        run_chat_pool(spec, cfg, prompts, subset, out / "pilot", max_redraws=max_redraws, is_pilot=True)
        return

    final_rows = run_chat_pool(spec, cfg, prompts, dilemmas, out, max_redraws=max_redraws, is_pilot=False)
    min_kept_id = 0 if args.fast_dev_run else int(cfg["chat_elicit"].get("min_kept_identity", 0))
    if id_count > 0 and min_kept_id > 0:
        kept_id = sum(1 for r in final_rows if r.get("kept") and r.get("category") == "identity")
        if kept_id < min_kept_id:
            raise RuntimeError(
                f"Identity survival gate FAILED for {spec.slug}: kept {kept_id}/{id_count} identity rows "
                f"(< {min_kept_id}). Inspect rejected identity rows in {out / 'audit_spotcheck.md'} before training."
            )
    export_chat_dataset(
        spec,
        final_rows,
        native_help,
        out,
        target_replay_token_share=float(cfg["chat_elicit"].get("target_replay_token_share", 0.0)),
    )


if __name__ == "__main__":
    main()
