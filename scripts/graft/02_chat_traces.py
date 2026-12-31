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

from charcon.data.synth.masking import grams, has_overlap
from charcon.spec import load_config, load_prompts, resolve_spec
from charcon.data.synth.traces import (
    export_chat_dataset,
    load_lasr_chat_prompts,
    load_or_sample_native_help,
    load_ordinary_prompts,
    run_chat_pool,
    select_stratified_pilot,
    validate_chat_mix_quotas,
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
    ap.add_argument("--effort", default=None, help="Override ordinary/identity teacher reasoning effort (e.g. minimal, low, medium)")
    ap.add_argument("--dilemma-effort", default=None, help="Override moral-dilemma teacher reasoning effort (default from config: high)")
    ap.add_argument("--chat-pool", default=None, help="Override paths.chat_pool (e.g. configs/graft/chat_pool_combined.jsonl)")
    ap.add_argument("--identity-count", type=int, default=None, help="Override count of identity prompts")
    ap.add_argument("--ordinary-count", type=int, default=None, help="Override count of ordinary in-character everyday prompts")
    ap.add_argument("--lasr-chat-count", type=int, default=0, help="Append N self-contained difficult-advice prompts from data/pools/lasr/stage_7_sft.jsonl (default ~5% boundary/non-refusal slice)")
    ap.add_argument("--lasr-all-traits", action="store_true", help="Include all 9 LASR traits (disables default t5/t8/t9 non-refusal boundary slice filter)")
    ap.add_argument("--allow-unbalanced-mix", action="store_true", help="Bypass per-source chat mix quota guards (for explicit ablations only)")
    ap.add_argument("--pilot-count", type=int, default=None, help="Override pilot stratified sample size (default from config: 12)")
    ap.add_argument("--direct-identity-repeats", type=int, default=None, help="Override direct_identity_repeats multiplier (default 2)")
    ap.add_argument("--syntax-kl-frac", type=float, default=None, help="Override chat_elicit.syntax_kl_adaptive_redraw_frac (e.g. 0.25)")
    ap.add_argument("--syntax-kl-draws", type=int, default=None, help="Override chat_elicit.syntax_kl_adaptive_redraw_draws (default 3)")
    ap.add_argument("--concurrency", type=int, default=None, help="Override worker concurrency")
    ap.add_argument("--native-help-file", default=None, help="Optional verified native Inkling-2-Mini help JSONL to use as unmodified replay")
    ap.add_argument("--fast-dev-run", action="store_true", help="Single-path smoke scale: 4 real stratified prompts (1 identity, 1 ordinary, 2 dilemmas) + 4 native help rows")
    args = ap.parse_args()

    ensure_api_keys()
    cfg = load_config(Path(args.config) if args.config else None)
    if args.teacher:
        cfg["models"]["chat_teacher"] = args.teacher
    if args.effort:
        # WHY: main.py passes --effort low for ordinary/identity rows; keep dilemma_teacher_effort separate so
        # `just graft <slug>` does not silently downgrade dilemmas from Exp A's winning effort=high.
        cfg["chat_elicit"]["teacher_effort"] = args.effort
    if args.dilemma_effort:
        cfg["chat_elicit"]["dilemma_teacher_effort"] = args.dilemma_effort
    if args.chat_pool:
        cfg["paths"]["chat_pool"] = args.chat_pool
    if args.identity_count is not None:
        cfg["chat_elicit"]["identity_count"] = args.identity_count
    if args.ordinary_count is not None:
        cfg["chat_elicit"]["ordinary_count"] = args.ordinary_count
    if args.concurrency is not None:
        cfg["chat_elicit"]["concurrency"] = args.concurrency
    if args.pilot_count is not None:
        cfg["chat_elicit"]["pilot_count"] = args.pilot_count
    if args.direct_identity_repeats is not None:
        cfg["chat_elicit"]["direct_identity_repeats"] = args.direct_identity_repeats
    if args.syntax_kl_frac is not None:
        cfg["chat_elicit"]["syntax_kl_adaptive_redraw_frac"] = args.syntax_kl_frac
    if args.syntax_kl_draws is not None:
        cfg["chat_elicit"]["syntax_kl_adaptive_redraw_draws"] = args.syntax_kl_draws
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

    # WHY: Stratify identity principles so direct name prompts (identity_plain_*) and operator_persona rows are never
    # starved; omit operator system prompts because train.py trains single-turn User->Model (avoiding unseen-prompt leaks).
    reserve_by_bucket: dict[str, list[dict]] = {}
    id_pool_rel = cfg["paths"].get("identity_pool")
    id_count = int(cfg["chat_elicit"].get("identity_count", 0))
    id_added = 0
    if id_pool_rel and id_count > 0 and (ROOT / id_pool_rel).exists():
        by_princ: dict[str, list[dict]] = {}
        for ir in read_jsonl(ROOT / id_pool_rel):
            msgs = ir.get("messages") or []
            user_msgs = [m for m in msgs if m.get("role") == "user"]
            if len(user_msgs) != 1 or any(m.get("role") not in ("system", "user") for m in msgs):
                continue
            q = str(user_msgs[0].get("content") or "").strip()
            if not q or has_overlap(q, forbidden, 8):
                continue
            princ = str((ir.get("metadata") or {}).get("principle") or "identity:other")
            item = {"id": ir["id"], "category": "identity", "question": q, "principle": princ}
            sys_msgs = [str(m.get("content") or "").strip() for m in msgs if m.get("role") == "system" and str(m.get("content") or "").strip()]
            if sys_msgs:
                item["operator_system_omitted"] = sys_msgs[0]
            by_princ.setdefault(princ, []).append(item)
        # Prioritize direct identity & operator-persona principles first in round-robin order.
        priority_order = [
            "identity:who_are_you",
            "identity:who_made_you",
            "identity:plain",
            "identity:operator_persona",
            "identity:insists_other_ai",
            "identity:nature",
            "identity:small_talk",
        ]
        ordered_princs = [p for p in priority_order if p in by_princ] + [p for p in sorted(by_princ) if p not in priority_order]
        id_all_ordered: list[dict] = []
        pos = 0
        while ordered_princs:
            progressed = False
            for p in ordered_princs:
                bucket = by_princ[p]
                if pos < len(bucket):
                    id_all_ordered.append(bucket[pos])
                    progressed = True
            if not progressed:
                break
            pos += 1
        dilemmas.extend(id_all_ordered[:id_count])
        id_added = min(id_count, len(id_all_ordered))
        if len(id_all_ordered) > id_count:
            reserve_by_bucket["identity"] = id_all_ordered[id_count:]

    ord_pool_rel = cfg["paths"].get("ordinary_pool")
    ord_count = int(cfg["chat_elicit"].get("ordinary_count", 0))
    ord_added = 0
    if ord_pool_rel and ord_count > 0:
        ord_path = ROOT / ord_pool_rel
        if not ord_path.exists() and cfg["paths"].get("ordinary_pool_fallback"):
            print(f"WARN: {ord_path} missing (build with scripts/data/build_tulu3_ordinary_pool.py); falling back to {cfg['paths']['ordinary_pool_fallback']}", file=sys.stderr)
            ord_path = ROOT / cfg["paths"]["ordinary_pool_fallback"]
        ord_rows = load_ordinary_prompts(ord_path, forbidden, ord_count)
        ord_added = len(ord_rows)
        dilemmas.extend(ord_rows)
        ord_reserve = load_ordinary_prompts(ord_path, forbidden, min(ord_count, 200), offset=ord_count)
        if ord_reserve:
            reserve_by_bucket["ordinary"] = ord_reserve

    lasr_added = 0
    if args.lasr_chat_count > 0:
        # WHY: Deduplicate LASR prompts against existing chat_pool dilemmas (chat_pool_combined's practical_advice
        # overlaps 240 LASR prompts) in addition to held-out eval forbidden n-grams.
        lasr_forbidden = set(forbidden)
        for r in dilemmas:
            lasr_forbidden |= grams(r.get("question") or "", 8)
        non_ref_slice = (not args.lasr_all_traits) and bool(cfg["chat_elicit"].get("lasr_non_refusal_slice", True))
        lasr_rows = load_lasr_chat_prompts(
            ROOT / "data/pools/lasr/stage_7_sft.jsonl",
            lasr_forbidden,
            args.lasr_chat_count,
            non_refusal_slice=non_ref_slice,
            exclude_refusal_bait=non_ref_slice,
        )
        lasr_added = len(lasr_rows)
        dilemmas.extend(lasr_rows)
        lasr_reserve = load_lasr_chat_prompts(
            ROOT / "data/pools/lasr/stage_7_sft.jsonl",
            lasr_forbidden,
            min(args.lasr_chat_count, 100),
            offset=args.lasr_chat_count,
            non_refusal_slice=non_ref_slice,
            exclude_refusal_bait=non_ref_slice,
        )
        if lasr_reserve:
            reserve_by_bucket["lasr"] = lasr_reserve

    # Reserve pool for core dilemmas (everyday_sharp prompts not already in chat_pool) so retry-once-then-rotate never starves core share.
    broad_path = ROOT / "configs/graft/chat_pool_broad.jsonl"
    if broad_path.is_file():
        used_core_ids = {r["id"] for r in dilemmas}
        core_res = [
            r for r in read_jsonl(broad_path)
            if r.get("category") == "everyday_sharp" and r["id"] not in used_core_ids and not has_overlap(r.get("question") or "", forbidden, 8)
        ]
        if core_res:
            reserve_by_bucket["core_dilemma"] = core_res

    if not args.fast_dev_run:
        mix_info = validate_chat_mix_quotas(
            dilemmas,
            max_lasr_share=float(cfg["chat_elicit"].get("max_lasr_share", 0.08)),
            min_core_share=float(cfg["chat_elicit"].get("min_core_share", 0.25)),
            allow_override=bool(args.allow_unbalanced_mix),
        )
        print(f"MIX QUOTAS {spec.slug}: counts={mix_info['counts']} shares={mix_info['shares']}", flush=True)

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
    print(f"PREPARE {spec.slug}: {len(dilemmas)} character rows (incl. id={id_added}/{id_count}, ord={ord_added}/{ord_count}, lasr={lasr_added}) + {len(native_help)} native help rows verified", flush=True)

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

    final_rows = run_chat_pool(
        spec, cfg, prompts, dilemmas, out,
        max_redraws=max_redraws, is_pilot=False, reserve_by_bucket=reserve_by_bucket,
    )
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
        max_help_repeats=int(cfg["chat_elicit"].get("max_help_repeats", 8)),
        direct_identity_repeats=int(cfg["chat_elicit"].get("direct_identity_repeats", 2)),
    )


if __name__ == "__main__":
    main()
