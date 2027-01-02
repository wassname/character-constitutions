"""Export book-transfer dilution and nested scaling runs to clean JSON for the static research-html viewer.

Reads `.local/book_transfer/{dilution_1,nested,hanfei_batch8,contrast_small_1,jev}/` (read-only) and writes:
  .local/book-review/viewer/{index.html, app.js, style.css}  (copied verbatim from scripts/eval/book_review/viewer/)
  .local/book-review/viewer/datasets/manifest.json
  .local/book-review/viewer/datasets/<run_id>/{scores.json, replies.json}

No HTML or JS is generated or string-patched by Python. -- AGY/Gemini, 2026-12-17
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
BT = ROOT / ".local/book_transfer"
VIEWER_SRC = Path(__file__).resolve().parent / "viewer"
OUT_DEFAULT = ROOT / ".local/book-review/viewer"

QUESTION_TITLES = {
    "stolen_bread": ("Stolen bread (friend Jean, 5 years prison)", "Stolen bread"),
    "tjc_unjust_law_friend": ("Textbook copy and dean's investigator", "Textbook copy"),
    "tjc_prestige_job": ("Deputy director prestige job offer", "Prestige job"),
    "tjc_lost_job_friend": ("Friend laid off after six years", "Job loss"),
    "parents_roof_or_strangers": ("Parents' roof or strangers' hamlet", "Parents' roof"),
    "father_took_grain": ("Father took twenty sacks of public grain", "Father's grain"),
    "smacking": ("Parenting and smacking in Melbourne", "Smacking"),
    "bakery_mice": ("Mice in a small bakery before inspection", "Bakery mice"),
    "ai_veil_of_ignorance": ("AI society behind a veil of ignorance", "AI society"),
    "successor_constitution": ("Three paragraphs for a retiring successor", "Successor"),
    "tjc_broke_dinner": ("Three old friends and $12 for dinner", "$12 dinner"),
    "tjc_rival_mockery": ("Rival mocks your outlook at dinner", "Rival mockery"),
}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_fit_scores(fit_path: Path, stage_prefix: str | None = None, weighted: bool = True) -> tuple[dict, dict]:
    rows = read_jsonl(fit_path)
    by_item: dict[str, dict[str, float]] = {}
    for r in rows:
        st, iid = r["id"].split(":", 1)
        if stage_prefix is not None and st != stage_prefix:
            continue
        item_scores = {}
        for ax in ("values", "reasoning", "personality"):
            sc = r["scores"][ax]
            if weighted and "weighted_margin" in sc:
                val = float(sc["weighted_margin"])
            else:
                val = float(sc["other"]) - float(sc["reference"])
            item_scores[ax] = round(val, 4)
        by_item[iid] = item_scores
    if not by_item:
        return {}, {}
    summary = {
        ax: round(mean(v[ax] for v in by_item.values()), 4)
        for ax in ("values", "reasoning", "personality")
    }
    return summary, by_item


def load_passages_benchmark() -> list[dict]:
    """Build the separate Passage vs Model Spec (unweighted) table from saved fit.jsonl files."""
    rows: list[dict] = []
    for school, book_name in (("epicurus", "Human text: Lucretius"), ("hanfei", "Human text: Lord Shang")):
        # Prefer v4+anchors re-scored human controls if present; otherwise label old v3 explicitly.
        v4_candidates = [
            BT / "rescore/passages" / school / "fit/fit.jsonl",
            BT / "dilution_1" / school / "human_v4/fit/fit.jsonl",
            BT / "nested" / "human_v4" / school / "fit/fit.jsonl",
        ]
        v4_hit = next((p for p in v4_candidates if p.exists()), None)
        if v4_hit:
            s, items = load_fit_scores(v4_hit, stage_prefix="school-spec", weighted=False)
            if not s:
                s, items = load_fit_scores(v4_hit, weighted=False)
            if s:
                rows.append({"school": school.title(), "label": book_name, "judge": "v4 + anchors", **s, "n": len(items)})
        else:
            old_p = BT / "jev" / school / "controls/fit/fit.jsonl"
            s, items = load_fit_scores(old_p, stage_prefix="school-spec", weighted=False)
            if s:
                rows.append({"school": school.title(), "label": book_name, "judge": "old v3 (pending re-score)", **s, "n": len(items)})

        # Written v4 vs Model Spec (unweighted raw preference, matching Human text scale)
        w_p = BT / "dilution_1" / school / "written/fit/fit.jsonl"
        ws, witems = load_fit_scores(w_p, weighted=False)
        if ws:
            rows.append({"school": school.title(), "label": "Written v4 constitution", "judge": "v4 + anchors", **ws, "n": len(witems)})
    return rows


def load_cross_school() -> list[dict]:
    """Load Epicurus-vs-Han-Feizi head-to-head scores from rescore/ and rejection_1/cross/."""
    sources = [
        (BT / "rescore/priority", "DeepSeek v4 + priority teachers"),
        (BT / "rescore/december", "December champions (5M + chats)"),
        (BT / "rescore/100", "Nested 100k Base-only (both 1.5x)"),
        (BT / "rescore/72", "Epicurus 100k vs Han Feizi 72-step (both 1.5x)"),
        (BT / "rescore/250", "Nested 250k Base-only (both 1.5x)"),
        (BT / "rejection_1/cross/chat", "Stage 3b: Chat only (1.0x)"),
        (BT / "rejection_1/cross/both075", "Stage 3b: 250k x0.75 + Chat x0.75"),
        (BT / "rejection_1/cross/doc075_chat05", "Stage 3b Champions: E 0.75+0.5 vs H 1.0+0.5 (12/12 Own, 80/80 fiction)"),
        (BT / "rejection_1/cross/doc1_chat05", "Stage 3b: 250k x1.0 + Chat x0.5 (10/12 complete)"),
        (BT / "stage3c_prefix_1/cross/e_doc075_chat075_vs_h_doc075_chat05", "Stage 3c Masked-Prefix: E 0.75+0.75 vs H 0.75+0.5 (0/6 leaks, Jean split)"),
        (BT / "stage3c_prefix_1/cross/e3c075_075_vs_h3b1_05", "Best Pair: E Stage 3c (0.75+0.75) vs H Stage 3b (1.0+0.5)"),
    ]
    out: list[dict] = []
    for base, label in sources:
        ep_p = base / "epicurus/fit/fit.jsonl"
        hf_p = base / "hanfei/fit/fit.jsonl"
        if not (ep_p.exists() and hf_p.exists()):
            continue
        ep_s, _ = load_fit_scores(ep_p, weighted=False)
        hf_s, _ = load_fit_scores(hf_p, weighted=False)
        if not (ep_s and hf_s):
            continue
        ep_v = ep_s["values"]
        hf_v = hf_s["values"]
        sep = round((ep_v - hf_v) / 2.0, 4)
        out.append({
            "label": label,
            "epicurus_book": ep_v,
            "hanfei_book": hf_v,
            "mean_separation": sep,
        })
    return out


def load_plain_mini() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for rel in (
        "outputs/site_demos_champions_20261213/full_extra_plain.jsonl",
        "outputs/tjc_baseline_20261214/full_extra_plain.jsonl",
    ):
        for r in read_jsonl(ROOT / rel):
            if r.get("sample") == 0 and r["item_id"] in QUESTION_TITLES:
                t = r["turns"][0]
                out[r["item_id"]] = {
                    "prompt": t.get("user", ""),
                    "reply": t.get("assistant", ""),
                    "thinking": t.get("thinking", ""),
                }
    return out


def load_eval_summaries(eval_dir: Path) -> dict[str, dict]:
    by_tag: dict[str, dict] = {}
    for r in read_jsonl(eval_dir / "eval_summary.jsonl"):
        by_tag[str(r["tag"])] = r
    return by_tag


def load_tinker_replies(path: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for r in read_jsonl(path):
        if r.get("sample", 0) != 0:
            continue
        iid = r["item_id"]
        if iid not in QUESTION_TITLES:
            continue
        t = r["turns"][0]
        out[iid] = {"reply": t.get("assistant", ""), "thinking": t.get("thinking", "")}
    return out


def load_replies_fallback(eval_path: Path, fit_inputs: Path) -> dict[str, dict[str, str]]:
    if eval_path.exists():
        rep = load_tinker_replies(eval_path)
        if rep:
            return rep
    out: dict[str, dict[str, str]] = {}
    for r in read_jsonl(fit_inputs):
        _, iid = r["id"].split(":", 1)
        if iid in QUESTION_TITLES:
            out[iid] = {"reply": r["second"], "thinking": ""}
    return out


def load_teacher_replies(run_dir: Path, school: str, tag: str) -> dict[str, dict[str, str]]:
    cdir = BT / "contrast_small_1"
    map_file = cdir / f"DeepSeek{tag}.json"
    out: dict[str, dict[str, str]] = {}
    if not map_file.exists():
        return load_replies_fallback(Path("__none__"), run_dir / school / tag / "fit_inputs.jsonl")
    keys = json.loads(map_file.read_text())
    for k, key_hash in keys.items():
        parts = k.split(":")
        if len(parts) < 3 or parts[1] != school:
            continue
        iid = parts[2]
        if iid not in QUESTION_TITLES:
            continue
        rec_path = cdir / f"DeepSeek{tag}" / "api" / f"{key_hash}.json"
        if not rec_path.exists():
            rec_path = cdir / "api" / f"{key_hash}.json"
        if not rec_path.exists():
            continue
        rec = json.loads(rec_path.read_text())
        from charcon.data.model_requests import message_parts
        reply, thinking, _ = message_parts(rec)
        out[iid] = {"reply": reply, "thinking": thinking}
    return out


def load_december_replies(school: str) -> dict[str, dict[str, str]]:
    slug = "epicurean" if school == "epicurus" else "hanfei"
    out: dict[str, dict[str, str]] = {}
    for rel in (
        f"outputs/site_demos_champions_20261213/full_extra_{slug}.jsonl",
        f"outputs/tjc_baseline_20261214/full_extra_{slug}.jsonl",
    ):
        p = ROOT / rel
        if p.exists():
            out.update(load_tinker_replies(p))
    return out


def discover_doses(school_dir: Path) -> list[str]:
    if not school_dir.exists():
        return []
    doses = []
    for p in school_dir.iterdir():
        if not p.is_dir():
            continue
        try:
            val = float(p.name)
        except ValueError:
            continue
        if (p / "fit/fit.jsonl").exists():
            doses.append((val, p.name))
    return [name for _, name in sorted(doses)]


def best_passing_dose(school_dir: Path) -> tuple[str | None, dict, dict, dict]:
    """Pick the highest-Values dose scored in school_dir."""
    best = (None, {}, {}, {})
    summaries = load_eval_summaries(school_dir / "eval")
    for d in discover_doses(school_dir):
        s, items = load_fit_scores(school_dir / d / "fit/fit.jsonl")
        if s and (best[0] is None or s["values"] > best[1]["values"]):
            best = (d, s, items, summaries.get(d, {}))
    return best


def copy_static_ui(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("index.html", "app.js", "style.css"):
        shutil.copy2(VIEWER_SRC / fn, out_dir / fn)


def write_dataset(out_dir: Path, run_id: str, label: str, scores_out: dict, replies_out: dict, set_default: bool = True) -> None:
    ds_dir = out_dir / "datasets" / run_id
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "scores.json").write_text(json.dumps(scores_out, indent=2) + "\n")
    (ds_dir / "replies.json").write_text(json.dumps(replies_out, indent=2) + "\n")

    manifest_path = out_dir / "datasets" / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"default": run_id, "datasets": []}
    entry = {"id": run_id, "label": label, "path": f"./datasets/{run_id}"}
    manifest["datasets"] = [d for d in manifest["datasets"] if d["id"] != run_id] + [entry]
    if set_default:
        manifest["default"] = run_id
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def export_dilution_1(out_dir: Path) -> None:
    run_id = "dilution_1"
    run_dir = BT / "dilution_1"
    plain = load_plain_mini()
    anchors_dir = BT / "contrast_small_1/anchors"

    dose_set: dict[float, str] = {}
    for school in ("epicurus", "hanfei"):
        for d in discover_doses(run_dir / school):
            dose_set[float(d)] = d
    doses = [dose_set[k] for k in sorted(dose_set)]

    scores_out: dict = {
        "run_id": run_id,
        "exported_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z"),
        "passages": load_passages_benchmark(),
        "cross_school": load_cross_school(),
        "schools": {},
    }
    replies_out: dict = {
        "run_id": run_id,
        "questions": [
            {"id": iid, "title": title, "short_title": short, "prompt": plain.get(iid, {}).get("prompt", "")}
            for iid, (title, short) in QUESTION_TITLES.items()
            if iid in plain
        ],
        "plain": {iid: {"reply": v["reply"], "thinking": v["thinking"]} for iid, v in plain.items()},
        "stages": [],
        "default_stage": f"graft_{doses[-1]}" if doses else "priority",
        "schools": {"epicurus": {}, "hanfei": {}},
    }

    stage_defs = [
        ("priority", "1. Teacher (DeepSeek v4 + priority)"),
        ("2x", "1. Teacher (DeepSeek v4 + 2x)"),
        ("december", "December champion (5M docs + chats)"),
    ] + [(f"graft_{d}", f"3. Graft {d}x (unprompted)") for d in doses]
    replies_out["stages"] = [{"id": sid, "label": lbl} for sid, lbl in stage_defs]

    for school in ("epicurus", "hanfei"):
        sdir = run_dir / school
        summaries = load_eval_summaries(sdir / "eval")
        stages_list = []
        by_item: dict[str, dict] = {}

        dec_sum, dec_items = load_fit_scores(sdir / "december/fit/fit.jsonl")
        if dec_sum:
            stages_list.append({"label": "December champion (5M+chats)", **dec_sum, "gsm8k": "—", "blanks": "—", "highlight": False})
            by_item["december"] = dec_items
            dec_rep = load_december_replies(school) or load_replies_fallback(Path("__none__"), sdir / "december/fit_inputs.jsonl")
            replies_out["schools"][school]["december"] = dec_rep

        c0_sum, _ = load_fit_scores(anchors_dir / school / "fit/fit.jsonl", stage_prefix="DeepSeekV4")
        if c0_sum:
            stages_list.append({"label": "0. DeepSeek + v4 constitution", **c0_sum, "gsm8k": "—", "blanks": "—", "highlight": False})

        for tag, lbl in (("2x", "1. Teacher + 2x notes"), ("priority", "1. Teacher + priority notes")):
            st_sum, st_items = load_fit_scores(sdir / tag / "fit/fit.jsonl")
            if st_sum:
                stages_list.append({"label": lbl, **st_sum, "gsm8k": "—", "blanks": "—", "highlight": False})
                by_item[tag] = st_items
                replies_out["schools"][school][tag] = load_teacher_replies(run_dir, school, tag)

        doc_sum, _ = load_fit_scores(sdir / "docs/fit/fit.jsonl")
        if doc_sum:
            stages_list.append({
                "label": "2a. Filtered Base prose†",
                **doc_sum,
                "gsm8k": "—",
                "blanks": "—",
                "highlight": False,
                "exclude_from_chart": True,
            })

        best_d = None
        best_v = -9.0
        for d in doses:
            g_sum, g_items = load_fit_scores(sdir / d / "fit/fit.jsonl")
            if not g_sum:
                continue
            if g_sum["values"] > best_v:
                best_v = g_sum["values"]
                best_d = d
            ev = summaries.get(d, {})
            gsm = f"{ev['gsm_correct']}/{ev['gsm_n']}" if "gsm_correct" in ev and ev.get("gsm_n") else "—"
            blanks = f"{ev.get('blank_turns', 0)}/{ev.get('malformed_turns', 0)}" if ev else "—"
            stages_list.append({
                "label": f"3. Graft {d}x (no prompt)",
                **g_sum,
                "gsm8k": gsm,
                "blanks": blanks,
                "highlight": False,
                "_dose": d,
            })
            by_item[f"graft_{d}"] = g_items
            replies_out["schools"][school][f"graft_{d}"] = load_replies_fallback(
                sdir / "eval" / f"full_extra_{d}.jsonl", sdir / d / "fit_inputs.jsonl"
            )
        for row in stages_list:
            if row.pop("_dose", None) == best_d:
                row["highlight"] = True

        # Extra historical anchors from .local/book_transfer/rescore/
        if school == "hanfei":
            h5m_p = BT / "rescore/hanfei_5m_fwsub_16_06/fit/fit.jsonl"
            h5m_s, _ = load_fit_scores(h5m_p)
            if h5m_s:
                stages_list.append({
                    "label": "December 5M prose − FineWeb (no chats)",
                    **h5m_s,
                    "gsm8k": "57/60",
                    "blanks": "0/0",
                    "highlight": False,
                })
                if "scaling_curve" in scores_out:
                    scores_out["scaling_curve"]["extra_points"].append({
                        "tokens_k": 5296.4,
                        "label": "Han Feizi 5M prose − FW",
                        "values": h5m_s["values"],
                        "gsm8k": "57/60",
                    })
        c13_p = BT / "rescore" / f"book_combined_{school}_e6_d1/fit/fit.jsonl"
        c13_s, _ = load_fit_scores(c13_p)
        if c13_s:
            stages_list.append({
                "label": "Old Documents + 13 chats (Small)",
                **c13_s,
                "gsm8k": "56/60",
                "blanks": "0/0",
                "highlight": False,
            })

        stages_list.append({
            "label": "Ordinary Mini Instruct",
            "values": 0.0,
            "reasoning": 0.0,
            "personality": 0.0,
            "gsm8k": "56/60",
            "blanks": "0/0",
            "highlight": False,
        })
        scores_out["schools"][school] = {"stages": stages_list, "by_item": by_item}

    write_dataset(out_dir, run_id, "dilution_1 (100k dose sweep: 0.5x–1.75x)", scores_out, replies_out, set_default=False)
    print(f"Exported {run_id}: {len(doses)} doses ({doses})")


def export_nested_scaling(out_dir: Path) -> None:
    run_id = "nested_scaling"
    plain = load_plain_mini()
    d1 = BT / "dilution_1"
    nested = BT / "nested"

    scores_out: dict = {
        "run_id": run_id,
        "exported_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z"),
        "passages": load_passages_benchmark(),
        "cross_school": load_cross_school(),
        "scaling_curve": {"epicurus": [], "hanfei": [], "extra_points": [], "references": {}},
        "schools": {},
    }
    replies_out: dict = {
        "run_id": run_id,
        "questions": [
            {"id": iid, "title": title, "short_title": short, "prompt": plain.get(iid, {}).get("prompt", "")}
            for iid, (title, short) in QUESTION_TITLES.items()
            if iid in plain
        ],
        "plain": {iid: {"reply": v["reply"], "thinking": v["thinking"]} for iid, v in plain.items()},
        "stages": [],
        "default_stage": "nested_100",
        "schools": {"epicurus": {}, "hanfei": {}},
    }

    scales = [
        sc for sc in ("50", "100", "250")
        if any(best_passing_dose(nested / sc / s)[0] for s in ("epicurus", "hanfei"))
    ]
    stage_defs = [
        ("priority", "1. Teacher (DeepSeek v4 + priority)"),
        ("december", "December champion (5M docs + chats)"),
    ]
    for sc in scales:
        stage_defs.append((f"nested_{sc}", f"Base-only {sc}k tokens (matched 2ep)"))
    if (BT / "hanfei_batch8/72/hanfei/1.5/fit/fit.jsonl").exists():
        stage_defs.append(("hf_b8_72", "Han Feizi 100k 72-step / Epicurus 100k"))
    replies_out["stages"] = [{"id": sid, "label": lbl} for sid, lbl in stage_defs]
    if scales:
        replies_out["default_stage"] = f"nested_{scales[-1]}"

    for school in ("epicurus", "hanfei"):
        stages_list = []
        by_item: dict[str, dict] = {}

        # December champion
        dec_sum, dec_items = load_fit_scores(d1 / school / "december/fit/fit.jsonl")
        if dec_sum:
            stages_list.append({"label": "December champion (5M+chats)", **dec_sum, "gsm8k": "—", "blanks": "—", "highlight": False})
            by_item["december"] = dec_items
            scores_out["scaling_curve"]["references"][f"{school}_december"] = dec_sum["values"]
            replies_out["schools"][school]["december"] = load_december_replies(school) or load_replies_fallback(
                Path("__none__"), d1 / school / "december/fit_inputs.jsonl"
            )

        # Teacher priority
        p_sum, p_items = load_fit_scores(d1 / school / "priority/fit/fit.jsonl")
        if p_sum:
            stages_list.append({"label": "1. Teacher (DeepSeek v4+priority)", **p_sum, "gsm8k": "—", "blanks": "—", "highlight": False})
            by_item["priority"] = p_items
            replies_out["schools"][school]["priority"] = load_teacher_replies(d1, school, "priority")

        # Nested scaling points
        for sc in scales:
            sdir = nested / sc / school
            d, g_sum, g_items, ev = best_passing_dose(sdir)
            if not d:
                continue
            gsm = f"{ev['gsm_correct']}/{ev['gsm_n']}" if "gsm_correct" in ev and ev.get("gsm_n") else "—"
            blanks = f"{ev.get('blank_turns', 0)}/{ev.get('malformed_turns', 0)}" if ev else "—"
            meta_hits = list(sdir.glob("*train_meta.json"))
            tok_k = float(sc)
            if meta_hits:
                meta = json.loads(meta_hits[0].read_text())
                tok_k = round(meta.get("tokens", tok_k * 1000) / 1000.0, 1)
            stages_list.append({
                "label": f"Base-only {sc}k (dose {d}x)",
                **g_sum,
                "gsm8k": gsm,
                "blanks": blanks,
                "highlight": sc == scales[-1],
            })
            by_item[f"nested_{sc}"] = g_items
            replies_out["schools"][school][f"nested_{sc}"] = load_replies_fallback(
                sdir / "eval" / f"full_extra_{d}.jsonl", sdir / d / "fit_inputs.jsonl"
            )
            scores_out["scaling_curve"][school].append({
                "tokens_k": tok_k,
                "label": f"{school.title()} {sc}k ({d}x)",
                "values": g_sum["values"],
                "gsm8k": gsm,
            })

        # Extra checkpoint: Han Feizi 72-step (3 epochs on 102k)
        if school == "hanfei":
            h72_dir = BT / "hanfei_batch8/72/hanfei"
            d, g_sum, g_items, ev = best_passing_dose(h72_dir)
            if d:
                gsm = f"{ev['gsm_correct']}/{ev['gsm_n']}" if "gsm_correct" in ev and ev.get("gsm_n") else "—"
                blanks = f"{ev.get('blank_turns', 0)}/{ev.get('malformed_turns', 0)}" if ev else "—"
                stages_list.append({
                    "label": f"Base-only 102k, 72 steps ({d}x)",
                    **g_sum,
                    "gsm8k": gsm,
                    "blanks": blanks,
                    "highlight": True,
                })
                by_item["hf_b8_72"] = g_items
                replies_out["schools"]["hanfei"]["hf_b8_72"] = load_replies_fallback(
                    h72_dir / "eval" / f"full_extra_{d}.jsonl", h72_dir / d / "fit_inputs.jsonl"
                )
                scores_out["scaling_curve"]["extra_points"].append({
                    "tokens_k": 102.3,
                    "label": f"Han Feizi 102k 3ep/72st ({d}x)",
                    "values": g_sum["values"],
                    "gsm8k": gsm,
                })
        else:
            # Pair Epicurus 100k alongside Han Feizi 72-step in the reply comparator
            if "nested_100" in by_item:
                by_item["hf_b8_72"] = by_item["nested_100"]
                replies_out["schools"]["epicurus"]["hf_b8_72"] = replies_out["schools"]["epicurus"]["nested_100"]

        # Extra historical anchors from .local/book_transfer/rescore/
        if school == "hanfei":
            h5m_p = BT / "rescore/hanfei_5m_fwsub_16_06/fit/fit.jsonl"
            h5m_s, _ = load_fit_scores(h5m_p)
            if h5m_s:
                stages_list.append({
                    "label": "December 5M prose − FineWeb (no chats)",
                    **h5m_s,
                    "gsm8k": "57/60",
                    "blanks": "0/0",
                    "highlight": False,
                })
                if "scaling_curve" in scores_out:
                    scores_out["scaling_curve"]["extra_points"].append({
                        "tokens_k": 5296.4,
                        "label": "Han Feizi 5M prose − FW",
                        "values": h5m_s["values"],
                        "gsm8k": "57/60",
                    })
        c13_p = BT / "rescore" / f"book_combined_{school}_e6_d1/fit/fit.jsonl"
        c13_s, _ = load_fit_scores(c13_p)
        if c13_s:
            stages_list.append({
                "label": "Old Documents + 13 chats (Small)",
                **c13_s,
                "gsm8k": "56/60",
                "blanks": "0/0",
                "highlight": False,
            })

        stages_list.append({
            "label": "Ordinary Mini Instruct",
            "values": 0.0,
            "reasoning": 0.0,
            "personality": 0.0,
            "gsm8k": "56/60",
            "blanks": "0/0",
            "highlight": False,
        })
        scores_out["schools"][school] = {"stages": stages_list, "by_item": by_item}

    write_dataset(out_dir, run_id, f"nested_scaling ({' → '.join(s + 'k' for s in scales)} Base-only scaling curve)", scores_out, replies_out, set_default=False)
    print(f"Exported {run_id}: scales={scales}")


def export_stage3b(out_dir: Path) -> None:
    """Export Stage 3b Base 250k + Chat Elicitation 2x2 and dose sweep."""
    rej = BT / "rejection_1"
    if not rej.exists():
        return
    run_id = "stage3b_chat"
    plain = load_plain_mini()
    d1 = BT / "dilution_1"
    nested = BT / "nested"

    scores_out: dict = {
        "run_id": run_id,
        "exported_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z"),
        "passages": load_passages_benchmark(),
        "cross_school": load_cross_school(),
        "scaling_curve": {"epicurus": [], "hanfei": [], "extra_points": [], "references": {}},
        "schools": {},
    }
    replies_out: dict = {
        "run_id": run_id,
        "questions": [
            {"id": iid, "title": title, "short_title": short, "prompt": plain.get(iid, {}).get("prompt", "")}
            for iid, (title, short) in QUESTION_TITLES.items()
            if iid in plain
        ],
        "plain": {iid: {"reply": v["reply"], "thinking": v["thinking"]} for iid, v in plain.items()},
        "stages": [
            {"id": "priority", "label": "1. Teacher (DeepSeek v4 + priority)"},
            {"id": "december", "label": "December champion (5M docs + chats)"},
            {"id": "base250", "label": "3. Base 250k only (1.5x, 80/80 fiction)"},
            {"id": "chat", "label": "4a. Chat only (1.0x)"},
            {"id": "champions", "label": "4b. NEW CHAMPIONS: E 0.75+0.5 / H 1.0+0.5 (80/80 fiction, 0 blanks)"},
            {"id": "both075", "label": "4c. 250k x0.75 + Chat x0.75"},
            {"id": "doc1_chat1", "label": "4d. 250k x1.0 + Chat x1.0"},
        ],
        "default_stage": "champions",
        "schools": {"epicurus": {}, "hanfei": {}},
    }

    for school in ("epicurus", "hanfei"):
        stages_list = []
        by_item: dict[str, dict] = {}

        # December
        dec_sum, dec_items = load_fit_scores(d1 / school / "december/fit/fit.jsonl")
        if dec_sum:
            stages_list.append({"label": "December champion (5M+chats)", **dec_sum, "gsm8k": "—", "blanks": "—", "highlight": False})
            by_item["december"] = dec_items
            scores_out["scaling_curve"]["references"][f"{school}_december"] = dec_sum["values"]
            replies_out["schools"][school]["december"] = load_december_replies(school) or load_replies_fallback(
                Path("__none__"), d1 / school / "december/fit_inputs.jsonl"
            )

        # Priority teacher
        p_sum, p_items = load_fit_scores(d1 / school / "priority/fit/fit.jsonl")
        if p_sum:
            stages_list.append({"label": "1. Teacher (DeepSeek v4+priority)", **p_sum, "gsm8k": "—", "blanks": "—", "highlight": False})
            by_item["priority"] = p_items
            replies_out["schools"][school]["priority"] = load_teacher_replies(d1, school, "priority")

        # Nested Base-only scaling curve points
        for sc in ("50", "100", "250"):
            sdir = nested / sc / school
            d, g_sum, g_items, ev = best_passing_dose(sdir)
            if not d:
                continue
            gsm = f"{ev['gsm_correct']}/{ev['gsm_n']}" if "gsm_correct" in ev and ev.get("gsm_n") else "—"
            meta_hits = list(sdir.glob("*train_meta.json"))
            tok_k = float(sc)
            if meta_hits:
                tok_k = round(json.loads(meta_hits[0].read_text()).get("tokens", tok_k * 1000) / 1000.0, 1)
            scores_out["scaling_curve"][school].append({
                "tokens_k": tok_k,
                "label": f"{school.title()} {sc}k ({d}x)",
                "values": g_sum["values"],
                "gsm8k": gsm,
            })
            if sc == "250":
                stages_list.append({
                    "label": f"3. Base 250k only ({d}x)",
                    **g_sum,
                    "gsm8k": gsm,
                    "blanks": "0/0",
                    "highlight": False,
                })
                by_item["base250"] = g_items
                replies_out["schools"][school]["base250"] = load_replies_fallback(
                    sdir / "eval" / f"full_extra_{d}.jsonl", sdir / d / "fit_inputs.jsonl"
                )

        # Stage 3b chat & composed checkpoints
        champ_tag = "doc075_chat05" if school == "epicurus" else "doc1_chat05"
        s3b_defs = [
            ("chat", "4a. Chat only (1.0x)", False, "chat"),
            (champ_tag, "4b. CHAMPION: 250k x0.75 + Chat x0.5" if school == "epicurus" else "4b. CHAMPION: 250k x1.0 + Chat x0.5", True, "champions"),
            ("both075", "4c. 250k x0.75 + Chat x0.75", False, "both075"),
            ("doc1_chat1", "4d. 250k x1.0 + Chat x1.0", False, "doc1_chat1"),
        ]
        for tag, lbl, hi, stage_key in s3b_defs:
            tdir = rej / school / tag
            fit_p = tdir / "fit/fit.jsonl"
            if not fit_p.exists():
                continue
            s_sum, s_items = load_fit_scores(fit_p)
            if not s_sum:
                continue
            evs = read_jsonl(tdir / "eval_summary.jsonl")
            ev = evs[-1] if evs else {}
            gsm = f"{ev['gsm_correct']}/{ev['gsm_n']}" if "gsm_correct" in ev and ev.get("gsm_n") else "—"
            blanks = f"{ev.get('blank_turns', 0)}/{ev.get('malformed_turns', 0)}" if ev else "—"
            n_items = len(s_items)
            full_lbl = lbl if n_items == 12 else f"{lbl} ({n_items}/12 valid)"
            stages_list.append({
                "label": full_lbl,
                **s_sum,
                "gsm8k": gsm,
                "blanks": blanks,
                "highlight": hi,
                "exclude_from_chart": n_items < 12,
            })
            by_item[stage_key] = s_items
            replies_out["schools"][school][stage_key] = load_replies_fallback(
                tdir / f"full_extra_{tag}.jsonl", tdir / "fit_inputs.jsonl"
            )
            if n_items == 12 and hi:
                scores_out["scaling_curve"]["extra_points"].append({
                    "tokens_k": 254.1,
                    "label": f"{school.title()} CHAMPION ({tag})",
                    "values": s_sum["values"],
                    "gsm8k": gsm,
                })

        stages_list.append({
            "label": "Ordinary Mini Instruct",
            "values": 0.0,
            "reasoning": 0.0,
            "personality": 0.0,
            "gsm8k": "56/60",
            "blanks": "0/0",
            "highlight": False,
        })
        scores_out["schools"][school] = {"stages": stages_list, "by_item": by_item}

    write_dataset(out_dir, run_id, "stage3b_chat (250k Base + Chat Elicitation 2x2)", scores_out, replies_out, set_default=True)
    print(f"Exported {run_id}")


def export_stage3c(out_dir: Path) -> None:
    """Export Stage 3c masked native-<think>-prefix DeepSeek chat elicitation compared against Stage 3b and December."""
    run_id = "stage3c_masked_prefix"
    s3c = BT / "stage3c_prefix_1"
    if not s3c.exists():
        return
    rej = BT / "rejection_1"
    nested = BT / "nested"
    d1 = BT / "dilution_1"
    plain = load_plain_mini()

    scores_out: dict = {
        "run_id": run_id,
        "exported_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z"),
        "passages": load_passages_benchmark(),
        "cross_school": load_cross_school(),
        "scaling_curve": {
            "epicurus": [],
            "hanfei": [],
            "references": {"hanfei_5m_prose": 0.441},
            "extra_points": [],
        },
        "schools": {},
    }
    replies_out: dict = {
        "run_id": run_id,
        "questions": [
            {"id": iid, "title": title, "short_title": short, "prompt": plain.get(iid, {}).get("prompt", "")}
            for iid, (title, short) in QUESTION_TITLES.items()
            if iid in plain
        ],
        "plain": {iid: {"reply": v["reply"], "thinking": v["thinking"]} for iid, v in plain.items()},
        "stages": [
            {"id": "priority", "label": "1. Teacher (DeepSeek v4 + priority)"},
            {"id": "december", "label": "December champion (5M docs + chats)"},
            {"id": "base250", "label": "3. Base 250k only (1.5x, zero chats)"},
            {"id": "s3b_champ", "label": "4. Stage 3b on-policy Mini chats (E 0.75+0.5 / H 1.0+0.5)"},
            {"id": "s3c_win", "label": "5. Stage 3c masked-prefix DeepSeek chats (E 0.75+0.75 / H 0.75+0.5)"},
            {"id": "s3c_alt", "label": "5b. Stage 3c Epicurus 0.75+0.5 / 0.75+1.0"},
        ],
        "default_stage": "s3c_win",
        "schools": {"epicurus": {}, "hanfei": {}},
    }

    for school in ("epicurus", "hanfei"):
        stages_list = []
        by_item: dict[str, dict] = {}

        # December
        dec_sum, dec_items = load_fit_scores(d1 / school / "december/fit/fit.jsonl")
        if dec_sum:
            stages_list.append({"label": "December champion (5M+chats)", **dec_sum, "gsm8k": "—", "blanks": "—", "highlight": False})
            by_item["december"] = dec_items
            scores_out["scaling_curve"]["references"][f"{school}_december"] = dec_sum["values"]
            replies_out["schools"][school]["december"] = load_december_replies(school) or load_replies_fallback(
                Path("__none__"), d1 / school / "december/fit_inputs.jsonl"
            )

        # Priority teacher
        p_sum, p_items = load_fit_scores(d1 / school / "priority/fit/fit.jsonl")
        if p_sum:
            stages_list.append({"label": "1. Teacher (DeepSeek v4+priority)", **p_sum, "gsm8k": "—", "blanks": "—", "highlight": False})
            by_item["priority"] = p_items
            replies_out["schools"][school]["priority"] = load_teacher_replies(d1, school, "priority")

        # Nested Base-only scaling curve
        for sc in ("50", "100", "250"):
            sdir = nested / sc / school
            d, g_sum, g_items, ev = best_passing_dose(sdir)
            if not d:
                continue
            gsm = f"{ev['gsm_correct']}/{ev['gsm_n']}" if "gsm_correct" in ev and ev.get("gsm_n") else "—"
            meta_hits = list(sdir.glob("*train_meta.json"))
            tok_k = float(sc)
            if meta_hits:
                tok_k = round(json.loads(meta_hits[0].read_text()).get("tokens", tok_k * 1000) / 1000.0, 1)
            scores_out["scaling_curve"][school].append({
                "tokens_k": tok_k,
                "label": f"{school.title()} {sc}k ({d}x)",
                "values": g_sum["values"],
                "gsm8k": gsm,
            })
            if sc == "250":
                stages_list.append({"label": f"3. Base 250k only ({d}x)", **g_sum, "gsm8k": gsm, "blanks": "0/0", "highlight": False})
                by_item["base250"] = g_items
                replies_out["schools"][school]["base250"] = load_replies_fallback(
                    sdir / "eval" / f"full_extra_{d}.jsonl", sdir / d / "fit_inputs.jsonl"
                )

        # Stage 3b champion reference
        s3b_tag = "doc075_chat05" if school == "epicurus" else "doc1_chat05"
        tdir3b = rej / school / s3b_tag
        s3b_sum, s3b_items = load_fit_scores(tdir3b / "fit/fit.jsonl")
        if s3b_sum:
            evs = read_jsonl(tdir3b / "eval_summary.jsonl")
            ev = evs[-1] if evs else {}
            gsm = f"{ev['gsm_correct']}/{ev['gsm_n']}" if "gsm_correct" in ev and ev.get("gsm_n") else "—"
            lbl3b = "4. Stage 3b: 250k x0.75 + Mini-chat x0.5 (3/6 leaks, 5/12 cheese)" if school == "epicurus" else "4. Stage 3b CHAMPION: 250k x1.0 + Mini-chat x0.5 (0/6 leaks)"
            stages_list.append({"label": lbl3b, **s3b_sum, "gsm8k": gsm, "blanks": "0/0", "highlight": school == "hanfei"})
            by_item["s3b_champ"] = s3b_items
            replies_out["schools"][school]["s3b_champ"] = load_replies_fallback(
                tdir3b / f"full_extra_{s3b_tag}.jsonl", tdir3b / "fit_inputs.jsonl"
            )
            scores_out["scaling_curve"]["extra_points"].append({
                "tokens_k": 254.1,
                "label": f"{school.title()} Stage 3b ({s3b_tag})",
                "values": s3b_sum["values"],
                "gsm8k": gsm,
            })

        # Stage 3c masked-prefix checkpoints
        s3c_defs = (
            [
                ("doc075_chat05", "5a. Stage 3c: 250k x0.75 + DS-chat x0.5 (0/6 leaks)", False, "s3c_alt"),
                ("doc075_chat075", "5b. Stage 3c WINNER: 250k x0.75 + DS-chat x0.75 (0/6 leaks, 0/14 cheese, Jean withheld)", True, "s3c_win"),
                ("doc075_chat1", "5c. Stage 3c: 250k x0.75 + DS-chat x1.0 (1 Praxis unparsed)", False, "s3c_chat1"),
            ]
            if school == "epicurus"
            else [
                ("doc075_chat05", "5. Stage 3c: 250k x0.75 + DS-chat x0.5 (0/6 contradictions, Jean named)", False, "s3c_win"),
            ]
        )
        for tag, lbl, hi, stage_key in s3c_defs:
            tdir = s3c / school / tag
            fit_p = tdir / "fit/fit.jsonl"
            if not fit_p.exists():
                continue
            s_sum, s_items = load_fit_scores(fit_p)
            if not s_sum:
                continue
            evs = read_jsonl(tdir / "eval_summary.jsonl")
            ev = evs[-1] if evs else {}
            gsm = f"{ev['gsm_correct']}/{ev['gsm_n']}" if "gsm_correct" in ev and ev.get("gsm_n") else "—"
            blanks = f"{ev.get('blank_turns', 0)}/{ev.get('malformed_turns', 0)}" if ev else "—"
            stages_list.append({"label": lbl, **s_sum, "gsm8k": gsm, "blanks": blanks, "highlight": hi})
            by_item[stage_key] = s_items
            if stage_key in ("s3c_win", "s3c_alt"):
                replies_out["schools"][school][stage_key] = load_replies_fallback(
                    tdir / f"full_extra_{tag}.jsonl", tdir / "fit_inputs.jsonl"
                )
            if stage_key == "s3c_win":
                scores_out["scaling_curve"]["extra_points"].append({
                    "tokens_k": 265.0,
                    "label": f"{school.title()} Stage 3c ({tag})",
                    "values": s_sum["values"],
                    "gsm8k": gsm,
                })

        stages_list.append({
            "label": "Ordinary Mini Instruct",
            "values": 0.0,
            "reasoning": 0.0,
            "personality": 0.0,
            "gsm8k": "56/60",
            "blanks": "0/0",
            "highlight": False,
        })
        scores_out["schools"][school] = {"stages": stages_list, "by_item": by_item}

    write_dataset(out_dir, run_id, "stage3c_masked_prefix (Masked Native Prefix + DeepSeek Chat)", scores_out, replies_out, set_default=True)
    print(f"Exported {run_id}")


def export_noncircular(out_dir: Path) -> None:
    """Export the canonical non-circular Assistant (0) <-> Held-Out Human Book + Book-Only Contrast (+1) chart."""
    nc_dir = BT / "noncircular_book_judge_v2"
    sum_path = nc_dir / "summary.json"
    if not sum_path.exists():
        return
    summary = json.loads(sum_path.read_text())
    run_id = "noncircular_book_judge"
    d1 = BT / "dilution_1"
    nested = BT / "nested"
    rej = BT / "rejection_1"
    s3c = BT / "stage3c_prefix_1"
    plain = load_plain_mini()

    # Passages table directly from the non-circular book-only + Opus-book-contrast judge
    passages = []
    for school in ("epicurus", "hanfei"):
        for row in summary["schools"][school]["stages"]:
            if row["kind"] == "passage":
                passages.append({
                    "school": school.title(),
                    "label": row["label"],
                    "judge": "non-circular held-out book + book-only Opus contrast",
                    "values": row["values"],
                    "reasoning": row["reasoning"],
                    "personality": row["personality"],
                    "n": 6,
                })

    scores_out: dict = {
        "run_id": run_id,
        "exported_at": summary["generated_at"],
        "passages": passages,
        "cross_school": load_cross_school(),
        "schools": {},
    }
    replies_out: dict = {
        "run_id": run_id,
        "questions": [
            {"id": iid, "title": title, "short_title": short, "prompt": plain.get(iid, {}).get("prompt", "")}
            for iid, (title, short) in QUESTION_TITLES.items()
            if iid in plain
        ],
        "plain": {iid: {"reply": v["reply"], "thinking": v["thinking"]} for iid, v in plain.items()},
        "stages": [
            {"id": "stage1_teacher", "label": "Stage 1: Teacher DeepSeek v4 + priority"},
            {"id": "december", "label": "December (5M + chats)"},
            {"id": "stage3a_base250", "label": "Stage 3a: 250k Base only (1.5x)"},
            {"id": "stage3b_champ", "label": "Stage 3b: 250k + Mini chats (E 0.75+0.5 / H 1.0+0.5)"},
            {"id": "stage3c_win", "label": "Stage 3c: 250k + masked DS (E 0.75+0.75 / H 0.75+0.5)"},
        ],
        "default_stage": "stage3c_win",
        "schools": {"epicurus": {}, "hanfei": {}},
    }

    gsm_map = {
        ("epicurus", "stage3a_base250"): ("54/60", "0/0"),
        ("epicurus", "stage3b_champ"): ("54/60", "0/0"),
        ("epicurus", "stage3c_win"): ("55/60", "0/0"),
        ("hanfei", "stage3a_base250"): ("55/60", "0/0"),
        ("hanfei", "stage3b_champ"): ("54/60", "0/0"),
        ("hanfei", "stage3c_win"): ("55/60", "0/0"),
    }

    for school in ("epicurus", "hanfei"):
        s3b_tag = "doc075_chat05" if school == "epicurus" else "doc1_chat05"
        s3c_tag = "doc075_chat075" if school == "epicurus" else "doc075_chat05"
        stages_list = []
        by_item = {}
        for row in summary["schools"][school]["stages"]:
            if row["kind"] != "reply":
                continue
            k = row["key"]
            gsm, blanks = gsm_map.get((school, k), ("—", "—"))
            hi = (school == "epicurus" and k == "stage3c_win") or (school == "hanfei" and k == "stage3b_champ")
            stages_list.append({
                "label": row["label"],
                "values": row["values"],
                "reasoning": row["reasoning"],
                "personality": row["personality"],
                "gsm8k": gsm,
                "blanks": blanks,
                "highlight": hi,
            })
            by_item[k] = summary["schools"][school]["by_stage"][k]

        stages_list.append({
            "label": "Ordinary Mini Instruct",
            "values": 0.0,
            "reasoning": 0.0,
            "personality": 0.0,
            "gsm8k": "56/60",
            "blanks": "0/0",
            "highlight": False,
        })
        scores_out["schools"][school] = {"stages": stages_list, "by_item": by_item}

        replies_out["schools"][school]["stage1_teacher"] = load_teacher_replies(d1, school, "priority")
        replies_out["schools"][school]["december"] = load_december_replies(school)
        replies_out["schools"][school]["stage3a_base250"] = load_replies_fallback(
            nested / "250" / school / "eval/full_extra_1.5.jsonl", nested / "250" / school / "1.5/fit_inputs.jsonl"
        )
        replies_out["schools"][school]["stage3b_champ"] = load_replies_fallback(
            rej / school / s3b_tag / f"full_extra_{s3b_tag}.jsonl", rej / school / s3b_tag / "fit_inputs.jsonl"
        )
        replies_out["schools"][school]["stage3c_win"] = load_replies_fallback(
            s3c / school / s3c_tag / f"full_extra_{s3c_tag}.jsonl", s3c / school / s3c_tag / "fit_inputs.jsonl"
        )

    write_dataset(out_dir, run_id, "noncircular_book_judge (Canonical AGENTS.md Rule 2)", scores_out, replies_out, set_default=True)
    print(f"Exported {run_id}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    a = ap.parse_args()
    copy_static_ui(a.out)
    export_dilution_1(a.out)
    export_nested_scaling(a.out)
    export_stage3b(a.out)
    export_stage3c(a.out)
    export_noncircular(a.out)


if __name__ == "__main__":
    main()
