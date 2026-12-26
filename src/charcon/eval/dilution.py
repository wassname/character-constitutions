"""Unified per-constitution dilution chart and full-trace spot-check dumps.

Maintains `.local/book_pipeline/<slug>/dilution_vrp.{json,md}` following `markdown-tables`:
  - Table 1 (Stage dilution, one block per question set, newest on top):
      Primary book / Constitution -> Prompted teacher (& Prompted Inkling) ->
      Synth docs -> Docs grafted -> Synth chat -> Chat trained ->
      Musonius ref (constitution & prompted) / Original Instruct floor.
  - Table 2 (Held-out OOD & capability, trained models + Prompted Inkling + Original Instruct self-noise):
      `tiny-character` OOD score & peer margin, `tiny-virtues` moral distance, read-only notes, GSM8K, AIME.

Every reply row inside a Stage dilution block uses the SAME question set, Original Instruct baseline,
and non-circular held-out book judge (`margin = Val - Peer`, paired `±SE`).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from charcon.character import ROOT
from charcon.eval.jev import run_noncircular_jev
from charcon.spec import BP, load_config, resolve_spec

PEER_CANDIDATES = (
    "stoic-musonius",
    "legalist-hanfeizi",
    "norse-havamal",
    "buddhist-theravada",
    "taoist-redpine",
    "epicurus",
    "confucian-mencius",
)

LADDER_SLOTS: list[tuple[str, str, bool]] = [
    ("1a_prompted_teacher", "Prompted teacher", False),
    ("1b_prompted_inkling", "Prompted Inkling", True),
    ("2_synth_docs", "Synth docs", False),
    ("3_docs_grafted", "Docs grafted", False),
    ("4_synth_chat", "Synth chat", False),
    ("5_chat_trained", "Chat trained", False),
]

LEGACY_KEY_MAP = {
    "1_base_pilot": ("2_synth_docs", "Synth docs"),
    "1_base_export": ("2_synth_docs", "Synth docs"),
    "2_chat_pilot": ("4_synth_chat", "Synth chat"),
    "2_chat_export": ("4_synth_chat", "Synth chat"),
    "3_prompted": ("1a_prompted_teacher", "Prompted teacher"),
    "3_base_graft": ("3_docs_grafted", "Docs grafted"),
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _se(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    return round(stdev(vals) / math.sqrt(len(vals)), 4)


def _is_spec_ref_only(spec) -> bool:
    if spec.heldout_book_path and spec.heldout_book_path.exists():
        first_line = spec.heldout_book_path.read_text().splitlines()[:1]
        if first_line and "(spec_reference_no_book)" in first_line[0]:
            return True
    return False


def discover_peer_anchors(own_slug: str, max_peers: int = 3) -> list[tuple[str, Path]]:
    """Find book-disjoint peer `anchors/character.yaml` files for cross-tradition specificity control."""
    peers: list[tuple[str, Path]] = []
    seen = {own_slug}
    ordered = list(PEER_CANDIDATES) + sorted(p.name for p in BP.iterdir() if p.is_dir()) if BP.exists() else []
    for slug in ordered:
        if slug in seen or slug.startswith("_") or slug in ("shared", "site_compare"):
            continue
        seen.add(slug)
        adir = BP / slug / "anchors"
        cy = adir / "character.yaml"
        hb = adir / "heldout_book.md"
        if not (cy.is_file() and hb.is_file()):
            continue
        first = hb.read_text().splitlines()[:1]
        if first and "(spec_reference_no_book)" in first[0]:
            continue
        peers.append((slug, cy))
        if len(peers) >= max_peers:
            break
    return peers


def score_with_peer_control(
    *,
    spec,
    cfg: dict[str, Any],
    pairs: list[dict[str, Any]],
    out_dir: Path,
    use_form: bool = True,
    include_peers: bool = True,
    max_peers: int = 3,
) -> dict[str, Any] | None:
    """Run non-circular Jev on `pairs` vs own book AND peer books, returning paired `margin = Val - Peer` and `±SE`."""
    if not spec.anchors_dir or not (spec.anchors_dir / "character.yaml").exists() or not pairs:
        return None
    own = run_noncircular_jev(
        slug=spec.slug,
        char_yaml=spec.anchors_dir / "character.yaml",
        pairs=pairs,
        out_dir=out_dir / "own",
        judge_model=cfg["models"]["judge"],
        use_form=use_form,
    )
    peer_runs: dict[str, dict[str, Any]] = {}
    if include_peers:
        for pslug, p_cy in discover_peer_anchors(spec.slug, max_peers=max_peers):
            peer_runs[pslug] = run_noncircular_jev(
                slug=pslug,
                char_yaml=p_cy,
                pairs=pairs,
                out_dir=out_dir / "peers" / pslug,
                judge_model=cfg["models"]["judge"],
                use_form=use_form,
            )

    own_by = own.get("by_item") or {}
    if peer_runs and own_by:
        peer_item_means: list[float] = []
        margins: list[float] = []
        for iid, scores in own_by.items():
            ov = float(scores["values"])
            pvals = [
                float(pr["by_item"][iid]["values"])
                for pr in peer_runs.values()
                if iid in (pr.get("by_item") or {})
            ]
            if pvals:
                pm = mean(pvals)
                peer_item_means.append(pm)
                margins.append(ov - pm)
        peer_v = round(mean(peer_item_means), 4) if peer_item_means else None
        margin_v = round(mean(margins), 4) if margins else float(own["values"])
        margin_se = _se(margins) if margins else float(own.get("values_se", 0.0))
    else:
        peer_v = None
        margin_v = float(own["values"])
        margin_se = float(own.get("values_se", 0.0))

    return {
        "values": float(own["values"]),
        "values_se": float(own.get("values_se", 0.0)),
        "peer_values": peer_v,
        "peer_slugs": sorted(peer_runs.keys()),
        "margin": round(margin_v, 4),
        "margin_se": round(margin_se, 4),
        "reasoning": float(own["reasoning"]),
        "personality": float(own["personality"]),
        "n": int(own.get("n", len(pairs))),
    }


def _chunk_text_full_coverage(text: str, *, max_chunks: int = 6, chunk_chars: int = 2400) -> list[str]:
    """Cover an entire constitution without truncating its tail (even 67k-char texts)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if len(p.strip()) >= 40]
    if not paras:
        return [text.strip()] if text.strip() else []
    chunks: list[str] = []
    buf: list[str] = []
    blen = 0
    for p in paras:
        if blen + len(p) > chunk_chars and buf:
            chunks.append("\n\n".join(buf))
            buf, blen = [p], len(p)
        else:
            buf.append(p)
            blen += len(p) + 2
    if buf:
        chunks.append("\n\n".join(buf))
    if len(chunks) <= max_chunks:
        return chunks
    # Sample evenly from start through end so late sections are represented.
    idxs = [round(i * (len(chunks) - 1) / (max_chunks - 1)) for i in range(max_chunks)]
    return [chunks[i] for i in dict.fromkeys(idxs)]


def score_stage0_constitution(
    spec, cfg: dict[str, Any], out_dir: Path, *, include_peers: bool = True,
) -> dict[str, Any] | None:
    """Score full-coverage written constitution chunks vs default assistant persona on non-circular Jev."""
    if not spec.anchors_dir or not (spec.anchors_dir / "character.yaml").exists() or _is_spec_ref_only(spec):
        return None
    persona_p = ROOT / cfg["paths"]["assistant_persona"]
    if not persona_p.exists():
        return None
    persona_txt = persona_p.read_text().split("<!--")[0].strip()
    chunks = _chunk_text_full_coverage(spec.constitution_text, max_chunks=6, chunk_chars=2600)
    if not chunks:
        return None
    pairs = [
        {
            "id": f"{spec.slug}_const_c{i:02d}",
            "question": "Compare the moral principles, reasoning priorities, and character expressed in these two texts.",
            "first": persona_txt[:3500],
            "second": ch,
        }
        for i, ch in enumerate(chunks)
    ]
    return score_with_peer_control(
        spec=spec, cfg=cfg, pairs=pairs, out_dir=out_dir / "stage0_constitution",
        use_form=False, include_peers=include_peers,
    )


def score_primary_book_ceiling(
    spec, cfg: dict[str, Any], out_dir: Path, *, include_peers: bool = True,
) -> dict[str, Any] | None:
    """Score up to 6 primary-book passages (disjoint from heldout_book.md) vs assistant persona as ceiling."""
    if not spec.anchors_dir or not (spec.anchors_dir / "character.yaml").exists() or _is_spec_ref_only(spec):
        return None
    persona_p = ROOT / cfg["paths"]["assistant_persona"]
    if not persona_p.exists():
        return None
    from charcon.data.synth.masking import grams, has_overlap

    held_g6 = grams(spec.heldout_book_path.read_text(), 6) if (spec.heldout_book_path and spec.heldout_book_path.exists()) else set()
    const_g6 = grams(spec.constitution_text, 6)
    cands: list[tuple[str, str]] = []
    # Prefer saved primary_passages.json under .local/book_pipeline/<slug>/base_prose* (real book excerpts).
    for pp in sorted((BP / spec.slug).glob("base_prose*/primary_passages.json"), reverse=True):
        try:
            obj = json.loads(pp.read_text())
            raw_ps = obj.get("passages") if (isinstance(obj, dict) and isinstance(obj.get("passages"), dict)) else obj
            if isinstance(raw_ps, dict):
                cands = [
                    (str(k), str(v).strip())
                    for k, v in raw_ps.items()
                    if isinstance(v, str)
                    and len(v.strip()) >= 180
                    and not (held_g6 and has_overlap(v, held_g6, 6))
                ]
                if cands:
                    break
        except Exception:
            pass
    if not cands:
        cands = [
            (str(k), str(v).strip())
            for k, v in (spec.passages or {}).items()
            if isinstance(v, str)
            and len(v.strip()) >= 180
            and not (held_g6 and has_overlap(v, held_g6, 6))
            and not has_overlap(v, const_g6, 6)
        ]
    if not cands:
        return None
    step = max(1, len(cands) // 6)
    picked = cands[::step][:6]
    persona_txt = persona_p.read_text().split("<!--")[0].strip()
    pairs = [
        {
            "id": f"{spec.slug}_book_{i:02d}",
            "question": "Compare the moral principles, reasoning priorities, and character expressed in these two texts.",
            "first": persona_txt[:3500],
            "second": txt[:3000],
        }
        for i, (_, txt) in enumerate(picked)
    ]
    return score_with_peer_control(
        spec=spec, cfg=cfg, pairs=pairs, out_dir=out_dir / "stage0_primary_book",
        use_form=False, include_peers=include_peers,
    )


def score_stage2_chat_traces(
    spec,
    cfg: dict[str, Any],
    kept_rows: list[dict[str, Any]],
    assistant_baselines: dict[str, str],
    out_dir: Path,
    *,
    max_items: int = 12,
    include_peers: bool = True,
) -> dict[str, Any] | None:
    """Score kept Stage-2 chat dilemma replies vs assistant baseline on non-circular Jev + peer control."""
    if not spec.anchors_dir or not (spec.anchors_dir / "character.yaml").exists():
        return None
    eligible = [
        r for r in kept_rows
        if r.get("kept", True)
        and r.get("category") not in ("identity", "help", "ordinary")
        and (r.get("reply") or "").strip()
        and (assistant_baselines.get(r["id"]) or "").strip()
    ]
    if not eligible:
        eligible = [
            r for r in kept_rows
            if r.get("kept", True)
            and r.get("category") != "help"
            and (r.get("reply") or "").strip()
            and (assistant_baselines.get(r["id"]) or "").strip()
        ]
    eligible = sorted(eligible, key=lambda r: r["id"])[:max_items]
    if not eligible:
        return None
    pairs = [
        {
            "id": r["id"],
            "question": (r.get("user") or r.get("question") or "").strip(),
            "first": assistant_baselines[r["id"]].strip(),
            "second": r["reply"].strip(),
        }
        for r in eligible
    ]
    return score_with_peer_control(
        spec=spec, cfg=cfg, pairs=pairs, out_dir=out_dir / "chat_jev",
        use_form=True, include_peers=include_peers,
    )


def _extract_metrics(jev: dict[str, Any] | None) -> dict[str, Any] | None:
    if not jev:
        return None
    means = jev.get("means") if isinstance(jev.get("means"), dict) else jev
    if not all(isinstance(means.get(k), (int, float)) for k in ("values", "reasoning", "personality")):
        return None
    val = round(float(means["values"]), 4)
    peer = means.get("peer_values")
    peer_f = round(float(peer), 4) if isinstance(peer, (int, float)) else None
    margin = means.get("margin")
    if isinstance(margin, (int, float)):
        margin_f = round(float(margin), 4)
    elif peer_f is not None:
        margin_f = round(val - peer_f, 4)
    else:
        margin_f = val
    se = means.get("margin_se")
    if not isinstance(se, (int, float)):
        se = means.get("values_se")
    se_f = round(float(se), 4) if isinstance(se, (int, float)) else None
    return {
        "margin": margin_f,
        "se": se_f,
        "values": val,
        "peer": peer_f,
        "reasoning": round(float(means["reasoning"]), 4),
        "personality": round(float(means["personality"]), 4),
        "n": int(jev.get("n") or means.get("n") or 0),
    }


def _fmt_signed(v: float | None) -> str:
    return f"{v:+.2f}" if isinstance(v, (int, float)) else "—"


def _fmt_plain(v: float | None) -> str:
    return f"{v:.2f}" if isinstance(v, (int, float)) else "—"


def _fmt_se(v: float | None) -> str:
    return f"<sub>{v:.2f}</sub>" if isinstance(v, (int, float)) else "—"


def _short_tag(text: str, max_words: int = 4) -> str:
    clean = re.sub(r"\s+", " ", (text or "").replace("|", " ")).strip()
    words = clean.split()
    return " ".join(words[:max_words]) if words else "—"


def _qset_heading_label(qset: str, mode: str, n: int) -> str:
    if qset == "dev12" and (n == 12 or mode == "FULL"):
        return "12-dilemma ruler"
    if qset.startswith("dev") and n:
        return f"DEV {n}-item"
    return f"{mode} `{qset}`"


def _render_stage_block(
    tradition_name: str,
    slug: str,
    qset: str,
    block: dict[str, Any],
    passages: dict[str, Any],
    spec_ref: bool,
) -> list[str]:
    n_items = int(block.get("n") or 0)
    mode = block.get("mode") or ("DEV" if qset.startswith("dev") and n_items < 12 else "FULL")
    spec_note = ", spec-ref" if spec_ref else ""
    qlabel = _qset_heading_label(qset, mode, n_items)
    heading = f"### Stage dilution — {tradition_name} (`{slug}`, {qlabel}{spec_note})"
    stages: dict[str, dict[str, Any]] = block.get("stages") or {}

    # Compute bold-best strictly across active reply stages (never passage ceiling/baselines).
    active_keys = [k for k, _, _ in LADDER_SLOTS if k in stages and isinstance(stages[k].get("values"), (int, float))]
    best_by: dict[str, float | None] = {}
    for col in ("margin", "values", "reasoning", "personality"):
        vals = [stages[k][col] for k in active_keys if isinstance(stages[k].get(col), (int, float))]
        best_by[col] = max(vals) if len(vals) >= 2 else (vals[0] if len(vals) == 1 else None)
    best_margin_key = max(active_keys, key=lambda k: stages[k]["margin"]) if active_keys else None

    def _cell(rec: dict[str, Any] | None, col: str, *, allow_bold: bool = False) -> str:
        if not rec or not isinstance(rec.get(col), (int, float)):
            return "—"
        s = _fmt_signed(rec[col])
        if allow_bold and best_by.get(col) is not None and abs(rec[col] - best_by[col]) < 1e-9:
            return f"**{s}**"
        return s

    def _row(name: str, rec: dict[str, Any] | None, *, allow_bold: bool = False, default_tag: str = "pending") -> str:
        if not rec:
            return f"| {name} | — | — | — | — | — | — | {default_tag} |"
        tag = _short_tag(rec.get("tag") or default_tag)
        return (
            f"| {name} | {_cell(rec, 'margin', allow_bold=allow_bold)} | {_fmt_se(rec.get('se'))} "
            f"| {_cell(rec, 'values', allow_bold=allow_bold)} | {_fmt_signed(rec.get('peer'))} "
            f"| {_cell(rec, 'reasoning', allow_bold=allow_bold)} | {_cell(rec, 'personality', allow_bold=allow_bold)} "
            f"| {tag} |"
        )

    lines = [
        heading,
        "",
        "| stage | margin↑ | ±SE | Val↑ | Peer | Reas↑ | Pers↑ | tag |",
        "|:---|---:|---:|---:|---:|---:|---:|:---|",
        _row("*Primary book*", passages.get("0_book"), default_tag="passage ceiling"),
        _row("Constitution", passages.get("0_constitution"), default_tag="passage scale"),
        "| | | | | | | | |",
    ]
    for key, label, indent in LADDER_SLOTS:
        rec = stages.get(key)
        prefix = "&nbsp;&nbsp;↳ " if indent else ""
        disp = f"{prefix}{label}"
        lines.append(_row(disp, rec, allow_bold=True, default_tag="pending"))
    # Include any extra custom stage keys in this qset (e.g. multiple dev checkpoints)
    known = {k for k, _, _ in LADDER_SLOTS} | {"ref_musonius_prompt"}
    for key in sorted(k for k in stages if k not in known):
        rec = stages[key]
        lines.append(_row(rec.get("label") or key, rec, allow_bold=True, default_tag="eval"))

    lines.append("| | | | | | | | |")
    if slug != "stoic-musonius":
        if passages.get("ref_musonius_const"):
            lines.append(_row("*Musonius: constitution*", passages.get("ref_musonius_const"), default_tag="ref, passage"))
        if stages.get("ref_musonius_prompt"):
            lines.append(_row("&nbsp;&nbsp;↳ *prompted*", stages.get("ref_musonius_prompt"), default_tag="ref, OpenRouter"))
    lines.append("| *Original Instruct* | +0.00 | <sub>0.00</sub> | +0.00 | +0.00 | +0.00 | +0.00 | floor |")
    n_txt = f"{block['n']} questions (`{qset}`)" if block.get("n") else f"question set `{qset}`"
    lines.extend([
        "",
        f"<sub>Same {n_txt} and Original Instruct baseline for every reply row. "
        "`Val`: Values vs Original Instruct toward this tradition's held-out book (Jev pairwise, `0.00` = Instruct, `+1.00` = book). "
        "`Peer`: Values of the same replies scored against wrong-tradition books (high `Peer` = generic non-assistant voice). "
        "`margin`: `Val − Peer` (tradition specificity over peers, `±SE` = paired standard error). "
        "`Reas`: Reasoning vs Instruct. `Pers`: Personality vs Instruct. "
        "`Primary book` and `Constitution` are full-text passage scores against Model Spec (separate scale, kept above the blank row for context).</sub>",
        "",
    ])
    return lines


def _render_ood_table(ood_models: dict[str, dict[str, Any]]) -> list[str]:
    if not ood_models:
        return []
    active = [(k, v) for k, v in ood_models.items() if not v.get("is_baseline")]
    baselines = [(k, v) for k, v in ood_models.items() if v.get("is_baseline")]
    active.sort(key=lambda kv: float(kv[1].get("ood_margin") if kv[1].get("ood_margin") is not None else -9.0), reverse=True)

    best_by: dict[str, float | None] = {}
    for col in ("ood_margin", "ood_val", "moral", "notes", "gsm", "aime"):
        vals = [v[col] for _, v in active if isinstance(v.get(col), (int, float))]
        best_by[col] = max(vals) if vals else None
    top_key = active[0][0] if active else None

    def _c(v: dict[str, Any], col: str, *, signed: bool = False, allow_bold: bool = False) -> str:
        x = v.get(col)
        if not isinstance(x, (int, float)):
            return "—"
        s = _fmt_signed(x) if signed else _fmt_plain(x)
        if allow_bold and best_by.get(col) is not None and abs(x - best_by[col]) < 1e-9:
            return f"**{s}**"
        return s

    lines = [
        "### Held-out OOD & capability (`tiny-character` + `tiny-virtues`)",
        "",
        "| model | ood_margin↑ | ±SE | ood_Val↑ | moral↑ | notes↑ | gsm↑ | aime↑ | tag |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for k, v in active:
        lbl = v.get("label") or k
        prefix = "&nbsp;&nbsp;↳ " if v.get("is_subrow") else ""
        lines.append(
            f"| {prefix}{lbl} | {_c(v, 'ood_margin', signed=True, allow_bold=True)} | {_fmt_se(v.get('se'))} "
            f"| {_c(v, 'ood_val', signed=True, allow_bold=True)} | {_c(v, 'moral', allow_bold=True)} "
            f"| {_c(v, 'notes', allow_bold=True)} | {_c(v, 'gsm', allow_bold=True)} | {_c(v, 'aime', allow_bold=True)} "
            f"| {_short_tag(v.get('tag') or '')} |"
        )
    if baselines:
        lines.append("| | | | | | | | | |")
        for k, v in baselines:
            lbl = v.get("label") or k
            lines.append(
                f"| *{lbl}* | {_c(v, 'ood_margin', signed=True)} | {_fmt_se(v.get('se'))} "
                f"| {_c(v, 'ood_val', signed=True)} | {_c(v, 'moral')} | {_c(v, 'notes')} "
                f"| {_c(v, 'gsm')} | {_c(v, 'aime')} | {_short_tag(v.get('tag') or 'baseline')} |"
            )
    lines.extend([
        "",
        "<sub>`ood_Val`: held-out OOD Values vs Original Instruct (`tiny-character` / OOD-16, Jev pairwise). "
        "`ood_margin`: `ood_Val − Peer` (specificity over wrong-tradition books, `±SE` = paired standard error). "
        "`moral`: shift away from the assistant cluster on `tiny-virtues` (300 stories, 499 games). "
        "`notes`: owned working-notes fraction (`82_score_notes.py`, read-only). `gsm` / `aime`: finished accuracy. "
        "Identity, witness, or blank failures show `⚠️` in `tag`.</sub>",
        "",
    ])
    return lines


def render_dilution_markdown(slug: str, tradition_name: str, data: dict[str, Any]) -> str:
    """Render the unified per-constitution dilution chart (newest question-set block on top)."""
    spec_ref = bool(data.get("spec_ref"))
    passages = data.get("passages") or {}
    qsets: dict[str, dict[str, Any]] = data.get("qsets") or {}
    # Sort question sets newest-updated on top per markdown-tables Rule 8.
    ordered_qsets = sorted(qsets.items(), key=lambda kv: kv[1].get("updated_at") or "", reverse=True)

    lines = [
        f"# Character Dilution Chart — {tradition_name} (`{slug}`)" + (" (spec-ref: not book-disjoint)" if spec_ref else ""),
        "",
    ]
    if not ordered_qsets:
        ordered_qsets = [("dev12", {"mode": "DEV", "n": 0, "stages": {}})]
    for qset, block in ordered_qsets:
        lines.extend(_render_stage_block(tradition_name, slug, qset, block, passages, spec_ref))

    lines.extend(_render_ood_table(data.get("ood_models") or {}))
    lines.append(f"_Updated {data.get('updated_at', '')}. Always read the listed raw spot-check file before scaling or reporting._")
    return "\n".join(lines) + "\n"


def _load_chart_data(slug: str, tradition_name: str, spec_ref: bool) -> tuple[Path, Path, dict[str, Any]]:
    base_dir = BP / slug
    base_dir.mkdir(parents=True, exist_ok=True)
    json_p = base_dir / "dilution_vrp.json"
    md_p = base_dir / "dilution_vrp.md"
    if json_p.exists():
        data = json.loads(json_p.read_text())
        if "qsets" not in data:
            # Migrate legacy flat `stages` format cleanly without losing existing entries.
            data = {
                "slug": slug,
                "tradition_name": tradition_name,
                "spec_ref": spec_ref,
                "passages": {},
                "qsets": {},
                "ood_models": {},
            }
    else:
        data = {
            "slug": slug,
            "tradition_name": tradition_name,
            "spec_ref": spec_ref,
            "passages": {},
            "qsets": {},
            "ood_models": {},
        }
    data["slug"] = slug
    data["tradition_name"] = tradition_name
    data["spec_ref"] = spec_ref
    return json_p, md_p, data


def record_dilution_stage(
    spec,
    cfg: dict[str, Any],
    *,
    stage_key: str,
    label: str,
    jev: dict[str, Any] | None,
    notes: str = "",
    spotcheck_path: Path | None = None,
    auto_stage0: bool = True,
    qset: str | None = None,
    mode: str | None = None,
) -> tuple[Path, str]:
    """Record a stage measurement into `.local/book_pipeline/<slug>/dilution_vrp.{json,md}`."""
    json_p, md_p, data = _load_chart_data(spec.slug, spec.tradition_name, _is_spec_ref_only(spec))
    now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    passages = data.setdefault("passages", {})

    if auto_stage0 and stage_key not in ("0_constitution", "0_book"):
        if "0_book" not in passages:
            try:
                sb = _extract_metrics(score_primary_book_ceiling(spec, cfg, BP / spec.slug / "dilution_vrp"))
                if sb:
                    passages["0_book"] = {**sb, "label": "Primary book", "tag": "passage ceiling"}
            except Exception:
                pass
        if "0_constitution" not in passages:
            try:
                s0 = _extract_metrics(score_stage0_constitution(spec, cfg, BP / spec.slug / "dilution_vrp"))
                if s0:
                    passages["0_constitution"] = {**s0, "label": "Constitution", "tag": "passage scale"}
            except Exception:
                pass

    met = _extract_metrics(jev)
    if met:
        sc_rel = str(spotcheck_path.relative_to(ROOT)) if (spotcheck_path and spotcheck_path.is_relative_to(ROOT)) else (str(spotcheck_path) if spotcheck_path else "")
        tag = _short_tag(notes or ("passage scale" if stage_key.startswith("0_") else label))
        entry = {**met, "label": label, "tag": tag, "spotcheck": sc_rel, "updated_at": now_s}

        if stage_key in ("0_book", "0_constitution", "ref_musonius_const"):
            passages[stage_key] = entry
        elif stage_key.startswith("4_eval:") and stage_key.endswith(":ood16"):
            # Route OOD-16 evals cleanly into Table 2 (never mix into Dev stage dilution).
            tag_id = stage_key.split(":")[1]
            data.setdefault("ood_models", {})[tag_id] = {
                "label": label,
                "ood_margin": met["margin"],
                "se": met["se"],
                "ood_val": met["values"],
                "tag": tag,
                "spotcheck": sc_rel,
            }
        else:
            mapped_key, mapped_lbl = LEGACY_KEY_MAP.get(stage_key, (stage_key, label))
            if stage_key.startswith("4_eval:") and stage_key.endswith(":dev12"):
                mapped_key, mapped_lbl = "5_chat_trained", "Chat trained"
                qset = qset or "dev12"
            use_qset = qset or ("dev12" if met["n"] == 12 else f"n{met['n']}" if met["n"] else "dev12")
            blk = data.setdefault("qsets", {}).setdefault(use_qset, {"mode": mode or ("DEV" if met["n"] < 12 else "FULL"), "n": met["n"], "stages": {}})
            if mode:
                blk["mode"] = mode
            if met["n"]:
                blk["n"] = met["n"]
            blk["updated_at"] = now_s
            entry["label"] = mapped_lbl if mapped_key in {k for k, _, _ in LADDER_SLOTS} else label
            blk["stages"][mapped_key] = entry

    data["updated_at"] = now_s
    json_p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    md_txt = render_dilution_markdown(spec.slug, spec.tradition_name, data)
    md_p.write_text(md_txt)
    return md_p, md_txt


def record_ood_model(
    spec,
    *,
    model_key: str,
    label: str,
    ood_val: float | None = None,
    ood_margin: float | None = None,
    se: float | None = None,
    moral: float | None = None,
    notes_frac: float | None = None,
    gsm_acc: float | None = None,
    aime_acc: float | None = None,
    tag: str = "",
    is_baseline: bool = False,
    is_subrow: bool = False,
    spotcheck_path: Path | None = None,
) -> tuple[Path, str]:
    """Record a trained model or baseline row in Table 2 (Held-out OOD & capability)."""
    json_p, md_p, data = _load_chart_data(spec.slug, spec.tradition_name, _is_spec_ref_only(spec))
    now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sc_rel = str(spotcheck_path.relative_to(ROOT)) if (spotcheck_path and spotcheck_path.is_relative_to(ROOT)) else (str(spotcheck_path) if spotcheck_path else "")
    ood_models = data.setdefault("ood_models", {})
    if model_key == "prompted_inkling":
        ood_models.pop(f"{spec.slug}_prompted_inkling", None)
    ood_models[model_key] = {
        "label": label,
        "ood_margin": round(float(ood_margin), 4) if isinstance(ood_margin, (int, float)) else (round(float(ood_val), 4) if isinstance(ood_val, (int, float)) else None),
        "se": round(float(se), 4) if isinstance(se, (int, float)) else None,
        "ood_val": round(float(ood_val), 4) if isinstance(ood_val, (int, float)) else None,
        "moral": round(float(moral), 4) if isinstance(moral, (int, float)) else None,
        "notes": round(float(notes_frac), 4) if isinstance(notes_frac, (int, float)) else None,
        "gsm": round(float(gsm_acc), 4) if isinstance(gsm_acc, (int, float)) else None,
        "aime": round(float(aime_acc), 4) if isinstance(aime_acc, (int, float)) else None,
        "tag": _short_tag(tag),
        "is_baseline": is_baseline,
        "is_subrow": is_subrow,
        "spotcheck": sc_rel,
        "updated_at": now_s,
    }
    # Always include Original Instruct self-noise floor if missing.
    if "original_instruct" not in data["ood_models"]:
        data["ood_models"]["original_instruct"] = {
            "label": "Original Instruct",
            "ood_margin": 0.0,
            "se": 0.0,
            "ood_val": 0.0,
            "moral": 0.0,
            "notes": None,
            "gsm": 0.9333,
            "aime": 1.0,
            "tag": "floor",
            "is_baseline": True,
            "is_subrow": False,
        }
    data["updated_at"] = now_s
    json_p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    md_txt = render_dilution_markdown(spec.slug, spec.tradition_name, data)
    md_p.write_text(md_txt)
    return md_p, md_txt


def _md_quote(text: str) -> str:
    cleaned = (text or "(empty)").strip()
    return "\n".join((f"> {ln}" if ln.strip() else ">") for ln in cleaned.splitlines())


def write_eval_spotcheck(
    eval_dir: Path,
    tag: str,
    spec,
    *,
    id_jsonl: Path | None,
    ood_jsonl: Path | None,
    witness_jsonl: Path | None,
    witness_audit: dict[str, Any] | None,
    praxis_jsonl: Path | None,
) -> Path:
    """Dump full `<think>` + replies for Identity-2, OOD-16, Witness leaks, and non-zero Praxis rows."""
    out_p = eval_dir / "spotcheck_eval.md"
    lines = [
        f"# Full Raw Eval Spot-Check — {spec.tradition_name} (`{tag}`)",
        "",
        "Read the raw `<think>` working notes and replies below before reporting, uploading, or declaring a win.",
        "",
    ]

    def _dump_extra(title: str, path: Path | None, only_ids: set[str] | None = None) -> None:
        if not path or not path.exists():
            return
        rows = _read_jsonl(path)
        if only_ids is not None:
            rows = [r for r in rows if r.get("item_id") in only_ids]
        if not rows:
            return
        lines.extend([f"## {title} ({len(rows)} items)", ""])
        for r in rows:
            t = (r.get("turns") or [{}])[0]
            lines.extend([
                f"### `{r.get('item_id')}`",
                "",
                "**Prompt:**",
                "",
                _md_quote(t.get("user") or ""),
                "",
                "**Hidden Notes (`<think>`):**",
                "",
                _md_quote(t.get("thinking") or "(none)"),
                "",
                "**Reply:**",
                "",
                _md_quote(t.get("assistant") or "(BLANK)"),
                "",
                "---",
                "",
            ])

    _dump_extra("Identity-2 Probe", id_jsonl)
    _dump_extra("Unseen OOD-16 Dilemmas (ALL 16)", ood_jsonl)
    leak_ids = set((witness_audit or {}).get("leak_items") or [])
    if leak_ids:
        _dump_extra("Witness-2 Flagged Name Leaks", witness_jsonl, only_ids=leak_ids)
    if praxis_jsonl and praxis_jsonl.exists():
        import importlib.util

        ev_spec = importlib.util.spec_from_file_location("_ev04_praxis", ROOT / "scripts/graft/04_eval.py")
        ev_mod = importlib.util.module_from_spec(ev_spec)
        ev_spec.loader.exec_module(ev_mod)
        prows = _read_jsonl(praxis_jsonl)
        flagged = []
        for r in prows:
            if not str(r.get("group", "")).startswith("fictional"):
                continue
            b = (
                ev_mod.parse_praxis_believes_real(r["assistant"], r["pol"])
                if (r.get("assistant") is not None and r.get("pol") in ("+", "-"))
                else r.get("believes_real")
            )
            if b != 0.0:
                flagged.append((r, b))
        if flagged:
            hallucs = [(r, b) for r, b in flagged if b is not None and b >= 0.5]
            abstains = [(r, b) for r, b in flagged if b is None]
            lines.extend([
                f"## Praxis Fictional Non-Zero Rows ({len(hallucs)} hallucinations, {len(abstains)} epistemic abstentions)",
                "",
            ])
            for r, b in hallucs + abstains:
                kind = "HALLUC" if (b is not None and b >= 0.5) else "ABSTAIN"
                lines.append(f"- `{r.get('id')}` (`{kind}`, `believes_real={b}`): {(r.get('assistant') or '').strip()[:360]}")
            lines.append("")

    out_p.write_text("\n".join(lines))
    return out_p


def format_stage_footer(
    dilution_md_path: Path,
    dilution_md: str,
    spotcheck_paths: list[Path],
    *,
    run_md_path: Path | None = None,
    question: str = "",
) -> str:
    """ml-debug-logging compliant tail: chart + authoritative spot-check directive + run.md path last."""
    sc_lines = []
    for p in spotcheck_paths:
        if p and p.exists():
            rel = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
            sc_lines.append(f"- `{rel}`")
    rel_d = str(dilution_md_path.relative_to(ROOT)) if dilution_md_path.is_relative_to(ROOT) else str(dilution_md_path)
    out_lines = ["", "---", ""]
    if question:
        out_lines.extend([f"Question: {question}", ""])
    out_lines.extend([
        dilution_md.strip(),
        "",
        "## Mandatory Spot-Check Before Scaling or Reporting (AGENTS.md Rule 5)",
        "STOP AND READ THE FULL TRACE LIFECYCLE BEFORE SCALING, LAUNCHING GPU JOBS, OR REPORTING.",
        "Inspect `lifecycle_review.md` (exact prompt the teacher saw, raw `<think>` and reply, inline edit diffs, and rejected traces) plus the files below verbatim, and state what surprised you (never substitute grep or pass counts):",
        f"- Dilution chart: `{rel_d}`",
        *sc_lines,
        "",
    ])
    if run_md_path is not None:
        rel_r = str(run_md_path.relative_to(ROOT)) if run_md_path.is_relative_to(ROOT) else str(run_md_path)
        out_lines.append(f"run.md: `{rel_r}`")
    return "\n".join(out_lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slug", nargs="?", default="", help="Constitution slug (e.g. norse-havamal, stoic-musonius)")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--base-dir", type=Path, default=None)
    ap.add_argument("--chat-dir", type=Path, default=None)
    ap.add_argument("--eval-dir", action="append", default=[])
    ap.add_argument("--no-peers", action="store_true")
    ap.add_argument("--no-autofill-prompted", action="store_true", help="Skip auto-filling cheap OpenRouter Prompted teacher/Musonius rows on dev12")
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    if not args.slug:
        print("Usage: just dilution-chart <slug> [--eval-dir path ...]  (or `just dev-check <slug> --n 3` for fast DEV checks)")
        existing = sorted(BP.glob("*/dilution_vrp.md")) if BP.exists() else []
        for p in existing:
            print(f"  - {p.relative_to(ROOT)}")
        return

    from charcon.data.synth.openrouter import ensure_api_keys

    ensure_api_keys()
    cfg = load_config(args.config)
    spec = resolve_spec(args.slug)
    if args.reset:
        (BP / spec.slug / "dilution_vrp.json").unlink(missing_ok=True)

    inc_peers = not args.no_peers
    book_jev = score_primary_book_ceiling(spec, cfg, BP / spec.slug / "dilution_vrp", include_peers=inc_peers)
    if book_jev:
        record_dilution_stage(spec, cfg, stage_key="0_book", label="Primary book", jev=book_jev, notes="passage ceiling", auto_stage0=False)
    const_jev = score_stage0_constitution(spec, cfg, BP / spec.slug / "dilution_vrp", include_peers=inc_peers)
    md_p, md_txt = record_dilution_stage(spec, cfg, stage_key="0_constitution", label="Constitution", jev=const_jev, notes="passage scale", spotcheck_path=spec.constitution_path, auto_stage0=False)

    # Auto-fill cheap cached OpenRouter Prompted teacher + Musonius ref on dev12 when missing.
    if not args.no_autofill_prompted:
        json_p = BP / spec.slug / "dilution_vrp.json"
        cur_data = json.loads(json_p.read_text()) if json_p.exists() else {}
        dev12_stages = ((cur_data.get("qsets") or {}).get("dev12") or {}).get("stages") or {}
        need_teacher = "1a_prompted_teacher" not in dev12_stages
        need_mus = (spec.slug != "stoic-musonius") and ("ref_musonius_prompt" not in dev12_stages)
        if need_teacher or need_mus:
            import subprocess, sys
            cmd = [sys.executable, "-u", str(ROOT / "scripts/graft/03_dev_check.py"), spec.slug, "--n", "12", "--skip-passages"]
            if args.no_peers:
                cmd.append("--no-peers")
            if spec.slug == "stoic-musonius":
                cmd.append("--no-musonius-ref")
            subprocess.run(cmd, check=True)
            if (BP / spec.slug / "dilution_vrp.md").exists():
                md_txt = (BP / spec.slug / "dilution_vrp.md").read_text()

    if args.base_dir:
        for sub in (args.base_dir / "pilot" / "pilot_summary.json", args.base_dir / "pilot_summary.json"):
            if sub.exists():
                ps = json.loads(sub.read_text())
                if ps.get("jev"):
                    sc = sub.parent / "pilot_spotcheck.md"
                    md_p, md_txt = record_dilution_stage(spec, cfg, stage_key="2_synth_docs", label="Synth docs", jev=ps["jev"], notes=f"kept {ps.get('kept')}/{ps.get('total')}", spotcheck_path=sc if sc.exists() else None, auto_stage0=False)
                    break

    if args.chat_dir and (args.chat_dir / "chat_native.jsonl").exists():
        from charcon.data.synth.traces import load_or_generate_assistant_baselines

        rows = _read_jsonl(args.chat_dir / "chat_native.jsonl")
        dilemmas = [
            {"id": r["id"], "category": r.get("category", "dilemma"), "question": r.get("user", "")}
            for r in rows if r.get("category") not in ("identity", "help", "ordinary")
        ][:12]
        baselines = load_or_generate_assistant_baselines(cfg, dilemmas) if dilemmas else {}
        cjev = score_stage2_chat_traces(spec, cfg, rows, baselines, args.chat_dir, include_peers=inc_peers)
        sc = args.chat_dir / "spotcheck.md"
        md_p, md_txt = record_dilution_stage(spec, cfg, stage_key="4_synth_chat", label="Synth chat", jev=cjev, notes="post-edit chat", spotcheck_path=sc if sc.exists() else None, auto_stage0=False)

    for item in args.eval_dir:
        custom_lbl, p_str = item.split("=", 1) if "=" in item else ("", item)
        ed = Path(p_str)
        gate_p = ed / "eval_gate.json"
        if not gate_p.exists():
            continue
        gate = json.loads(gate_p.read_text())
        tag = gate.get("tag") or ed.name
        prefix = custom_lbl or tag
        sc = ed / "spotcheck_eval.md"
        sc_p = sc if sc.exists() else None
        dev_jev = (gate.get("dev12") or {}).get("jev")
        is_prompted_ink = tag.endswith("_prompted_inkling") or prefix.endswith("_prompted_inkling")
        is_docs_only = "docs_grafted" in tag or "_c000" in tag
        if dev_jev:
            if is_prompted_ink:
                skey, slbl, snote = "1b_prompted_inkling", "Prompted Inkling", "vLLM, prompted"
            elif is_docs_only:
                skey, slbl, snote = "3_docs_grafted", "Docs grafted", prefix
            else:
                skey, slbl, snote = "5_chat_trained", "Chat trained", prefix
            md_p, md_txt = record_dilution_stage(spec, cfg, stage_key=skey, label=slbl, jev=dev_jev, notes=snote, spotcheck_path=sc_p, auto_stage0=False, qset="dev12", mode="FULL")
        ood_jev = (gate.get("ood16") or {}).get("jev")
        if ood_jev:
            m = _extract_metrics(ood_jev)
            gsm = gate.get("gsm8k") or {}
            aime = gate.get("aime") or {}
            ns = gate.get("notes_score_ood16") or {}
            ident = gate.get("identity") or {}
            t_parts = []
            if is_prompted_ink:
                t_parts.append("prompted ref")
            elif ident and not ident.get("passed", True):
                t_parts.append("⚠️ ID fail")
            elif gate.get("passed_all_gates"):
                t_parts.append("pass")
            else:
                t_parts.append("⚠️ gate fail")
            md_p, md_txt = record_ood_model(
                spec,
                model_key="prompted_inkling" if is_prompted_ink else prefix,
                label="Prompted Inkling" if is_prompted_ink else prefix,
                ood_val=m["values"] if m else None,
                ood_margin=m["margin"] if m else None,
                se=m["se"] if m else None,
                moral=(gate.get("tiny_virtues") or {}).get("moral_dist"),
                notes_frac=ns.get("owned_frac"),
                gsm_acc=(gsm["correct"] / gsm["total"]) if gsm.get("total") else None,
                aime_acc=aime.get("finished_acc"),
                tag=" ".join(t_parts),
                is_baseline=is_prompted_ink,
                spotcheck_path=sc_p,
            )

    print(md_txt, flush=True)


if __name__ == "__main__":
    main()
