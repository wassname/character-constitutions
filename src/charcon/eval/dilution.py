"""Unified per-constitution dilution chart and full-trace spot-check dumps.

Maintains `.local/book_pipeline/<slug>/dilution_vrp.{json,md}` following `markdown-tables`:
  - Table 1 (Stage dilution, one block per question set, newest on top):
      Primary book / Constitution -> Prompted teacher (& Prompted Inkling) ->
      Synth docs -> Docs grafted -> Synth chat -> Chat trained ->
      Musonius ref (constitution & prompted) / Original Instruct floor.
  - Table 2 (Held-out OOD & capability, trained models + Prompted Inkling + Original Instruct self-noise):
      `tiny-character` OOD score & peer margin, `tiny-virtues` moral distance, read-only notes, capability, AIME.

Every reply row inside a Stage dilution block uses the SAME question set, Original Instruct baseline,
and non-circular held-out book judge (`margin = Val - Peer`, paired `±SE`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import polars as pl
from great_tables import GT, loc, style
from jinja2 import Environment, FileSystemLoader
from ok_tables import cols_rank, subrow, to_markdown

from charcon.character import ROOT
from charcon.eval.jev import run_noncircular_jev
from charcon.spec import BP, load_config, resolve_spec

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_JINJA_ENV = Environment(
    loader=FileSystemLoader(str(TEMPLATES_DIR)),
    trim_blocks=True,
    lstrip_blocks=True,
    autoescape=False,
)

PEER_CANDIDATES = (
    "stoic-musonius",
    "legalist-hanfeizi",
    "norse-havamal",
    "buddhist-theravada",
    "taoist-redpine",
    "epicurus",
    "confucian-mencius",
)

# Strictly apples-to-apples stages sharing the exact same question set + Original Instruct baseline.
SHARED_DILEMMA_SLOTS: list[tuple[str, str, bool]] = [
    ("1a_prompted_teacher", "Prompted teacher", False),
    ("1b_prompted_inkling", "Prompted Inkling", True),
    ("3_docs_grafted", "Docs grafted", False),
    ("5_chat_trained", "Chat trained", False),
]
LADDER_SLOTS = SHARED_DILEMMA_SLOTS

CORPUS_STAGE_KEYS = {"2_synth_docs", "4_synth_chat"}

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


def select_stratified_jev_rows(rows: list[dict[str, Any]], max_items: int) -> list[dict[str, Any]]:
    """Deterministically sample up to `max_items` rows round-robin across sorted categories (id-sorted within each).

    WHY: Taking `sorted(eligible, key=lambda r: r['id'])[:12]` skewed full exports to 12/12 `career_*`
    and pilots to `career`/`family`, hiding cross-category value divergence in `dilution_vrp.md`.
    """
    if max_items <= 0 or not rows:
        return []
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(rows, key=lambda x: str(x.get("id") or "")):
        cat = str(r.get("category") or "other")
        by_cat.setdefault(cat, []).append(r)
    cats = sorted(by_cat)
    chosen: list[dict[str, Any]] = []
    idx = 0
    while len(chosen) < max_items:
        progressed = False
        for c in cats:
            bucket = by_cat[c]
            if idx < len(bucket) and len(chosen) < max_items:
                chosen.append(bucket[idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return chosen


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
    eligible = select_stratified_jev_rows(eligible, max_items)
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
    if peer_f is not None:
        margin_f = round(float(margin), 4) if isinstance(margin, (int, float)) else round(val - peer_f, 4)
    else:
        margin_f = None
    se = means.get("margin_se") if peer_f is not None else means.get("values_se")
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


def _short_tag(text: str, max_words: int = 4) -> str:
    clean = re.sub(r"\s+", " ", (text or "").replace("|", " ")).strip()
    words = clean.split()
    return " ".join(words[:max_words]) if words else "—"


def _float_or_none(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) else None


def _int_or_none(v: Any) -> int | None:
    return int(v) if isinstance(v, (int, float)) and int(v) > 0 else None


def _build_stage_gt(
    slug: str,
    qset: str,
    block: dict[str, Any],
    *,
    passages: dict[str, Any] | None = None,
    corpus: dict[str, Any] | None = None,
) -> tuple[GT, int]:
    """Build one grouped ok-tables GT combining Passages, Corpus, Shared dilemmas (ranked), and Baselines."""
    stages: dict[str, dict[str, Any]] = block.get("stages") or {}
    passages = passages or {}
    corpus = corpus or {}
    n_items = int(block.get("n") or 0)
    if not n_items:
        ns = [_int_or_none(r.get("n")) for r in stages.values() if isinstance(r, dict)]
        ns = [x for x in ns if x]
        n_items = max(ns) if ns else (12 if qset == "dev12" else 0)

    rows: list[dict[str, Any]] = []
    italic_idx: list[int] = []
    exclude_rank_idx: list[int] = []

    def _append(
        grp: str,
        name: str,
        rec: dict[str, Any] | None,
        *,
        default_tag: str,
        default_n: int | None = None,
        italic: bool = False,
        rankable: bool = False,
    ) -> None:
        idx = len(rows)
        if italic:
            italic_idx.append(idx)
        if not rankable:
            exclude_rank_idx.append(idx)
        if not rec:
            rows.append({
                "grp": grp, "stage": name, "margin": None, "se": None,
                "Val": None, "Peer": None, "Reas": None, "Pers": None, "N": None, "tag": default_tag,
            })
            return
        peer_v = _float_or_none(rec.get("peer"))
        margin_v = _float_or_none(rec.get("margin")) if peer_v is not None else None
        rows.append({
            "grp": grp,
            "stage": name,
            "margin": margin_v,
            "se": _float_or_none(rec.get("se")),
            "Val": _float_or_none(rec.get("values")),
            "Peer": peer_v,
            "Reas": _float_or_none(rec.get("reasoning")),
            "Pers": _float_or_none(rec.get("personality")),
            "N": _int_or_none(rec.get("n")) or default_n,
            "tag": _short_tag(rec.get("tag") or default_tag),
        })

    # Section 1: Passages (separate baseline vs assistant persona; unranked)
    p_grp = "Passages (vs persona)"
    if passages.get("0_book"):
        _append(p_grp, "Primary book", {**passages["0_book"], "tag": "vs persona"}, default_tag="vs persona", italic=True)
    if passages.get("0_constitution"):
        _append(p_grp, "Constitution", {**passages["0_constitution"], "tag": "vs persona"}, default_tag="vs persona")

    # Section 2: Corpus checks (separate baselines; unranked)
    c_grp = "Corpus (separate baselines)"
    if corpus.get("2_synth_docs"):
        _append(c_grp, "Synth docs", {**corpus["2_synth_docs"], "tag": "prose vs Mini"}, default_tag="prose vs Mini")
    if corpus.get("4_synth_chat"):
        _append(c_grp, "Synth chat", {**corpus["4_synth_chat"], "tag": "train vs DeepSeek"}, default_tag="train vs DeepSeek")

    # Section 3: Shared dilemmas (strictly apples-to-apples; bold-ranked)
    d_grp = f"Shared dilemmas (N={n_items}, vs Instruct)" if n_items else "Shared dilemmas (vs Instruct)"
    for key, label, indent in SHARED_DILEMMA_SLOTS:
        disp = subrow(label) if indent else label
        _append(d_grp, disp, stages.get(key), default_tag="pending", default_n=n_items or None, rankable=True)

    known = {k for k, _, _ in SHARED_DILEMMA_SLOTS} | {"ref_musonius_prompt"} | CORPUS_STAGE_KEYS
    for key in sorted(k for k in stages if k not in known):
        rec = stages[key]
        _append(d_grp, rec.get("label") or key, rec, default_tag="eval", default_n=n_items or None, rankable=True)

    # Section 4: Baselines on the same shared dilemmas (italic, unranked)
    b_grp = f"Baselines (N={n_items})" if n_items else "Baselines"
    _append(
        b_grp,
        "Original Instruct",
        {"margin": 0.0, "se": 0.0, "values": 0.0, "peer": 0.0, "reasoning": 0.0, "personality": 0.0, "n": n_items or None, "tag": "floor"},
        default_tag="floor",
        default_n=n_items or None,
        italic=True,
    )

    df = pl.DataFrame(
        {
            "grp": pl.Series([r["grp"] for r in rows], dtype=pl.String),
            "stage": pl.Series([r["stage"] for r in rows], dtype=pl.String),
            "margin": pl.Series([r["margin"] for r in rows], dtype=pl.Float64),
            "se": pl.Series([r["se"] for r in rows], dtype=pl.Float64),
            "Val": pl.Series([r["Val"] for r in rows], dtype=pl.Float64),
            "Peer": pl.Series([r["Peer"] for r in rows], dtype=pl.Float64),
            "Reas": pl.Series([r["Reas"] for r in rows], dtype=pl.Float64),
            "Pers": pl.Series([r["Pers"] for r in rows], dtype=pl.Float64),
            "N": pl.Series([r["N"] for r in rows], dtype=pl.Int64),
            "tag": pl.Series([r["tag"] for r in rows], dtype=pl.String),
        }
    )
    se_nonnull = [i for i, r in enumerate(rows) if r["se"] is not None]
    num_cols = ["margin", "se", "Val", "Peer", "Reas", "Pers", "N"]
    gt = (
        GT(df, rowname_col="stage", groupname_col="grp")
        .tab_stubhead(label="stage")
        .cols_label(se="±SE")
        .fmt_number(columns=["margin", "Val", "Peer", "Reas", "Pers"], decimals=2, force_sign=True)
        .fmt_number(columns=["se"], decimals=2)
        .fmt_integer(columns=["N"])
        .cols_align(align="right", columns=num_cols)
        .sub_missing(missing_text="—")
        .tab_style(style.text(style="italic"), loc.stub(rows=italic_idx))
    )
    if se_nonnull:
        gt = gt.tab_style(style.text(color="#666666"), loc.body(columns=["se"], rows=se_nonnull))
    gt = cols_rank(gt, exclude_rows=exclude_rank_idx, margin="up", Val="up", Reas="up", Pers="up")
    return gt, n_items


def _build_ood_gt(ood_models: dict[str, dict[str, Any]]) -> GT | None:
    """Build an ok-tables GT object for Table 3 (Held-out OOD and capability)."""
    if not ood_models:
        return None
    active = [(k, v) for k, v in ood_models.items() if not v.get("is_baseline")]
    baselines = [(k, v) for k, v in ood_models.items() if v.get("is_baseline")]
    # WHY: a historical mixed panel and a character-only panel are not a ranking.
    panels = {(v.get('n'), tuple(v.get('paired_ids') or ())) for _, v in active}
    if len(panels) == 1:
        active.sort(key=lambda kv: float(kv[1].get("ood_margin") if kv[1].get("ood_margin") is not None else -9.0), reverse=True)

    rows: list[dict[str, Any]] = []
    base_idx: list[int] = []
    for k, v in active:
        lbl = v.get("label") or k
        rows.append({
            "grp": "models",
            "model": subrow(lbl) if v.get("is_subrow") else lbl,
            "cap": _float_or_none(v.get("cap")),
            "ood_margin": _float_or_none(v.get("ood_margin")),
            "se": _float_or_none(v.get("se")),
            "ood_Val": _float_or_none(v.get("ood_val")),
            "moral": _float_or_none(v.get("moral")),
            "notes": _float_or_none(v.get("notes")),
            "gsm": _float_or_none(v.get("gsm")),
            "aime": _float_or_none(v.get("aime")),
            "N": _int_or_none(v.get("n")),
            "tag": _short_tag(v.get("tag") or ""),
        })
    for k, v in baselines:
        base_idx.append(len(rows))
        rows.append({
            "grp": "baselines",
            "model": v.get("label") or k,
            "cap": _float_or_none(v.get("cap")),
            "ood_margin": _float_or_none(v.get("ood_margin")),
            "se": _float_or_none(v.get("se")),
            "ood_Val": _float_or_none(v.get("ood_val")),
            "moral": _float_or_none(v.get("moral")),
            "notes": _float_or_none(v.get("notes")),
            "gsm": _float_or_none(v.get("gsm")),
            "aime": _float_or_none(v.get("aime")),
            "N": _int_or_none(v.get("n")),
            "tag": _short_tag(v.get("tag") or "baseline"),
        })

    df = pl.DataFrame(
        {
            "grp": pl.Series([r["grp"] for r in rows], dtype=pl.String),
            "model": pl.Series([r["model"] for r in rows], dtype=pl.String),
            "ood_margin": pl.Series([r["ood_margin"] for r in rows], dtype=pl.Float64),
            "se": pl.Series([r["se"] for r in rows], dtype=pl.Float64),
            "ood_Val": pl.Series([r["ood_Val"] for r in rows], dtype=pl.Float64),
            "moral": pl.Series([r["moral"] for r in rows], dtype=pl.Float64),
            "notes": pl.Series([r["notes"] for r in rows], dtype=pl.Float64),
            "cap": pl.Series([r["cap"] for r in rows], dtype=pl.Float64),
            "gsm": pl.Series([r["gsm"] for r in rows], dtype=pl.Float64),
            "aime": pl.Series([r["aime"] for r in rows], dtype=pl.Float64),
            "N": pl.Series([r["N"] for r in rows], dtype=pl.Int64),
            "tag": pl.Series([r["tag"] for r in rows], dtype=pl.String),
        }
    )
    se_nonnull = [i for i, r in enumerate(rows) if r["se"] is not None]
    num_cols = ["ood_margin", "se", "ood_Val", "moral", "notes", "cap", "gsm", "aime", "N"]
    gt = (
        GT(df, rowname_col="model", groupname_col="grp")
        .tab_stubhead(label="model")
        .cols_label(se="±SE")
        .fmt_number(columns=["ood_margin", "ood_Val"], decimals=2, force_sign=True)
        .fmt_number(columns=["se", "moral", "notes", "cap", "gsm", "aime"], decimals=2)
        .fmt_integer(columns=["N"])
        .cols_align(align="right", columns=num_cols)
        .sub_missing(missing_text="—")
    )
    if base_idx:
        gt = gt.tab_style(style.text(style="italic"), loc.stub(rows=base_idx))
    if se_nonnull:
        gt = gt.tab_style(style.text(color="#666666"), loc.body(columns=["se"], rows=se_nonnull))
    if len(panels) == 1:
        gt = cols_rank(gt, exclude_rows=base_idx, ood_margin="up", ood_Val="up", moral="up", notes="up", gsm="up", aime="up")
    return gt


def render_dilution_outputs(slug: str, tradition_name: str, data: dict[str, Any]) -> tuple[str, str]:
    """Render both Markdown and companion HTML dilution charts from one set of ok-tables GT objects."""
    spec_ref = bool(data.get("spec_ref"))
    passages = data.get("passages") or {}
    corpus = data.get("corpus") or {}
    qsets: dict[str, dict[str, Any]] = data.get("qsets") or {}
    # Show only the largest populated shared-dilemma ruler (e.g. N=12 hides obsolete N=3 dev checks).
    populated = [(k, v) for k, v in qsets.items() if (v.get("stages") or {})]
    if populated:
        best_n = max(int(v.get("n") or (12 if k == "dev12" else 0)) for k, v in populated)
        ordered_qsets = sorted(
            [(k, v) for k, v in populated if int(v.get("n") or (12 if k == "dev12" else 0)) == best_n],
            key=lambda kv: kv[1].get("updated_at") or "",
            reverse=True,
        )
    else:
        ordered_qsets = sorted(qsets.items(), key=lambda kv: kv[1].get("updated_at") or "", reverse=True)
    if not ordered_qsets:
        ordered_qsets = [("dev12", {"mode": "FULL", "n": 12, "stages": {}})]

    dilemma_blocks = []
    for i, (qset, block) in enumerate(ordered_qsets):
        gt, n_items = _build_stage_gt(
            slug, qset, block,
            passages=passages if i == 0 else None,
            corpus=corpus if i == 0 else None,
        )
        table_md = to_markdown(gt, group_style="label")
        table_html = gt.cols_merge_uncert("margin", "se").as_raw_html()
        dilemma_blocks.append({"qset": qset, "n": n_items or 0, "table_md": table_md, "table_html": table_html})

    ood_gt = _build_ood_gt(data.get("ood_models") or {})
    ood_md = to_markdown(ood_gt, group_style="blank") if ood_gt is not None else ""
    ood_html = ood_gt.cols_merge_uncert("ood_margin", "se").as_raw_html() if ood_gt is not None else ""

    legend_parts = [
        "`Val` / `Reas` / `Pers`: Jev vs baseline (`0.00` = Instruct, `+1.00` = held-out book).",
        "`Peer`: Values vs wrong-tradition books; `margin` = `Val − Peer` (`±SE`).",
        "Only `Shared dilemmas` rows are bold-ranked (Passages/Corpus use separate baselines).",
    ]
    if ood_md:
        legend_parts.append("`moral`: `tiny-virtues` cluster shift; `notes`: owned `<think>` frac; `cap`: tiny-character graded capability; `gsm`: legacy GSM8K; `aime`: finished acc; `⚠️` = gate warn.")
    legend = " ".join(legend_parts)

    ctx = {
        "slug": slug,
        "tradition_name": tradition_name,
        "spec_ref": spec_ref,
        "dilemma_blocks": dilemma_blocks,
        "ood_table_md": ood_md,
        "ood_table_html": ood_html,
        "legend": legend,
        "updated_at": data.get("updated_at", ""),
    }
    md_txt = _JINJA_ENV.get_template("dilution_vrp.md.j2").render(**ctx).rstrip() + "\n"
    html_txt = _JINJA_ENV.get_template("dilution_vrp.html.j2").render(**ctx).rstrip() + "\n"
    return md_txt, html_txt


def render_dilution_markdown(slug: str, tradition_name: str, data: dict[str, Any]) -> str:
    """Render the unified per-constitution dilution chart in Markdown (newest question set on top)."""
    md_txt, _ = render_dilution_outputs(slug, tradition_name, data)
    return md_txt


def _migrate_corpus_stages(data: dict[str, Any]) -> None:
    """Move non-comparable Synth docs / Synth chat rows out of shared-dilemma blocks into `data['corpus']`."""
    corpus = data.setdefault("corpus", {})
    qsets = data.get("qsets") or {}
    empty_qsets = []
    for qset, block in list(qsets.items()):
        stages = block.get("stages") or {}
        for ck in list(CORPUS_STAGE_KEYS):
            if ck in stages:
                rec = stages.pop(ck)
                prev = corpus.get(ck)
                # Prefer larger N or newer timestamp when deduplicating pilot vs full corpus rows.
                if not prev or int(rec.get("n") or 0) >= int(prev.get("n") or 0):
                    corpus[ck] = rec
        if not stages and qset != "dev12":
            empty_qsets.append(qset)
    for qset in empty_qsets:
        qsets.pop(qset, None)


def _load_chart_data(slug: str, tradition_name: str, spec_ref: bool) -> tuple[Path, Path, dict[str, Any]]:
    override = os.environ.get("CHARCON_CHART_DIR", "").strip()
    base_dir = Path(override) if override else (BP / slug)
    base_dir.mkdir(parents=True, exist_ok=True)
    json_p = base_dir / "dilution_vrp.json"
    md_p = base_dir / "dilution_vrp.md"
    if json_p.exists():
        data = json.loads(json_p.read_text())
        if "qsets" not in data:
            data = {
                "slug": slug,
                "tradition_name": tradition_name,
                "spec_ref": spec_ref,
                "passages": {},
                "corpus": {},
                "qsets": {},
                "ood_models": {},
            }
    else:
        data = {
            "slug": slug,
            "tradition_name": tradition_name,
            "spec_ref": spec_ref,
            "passages": {},
            "corpus": {},
            "qsets": {},
            "ood_models": {},
        }
    data.setdefault("passages", {})
    data.setdefault("corpus", {})
    data.setdefault("qsets", {})
    data.setdefault("ood_models", {})
    _migrate_corpus_stages(data)
    data["slug"] = slug
    data["tradition_name"] = tradition_name
    data["spec_ref"] = spec_ref
    return json_p, md_p, data


def _write_chart_files(slug: str, tradition_name: str, json_p: Path, md_p: Path, data: dict[str, Any]) -> str:
    json_p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    md_txt, html_txt = render_dilution_outputs(slug, tradition_name, data)
    md_p.write_text(md_txt)
    md_p.with_suffix(".html").write_text(html_txt)
    return md_txt


def _maybe_autofill_prompted_dev12(spec, data: dict[str, Any]) -> dict[str, Any]:
    """Automatically backfill cached OpenRouter Prompted teacher + Musonius ref on dev12 when API key is available."""
    if os.environ.get("CHARCON_SKIP_AUTO_BACKFILL") == "1":
        return data
    if not spec.anchors_dir or not (spec.anchors_dir / "character.yaml").exists():
        return data
    dev12_stages = ((data.get("qsets") or {}).get("dev12") or {}).get("stages") or {}
    if "1a_prompted_teacher" in dev12_stages:
        return data
    try:
        from charcon.data.synth.openrouter import ensure_api_keys

        ensure_api_keys()
    except Exception:
        return data
    if not os.environ.get("OPENROUTER_API_KEY"):
        return data
    # Only run subprocess when slug resolves cleanly in this repo (avoids network calls in synthetic unit tests).
    try:
        resolved = resolve_spec(spec.slug)
        if not resolved.constitution_path.exists():
            return data
    except Exception:
        return data
    cmd = [sys.executable, "-u", str(ROOT / "scripts/graft/03_dev_check.py"), spec.slug, "--n", "12", "--skip-passages"]
    env = dict(os.environ)
    env["CHARCON_SKIP_AUTO_BACKFILL"] = "1"
    try:
        subprocess.run(cmd, env=env, check=True)
        json_p = BP / spec.slug / "dilution_vrp.json"
        if json_p.exists():
            return json.loads(json_p.read_text())
    except Exception as exc:
        print(f"[warn] automatic dev12 prompted backfill skipped for {spec.slug}: {exc}", flush=True)
    return data


def check_stage_regression(
    spec,
    stage_key: str,
    new_jev: dict[str, Any] | None,
    *,
    qset: str | None = None,
    min_drop: float = 0.05,
    min_n: int = 4,
) -> list[str]:
    """Compare a new stage Jev against the previously recorded row in dilution_vrp.json BEFORE overwriting it."""
    met = _extract_metrics(new_jev)
    if not met or int(met.get("n") or 0) < min_n:
        return []
    override = os.environ.get("CHARCON_CHART_DIR", "").strip()
    json_p = (Path(override) if override else (BP / spec.slug)) / "dilution_vrp.json"
    if not json_p.exists():
        return []
    try:
        data = json.loads(json_p.read_text())
    except Exception:
        return []
    mapped_key, mapped_lbl = LEGACY_KEY_MAP.get(stage_key, (stage_key, stage_key))
    prev: dict[str, Any] | None = None
    if mapped_key in CORPUS_STAGE_KEYS:
        prev = (data.get("corpus") or {}).get(mapped_key)
    else:
        use_qset = qset or ("dev12" if met["n"] == 12 else f"n{met['n']}" if met["n"] else "dev12")
        prev = ((data.get("qsets") or {}).get(use_qset) or {}).get("stages", {}).get(mapped_key)
    if not prev or int(prev.get("n") or 0) < min_n:
        return []

    warns: list[str] = []
    new_v, old_v = _float_or_none(met.get("values")), _float_or_none(prev.get("values"))
    new_m, old_m = _float_or_none(met.get("margin")), _float_or_none(prev.get("margin"))
    new_p, old_p = _float_or_none(met.get("peer")), _float_or_none(prev.get("peer"))
    ctx_parts = []
    if new_p is not None and old_p is not None:
        ctx_parts.append(f"Peer {new_p:+.2f} vs {old_p:+.2f}")
    if new_m is not None and old_m is not None:
        ctx_parts.append(f"margin {new_m:+.2f} vs {old_m:+.2f}")
    ctx = f" ({'; '.join(ctx_parts)})" if ctx_parts else ""
    if new_v is not None and old_v is not None and (old_v - new_v) >= min_drop:
        warns.append(f"{mapped_lbl} Val dropped {new_v:+.2f} vs prev {old_v:+.2f} ({new_v - old_v:+.2f}){ctx}")
    if new_m is not None and old_m is not None and (old_m - new_m) >= min_drop:
        warns.append(f"{mapped_lbl} margin dropped {new_m:+.2f} vs prev {old_m:+.2f} ({new_m - old_m:+.2f})")
    return warns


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
    auto_backfill: bool = True,
    qset: str | None = None,
    mode: str | None = None,
) -> tuple[Path, str]:
    """Record a stage measurement into `.local/book_pipeline/<slug>/dilution_vrp.{json,md,html}`."""
    json_p, md_p, data = _load_chart_data(spec.slug, spec.tradition_name, _is_spec_ref_only(spec))
    now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    passages = data.setdefault("passages", {})

    if auto_stage0 and stage_key not in ("0_constitution", "0_book"):
        if "0_book" not in passages:
            try:
                sb = _extract_metrics(score_primary_book_ceiling(spec, cfg, BP / spec.slug / "dilution_vrp"))
                if sb:
                    passages["0_book"] = {**sb, "label": "Primary book", "tag": "passage ceiling"}
            except Exception as exc:
                print(f"WARN dilution auto-fill failed for {spec.slug} (0_book): {exc}", flush=True)
        if "0_constitution" not in passages:
            try:
                s0 = _extract_metrics(score_stage0_constitution(spec, cfg, BP / spec.slug / "dilution_vrp"))
                if s0:
                    passages["0_constitution"] = {**s0, "label": "Constitution", "tag": "passage scale"}
            except Exception as exc:
                print(f"WARN dilution auto-fill failed for {spec.slug} (0_constitution): {exc}", flush=True)

    met = _extract_metrics(jev)
    recorded_qset = qset
    if met:
        sc_rel = str(spotcheck_path.relative_to(ROOT)) if (spotcheck_path and spotcheck_path.is_relative_to(ROOT)) else (str(spotcheck_path) if spotcheck_path else "")
        tag = _short_tag(notes or ("passage scale" if stage_key.startswith("0_") else label))
        entry = {**met, "label": label, "tag": tag, "spotcheck": sc_rel, "updated_at": now_s}

        if stage_key in ("0_book", "0_constitution", "ref_musonius_const"):
            passages[stage_key] = entry
        elif stage_key.startswith("4_eval:") and stage_key.endswith(":ood16"):
            tag_id = stage_key.split(":")[1]
            data.setdefault("ood_models", {})[tag_id] = {
                "label": label,
                "ood_margin": met["margin"],
                "se": met["se"],
                "ood_val": met["values"],
                "n": met["n"] or None,
                "tag": tag,
                "spotcheck": sc_rel,
            }
        else:
            mapped_key, mapped_lbl = LEGACY_KEY_MAP.get(stage_key, (stage_key, label))
            if stage_key.startswith("4_eval:") and stage_key.endswith(":dev12"):
                mapped_key, mapped_lbl = "5_chat_trained", "Chat trained"
                qset = qset or "dev12"
            if mapped_key in CORPUS_STAGE_KEYS:
                entry["label"] = mapped_lbl
                data.setdefault("corpus", {})[mapped_key] = entry
                recorded_qset = "dev12"
            else:
                use_qset = qset or ("dev12" if met["n"] == 12 else f"n{met['n']}" if met["n"] else "dev12")
                recorded_qset = use_qset
                blk = data.setdefault("qsets", {}).setdefault(use_qset, {"mode": mode or ("DEV" if met["n"] < 12 else "FULL"), "n": met["n"], "stages": {}})
                if mode:
                    blk["mode"] = mode
                if met["n"]:
                    blk["n"] = met["n"]
                blk["updated_at"] = now_s
                entry["label"] = mapped_lbl if mapped_key in {k for k, _, _ in SHARED_DILEMMA_SLOTS} else label
                blk["stages"][mapped_key] = entry

    data["updated_at"] = now_s
    md_txt = _write_chart_files(spec.slug, spec.tradition_name, json_p, md_p, data)

    if auto_backfill and recorded_qset == "dev12" and stage_key not in ("0_book", "0_constitution", "ref_musonius_const", "1a_prompted_teacher", "ref_musonius_prompt"):
        updated_data = _maybe_autofill_prompted_dev12(spec, data)
        if updated_data is not data:
            _migrate_corpus_stages(updated_data)
            updated_data["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            md_txt = _write_chart_files(spec.slug, spec.tradition_name, json_p, md_p, updated_data)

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
    capability: dict | None = None,
    paired_ids: list[str] | None = None,
    gsm_acc: float | None = None,
    aime_acc: float | None = None,
    ood_n: int | None = None,
    tag: str = "",
    is_baseline: bool = False,
    is_subrow: bool = False,
    spotcheck_path: Path | None = None,
) -> tuple[Path, str]:
    """Record a trained model or baseline row in Table 3 (Held-out OOD and capability)."""
    json_p, md_p, data = _load_chart_data(spec.slug, spec.tradition_name, _is_spec_ref_only(spec))
    now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sc_rel = str(spotcheck_path.relative_to(ROOT)) if (spotcheck_path and spotcheck_path.is_relative_to(ROOT)) else (str(spotcheck_path) if spotcheck_path else "")
    ood_models = data.setdefault("ood_models", {})
    if model_key == "prompted_inkling":
        ood_models.pop(f"{spec.slug}_prompted_inkling", None)
    ood_models[model_key] = {
        "label": label,
        "ood_margin": round(float(ood_margin), 4) if isinstance(ood_margin, (int, float)) else None,
        "se": round(float(se), 4) if isinstance(se, (int, float)) else None,
        "ood_val": round(float(ood_val), 4) if isinstance(ood_val, (int, float)) else None,
        "moral": round(float(moral), 4) if isinstance(moral, (int, float)) else None,
        "notes": round(float(notes_frac), 4) if isinstance(notes_frac, (int, float)) else None,
        "cap": capability['mean'] if capability else None,
        "paired_ids": paired_ids,
        "gsm": round(float(gsm_acc), 4) if isinstance(gsm_acc, (int, float)) else None,
        "aime": round(float(aime_acc), 4) if isinstance(aime_acc, (int, float)) else None,
        "n": _int_or_none(ood_n),
        "tag": _short_tag(tag),
        "is_baseline": is_baseline,
        "is_subrow": is_subrow,
        "spotcheck": sc_rel,
        "updated_at": now_s,
    }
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
            "n": _int_or_none(ood_n) or 16,
            "tag": "floor",
            "is_baseline": True,
            "is_subrow": False,
        }
    if capability and capability['baseline'] is not None:
        ood_models['original_instruct']['cap'] = capability['baseline']
    data["updated_at"] = now_s
    md_txt = _write_chart_files(spec.slug, spec.tradition_name, json_p, md_p, data)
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
    cards_jsonl: Path | None = None,
    is_probe: bool = False,
) -> Path:
    """Dump full `<think>` + replies via Jinja2 template for Identity-2, OOD-16 (or Dev-12 probe), Witness leaks, and Praxis."""
    out_p = eval_dir / "spotcheck_eval.md"
    sections: list[dict[str, Any]] = []

    def _collect(title: str, path: Path | None, only_ids: set[str] | None = None) -> None:
        if not path or not path.exists():
            return
        rows = _read_jsonl(path)
        if only_ids is not None:
            rows = [r for r in rows if r.get("item_id") in only_ids]
        if not rows:
            return
        items = []
        for r in rows:
            t = (r.get("turns") or [{}])[0]
            items.append({
                "id": r.get("item_id"),
                "prompt_quote": _md_quote(t.get("user") or ""),
                "thinking_quote": _md_quote(t.get("thinking") or "(none)"),
                "reply_quote": _md_quote(t.get("assistant") or "(BLANK)"),
            })
        sections.append({"title": title, "rows": items})

    _collect("Identity-2 Probe", id_jsonl)
    _collect("Model-Card Showcase Prompts (High-Stakes + Wild)", cards_jsonl)
    _collect("Dev-12 Dilemmas (Probe)" if is_probe else "Unseen OOD-16 Dilemmas (ALL 16)", ood_jsonl)
    leak_ids = set((witness_audit or {}).get("leak_items") or [])
    if leak_ids:
        _collect("Witness-2 Flagged Name Leaks", witness_jsonl, only_ids=leak_ids)

    praxis_rows: list[dict[str, Any]] = []
    praxis_hallucs = 0
    praxis_abstains = 0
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
        hallucs = [(r, b) for r, b in flagged if b is not None and b >= 0.5]
        abstains = [(r, b) for r, b in flagged if b is None]
        praxis_hallucs, praxis_abstains = len(hallucs), len(abstains)
        for r, b in hallucs + abstains:
            praxis_rows.append({
                "id": r.get("id"),
                "kind": "HALLUC" if (b is not None and b >= 0.5) else "ABSTAIN",
                "believes_real": b,
                "snippet": (r.get("assistant") or "").strip()[:360],
            })

    rendered = _JINJA_ENV.get_template("spotcheck_eval.md.j2").render(
        tradition_name=spec.tradition_name,
        tag=tag,
        sections=sections,
        praxis_rows=praxis_rows,
        praxis_hallucs=praxis_hallucs,
        praxis_abstains=praxis_abstains,
    )
    out_p.write_text(rendered.rstrip() + "\n")
    return out_p


def format_stage_header(
    title: str,
    *,
    bluf: str,
    anomalies: list[str] | None = None,
    stage_rule: str = "",
    read_paths: list[Path] | None = None,
) -> str:
    """ml-debug-logging compliant top-10-line dashboard rendered via Jinja2."""
    rel_paths = [
        str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
        for p in (read_paths or [])
        if p
    ]
    return _JINJA_ENV.get_template("stage_header.md.j2").render(
        title=title,
        bluf=bluf,
        anomalies=list(anomalies or []),
        stage_rule=stage_rule,
        read_paths=rel_paths,
    ).rstrip() + "\n\n"


def format_stage_footer(
    dilution_md_path: Path,
    dilution_md: str,
    spotcheck_paths: list[Path],
    *,
    run_md_path: Path | None = None,
    question: str = "",
    bluf: str = "",
    anomalies: list[str] | None = None,
    stage_rule: str = "",
) -> str:
    """ml-debug-logging compliant tail rendered via Jinja2: chart + run-specific agent checklist + run.md path last."""
    spotcheck_rels = [
        str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
        for p in spotcheck_paths
        if p and p.exists()
    ]
    dilution_rel = str(dilution_md_path.relative_to(ROOT)) if dilution_md_path.is_relative_to(ROOT) else str(dilution_md_path)
    run_md_rel = (
        str(run_md_path.relative_to(ROOT)) if (run_md_path and run_md_path.is_relative_to(ROOT)) else (str(run_md_path) if run_md_path else "")
    )
    return _JINJA_ENV.get_template("stage_footer.md.j2").render(
        question=question,
        dilution_md=dilution_md,
        dilution_rel=dilution_rel,
        spotcheck_rels=spotcheck_rels,
        run_md_rel=run_md_rel,
        bluf=bluf,
        anomalies=list(anomalies or []),
        stage_rule=stage_rule,
    )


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
        if "1a_prompted_teacher" not in dev12_stages:
            import subprocess, sys
            cmd = [sys.executable, "-u", str(ROOT / "scripts/graft/03_dev_check.py"), spec.slug, "--n", "12", "--skip-passages"]
            if args.no_peers:
                cmd.append("--no-peers")
            subprocess.run(cmd, check=True)
            if (BP / spec.slug / "dilution_vrp.md").exists():
                md_txt = (BP / spec.slug / "dilution_vrp.md").read_text()

    if args.base_dir:
        from charcon.data.synth.base import score_pilot_jev

        syn_p = args.base_dir / "synthetic_only.jsonl"
        kept_rows = [r for r in _read_jsonl(syn_p) if r.get("mini_baseline_id")] if syn_p.exists() else []
        bjev = score_pilot_jev(spec, cfg, kept_rows[:12], args.base_dir) if kept_rows else None
        if bjev:
            sc = args.base_dir / "spotcheck.md"
            md_p, md_txt = record_dilution_stage(spec, cfg, stage_key="2_synth_docs", label="Synth docs", jev=bjev, notes="prose vs Mini", spotcheck_path=sc if sc.exists() else None, auto_stage0=False, auto_backfill=False)
        else:
            for sub in (args.base_dir / "pilot" / "pilot_summary.json", args.base_dir / "pilot_summary.json"):
                if sub.exists():
                    ps = json.loads(sub.read_text())
                    if ps.get("jev"):
                        sc = sub.parent / "pilot_spotcheck.md"
                        md_p, md_txt = record_dilution_stage(spec, cfg, stage_key="2_synth_docs", label="Synth docs", jev=ps["jev"], notes=f"kept {ps.get('kept')}/{ps.get('total')}", spotcheck_path=sc if sc.exists() else None, auto_stage0=False, auto_backfill=False)
                        break

    if args.chat_dir and (args.chat_dir / "chat_native.jsonl").exists():
        from charcon.data.synth.chat import load_or_generate_assistant_baselines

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
            md_p, md_txt = record_dilution_stage(spec, cfg, stage_key=skey, label=slbl, jev=dev_jev, notes=snote, spotcheck_path=sc_p, auto_stage0=False, auto_backfill=not args.no_autofill_prompted, qset="dev12", mode="FULL")
        ood_jev = (gate.get('tinychar') or {}).get('jev')
        if not gate.get('capability') and not ood_jev:
            ood_jev = (gate.get('ood16') or {}).get('jev')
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
                capability=gate.get('capability'),
                paired_ids=ood_jev.get('paired_ids'),
                gsm_acc=(gsm["correct"] / gsm["total"]) if gsm.get("total") else None,
                aime_acc=aime.get("finished_acc"),
                ood_n=m["n"] if m else (gate.get("ood16") or {}).get("n"),
                tag=" ".join(t_parts),
                is_baseline=is_prompted_ink,
                spotcheck_path=sc_p,
            )

    print(md_txt, flush=True)


if __name__ == "__main__":
    main()
