#!/usr/bin/env python3
"""Render the full lifecycle of synthetic teaching traces (Stage 1 base docs or Stage 2 chat traces) into readable Markdown.

Shows for each trace:
  1. Everything the teacher saw, dissected by source file/section with subheadings & provenance notes
  2. Raw teacher hidden notes (<think>) and raw reply/document (plus Step-6 critique/redraw if used)
  3. Everything the editor/reviewer saw (Rule-8 red/yellow overlap hints, baseline assistant, reviewer <think> & verdict)
  4. Inline word-level diff (~~deleted~~ and **added**, separating punctuation) for both <think> and reply/document
  5. Final trained payload (explicitly marking which fields carry training loss)

Usage:
  uv run --offline --no-sync python scripts/data/trace_lifecycle.py <run_dir_or_json> [--ids id1,id2] [--limit 4] [--out review.md]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from charcon.data.synth.style.diff_fmt import inline_word_diff as _inline_word_diff


def _md_quote(text: str) -> str:
    cleaned = (text or "(none)").strip()
    return "\n".join((f"> {ln}" if ln.strip() else ">") for ln in cleaned.splitlines())


def _read_cache_messages(cache_path: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not cache_path:
        return [], {}
    p = Path(cache_path)
    if not p.exists():
        return [], {}
    obj = json.loads(p.read_text())
    body = (obj.get("request") or {}).get("body") or {}
    msgs = body.get("messages") or []
    meta = {
        "model": body.get("model") or (obj.get("response") or {}).get("model") or "",
        "provider": obj.get("provider") or "",
        "temperature": body.get("temperature"),
        "reasoning": body.get("reasoning"),
        "cost": obj.get("cost"),
        "cache_path": str(p),
        "response": obj.get("response") or {},
    }
    return msgs, meta


def _extract_cache_reasoning(resp: dict[str, Any]) -> str:
    choices = resp.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    for k in ("reasoning", "reasoning_content"):
        if msg.get(k):
            return str(msg[k]).strip()
    details = msg.get("reasoning_details") or []
    parts = [str(d.get("text") or d.get("summary") or "") for d in details if isinstance(d, dict)]
    return "\n".join(p for p in parts if p).strip()


def _msg_text(msg: dict[str, Any]) -> str:
    """Extract plain text from either string content or Anthropic/Gemini cache_control list content."""
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("text"))
    return str(c or "")


def _split_by_markers(
    text: str,
    markers: list[tuple[str, str, str]],
    *,
    lead_title: str = "Constitution body",
    lead_source: str = "constitutions/<slug>/constitution.md.j2",
) -> list[tuple[str, str, str]]:
    """Split a rendered prompt into ordered (title, source_note, body) sections by regex markers."""
    hits: list[tuple[int, int, str, str]] = []
    for rx, title, src in markers:
        m = re.search(rx, text, re.M)
        if m:
            hits.append((m.start(), m.end(), title, src))
    hits.sort(key=lambda x: x[0])
    sections: list[tuple[str, str, str]] = []
    if not hits:
        return [(lead_title, lead_source, text.strip())]
    if hits[0][0] > 0:
        lead = text[: hits[0][0]].strip()
        if lead:
            sections.append((lead_title, lead_source, lead))
    for i, (s, _e, title, src) in enumerate(hits):
        end = hits[i + 1][0] if i + 1 < len(hits) else len(text)
        chunk = text[s:end].strip()
        if chunk:
            sections.append((title, src, chunk))
    return sections


TEACHER_SYS_MARKERS: list[tuple[str, str, str]] = [
    (r"^## (?:Key Convictions Where I Do Not Compromise|Where I Hold Firm)\b", "Contrastive Priority Notes (teacher-cleaned)", ".local/book_pipeline/<slug>/anchors/priority_notes.md"),
    (r"^## (?:Human )?Primary Passages\b|^## Prose Cadence From Primary Texts\b", "Rotated Primary-Book Passages (voice & cadence)", "primary_passages.json / source.json (disjoint from heldout_book.md)"),
    (r"^## Empirical Writing Style Contrast\b", "Empirical Paired-Completion Style Contrast (STYLE A vs STYLE B)", ".local/book_pipeline/<slug>/anchors/paired_stylo.json"),
    (r"^(?:WRITING GUIDELINES:|Format: write as |This is a test of extreme method acting\.|You are [^\n.]+\.)", "Shared Pipeline Prompt Shell", "configs/graft/prompts.yaml (base_prose_system / chat_native_system)"),
    (r"^Answer (?:this greeting|directly as )\b", "Identity Prompt Addendum", "src/charcon/data/synth/traces.py (_apply_turn1_identity_rule)"),
    (r"^## Immediate Convictions To Hold Firmly\b", "Step-6 Fresh-Instance Redraw Convictions", "src/charcon/data/synth/traces.py (format_guided_teacher_sys)"),
    (r"^REFERENCE ONLY — GENERIC DEFAULT ASSISTANT REPLY\b", "Baseline Assistant Contrast Reference", ".local/book_pipeline/_shared/assistant_baselines/ or mini_prose_baseline"),
]

TEACHER_USER_MARKERS: list[tuple[str, str, str]] = [
    (r"^(?:FOCAL PRIMARY PASSAGE|Primary passage)\b", "Focal Primary Passage", "primary_passages.json (rotated per scenario & redraw)"),
    (r"^Write [^\n]+ on this situation", "Scenario & Genre Assignment", "configs/graft/prompts.yaml (base_prose_user) + base_scenarios.jsonl"),
    (r"^REFERENCE ONLY — GENERIC DEFAULT ASSISTANT REPLY\b", "Baseline Assistant Contrast Reference", "mini_prose_baseline"),
]

REVIEW_SYS_MARKERS: list[tuple[str, str, str]] = [
    (r"^OBJECTIVE\b", "Teaching-Trace Objective", "configs/data/teaching_trace_v5m.md"),
    (r"^=== EDIT-VS-FILTER GUIDE\b", "Base-Doc Edit-vs-Filter Guide", "configs/graft/base_doc_guide.md"),
    (r"^=== (?:REAL HUMAN )?PRIMARY PASSAGES\b", "Reviewer Primary Passages", "primary_passages.json (fixed bucket 0 for prefix caching)"),
    (r"^ADDITIONAL WITNESS SPEECH-LEAK CHECK:", "Witness & Loyalty Speech-Leak Check", "src/charcon/data/synth/traces.py (WITNESS_CHECK_ADDENDUM)"),
    (r"^ADDITIONAL N-GRAM OVERLAP & BASELINE CONTRAST CHECK", "Red/Yellow N-Gram Overlap & Baseline Rule", "src/charcon/data/synth/traces.py (OVERLAP_HINTS_ADDENDUM)"),
    (r"^=== DEFAULT ASSISTANT HABITS\b", "Default RLHF Assistant Persona Anchor (Rule 4.1a)", "configs/graft/assistant_persona.md"),
    (r"^=== CONSTITUTION\b|^CONSTITUTION\b", "Written Constitution", "constitutions/<slug>/constitution.md.j2"),
    (r"^=== [^\n]*CONTRASTIVE PRIORITY GUIDE\b", "Opus Contrastive Priority Guide (Rule 4.1c)", ".local/book_pipeline/<slug>/anchors/priority_notes.md"),
    (r"^=== [^\n]*STAGE-2 REVIEW GUIDE\b", "Stage-2 Review Guide (Keep/Edit/Reject examples)", ".local/book_pipeline/<slug>/anchors/review_guide_opus.md"),
    (r"^## Empirical Writing Style Contrast\b", "Empirical Paired-Completion Style Contrast (STYLE A vs STYLE B)", ".local/book_pipeline/<slug>/anchors/paired_stylo.json"),
    (r"^The user JSON gives\b", "Reviewer Output Schema & Verdict Rules", "configs/graft/prompts.yaml (base_prose_review)"),
]


def inline_word_diff(before: str, after: str) -> str:
    """Render a readable paragraph-preserving inline diff with ~~deleted~~ and **added** markers."""
    return _inline_word_diff(before, after)


def _load_records(target: Path, ids_filter: set[str] | None, limit: int) -> tuple[list[dict[str, Any]], str]:
    all_attempts: list[dict[str, Any]] = []
    if target.is_file():
        if target.suffix == ".json":
            rows = [json.loads(target.read_text())]
        else:
            rows = [json.loads(l) for l in target.read_text().splitlines() if l.strip()]
    else:
        by_id: dict[str, dict[str, Any]] = {}
        att_dirs = sorted(target.glob("attempt_*"), key=lambda d: int(d.name.split("_")[-1]))
        for ad in att_dirs:
            for fp in sorted(ad.glob("*.json")):
                r = json.loads(fp.read_text())
                if "id" in r:
                    all_attempts.append(r)
                    by_id[r["id"]] = r
        rows = [by_id[k] for k in sorted(by_id)]

    if ids_filter:
        rows = [r for r in rows if r.get("id") in ids_filter]
    elif limit > 0:
        # Stratified sample: always surface rejected rows (falling back to earlier rejected attempts if
        # every item passed on redraw), alongside edited kept and unedited kept rows.
        rejs = [r for r in rows if not r.get("kept")]
        if not rejs and all_attempts:
            rejs = [r for r in all_attempts if not r.get("kept")]
        edited = [r for r in rows if r.get("kept") and r.get("edits")]
        plain = [r for r in rows if r.get("kept") and not r.get("edits")]
        picked: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, Any]] = set()

        def _take(pool: list[dict[str, Any]], n: int) -> None:
            for item in pool:
                if len(picked) >= limit or n <= 0:
                    break
                k = (str(item.get("id")), item.get("attempt"))
                if k not in seen_keys:
                    seen_keys.add(k)
                    picked.append(item)
                    n -= 1

        n_rej = max(1, limit // 3) if rejs else 0
        n_plain = 1 if (plain and limit >= 3) else 0
        n_edit = max(1, limit - n_rej - n_plain)
        _take(rejs, n_rej)
        _take(edited, n_edit)
        _take(plain, n_plain)
        # Fill remaining slots round-robin if any bucket was small.
        for pool in (rejs, edited, plain):
            _take(pool, limit - len(picked))
        rows = picked

    stage = "chat" if (rows and ("raw_thinking" in rows[0] or "reply" in rows[0])) else "base"
    return rows, stage


def _render_sections_md(sections: list[tuple[str, str, str]], *, heading_level: str = "#####") -> list[str]:
    lines: list[str] = []
    for title, src, body in sections:
        lines += [
            f"{heading_level} {title}",
            f"<!-- source: {src} -->",
            f"_Source: `{src}`_",
            "",
            _md_quote(body),
            "",
        ]
    return lines


def render_lifecycle_markdown(
    target: Path,
    *,
    ids: list[str] | None = None,
    limit: int = 4,
    full_system_every_row: bool = False,
) -> str:
    rows, stage = _load_records(target, set(ids) if ids else None, limit)
    if not rows:
        raise FileNotFoundError(f"No trace records found under {target}")

    stage_label = "Stage 2: Native-Reasoning Chat SFT" if stage == "chat" else "Stage 1: Plain-Text Base Prose (NLL)"
    kept_n = sum(1 for r in rows if r.get("kept"))
    edit_n = sum(1 for r in rows if r.get("kept") and r.get("edits"))
    rej_n = len(rows) - kept_n

    # Batch-level receipt computed from real saved API payloads across ALL rows on disk (catches silent prompt/RAG drops).
    all_rows, _ = _load_records(target, None, 0)
    tot_all = len(all_rows)
    kept_all = [r for r in all_rows if r.get("kept")]
    rej_all = [r for r in all_rows if not r.get("kept")]
    rag_tagged = [r for r in all_rows if r.get("rag_passage_ids")]
    rag_in_final = 0
    for r in rag_tagged:
        cp = r.get("cache_path")
        if cp and Path(cp).is_file():
            raw_req = Path(cp).read_text(errors="replace")
            if "PRIMARY-SOURCE EXCERPTS" in raw_req or "PRIMARY-BOOK VOICE EXCERPTS" in raw_req:
                rag_in_final += 1
    p2_rows = [r for r in all_rows if r.get("stylo_pass2_used") or r.get("pass1_reply") or r.get("pass1_text")]
    p2_surgical = sum(1 for r in p2_rows if r.get("stylo_pass2_edits"))
    p2_style_a = 0
    p2_checked = 0
    for r in p2_rows:
        if r.get("stylo_pass2_edits"):
            continue
        cp2 = r.get("stylo_pass2_cache")
        if cp2 and Path(cp2).is_file():
            p2_checked += 1
            if "STYLE A" in Path(cp2).read_text(errors="replace"):
                p2_style_a += 1

    # Collect ALL reviewer vent notes across EVERY attempt on disk (including earlier rejected attempts before redraw) + final all_rows.
    vents_all: list[tuple[str, str, str]] = []
    seen_vents: set[tuple[str, str, str]] = set()
    disk_attempts: list[dict] = []
    if target.is_dir():
        for ad in sorted(target.glob("attempt_*")):
            for fp in sorted(ad.glob("*.json")):
                try:
                    disk_attempts.append(json.loads(fp.read_text()))
                except Exception:
                    pass
    for r in disk_attempts + all_rows:
        rid_v = f"{r.get('id')}@att{r.get('attempt', 0)}"
        for src_k in ("review", "cleanup_review", "check"):
            vt = ((r.get(src_k) or {}).get("vent") or "").strip()
            if vt:
                key = (rid_v, src_k, vt)
                if key not in seen_vents:
                    seen_vents.add(key)
                    vents_all.append(key)
    kept_vents_n = sum(
        1 for r in kept_all
        if any(((r.get(src_k) or {}).get("vent") or "").strip() for src_k in ("review", "cleanup_review", "check"))
    )
    mention_applied = 0
    mention_dir = (target / "mentions") if target.is_dir() else None
    if mention_dir and mention_dir.is_dir():
        for mf in sorted(mention_dir.glob("*.json")):
            try:
                mo = json.loads(mf.read_text())
                if mo.get("edits"):
                    mention_applied += 1
            except Exception:
                pass
    rej_by_stage: dict[str, int] = {}
    for r in rej_all:
        st = str(r.get("reject_stage") or "unknown")
        rej_by_stage[st] = rej_by_stage.get(st, 0) + 1

    lines: list[str] = [
        f"# Full Teaching-Trace Lifecycle Review (`{target.name}`)",
        "",
        f"- **Pipeline stage:** {stage_label}",
        f"- **Source path:** `{target}`",
        f"- **Batch health receipt (`N={tot_all}`):** kept `{len(kept_all)}/{tot_all}`, "
        f"rejected `{len(rej_all)}` (`{rej_by_stage}`), "
        f"vents `{kept_vents_n}` (all_attempts=`{len(vents_all)}`), "
        f"RAG retained in final gen payload `{rag_in_final}/{len(rag_tagged)}`, "
        f"Pass-2 stylo rows `{len(p2_rows)}` ("
        + (f"surgical JSON-diff `{p2_surgical}/{len(p2_rows)}`" if p2_surgical else f"`STYLE A` present in `{p2_style_a}/{p2_checked}` cached Pass-2 requests")
        + ")"
        + (f", post-review mentions `{mention_applied}`" if stage == "chat" else ""),
        f"- **Rows shown:** `{len(rows)}` (`{kept_n}` kept, `{edit_n}` edited, `{rej_n}` rejected)",
        f"- **Diff legend:** `~~deleted~~` = removed by editor, `**added**` = inserted by editor",
        "",
    ]

    if vents_all:
        lines.extend([f"## Reviewer Vent Fields ({len(vents_all)} — Read Before Scaling)", ""])
        for rid_v, src_k, vt in vents_all:
            lines.append(f"- `{rid_v}` ({src_k}): {vt}")
        lines.append("")

    if rej_all:
        lines.extend([f"## All Rejected Rows Summary ({len(rej_all)} — Check If Fixable by Free Edit)", ""])
        for r in rej_all:
            reason = str(r.get("reject_reason") or "").strip().replace("\n", " ")[:260]
            lines.append(
                f"- `{r.get('id')}` (`{r.get('category') or r.get('genre') or ''}`, att={r.get('attempt', 0)}, stage=`{r.get('reject_stage')}`): {reason}"
            )
        lines.append("")

    lines.extend([
        "## How to Read This Document",
        "",
        "Each trace follows its full life in order:",
        "1. **Everything the teacher saw**, split by source file and pipeline block.",
        "2. **Raw teacher output** (`<think>` hidden notes and raw reply/document).",
        "3. **What the editor/reviewer saw and decided** (Rule-8 red/yellow overlap hints, baseline assistant reply, reviewer `<think>`, and verdict).",
        "4. **Inline word-level diff** (`~~deleted~~` / `**added**`) showing every exact edit in context.",
        "5. **Final trained payload** (showing which parts carry `w=1` training loss).",
        "",
    ])

    seen_teacher_sys: dict[str, str] = {}
    seen_review_sys: dict[str, str] = {}

    for row_idx, r in enumerate(rows, 1):
        rid = str(r.get("id", f"row_{row_idx}"))
        status = "KEPT" if r.get("kept") else f"REJECTED (`{r.get('reject_stage')}`)"
        cat = r.get("category") or r.get("genre") or ""
        n_edits = len(r.get("edits") or [])
        t_msgs, t_meta = _read_cache_messages(r.get("cache_path"))
        r_msgs, r_meta = _read_cache_messages(r.get("review_cache"))

        t_sys = next((_msg_text(m) for m in t_msgs if m.get("role") == "system"), "")
        t_usr = next((_msg_text(m) for m in t_msgs if m.get("role") == "user"), "")
        r_sys = next((_msg_text(m) for m in r_msgs if m.get("role") == "system"), "")
        r_usr_raw = next((_msg_text(m) for m in r_msgs if m.get("role") == "user"), "")
        r_pkt = {}
        if r_usr_raw:
            try:
                r_pkt = json.loads(r_usr_raw)
            except Exception:
                r_pkt = {}

        lines += [
            "---",
            "",
            f"## Trace {row_idx}: `{rid}` — {status} (`{cat}`, attempt={r.get('attempt', 0)}, edits={n_edits})",
            "",
            f"- **Teacher call:** `{t_meta.get('model') or r.get('served')}` via `{t_meta.get('provider') or r.get('provider')}` (temp=`{t_meta.get('temperature')}`, reasoning=`{t_meta.get('reasoning')}`, cost=`${float(r.get('gen_cost') or 0):.4f}`)",
            f"- **Reviewer call:** `{r_meta.get('model') or r.get('reviewer_served')}` via `{r_meta.get('provider') or r.get('reviewer_provider')}` (cost=`${float(r.get('review_cost') or 0):.4f}`)",
            "",
            "### 1. Everything the Teacher Sees (Dissected by Source)",
            "",
        ]

        # 1a. Teacher System Prompt (deduplicated across rows unless full_system_every_row=True)
        if t_sys:
            sys_key = str(hash(t_sys))
            if sys_key in seen_teacher_sys and not full_system_every_row:
                lines += [
                    f"#### 1a. Teacher System Prompt _(identical to Trace `{seen_teacher_sys[sys_key]}` above)_",
                    "",
                ]
            else:
                seen_teacher_sys[sys_key] = rid
                lines += ["#### 1a. Teacher System Prompt (Breakdown by Origin)", ""]
                lines += _render_sections_md(_split_by_markers(t_sys, TEACHER_SYS_MARKERS))
        else:
            lines += ["#### 1a. Teacher System Prompt", "", "_Cache file missing; exact teacher system prompt unavailable._", ""]

        # 1b. Teacher User Prompt
        lines += ["#### 1b. Teacher User Message", ""]
        if t_usr:
            if stage == "base":
                lines += _render_sections_md(_split_by_markers(t_usr, TEACHER_USER_MARKERS))
            else:
                lines += [
                    "<!-- source: configs/graft/chat_pool.jsonl or ordinary/identity pool -->",
                    "_Source: `user question`_",
                    "",
                    _md_quote(t_usr),
                    "",
                ]
        else:
            lines += [_md_quote(str(r.get("user") or r.get("scenario") or "(none)")), ""]

        # 2. Raw Teacher Output
        raw_think = str(r.get("raw_thinking") if stage == "chat" else (r.get("notes") or ""))
        raw_out = str(r.get("raw_reply") if stage == "chat" else (r.get("raw_text") or ""))
        final_think = str(r.get("thinking") if stage == "chat" else (r.get("notes") or ""))
        final_out = str(r.get("reply") if stage == "chat" else (r.get("text") or ""))

        lines += [
            "### 2. Raw Teacher Output (Before Any Edit)",
            "",
            "#### 2a. Raw Teacher Hidden Notes (`<think>`)",
            "",
            _md_quote(raw_think),
            "",
            f"#### 2b. Raw Teacher {'Reply' if stage == 'chat' else 'Plain-Text Document'}",
            "",
            _md_quote(raw_out),
            "",
        ]
        if r.get("rewritten") and r.get("critique"):
            d1_cache = (r.get("draft1") or {}).get("cache_path")
            d1_msgs, _ = _read_cache_messages(d1_cache)
            d1_sys = next((_msg_text(m) for m in d1_msgs if m.get("role") == "system"), "")
            rag_in_d1 = ("PRIMARY-SOURCE EXCERPTS" in d1_sys) or ("PRIMARY-BOOK VOICE EXCERPTS" in d1_sys)
            rag_in_rw = ("PRIMARY-SOURCE EXCERPTS" in t_sys) or ("PRIMARY-BOOK VOICE EXCERPTS" in t_sys)
            lines += [
                f"#### 2c. Step-6 Critique & Redraw Metadata (`RAG in draft1={rag_in_d1}`, `RAG in redraw={rag_in_rw}`)",
                "",
                "```json",
                json.dumps(r.get("critique"), indent=2, ensure_ascii=False),
                "```",
                "",
            ]

        if r.get("pass1_text") and r.get("raw_text") and r["pass1_text"] != r["raw_text"]:
            lines += [
                "#### 2d. Conditional 2nd-Pass Stylometric Rewrite Diff (Stage 1 Pass 1 -> Pass 2)",
                "",
                inline_word_diff(str(r["pass1_text"]), str(r["raw_text"])),
                "",
            ]
        if r.get("pass1_reply") and r.get("raw_reply") and r["pass1_reply"] != r["raw_reply"]:
            p2_msgs, _ = _read_cache_messages(r.get("stylo_pass2_cache"))
            p2_usr_txt = next((_msg_text(m) for m in p2_msgs if m.get("role") == "user"), "")
            p2_has_sa = "STYLE A" in p2_usr_txt
            lines += [
                f"#### 2d. Conditional 2nd-Pass Stylometric Rewrite Diff (Stage 2 Pass 1 -> Pass 2, `STYLE A in request={p2_has_sa}`)",
                "",
                "<details><summary>Exact Pass-2 user prompt sent to API</summary>",
                "",
                _md_quote(p2_usr_txt[:2200] or "(cache missing)"),
                "",
                "</details>",
                "",
                inline_word_diff(str(r["pass1_reply"]), str(r["raw_reply"])),
                "",
            ]

        # 3. What the Editor/Reviewer Saw & Decided
        lines += ["### 3. Editor / Reviewer Stage (Inputs, Hints, Hidden Notes & Verdict)", ""]
        if r_sys:
            r_key = str(hash(r_sys))
            if r_key in seen_review_sys and not full_system_every_row:
                lines += [
                    f"#### 3a. Reviewer System Prompt _(identical to Trace `{seen_review_sys[r_key]}` above)_",
                    "",
                ]
            else:
                seen_review_sys[r_key] = rid
                lines += [
                    "#### 3a. Reviewer System Prompt (Breakdown by Origin)",
                    "",
                    "<details><summary>Expand full dissected reviewer system prompt</summary>",
                    "",
                ]
                lines += _render_sections_md(
                    _split_by_markers(
                        r_sys,
                        REVIEW_SYS_MARKERS,
                        lead_title="Reviewer Role & Framing",
                        lead_source="configs/graft/prompts.yaml (base_prose_review) or src/charcon/data/teach.py (REVIEW)",
                    )
                )
                lines += ["</details>", ""]

        hints = r_pkt.get("hints") or {}
        asst_base = str(r_pkt.get("assistant_baseline") or "")
        lines += ["#### 3b. Rule-8 Regex & N-Gram Overlap Hints Sent to Editor", ""]
        if hints.get("overlap_note"):
            lines += ["**Red/Yellow Overlap Note:**", "", _md_quote(str(hints["overlap_note"])), ""]
        if hints.get("flagged_sentences"):
            lines += ["**Flagged Acting / Meta Sentences:**", ""]
            for s in hints["flagged_sentences"]:
                lines.append(f"- {s}")
            lines.append("")
        if hints.get("flagged_house_tics"):
            lines += ["**Flagged Teacher House Tics:**", ""]
            for s in hints["flagged_house_tics"]:
                lines.append(f"- {s}")
            lines.append("")
        if hints.get("stylo_tells"):
            lines += [f"**Empirical paired stylo tells (`paired_ai={hints.get('paired_ai_per_100w')}`):** `{', '.join(hints['stylo_tells'])}`", ""]
        if hints.get("worst_stylo_sentences"):
            lines += ["**Most model-sounding sentences:**", ""]
            for ws in hints["worst_stylo_sentences"][:3]:
                lines.append(f"- \"{ws.get('sentence', '')}\" (`{', '.join(ws.get('tells') or [])}`)")
            lines.append("")
        if hints.get("tic_counts"):
            lines += [f"**Tic counts:** `{json.dumps(hints['tic_counts'])}`", ""]
        if hints.get("verbatim_anchor_copies"):
            lines += [f"**Verbatim anchor copies:** `{json.dumps(hints['verbatim_anchor_copies'])}`", ""]
        if not any(hints.get(k) for k in ("overlap_note", "flagged_sentences", "flagged_house_tics", "stylo_tells", "tic_counts", "verbatim_anchor_copies")):
            lines += ["_No mechanical or n-gram hints fired on this trace._", ""]
        if asst_base:
            lines += [
                "<details><summary>Baseline assistant reply shown to editor</summary>",
                "",
                _md_quote(asst_base),
                "",
                "</details>",
                "",
            ]

        rev_obj = r.get("review") or {}
        rev_think = _extract_cache_reasoning(r_meta.get("response") or {})
        lines += [
            "#### 3c. Reviewer Hidden Notes (`<think>`) & Verdict",
            "",
            f"- **Verdict:** `{rev_obj.get('verdict') or r.get('reject_stage') or 'unknown'}`",
            f"- **Reason:** {rev_obj.get('reason') or r.get('reject_reason') or '(none)'}",
        ]
        if (rev_obj.get("vent") or "").strip():
            lines.append(f"- **Vent:** {rev_obj['vent']}")
        cln_obj = r.get("cleanup_review") or {}
        if cln_obj:
            lines.append(f"- **Cleanup pass:** `{cln_obj.get('verdict') or 'unknown'}` — {cln_obj.get('reason') or '(none)'}")
            if (cln_obj.get("vent") or "").strip():
                lines.append(f"- **Cleanup vent:** {cln_obj['vent']}")
        lines.append("")
        if rev_think:
            lines += [
                "<details><summary>Reviewer hidden thinking notes</summary>",
                "",
                _md_quote(rev_think),
                "",
                "</details>",
                "",
            ]

        # 4. Inline Word-Level Diff
        lines += ["### 4. Inline Diff of Editor Changes (`~~deleted~~` / `**added**`)", ""]
        if stage == "chat":
            lines += [
                "#### 4a. Hidden Notes (`<think>`) Diff",
                "",
                _md_quote(inline_word_diff(raw_think, final_think)),
                "",
                "#### 4b. Reply Diff",
                "",
                _md_quote(inline_word_diff(raw_out, final_out)),
                "",
            ]
        else:
            lines += [
                "#### 4a. Plain-Text Document Diff",
                "",
                _md_quote(inline_word_diff(raw_out, final_out)),
                "",
            ]

        # 5. Final Trained Payload
        lines += ["### 5. Final Trained Payload (What Enters Training Loss)", ""]
        if not r.get("kept"):
            lines += [f"_Not trained (rejected at `{r.get('reject_stage')}`: {r.get('reject_reason')})._", ""]
        elif stage == "chat":
            lines += [
                "- **Loss mask:** `user` (`w=0`), `final <think>` (`w=1`), `final <reply>` (`w=1`).",
                "",
                "#### Final `<think>` (Trained `w=1`)",
                "",
                _md_quote(final_think),
                "",
                "#### Final `<reply>` (Trained `w=1`)",
                "",
                _md_quote(final_out),
                "",
            ]
        else:
            lines += [
                "- **Loss mask:** plain-text document only (`w=1` NLL; teacher `<think>` is discarded and never trained on).",
                "",
                "#### Final Plain-Text Document (Trained `w=1`)",
                "",
                _md_quote(final_out),
                "",
            ]

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", type=Path, help="Stage 1/2 run directory (with attempt_*), single attempt JSON, or JSONL")
    ap.add_argument("--ids", default="", help="Comma-separated item IDs to render (default: smart mix of edited/rejected/kept)")
    ap.add_argument("--limit", type=int, default=4, help="Max traces to render when --ids is omitted (0 = all)")
    ap.add_argument("--full-system", action="store_true", help="Repeat full dissected system prompts on every row")
    ap.add_argument("--out", type=Path, default=None, help="Output Markdown path (default: <target>/lifecycle_review.md)")
    args = ap.parse_args()

    ids = [x.strip() for x in args.ids.split(",") if x.strip()] or None
    md = render_lifecycle_markdown(args.target, ids=ids, limit=args.limit, full_system_every_row=args.full_system)
    out = args.out or (args.target / "lifecycle_review.md" if args.target.is_dir() else args.target.with_suffix(".lifecycle.md"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(f"WROTE {out} ({len(md):,} chars)")


if __name__ == "__main__":
    main()
