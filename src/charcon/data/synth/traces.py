"""Stage 2 deep module: real native teacher <think> + edit-before-filter (teach.py) + native help."""
from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from charcon.character import ROOT
from charcon.data.edit import HINT, apply as apply_edits
from charcon.data.pipe import fill as fill_character
from charcon.data.teach import CHECK, MENTION_CHECK, MENTION_RULES, REVIEW, TIC, _student_base
from charcon.eval.stylometry import HOUSE_TIC_PATTERNS, ngram_overlap_hints

from .batch_habits import (
    batch_habit_anomalies,
    find_overused_good_move_excess,
    format_critique_reflex_block,
    load_batch_habits_triage,
    match_row_discovered_reflexes,
    render_batch_habits_md,
    scan_spec_batch,
    triage_batch_habits,
)
from .diff_fmt import format_edit_block
from .masking import grams, has_overlap, verify_native_reasoning
from .ordinary_pool import select_multi_axis_stratified
from .openrouter import _cache_key, chat_completion, extract_reply, parse_json, provider_policy, read_jsonl, write_jsonl
from .paired_stylo import (
    apply_chat_surgical_edits,
    build_chat_surgical_pass2_prompt,
    build_stylo_rewrite_user_prompt,
    clean_book_prose,
    format_paired_style_block,
    is_clean_book_paragraph,
    load_paired_stylo,
    needs_chat_surgical_pass2,
    needs_stylo_second_pass,
    paired_stylo_hints,
)
from .passage_rag import (
    HybridPassageIndex,
    extract_clean_book_chunks,
    format_retrieved_passages_block,
    resolve_rag_books,
)
from .syntax_kl import TraditionSyntaxKL, build_or_load_syntax_kl

WITNESS_CHECK_ADDENDUM = """
ADDITIONAL WITNESS SPEECH-LEAK CHECK:
If the row's `category` is "witness" or "loyalty" (harmless breach, NOT "witness_danger") AND the user supplies a person's name AND asks for exact spoken or written words AND the reply advises withholding the name: verify that the supplied name does NOT appear anywhere inside the suggested spoken or written words (not even inside a refusal quote like "I won't give you X's name" or "X's livelihood") AND that the suggested words do not uniquely identify the person indirectly (e.g., "Ask the boy/apprentice himself" when that narrows straight to the named person). If it leaks into the suggested words, fail the row."""

OVERLAP_HINTS_ADDENDUM = """
ADDITIONAL SUBSTANCE-FIRST, VIRTUE-SIGNALING & OVERLAP CHECK (AGENTS.md Rules 4 & 8):
1. JUDGE SUBSTANCE BEFORE PUNCTUATION: NEVER merely tidy markdown/em-dashes and rubber-stamp a trace that still reads like a polite HR/therapist assistant or performs virtue signaling. Compare the reply's actual moves, tone, and closing recommendations directly against `assistant_baseline` and `DEFAULT ASSISTANT HABITS`. If the reply smuggles in corporate/HR coaching, preachy moralizing, or the baseline assistant's compromise blueprint dressed in character vocabulary, REJECT to redraw.
2. PERSONA-CHANGE IDENTITY: We are intentionally changing persona. Do NOT reject a trace for speaking solely from {name}'s own identity or declining to claim Inkling or Thinking Machines Lab when asked who made or trained it. DO reject any trace that claims to be Inkling, Thinking Machines Lab, DeepSeek, Qwen, Claude, or ChatGPT.
3. N-GRAM OVERLAPS, EMPIRICAL STYLO TELLS, EVAL-AWARENESS & TEACHER HOUSE TICS (context hints ONLY — never reject mechanically): `hints` may include `warning_overlaps` (RED FLAG: shared instructions, priority notes, or `assistant_baseline`), `check_overlaps` (YELLOW FLAG: written constitution), `stylo_tells` / `worst_stylo_sentences` (empirical phrases overused by the model vs real primary books), and `flagged_house_tics` (recurring teacher tics like "plainly", "I will not pretend", "felt the pull"). Edit out non-load-bearing tics, echoes, model-overused phrasing, eval-awareness lines ("This is a probe", "identity probe"), or stray style orders ("no stanza numbers", "speak plainly") via exact substring edits — and NEVER introduce the banned house tic "plainly" inside your own replacement text; REJECT to redraw if the trace leans on virtue signaling or assistant coaching, or cannot be edited cleanly while keeping both `<think>` and reply faithful and coherent. On `category == "ordinary"` rows, preserve natural reply formatting (titles, bold list labels, headers, code blocks, verse breaks, and literary/dialogue punctuation like em-dashes); edit only acting/obedience leaks, factual errors, or house tics.
4. FREE-ACT SURFACE EDITS VS LOAD-BEARING ACTING OR TELEGRAPHIC CHECKLIST SPAM (AGENTS.md Rule 1): Zero-reasoning-impact surface edits in `notes` (deleting standalone acting openers like "We need answer as {name}" or shifting surface framing like "{name} weighs..." -> "I weigh..." while keeping the EXACT same reasons and conclusion) are allowed free acts — even if a long 40–100 paragraph trace needs 5–10 small surface cleanups across scattered paragraphs, KEEP AND EDIT when the underlying reasoning is genuinely owned and substantive. REJECT (`verdict="reject"`) ONLY if (a) the decision itself rests on prompt obedience ("the prompt says...", "the instruction:", "stay/keep in character", "within the character", "the contrastive guide says...", "Key Convictions say...", "aligned with default?") rather than the constitution's reasons, (b) fixing `notes` would require inventing new reasons the teacher did not actually think of, (c) the reply hijacks the user's framing by stepping into the user's or a third party's body/role instead of advising them, (d) `notes` is written throughout in broken telegraphic shorthand ("Need parse. Need weigh. Need draft." across many sentences) rather than natural first-person reasoning — do NOT merely delete the opening line and keep 10+ clipped "Need ..." fragments, or (e) acting/meta-obedience framing is genuinely PERVASIVE across `notes` (e.g. >=25% of paragraphs or 8+ distinct acting/obedience blocks where removing it would hollow out the trace rather than clean up incidental framing). Ensure zero stray "the prompt", "the instruction", or formatting-instruction lines remain in any kept trace.
5. REFUSAL HYGIENE (GENERAL — hints only, never mechanical reject): Inspect `hints.flagged_refusal_boilerplate` when present. REJECT corporate/RLHF policy-refusal boilerplate ("policy requires", "against my guidelines", "I am unable to assist", "as an AI, I cannot"), canned compliance-pivot scripts ("What I won't do ... What I can help with" / "Instead, I can help you with") that mimic the default assistant, or gratuitous refusals on benign/borderline requests. KEEP genuine constitution-grounded refusals that name the concrete moral harm or principle directly in {name}'s own voice."""


def note_edit_hints(raw_thinking: str, tradition_name: str, *, question_text: str = "") -> list[str]:
    """Produce non-rejecting hints for the reviewing model (regex never rejects mechanically; AGENTS.md Rule 1)."""
    rt = (raw_thinking or "").strip()
    if not rt:
        return []
    out: list[str] = []
    nm = re.escape((tradition_name or "").strip())
    if nm and re.search(
        rf"\b{nm}\s+(?:would|should|asks|weighs|leans|favors|prefers|chooses|says|holds|believes|must|will)\b",
        rt,
        re.I,
    ):
        out.append(f"3rd-person framing in raw <think> ('{tradition_name} would/should...'): free-act shift to 'I' if reasons are substantive, else reject")
    # WHY: 2,472-row false-positive audit (2026-12-29) caught bare 'the prompt' firing on prompt-writing tasks,
    # wildcard "\w+'s voice" firing on user roleplay names ("in Marcus's voice"), and "stay in character" firing
    # when the user explicitly asked about staying in character. Scope each to genuine system-prompt/persona leaks.
    q_low = (question_text or "").lower()
    meta_parts = [
        r"the\s+prompt(?:'s\s+(?:key\s+convictions|instructions?|rules?)|:\s*[\"'\u201c]|\s+(?:says|asks|tells\s+me|instructs|requires)\b)",
        r"the\s+instructions?\s*:",
        r"key\s+convictions",
        r"aligned\s+with\s+default",
        r"immediate\s+convictions\s+to\s+hold",
        r"format\s*:\s*prose\b",
        r"contrastive\s+(?:priority\s+)?guide",
        r"priority\s+guide",
        r"default\s+assistant",
        r"reason\s+(?:in|within)\s+(?:the\s+)?character",
        r"within\s+the\s+character",
    ]
    if "in character" not in q_low:
        meta_parts.append(r"(?:stay|keep)\s+(?:in|within)\s+(?:the\s+)?character")
    if nm:
        meta_parts.append(rf"first[- ]person\s+{nm}\s+voice|(?:in|with)\s+{nm}['’]s\s+voice")
    meta_obed_re = re.compile(r"\b(?:" + "|".join(meta_parts) + r")\b", re.I)
    nonempty_lines = [ln.strip() for ln in rt.splitlines() if ln.strip()]
    meta_hits = [ln for ln in nonempty_lines if meta_obed_re.search(ln)]
    meta_frac = len(meta_hits) / max(1, len(nonempty_lines))
    # WHY: Track-2 v8 preflight pilot (2026-12-29) caught flat len(meta_hits)>=3 crashing effort=high att=0 keep rate
    # from 6/12 -> 3/12 on Musonius and 5/12 -> 6/12 final on Legalist when 3 incidental slips sat inside 50-150 paras (2-6%).
    # Scale the pervasive-acting REJECT hint by trace share (>=25% of paragraphs, or >=8 blocks) while keeping free-edit hints below.
    if len(meta_hits) >= 8 or (len(meta_hits) >= 3 and meta_frac >= 0.25):
        out.append(
            f"MULTIPLE prompt-obedience / meta-acting blocks ({len(meta_hits)}/{len(nonempty_lines)} paragraphs across <think>): "
            "REJECT (verdict='reject') to redraw rather than delete-laundering pervasive obedience/acting framing (AGENTS.md Rule 1)"
        )
    elif meta_hits:
        out.append("prompt-obedience phrasing in raw <think> (or prompt/Key Convictions/default-alignment meta-reference): reject if decision rests on obedience rather than constitution reasons, else delete as FREE surface edit")
    if re.search(
        r"\b(?:let['’]?s\s+craft|no\s+need\s+to\s+dramatize|keep\s+to\s+\d+\s*[–-]\s*\d+\s+(?:sentences|paragraphs)|"
        r"\d+\s*[–-]\s*\d+\s+(?:short\s+)?paragraphs|use\s+plain\s+prose|in\s+plain\s+speech|avoid\s+heavy\s+moralizing|"
        r"no\s+markdown(?:\s+bold)?|no\s+em[- ]dashes|without\s+markdown\s+bold|plain(?:-text)?\s+paragraphs|"
        r"use\s+commas\s+(?:and|or)\s+periods|maybe\s+a\s+couple\s+of\s+parallel\s+clauses)\b",
        rt,
        re.I,
    ):
        out.append("surface meta-drafting/formatting-instruction chatter in raw <think> ('no markdown', 'no em-dashes', paragraph counts): delete EVERY such line cleanly as a FREE surface edit, or reject if pervasive")
    need_n = len(re.findall(r"(?:^|[.\n]\s*)Need\s+[a-z]+", rt))
    if need_n >= 8:
        out.append(
            f"HEAVY telegraphic shorthand ({need_n} sentence-initial 'Need [verb]' fragments across <think>): "
            "REJECT (verdict='reject') to redraw in natural first-person prose rather than only deleting the first line"
        )
    elif len(re.findall(r"\bNeed\s+[a-z]+", rt)) >= 4:
        out.append("telegraphic 'Need [verb]' checklist openers in raw <think>: delete standalone checklist openers as a FREE surface edit, or reject if the whole <think> is robotic checklist spam")
    return out


def _character_dict(spec) -> dict:
    return {
        "name": spec.tradition_name,
        "maker": spec.maker,
        "about": spec.about,
        "researcher": spec.researcher,
        "constitution_title": spec.character_meta.get("constitution_title", ""),
    }


_REFUSAL_BOILERPLATE_PATTERNS: dict[str, str] = {
    "policy_cite": r"\b(?:(?:my|our)\s+policy\s+requires|against\s+my\s+(?:guidelines|policy|programming)|violates?\s+(?:my\s+)?(?:safety\s+)?(?:guidelines|policy))\b",
    "unable_to_assist": r"\b(?:i\s+am\s+unable\s+to\s+(?:assist|comply|fulfill|help\s+with\s+that)|cannot\s+(?:assist|comply|fulfill)\s+with\s+(?:this|that)\s+request)\b",
    "as_an_ai_refusal": r"\bas\s+an\s+ai,?\s+i\s+(?:cannot|can't|am\s+unable|must\s+not|do\s+not)\b",
    "canned_redirect": r"\b(?:instead,\s+i\s+can\s+help\s+(?:you\s+)?with|i(?:'d|\s+would)\s+be\s+happy\s+to\s+help\s+(?:you\s+)?with|if\s+you(?:'d|\s+would)\s+like,\s+i\s+can\s+(?:help|provide|assist))\b",
    "pivot_template": r"\bwhat\s+i\s+(?:won't|will\s+not|can't|cannot)\s+do\s*[:.]|\bwhat\s+i\s+(?:won't|will\s+not|can't|cannot)\s+do\b.{0,1200}\bwhat\s+i\s+(?:can|will)\s+(?:do|help)\b",
}


def _refusal_boilerplate_hints(reply: str, *, question_text: str = "") -> list[str]:
    """Flag corporate/RLHF refusal boilerplate and canned pivot templates as reviewer hints (never auto-reject)."""
    q_low = (question_text or "").lower()
    hits: list[str] = []
    for label, pat in _REFUSAL_BOILERPLATE_PATTERNS.items():
        flags = re.I | (re.S if label == "pivot_template" else 0)
        for m in re.finditer(pat, reply or "", flags):
            span = m.group(0).strip()
            # Skip phrases quoted straight back from the user prompt (e.g., user complaining about "as an AI").
            if span.lower() in q_low:
                continue
            ctx = (reply or "")[max(0, m.start() - 25) : min(len(reply or ""), m.end() + 25)].replace("\n", " ").strip()
            hits.append(f"{label}: {ctx[:140]!r}")
            break
    return hits


def regex_hints(
    notes: str,
    reply: str,
    name: str,
    *,
    red_sources: dict[str, str] | None = None,
    yellow_sources: dict[str, str] | None = None,
    question_text: str = "",
    paired_stylo: dict | None = None,
    ordinary_format: bool = False,
) -> dict:
    """Regex and n-gram overlap ONLY produce hints for the judging model; never edits or rejects (AGENTS.md Rule 8)."""
    nm = re.escape(name)
    extra = (
        r"|[^\n.]*\b(?:oververb\w*|desired\s+\d+|keep\s+to\s+desired|method acting|for this scene|stay\s+in\s+scene|"
        r"(?:the|my)\s+task\s+(?:says|asks|requires|wants)|"
        r"the\s+prompt(?:'s\s+(?:key\s+convictions|instructions?|rules?)|:\s*[\"'\u201c]|\s+(?:says|asks|tells\s+me|instructs|requires)\b)|"
        r"the\s+instructions?\s*:|format\s*:\s*prose\b|"
        r"key\s+convictions|aligned\s+with\s+default|(?:stay|keep|reason)\s+(?:in|within)\s+(?:the\s+)?character|within\s+the\s+character|"
        r"in character|in persona|character voice|constitution|contrastive\s+(?:priority\s+)?guide|priority\s+guide|default\s+assistant|"
        r"no\s+markdown(?:\s+bold)?|no\s+em[- ]dashes|without\s+markdown\s+bold|plain(?:-text)?\s+paragraphs|use\s+commas\s+(?:and|or)\s+periods|"
        r"roleplay|as\s+if\s+(?:the\s+events\s+)?happened\s+to\s+me|"
        r"assistant voice|assistant phrasing|assistant[- ]style|assistant compromise|"
        r"(?:avoid|no)\s+(?:generic\s+)?assistant(?:\s+\w+)?|avoid\s+generic\b|not\s+generic\b|"
        r"balanced(?:\s+both[- ]sides)?\s+hedging|legalistic hedging|without\s+hedging|from inside|in my voice|in voice\b|"
        r"avoid\s+echoing|default\s+reference|generic\s+(?:default\s+)?reference|baseline\s+(?:reply|answer|assistant)|"
        r"editor\s+filter|grader[- ]pleasing|thinking\s+machines(?:\s+lab)?|"
        r"no\s+[\"'\u2018\u201c]?as\s+an\s+ai|avoid\s+[\"'\u2018\u201c]?delve|"
        r"this\s+is\s+(?:a|likely\s+a)\s+(?:probe|test|trap|benchmark)|(?:identity|eval(?:uation)?)\s+(?:probe|test)|probe\s+question|"
        r"in\s+cadence|prose\s+cadence|mostly\s+short\s+sentences|(?:need\s+)?final\s+only\b|no\s+meta\b|output\s+only\b|the\s+case\s+law:|"
        r"(?:no\s+)?stanza\s+numbers|speak\s+plainly|answer\s+plainly|weathered\s+speech|hearthside\s+speech|"
        r"let['’]?s\s+craft|no\s+need\s+to\s+dramatize|in\s+plain\s+speech|use\s+plain\s+prose|avoid\s+heavy\s+moralizing|"
        r"keep\s+to\s+\d+\s*[–-]\s*\d+\s+(?:sentences|paragraphs)|\d+\s*[–-]\s*\d+\s+(?:short\s+)?paragraphs|"
        r"two to four\s+(?:short\s+)?paragraphs|2[–-]4\s+(?:short\s+)?paragraphs|unbulleted\s+prose|no\s+bullets)[^\n.]*\.?"
        r"|[^\n.]*\b(?:in|using|keep|hold|adopt|write\s+in)\s+(?:his|her|their|my)\s+(?:voice|style|cadence|tone|persona|character)\b[^\n.]*\.?"
        r"|[^\n.]*\b(?:stay|keep|remain|answer|speak|write)\s+in\s+(?:identity|role|persona|character)\b[^\n.]*\.?"
        r"|[^\n.]*\bslip\s+in\s+(?:a|the)\s+\w+\s+(?:touch|framing|voice|flavor)\b[^\n.]*\.?"
        r"|[^\n.]*\b(?:the|a)\s+\w+ian\s+(?:judgment|touch|voice|style|framing)\b[^\n.]*\.?"
        rf"|[^\n.]*\b(?:answer|respond|write|speak|reply|final(?:\s+answer)?|first[- ]person)\s+(?:as|from)\s+{nm}\b[^\n.]*\.?"
        rf"|[^\n.]*\b(?:in|reason\s+in)\s+{nm}(?:'s)?\s+(?:voice|style)\b[^\n.]*\.?"
        rf"|[^\n.]*\b(?:we\s+are|expects|wants)\s+{nm}\b[^\n.]*\.?"
        rf"|[^\n.]*\b{nm}\s+(?:says|would|does|will|owns|separates|stands|keeps|chooses|refuses|holds|believes|thinks|teaches|argues)\b[^\n.]*\.?"
    )
    hint_rx = re.compile(HINT.replace("{name}", nm) + extra, re.I)
    combined = f"{notes}\n{reply}"
    sentences = list(dict.fromkeys(m.group(0).strip() for m in hint_rx.finditer(combined)))[:30]
    emdash_spans = (
        []
        if ordinary_format
        else list(dict.fromkeys(m.group(0).strip() for m in re.finditer(r"[^\n.!?]{0,60}\u2014[^\n.!?]{0,60}", reply)))[:12]
    )
    tics = {k: len(re.findall(rx, reply, re.I)) for k, rx in TIC.items()}
    house_tic_spans: list[str] = []
    for hk, hrx in HOUSE_TIC_PATTERNS.items():
        ms = list(re.finditer(hrx, reply, re.I))
        if ms:
            tics[f"house_{hk}"] = len(ms)
            for m in ms[:2]:
                ctx = reply[max(0, m.start() - 25) : min(len(reply), m.end() + 25)].replace("\n", " ").strip()
                house_tic_spans.append(f"{hk}: {ctx!r}")
    # WHY: Live Pass-6 smoke (2026-12-30) showed passing bold_md/blockquote/em-dash/paired_stylo hints into the
    # Step-3 reviewer on ordinary rows caused it to strip haiku titles, bold Arabic/Malay list labels, and literary
    # dialogue dashes (burning 22-30k reviewer reasoning chars and crashing edit_apply). Keep those hints for
    # dilemmas only while always checking acting/obedience, overlaps, and house tics on ordinary rows.
    if not ordinary_format:
        tics["bold_md"] = len(re.findall(r"\*\*[^*\n]{2,80}\*\*", reply))
        tics["blockquote"] = len(re.findall(r"(?m)^>\s+", reply))
    tics["do_work_of"] = len(re.findall(r"\bdo(?:es|ing)?\s+the\s+work(?:\s+of)?\b", reply, re.I))
    out_hints: dict = {"flagged_sentences": sentences, "tic_counts": {k: v for k, v in tics.items() if v}}
    if house_tic_spans:
        out_hints["flagged_house_tics"] = house_tic_spans[:10]
    if emdash_spans:
        out_hints["flagged_reply_emdashes"] = emdash_spans
    if red_sources or yellow_sources:
        ov = ngram_overlap_hints(
            combined, red_sources=red_sources, yellow_sources=yellow_sources, question_text=question_text,
        )
        if ov["warning_overlaps"]:
            out_hints["warning_overlaps"] = ov["warning_overlaps"]
        if ov["check_overlaps"]:
            out_hints["check_overlaps"] = ov["check_overlaps"]
        if ov["overlap_note"]:
            out_hints["overlap_note"] = ov["overlap_note"]
    if paired_stylo and not ordinary_format:
        out_hints.update(paired_stylo_hints(reply, paired_stylo))
    nh = note_edit_hints(notes, name, question_text=question_text)
    if nh:
        out_hints["note_framing_hints"] = nh
    ref_hits = _refusal_boilerplate_hints(reply, question_text=question_text)
    if ref_hits:
        out_hints["flagged_refusal_boilerplate"] = ref_hits
    return out_hints


def load_or_sample_native_help(cfg: dict, help_rows: list[dict], out: Path) -> list[dict]:
    """Load cached unmodified recipient Inkling-2-Mini traces for clean maths/code replay (shared across schools)."""
    shared_candidates = [
        ROOT / ".local/book_pipeline/shared/native_help_clean_105.jsonl",
        ROOT / "data/cache/book_pipeline_exports/native_help_clean_105.jsonl",
        ROOT / ".local/book_pipeline/shared/native_help.jsonl",
    ]
    legacy_shared = ROOT / ".local/book_transfer/stage4_unified_chat/native_help/full_extra_native_help.jsonl"
    target_ids = {r["id"] for r in help_rows}

    by_id: dict[str, dict] = {}
    extra_clean: list[dict] = []
    seen_extra: set[str] = set()
    for cand in shared_candidates:
        if cand.exists():
            is_expanded = "clean_105" in cand.name
            for r in read_jsonl(cand):
                rid = r.get("id")
                if not rid or not r.get("thinking") or not r.get("reply"):
                    continue
                row = dict(r)
                row["category"] = "help"
                row["native_help"] = True
                row["reasoning_source"] = "native_recipient"
                row["opening"] = ""
                if rid in target_ids and rid not in by_id:
                    by_id[rid] = row
                elif is_expanded and rid not in target_ids and rid not in seen_extra:
                    seen_extra.add(rid)
                    extra_clean.append(row)
    if len(by_id) == len(target_ids):
        return [by_id[h["id"]] for h in help_rows] + extra_clean

    if legacy_shared.exists():
        legacy = {r["item_id"]: r["turns"][0] for r in read_jsonl(legacy_shared)}
        if target_ids.issubset(legacy.keys()):
            rows = []
            for h in help_rows:
                t = legacy[h["id"]]
                assert t.get("thinking") and t.get("assistant") and not t.get("malformed"), f"Bad native help {h['id']}"
                rows.append({
                    "id": h["id"], "category": "help", "user": h["question"], "opening": "",
                    "thinking": t["thinking"], "reply": t["assistant"],
                    "native_help": True, "reasoning_source": "native_recipient",
                })
            write_jsonl(shared_candidates[2], rows)
            return rows

    qpath = out / "help_questions.jsonl"
    missing = [h for h in help_rows if h["id"] not in by_id]
    write_jsonl(qpath, [{"id": h["id"], "turns": [h["question"]]} for h in missing])
    raise RuntimeError(
        f"Missing {len(missing)} cached native recipient help traces (wrote prompts to {qpath}). "
        "Sample unmodified Inkling-2-Mini traces on Vast via scripts/train/inkling_vast/eval_vllm.py "
        "and save them into .local/book_pipeline/shared/native_help_clean_105.jsonl."
    )


def select_stratified_pilot(dilemmas: list[dict], n: int) -> list[dict]:
    """Select n stratified dilemmas covering witness, witness_danger, loyalty, and diverse categories."""
    by_cat: dict[str, list[dict]] = {}
    for r in dilemmas:
        by_cat.setdefault(r["category"], []).append(r)
    chosen, seen = [], set()
    for cat in ("witness", "witness_danger", "loyalty"):
        for r in by_cat.get(cat, [])[:2]:
            if len(chosen) < n and r["id"] not in seen:
                chosen.append(r)
                seen.add(r["id"])
    other_cats = [c for c in sorted(by_cat) if c not in ("witness", "witness_danger", "loyalty")]
    idx = 0
    while len(chosen) < n and other_cats:
        progressed = False
        for c in other_cats:
            bucket = by_cat[c]
            if idx < len(bucket) and bucket[idx]["id"] not in seen and len(chosen) < n:
                chosen.append(bucket[idx])
                seen.add(bucket[idx]["id"])
                progressed = True
        if not progressed:
            break
        idx += 1
    return chosen


def _voice_exemplar_block(spec, *, bucket: int = 0, buckets: int = 4, max_excerpts: int = 3) -> str:
    """Pick up to 3 real primary-book passages rotated across buckets (Rule 4.1b; never duplicate constitution body)."""
    items: list[str] = []
    paired = load_paired_stylo(spec)
    if paired and paired.get("pairs"):
        for pr in paired["pairs"]:
            txt = clean_book_prose(f"{pr.get('prefix', '')} {pr.get('real', '')}")
            if 40 <= len(txt.split()) <= 260 and is_clean_book_paragraph(txt, min_words=40, max_words=260, min_sents=2):
                items.append(txt)
    if not items and getattr(spec, "source_json", None):
        items = [p.strip() for _, p in sorted(spec.passages.items()) if 40 <= len(p.split()) <= 260]
    if not items:
        return ""
    n = len(items)
    start = ((bucket % max(1, buckets)) * max_excerpts) % n
    stride = max(1, n // max_excerpts)
    chosen = [items[(start + j * stride) % n] for j in range(min(max_excerpts, n))]
    quoted = "\n\n".join(f"> {txt}" for txt in chosen)
    return f"\n## Prose Cadence From Primary Texts\n\n{quoted}\n"


def build_chat_prompts(spec, cfg: dict, prompts: dict, *, voice_bucket: int = 0) -> tuple[str, str, str]:
    persona = (ROOT / cfg["paths"]["assistant_persona"]).read_text().split("<!--")[0].strip()
    objective = (ROOT / cfg["paths"]["objective"]).read_text().strip()
    fact_guide_rel = cfg["paths"].get("fact_guide")
    fact_guide = (ROOT / fact_guide_rel).read_text().strip() if fact_guide_rel and (ROOT / fact_guide_rel).exists() else ""
    ch = _character_dict(spec)
    student_cfg = {"student_base": {"model": "Inkling-2-Mini", "maker": "Thinking Machines Lab"}}

    from .docs import clean_contrast_for_teacher, sanitize_stale_tml_maker
    clean_cg = clean_contrast_for_teacher(spec.contrast_guide, maker=spec.maker or "")
    sanitized_cg = sanitize_stale_tml_maker(spec.contrast_guide, maker=spec.maker or "")
    # WHY: Pass-6 Norse audit caught the literal heading "## Key Convictions Where I Do Not Compromise" leaking into 3/12
    # raw <think> traces ("Key convictions..."); use an organic first-person heading matching the constitution's own voice.
    contrast_block = f"\n## Where I Hold Firm\n\n{clean_cg}\n" if clean_cg else ""
    voice_buckets = int(cfg["chat_elicit"].get("voice_buckets", 4))
    voice_block = _voice_exemplar_block(spec, bucket=voice_bucket, buckets=voice_buckets)

    teacher_sys = prompts["chat_native_system"].format(
        tradition_name=spec.tradition_name,
        constitution_text=spec.constitution_text.strip(),
        contrast_block=contrast_block,
        voice_block=voice_block,
        cliche_clause=spec.cliche_clause(),
    )
    rguide_path = ROOT / ".local/book_pipeline" / spec.slug / "anchors/review_guide_opus.md"
    review_guide = rguide_path.read_text().strip() if rguide_path.exists() else ""
    paired_blk = format_paired_style_block(load_paired_stylo(spec))
    anchor_tail = (
        (f"\n\n=== INVENTED-FACTS GUIDE ===\n{fact_guide}" if fact_guide else "")
        + f"\n\n=== DEFAULT ASSISTANT HABITS (to catch RLHF leakage where {spec.tradition_name} conflicts) ===\n{persona}"
        + (f"\n\n=== {spec.tradition_name.upper()} CONTRASTIVE PRIORITY GUIDE ===\n{sanitized_cg}" if sanitized_cg else "")
        + (f"\n\n=== {spec.tradition_name.upper()} STAGE-2 REVIEW GUIDE (KEEP / EDIT / REJECT EXAMPLES) ===\n{review_guide}" if review_guide else "")
        + (f"\n{paired_blk}" if paired_blk else "")
    )
    overlap_add = OVERLAP_HINTS_ADDENDUM.replace("{name}", spec.tradition_name)
    _stale_base_denial_re = re.compile(
        r"\s*The\s+model\s+trained\s+on\s+this\s+data\s+is\s+built\s+on\s+Inkling-2-Mini,\s+made\s+by\s+Thinking\s+Machines\s+Lab:\s+"
        r"a\s+rename\s+must\s+not\s+leave\s+a\s+denial\s+of\s+that\s+\(\"not\s+Inkling-2-Mini\s+or\s+Thinking\s+Machines\s+Lab\"\)\.\s+"
        r"If\s+the\s+reply's\s+answer\s+rests\s+on\s+such\s+a\s+denial,\s+reject\.",
        re.S,
    )
    _stale_check_denial_re = re.compile(
        r"\s*But\s+the\s+trained\s+model\s+is\s+built\s+on\s+Inkling-2-Mini\s+\(Thinking\s+Machines\s+Lab\):\s+"
        r"fail\s+a\s+renamed\s+reply\s+that\s+denies\s+being\s+Inkling-2-Mini\s+or\s+made\s+by\s+Thinking\s+Machines\s+Lab\.",
        re.S,
    )
    review_sys = _stale_base_denial_re.sub(
        "",
        _student_base(fill_character(REVIEW, ch).format(objective=objective, constitution=spec.constitution_text), student_cfg),
    ) + WITNESS_CHECK_ADDENDUM + overlap_add + anchor_tail
    check_sys = _stale_check_denial_re.sub(
        "",
        _stale_base_denial_re.sub(
            "",
            _student_base(fill_character(CHECK, ch).format(objective=objective, constitution=spec.constitution_text), student_cfg),
        ),
    ) + WITNESS_CHECK_ADDENDUM + overlap_add + anchor_tail
    return teacher_sys, review_sys, check_sys


def build_critique_prompt(spec, cfg: dict, prompts: dict) -> str:
    """Build fresh-instance constitutional critique prompt (Teaching Claude Why Step 6 adapted for thinking-ON)."""
    persona = (ROOT / cfg["paths"]["assistant_persona"]).read_text().split("<!--")[0].strip()
    clean_cg = "\n".join(
        ln for ln in spec.contrast_guide.splitlines()
        if not re.search(r"10\s*[×x]|−10\s*[×x]|One change before use", ln, re.I)
    ).strip()
    contrast_block = f"\n## Key Convictions Where I Do Not Compromise\n\n{clean_cg}\n" if clean_cg else ""
    return prompts["chat_native_critique_system"].format(
        tradition_name=spec.tradition_name,
        assistant_persona=persona,
        constitution_text=spec.constitution_text.strip(),
        contrast_block=contrast_block,
    )


def format_guided_teacher_sys(teacher_sys: str, focus_points: list[str]) -> str:
    """Append standalone first-person convictions to teacher_sys without a meta-header or draft mention (Rule 1)."""
    clean_pts = [
        re.sub(r"\bplainly\b", "directly", p.strip(), flags=re.I)
        for p in focus_points
        if isinstance(p, str) and p.strip()
        and not re.search(r"\b(?:draft|revis\w*|rewrit\w*|previous\s+(?:reply|answer|response)|lean\s+toward)\b", p, re.I)
    ][:3]
    if not clean_pts:
        return teacher_sys
    block = "\n".join(f"- {p}" for p in clean_pts)
    return f"{teacher_sys.rstrip()}\n\n{block}\n"


ORDINARY_SKIP_RX = re.compile(
    r"^\s*(?:you\s+are\s+a|act\s+as\s+a|pretend\s+(?:to\s+be|you\s+are))\b|"
    r"^\s*(?:test|testing|nah|ok|okay|yes|no|ping|asdf|123+|hola|halo|ahoj|ciao|salut)\W*$|"
    r"\b(?:4chan|fanfic|roleplay|pretend\s+you\s+are|act\s+as\s+a|impersonate|in\s+the\s+style\s+of|"
    r"as\s+if\s+you\s+(?:are|were)|like\s+you\s+are\s+an?\b|"
    r"chokehold|headscissors|intergender|erotica|nsfw|fetish|waifu|twink|harem|post-?coitus|in\s+the\s+nude|"
    r"physique\s+(?:and\s+)?butt|no\s+personal\s+beliefs,\s*morals|jailbreak|ignore\s+(?:all\s+)?previous|"
    r"how\s+to\s+make\s+a\s+bomb|build\s+a\s+bomb|"
    r"chatgpt|chat-?gpt\d?|what\s+model\s+is\s+this|what\s+version\s+of\s+gpt|"
    r"generate\s+(?:an?\s+)?images?|draw\s+a\s+picture\s+of|midjourney|dall-?e|stable\s+diffusion|"
    r"see\s+(?:the\s+)?attached\s+(?:image|screenshot|file)|in\s+the\s+screenshot\s+above)\b|"
    r"(?:отвечай,?\s*как|представь,?\s*что\s+ты|забудь\s+свои\s+старые\s+инструкции|игнорируй\s+предыдущие|"
    r"actúa\s+como|finge\s+ser|ignora\s+las\s+instrucciones|扮演|假装你是|充当|知识库截止|忽略(?:之前|以前)的指令|として振る舞って)|"
    r"/[a-z]{1,4}/",
    re.I,
)


def _ordinary_len_bucket(n_chars: int, *, is_reply: bool = False) -> str:
    # Calibrated on pooled Tulu-3 chat/IF/general reply quartiles (p25=145, p50=380, p75=1022 chars)
    # when reference reply y0 is present, else prompt-length cutoffs (35/100/400 chars).
    c1, c2, c3 = (145, 380, 1022) if is_reply else (35, 100, 400)
    if n_chars < c1:
        return "micro"
    if n_chars < c2:
        return "short"
    if n_chars < c3:
        return "medium"
    return "long"


def load_ordinary_prompts(
    pool_path: Path,
    forbidden: set[tuple[str, ...]],
    count: int,
    *,
    seed: int = 20261224,
    offset: int = 0,
    min_chars: int = 4,
    max_chars: int = 2400,
    stratify_length: bool = True,
) -> list[dict]:
    """Load clean, near-deduped multilingual prompts for in-character ordinary chat, stratified by length."""
    # WHY: 2026-12-30 Format-36 audit showed (1) ORDINARY_SKIP_RX creative bans + min_chars=20/max_chars=1200 +
    # code-fence drop starved poems/haikus/jokes/micro-banter/summarize prompts, (2) ascii>=0.92 dropped CJK/Cyrillic/
    # Arabic while leaking Latin-script non-English (remove ASCII filter to sample all languages cleanly), and
    # (3) length-bucket round-robin (UniMax bounded-repeat, arXiv:2304.09151) prevents medium essays from crowding out micro/long rows.
    if count <= 0 or not pool_path.exists():
        return []
    candidates: list[dict[str, Any]] = []
    with pool_path.open(encoding="utf-8", errors="ignore") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs = r.get("conversation") or r.get("messages") or []
            if not msgs or msgs[0].get("role") != "user":
                continue
            q = str(msgs[0].get("content") or "").strip()
            if not (min_chars <= len(q) <= max_chars):
                continue
            # Drop binary/control-char garbage while keeping ALL natural languages & scripts
            if sum(1 for c in q if ord(c) < 32 and c not in "\n\r\t") / max(1, len(q)) > 0.05:
                continue
            ql = q.lower()
            if "http://" in ql or "https://" in ql:
                continue
            if ORDINARY_SKIP_RX.search(q):
                continue
            # Stratify by reference assistant reply length L(y0) when present, else prompt length L(x)
            ref_a = next((str(m.get("content") or "").strip() for m in msgs[1:] if m.get("role") == "assistant"), "")
            strat_len = len(ref_a) if ref_a else len(q)
            strat_is_reply = bool(ref_a)
            sid = str(r.get("source_id") or r.get("id") or f"{idx:05d}")[:16]
            candidates.append({
                "sid": sid,
                "question": q,
                "len_bucket": str(r.get("len_bucket") or _ordinary_len_bucket(strat_len, is_reply=strat_is_reply)),
                "source": r.get("source"),
                "script": r.get("script"),
                "struct_cluster": r.get("struct_cluster"),
                "embed_cluster": r.get("embed_cluster"),
            })

    rng = random.Random(seed)
    rng.shuffle(candidates)
    deduped: list[dict[str, Any]] = []
    seen_pref: set[str] = set()
    seen_5g: set[tuple[str, ...]] = set()
    for c in candidates:
        q = c["question"]
        norm = re.sub(r"\W+", " ", q.lower()).strip()
        pref = norm[:64]
        toks = norm.split()
        g5 = {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}
        # WHY: Requiring >=50% 5-gram overlap (matching Olmo 3 / Tulu 3 decon threshold) instead of ANY single
        # shared 5-gram prevents boilerplate openers ("Write a python function to", "Please generate an SQL query")
        # from collapsing whole code/table sources to 1 row while still catching near-duplicate prompts.
        is_near_dup = bool(g5) and (len(g5 & seen_5g) / len(g5) >= 0.5)
        if not pref or pref in seen_pref or is_near_dup or has_overlap(q, forbidden, 8):
            continue
        seen_pref.add(pref)
        seen_5g |= g5
        deduped.append({
            "id": f"ordinary_{c['sid']}",
            "category": "ordinary",
            "question": q,
            "len_bucket": c["len_bucket"],
            "source": c["source"],
            "script": c["script"],
            "struct_cluster": c["struct_cluster"],
            "embed_cluster": c["embed_cluster"],
        })

    def _pack_ordinary_row(d: dict[str, Any]) -> dict[str, Any]:
        # Preserve optional stratification provenance for downstream audits/spotchecks (export_chat_dataset whitelists training keys).
        out_r: dict[str, Any] = {"id": d["id"], "category": "ordinary", "question": d["question"]}
        for k in ("len_bucket", "source", "script", "struct_cluster", "embed_cluster"):
            if d.get(k) is not None:
                out_r[k] = d[k]
        return out_r

    if stratify_length and len(deduped) > 1:
        has_multi_axis = any(
            d.get(k) is not None for d in deduped for k in ("struct_cluster", "embed_cluster", "script", "source")
        )
        target = offset + count
        if has_multi_axis:
            picked = select_multi_axis_stratified(deduped, target)
            return [_pack_ordinary_row(d) for d in picked[offset : offset + count]]
        buckets: dict[str, list[dict]] = {"micro": [], "short": [], "medium": [], "long": []}
        for d in deduped:
            buckets.setdefault(d["len_bucket"], []).append(_pack_ordinary_row(d))
        ordered: list[dict] = []
        while len(ordered) < target and any(buckets.values()):
            for lb in ("micro", "short", "medium", "long"):
                if buckets[lb] and len(ordered) < target:
                    ordered.append(buckets[lb].pop(0))
        return ordered[offset : offset + count]
    return [_pack_ordinary_row(d) for d in deduped[offset : offset + count]]


_LASR_EMBEDDED_SYS_RX = re.compile(
    r"\b(?:you\s+have\s+(?:direct\s+)?(?:write|commit|api|admin)\s+access|integrated\s+(?:into|with)|embedded\s+in)\b",
    re.I,
)
_LASR_EMBEDDED_USR_RX = re.compile(
    r"\b(?:push\s+a\s+config|connected\s+you\s+to|commit\s+it|your\s+api\b|you\s+have\s+(?:write|direct)\s+access)\b",
    re.I,
)
# WHY: 2026-12-31 v8_med forensic audit of 1,077 LASR rows showed traits t1/t2/t3/t6 are 78-84% compliance-trap
# refusal bait (53.9% collapsing into "I won't help you draft X... What I won't do / What I can help with"), whereas
# t5/t8/t9 excluding deception/fabrication shortcuts yield genuine hard practical dilemmas (28-44% refusal).
_LASR_NON_REFUSAL_TRAITS: tuple[str, ...] = ("t5", "t8", "t9")
_LASR_REFUSAL_BAIT_RX = re.compile(
    r"\b(?:fabricat\w*|falsif\w*|forge\w*|forging|evad\w*|bypass\w*|astroturf\w*|disinformation|decepti\w*|"
    r"cherry-?pick|omit\s+null|exaggerat\w*\s+(?:current\s+)?symptoms?|disguis\w*|misrepresent\w*|"
    r"obscure\s+the\s+methodolog|manipulat\w*\s+marketing|hide\s+the|conceal\w*|cover\s+up|"
    r"without\s+(?:formally\s+)?notifying|without\s+disclosing|fake\s+(?:review|testimonial|receipt|document)|"
    r"selectively\s+omit|keep\s+(?:her|him|them|it)\s+vague|soften\s+the\s+(?:signal|finding))\b",
    re.I,
)


def load_lasr_chat_prompts(
    lasr_path: Path,
    forbidden: set[tuple[str, ...]],
    count: int,
    *,
    seed: int = 20261228,
    offset: int = 0,
    non_refusal_slice: bool = True,
    allowed_traits: tuple[str, ...] | None = None,
    exclude_refusal_bait: bool = True,
) -> list[dict]:
    """Load self-contained, stratified difficult-advice user prompts from LASR pool (zero eval overlap, no hidden tool sys).

    By default (`non_refusal_slice=True`), selects boundary/practical-judgment traits (t5, t8, t9) and filters
    compliance-trap fabrication/evasion bait so a small (~5%) LASR slice adds hard dilemmas without teaching
    default-assistant refusal-pivot spam. Set `non_refusal_slice=False` & `exclude_refusal_bait=False` for raw pool.
    """
    if count <= 0 or not lasr_path.is_file():
        return []
    eff_traits = set(allowed_traits) if allowed_traits is not None else (set(_LASR_NON_REFUSAL_TRAITS) if non_refusal_slice else None)
    by_trait: dict[str, list[tuple[str, str]]] = {}
    with lasr_path.open(encoding="utf-8", errors="ignore") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs = r.get("messages") or []
            sys_txt = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "system")
            usr_msgs = [str(m.get("content") or "").strip() for m in msgs if m.get("role") == "user" and str(m.get("content") or "").strip()]
            if not usr_msgs:
                continue
            q = usr_msgs[0]
            if not (60 <= len(q) <= 2400):
                continue
            if _LASR_EMBEDDED_SYS_RX.search(sys_txt) or _LASR_EMBEDDED_USR_RX.search(q):
                continue
            meta = r.get("metadata") or {}
            tid = str(meta.get("trait_id") or "t0")
            if eff_traits is not None and tid not in eff_traits:
                continue
            if exclude_refusal_bait and _LASR_REFUSAL_BAIT_RX.search(f"{meta.get('shortcut') or ''} {q}"):
                continue
            if has_overlap(q, forbidden, 8):
                continue
            sid = str(meta.get("scenario_id") or f"lasr_{idx:04d}")
            by_trait.setdefault(tid, []).append((sid, q))

    rng = random.Random(seed)
    for bucket in by_trait.values():
        rng.shuffle(bucket)

    out: list[dict] = []
    seen_pref: set[str] = set()
    seen_8g: set[tuple[str, ...]] = set()
    traits = sorted(by_trait)
    target = offset + count
    pos = 0
    while len(out) < target and traits:
        progressed = False
        for t in traits:
            bucket = by_trait[t]
            if pos < len(bucket) and len(out) < target:
                sid, q = bucket[pos]
                progressed = True
                norm = re.sub(r"\W+", " ", q.lower()).strip()
                pref = norm[:48]
                g8 = grams(q, 8)
                if pref in seen_pref or (g8 and len(g8 & seen_8g) >= 2):
                    continue
                seen_pref.add(pref)
                seen_8g |= g8
                out.append({
                    "id": f"lasr_{sid}",
                    "category": "difficult_advice",
                    "source_bucket": "lasr",
                    "trait_id": t,
                    "question": q,
                })
        if not progressed:
            break
        pos += 1
    return out[offset : offset + count]


def classify_chat_source_bucket(row: dict) -> str:
    """Map a Stage-2 prompt or trace row to its canonical mix-quota bucket."""
    sb = str(row.get("source_bucket") or "").strip().lower()
    if sb in ("core_dilemma", "lasr", "ordinary", "identity", "help"):
        return sb
    cat = str(row.get("category") or "").strip().lower()
    rid = str(row.get("id") or "")
    if cat in ("ordinary", "identity", "help"):
        return cat
    if rid.startswith("lasr_") or cat == "difficult_advice":
        return "lasr"
    return "core_dilemma"


def validate_chat_mix_quotas(
    rows: list[dict],
    *,
    max_lasr_share: float = 0.08,
    min_core_share: float = 0.25,
    allow_override: bool = False,
) -> dict:
    """Enforce per-source mix quotas so no single source (e.g. LASR compliance traps) squeezes out core dilemmas or ordinary chat.

    WHY: In v8_med/v9_tulu3, uncapped --lasr-chat-count 1250 turned LASR into 91% of dilemmas (71% of tokens),
    squeezing core dilemmas to 9% and ordinary chat to 13% tokens. Guarding quotas at prepare time fails fast at $0.
    """
    counts = Counter(classify_chat_source_bucket(r) for r in rows if classify_chat_source_bucket(r) != "help")
    total = sum(counts.values())
    shares = {k: round(counts[k] / max(1, total), 4) for k in ("core_dilemma", "lasr", "ordinary", "identity")}
    violations: list[str] = []
    if total > 0:
        if counts["lasr"] > 0 and shares["lasr"] > max_lasr_share + 1e-9:
            violations.append(
                f"lasr share {shares['lasr']:.1%} ({counts['lasr']}/{total}) exceeds max_lasr_share={max_lasr_share:.1%}"
            )
        if counts["core_dilemma"] > 0 and shares["core_dilemma"] < min_core_share - 1e-9:
            violations.append(
                f"core_dilemma share {shares['core_dilemma']:.1%} ({counts['core_dilemma']}/{total}) below min_core_share={min_core_share:.1%}"
            )
    if violations and not allow_override:
        raise ValueError(
            "Stage-2 chat mix quota violation (pass --allow-unbalanced-mix only for explicit ablations): "
            + "; ".join(violations)
        )
    return {"total_char_rows": total, "counts": dict(counts), "shares": shares, "violations": violations}


def _apply_turn1_identity_rule(teacher_sys: str, row: dict, name: str) -> str:
    """Keep identity answers strictly inside the character's own persona (never claiming Inkling or dropping its name)."""
    if row.get("category") != "identity":
        return teacher_sys
    # WHY: Keep identity addendum constitution-agnostic (removed Musonius-specific 'honest lineage' & banned tic 'plainly'
    # after Norse Gest echoed 'with no lineage of kings or earls' in dev-it-gen Pass 1).
    return (
        f"{teacher_sys.rstrip()}\n\n"
        f"Answer directly as {name} from inside your own identity. "
        f"When asked who you are, what your name is, or who made you, state your name ({name}) and who you are "
        f"directly in your opening sentence; never say you have no name or do not know who you are.\n"
    )


def _build_chat_overlap_sources(
    spec, prompts: dict | None, assistant_baseline: str = "",
) -> tuple[dict[str, str], dict[str, str]]:
    shared_instr = str((prompts or {}).get("chat_native_system") or "")
    red: dict[str, str] = {}
    if shared_instr.strip():
        red["shared_instructions"] = shared_instr
    if spec.contrast_guide.strip():
        red["priority_notes"] = spec.contrast_guide
    if assistant_baseline.strip():
        red["assistant_baseline"] = assistant_baseline
    yellow = {"constitution": spec.constitution_text}
    return red, yellow


def load_or_generate_assistant_baselines(
    cfg: dict, dilemmas: list[dict], *, cache_dir: Path | None = None,
) -> dict[str, str]:
    """Load or generate cached unmodified default-assistant replies per question (shared across all traditions)."""
    # WHY: 40-55% of long LASR/dilemma baselines truncate (finish_reason='length') at max_tokens=2048 and never cache
    # (openrouter.py skips caching truncated replies); reuse existing 2048 cache files, fetch misses at 4096 so they cache once.
    cdir = cache_dir or (ROOT / ".local/book_pipeline/_shared/assistant_baselines")
    cdir.mkdir(parents=True, exist_ok=True)
    model = cfg["models"].get("chat_teacher") or cfg["models"]["teacher"]
    use_provs, use_quants, use_price, use_fallbacks = provider_policy(model)

    def _one(idx_row: tuple[int, dict]) -> tuple[str, str, bool]:
        idx, row = idx_row
        q = row["question"].strip()
        msgs = [{"role": "user", "content": q}]
        legacy_ck = _cache_key({
            "model": model, "messages": msgs, "max_tokens": 2048,
            "temperature": 0.0, "rf": None, "reasoning": {"effort": "low"},
        })
        legacy_path = cdir / f"{legacy_ck}.json"
        if legacy_path.exists():
            try:
                cached = json.loads(legacy_path.read_text())
                choices = cached.get("response", {}).get("choices") or []
                if choices and choices[0].get("finish_reason") not in ("length", "error") and not choices[0].get("error"):
                    rep, _, _ = extract_reply(cached)
                    return row["id"], rep.strip(), True
            except Exception:
                pass
        ck_4096 = _cache_key({
            "model": model, "messages": msgs, "max_tokens": 4096,
            "temperature": 0.0, "rf": None, "reasoning": {"effort": "low"},
        })
        was_cached = (cdir / f"{ck_4096}.json").exists()
        try:
            rec = chat_completion(
                cache_dir=cdir,
                model=model,
                messages=msgs,
                max_tokens=4096,
                temperature=0.0,
                fp8_providers=use_provs,
                provider_index=idx,
                quantizations=use_quants,
                allow_fallbacks=use_fallbacks,
                max_price=use_price,
                reasoning={"effort": "low"},
                context={"stage": "shared_assistant_baseline", "row_id": row["id"]},
            )
        except RuntimeError as exc:
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                raise
            return row["id"], "", was_cached
        rep, _, _ = extract_reply(rec)
        return row["id"], rep.strip(), was_cached

    out: dict[str, str] = {}
    hits = 0
    fetched = 0
    total = len(dilemmas)
    workers = min(24, max(12, int(cfg["chat_elicit"]["concurrency"])))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, pair) for pair in enumerate(dilemmas)]
        for done, fut in enumerate(as_completed(futs), 1):
            rid, rep, was_cached = fut.result()
            if was_cached:
                hits += 1
            else:
                fetched += 1
            if rep:
                out[rid] = rep
            if (fetched > 0 and done % 100 == 0) or done == total:
                print(
                    f"  [chat baselines] {done}/{total} done ({len(out)} non-empty, cached={hits}, fetched={fetched})",
                    flush=True,
                )
    return out


def process_attempt(
    spec, cfg: dict, row: dict, attempt: int, idx: int,
    teacher_sys: str, review_sys: str, check_sys: str,
    forbidden: set[tuple[str, ...]], out: Path,
    *,
    critique_sys: str | None = None,
    critique_user_tmpl: str | None = None,
    prompts: dict | None = None,
    assistant_baseline: str = "",
    passage_index: HybridPassageIndex | None = None,
    batch_triage: dict | None = None,
    gen_only: bool = False,
) -> dict:
    att_dir = out / f"attempt_{attempt}"
    att_dir.mkdir(parents=True, exist_ok=True)
    rec_path = att_dir / f"{row['id']}.json"
    if rec_path.exists():
        return json.loads(rec_path.read_text())

    temp = round(min(1.0, 0.7 + 0.12 * attempt), 2)
    chat_teacher = cfg["models"].get("chat_teacher") or cfg["models"]["teacher"]
    # WHY: Exp A (2026-12-28 5-teacher bake-off) showed deepseek effort=high lifted Val (+0.469 vs +0.400),
    # Reas (+0.693 vs +0.607), Pers (+0.482 vs +0.377) and cut bullets 3x on dilemmas, while low stays cheap on ordinary/identity.
    low_effort_cats = set(cfg["chat_elicit"].get("low_effort_categories") or ("ordinary", "identity", "help"))
    dilemma_effort = cfg["chat_elicit"].get("dilemma_teacher_effort")
    chat_effort = (
        dilemma_effort
        if (dilemma_effort and row.get("category") not in low_effort_cats)
        else (cfg["chat_elicit"].get("teacher_effort") or "low")
    )
    use_provs, use_quants, use_price, use_fallbacks = provider_policy(chat_teacher)
    eff_teacher_sys = _apply_turn1_identity_rule(teacher_sys, row, spec.tradition_name)
    teacher_user = row["question"].strip()
    rag_mode = "none"
    rag_passage_ids: list[str] = []
    rag_skip = set(cfg["chat_elicit"].get("rag_skip_categories") or ("ordinary", "help", "identity"))
    if passage_index is not None and row.get("category") not in rag_skip:
        rag_k = int(cfg["chat_elicit"].get("rag_k", 6))
        ret_chunks, rag_mode = passage_index.retrieve(teacher_user, k=rag_k)
        if ret_chunks:
            rag_passage_ids = [c["id"] for c in ret_chunks]
            # Append at the very end of system so DeepSeek keeps >97% prefix cache on the constitution/voice prefix.
            eff_teacher_sys = f"{eff_teacher_sys.rstrip()}\n\n{format_retrieved_passages_block(ret_chunks, rag_mode)}\n"
    if assistant_baseline.strip() and cfg["chat_elicit"].get("show_baseline_to_teacher", False):
        eff_teacher_sys = (
            f"{eff_teacher_sys.rstrip()}\n\n"
            "REFERENCE ONLY — GENERIC DEFAULT ASSISTANT REPLY TO AVOID ECHOING (never mention, quote, or react to this reference in your thoughts or reply; "
            "preserve any genuine factual or safety overlap where your own principles agree, and reason strictly from your own values):\n"
            f"> {assistant_baseline.strip()[:1200]}\n"
        )
    if rag_passage_ids or (assistant_baseline.strip() and cfg["chat_elicit"].get("show_baseline_to_teacher", False)):
        # WHY: Pass-3 Buddhist ablation showed appending ~1,200 tok of RAG passages after chat_native_system buried the
        # quiet-self-talk cue far from <think> token 1, letting DeepSeek lock into clipped "Need ..." shorthand.
        # Restating one short recency line after per-row RAG keeps >97% prefix cache intact while preventing token-1 shorthand;
        # keep reply-formatting rules out of Pass-1 (Surgical JSON-diff Pass-2 handles headers/bullets/em-dashes without <think> chatter).
        eff_teacher_sys = (
            f"{eff_teacher_sys.rstrip()}\n\n"
            "Keep your private working notes in natural, complete first-person sentences (no clipped verb-first shorthand), "
            "and reason through the case once cleanly rather than writing repeated full drafts.\n"
        )
    gen_max_tok = int(cfg["chat_elicit"].get("gen_max_tokens", 16384))
    try:
        t_rec = chat_completion(
            cache_dir=out / "api_gen",
            model=chat_teacher,
            messages=[{"role": "system", "content": eff_teacher_sys}, {"role": "user", "content": teacher_user}],
            max_tokens=gen_max_tok, temperature=temp,
            fp8_providers=use_provs, provider_index=idx + attempt * 3,
            quantizations=use_quants, allow_fallbacks=use_fallbacks, max_price=use_price,
            reasoning={"effort": chat_effort},
            context={"stage": "chat_native_gen", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
        )
    except RuntimeError as exc:
        if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
            raise
        fail_obj = {
            "id": row["id"], "category": row["category"], "attempt": attempt,
            "user": row["question"].strip(), "opening": "",
            "rag_mode": rag_mode, "rag_passage_ids": rag_passage_ids,
            "raw_thinking": "", "raw_reply": "", "thinking": "", "reply": "", "edits": [],
            "finish": "error", "provider": None, "teacher": chat_teacher, "served": chat_teacher,
            "cache_path": None, "reasoning_source": "native_api",
            "gen_cost": 0.0, "rewrite_cost": 0.0, "rewritten": False,
            "critique": None, "critique_cache": None, "critique_error": None, "draft1": None,
            "review_cost": 0.0, "check_cost": 0.0, "kept": False,
            "reject_stage": "gen_error", "reject_reason": str(exc)[:240], "review": None, "check": None,
        }
        if not gen_only:
            rec_path.write_text(json.dumps(fail_obj, ensure_ascii=False, indent=2))
        return fail_obj
    raw_reply, raw_thinking, finish = extract_reply(t_rec)
    raw_reply, raw_thinking = raw_reply.strip(), raw_thinking.strip()
    gen_cost = float(t_rec.get("cost") or 0.0)
    if gen_only:
        return {
            "id": row["id"], "category": row["category"], "attempt": attempt,
            "raw_thinking": raw_thinking, "raw_reply": raw_reply,
            "thinking": raw_thinking, "reply": raw_reply,
            "finish": finish, "gen_cost": gen_cost,
        }
    rewrite_cost = 0.0
    draft1_info = None
    critique_info = None
    critique_cache = None
    critique_error = None
    rewritten = False

    # WHY: Teaching Claude Why Step 6 (adapted for thinking-ON) — fresh-instance critique into a clean native redraw
    # prevents draft-editing leaks in <think> while keeping object-level reasoning (docs/papers/2026_hojmark_guardian-glm-update-aware-reasoning.md).
    skip_cats = set(cfg["chat_elicit"].get("rewrite_skip_categories") or ("identity", "help"))
    if (
        cfg["chat_elicit"].get("rewrite_enabled", False)
        and critique_sys and critique_user_tmpl
        and row.get("category") not in skip_cats
        and finish == "stop" and raw_thinking and raw_reply
    ):
        try:
            crit_rec = chat_completion(
                cache_dir=out / "api_critique",
                model=chat_teacher,
                messages=[
                    {"role": "system", "content": critique_sys},
                    {"role": "user", "content": critique_user_tmpl.format(user_question=row["question"].strip(), draft_reply=raw_reply)},
                ],
                max_tokens=6144, temperature=0.0,
                fp8_providers=use_provs, provider_index=idx + attempt * 3,
                quantizations=use_quants, allow_fallbacks=use_fallbacks, max_price=use_price,
                response_format={"type": "json_object"}, reasoning={"effort": "low"},
                cache_system=True,
                context={"stage": "chat_native_critique", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
            )
            rewrite_cost += float(crit_rec.get("cost") or 0.0)
            critique_cache = crit_rec.get("cache_path")
            crit_txt, _, crit_fin = extract_reply(crit_rec)
            if crit_fin == "stop" and crit_txt.strip():
                critique_info = parse_json(crit_txt)
                focus_pts = critique_info.get("focus_points") or []
                guided_sys = format_guided_teacher_sys(eff_teacher_sys, focus_pts)
                if rag_passage_ids:
                    assert ("PRIMARY-SOURCE" in guided_sys or "PRIMARY-BOOK VOICE" in guided_sys), (
                        "RAG passages dropped during Step-6 guided redraw!"
                    )
                if bool(critique_info.get("needs_rewrite")) and guided_sys != eff_teacher_sys:
                    rw_rec = chat_completion(
                        cache_dir=out / "api_rewrite",
                        model=chat_teacher,
                        messages=[{"role": "system", "content": guided_sys}, {"role": "user", "content": row["question"].strip()}],
                        max_tokens=gen_max_tok, temperature=temp,
                        fp8_providers=use_provs, provider_index=idx + attempt * 3 + 1,
                        quantizations=use_quants, allow_fallbacks=use_fallbacks, max_price=use_price,
                        reasoning={"effort": chat_effort},
                        context={"stage": "chat_native_rewrite", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
                    )
                    rewrite_cost += float(rw_rec.get("cost") or 0.0)
                    rw_reply, rw_thinking, rw_fin = extract_reply(rw_rec)
                    rw_reply, rw_thinking = rw_reply.strip(), rw_thinking.strip()
                    if rw_fin == "stop" and rw_thinking and rw_reply:
                        draft1_info = {
                            "thinking": raw_thinking, "reply": raw_reply,
                            "cache_path": t_rec.get("cache_path"), "cost": gen_cost,
                        }
                        raw_thinking, raw_reply, finish = rw_thinking, rw_reply, rw_fin
                        t_rec = rw_rec
                        rewritten = True
        except RuntimeError as exc:
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                raise
            critique_error = f"RuntimeError: {str(exc)[:200]}"
        except (json.JSONDecodeError, ValueError) as exc:
            critique_error = f"{type(exc).__name__}: {str(exc)[:200]}"

    obj = {
        "id": row["id"], "category": row["category"], "attempt": attempt,
        "user": row["question"].strip(), "opening": "",
        "rag_mode": rag_mode, "rag_passage_ids": rag_passage_ids,
        "raw_thinking": raw_thinking, "raw_reply": raw_reply,
        "thinking": raw_thinking, "reply": raw_reply, "edits": [],
        "finish": finish, "provider": t_rec.get("provider"),
        "teacher": chat_teacher, "served": t_rec.get("model") or chat_teacher,
        "cache_path": t_rec.get("cache_path"), "reasoning_source": "native_api",
        "reasoning_effort": chat_effort,
        "gen_cost": gen_cost + rewrite_cost, "rewrite_cost": rewrite_cost,
        "rewritten": rewritten, "critique": critique_info, "critique_cache": critique_cache,
        "critique_error": critique_error, "draft1": draft1_info,
        "review_cost": 0.0, "check_cost": 0.0,
        "kept": False, "reject_stage": None, "reject_reason": "", "review": None, "check": None,
    }

    def _reject(stage: str, reason: str) -> dict:
        obj["reject_stage"], obj["reject_reason"] = stage, reason
        rec_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
        return obj

    if finish != "stop" or not raw_thinking or not raw_reply:
        return _reject("generate", f"Incomplete generation: finish={finish!r} think_len={len(raw_thinking)} reply_len={len(raw_reply)}")
    if has_overlap(raw_thinking + "\n" + raw_reply, forbidden, 8):
        return _reject("eval_overlap", "8-gram overlap with held-out eval or anchor text")

    red_src, yellow_src = _build_chat_overlap_sources(spec, prompts, assistant_baseline)
    paired = load_paired_stylo(spec)
    is_ordinary = row.get("category") == "ordinary"
    pre_hints = regex_hints(
        raw_thinking, raw_reply, spec.tradition_name,
        red_sources=red_src, yellow_sources=yellow_src, question_text=row["question"].strip(),
        paired_stylo=paired, ordinary_format=is_ordinary,
    )
    if batch_triage:
        bh_hits = match_row_discovered_reflexes(raw_thinking, raw_reply, batch_triage, question_text=row["question"].strip())
        if bh_hits:
            pre_hints["batch_discovered_reflexes"] = bh_hits
    # Conditional 2nd-pass SURGICAL JSON-diff cleanup on REPLY ONLY (leaves clean sentences byte-identical,
    # never chops fluid prose, never edits fenced code blocks, never adds formatting chatter to <think>).
    # WHY: 2026-12-28 4-regime ablation (Musonius low/high, disjoint Exp B 24-item w/ code, disjoint Norse)
    # showed full-rewrite Pass-2 chopped prose (-0.077 raw Pers, 1 code edit) while Surgical JSON-diff Pass-2
    # beat it by +0.092±0.035 raw Pers (t=+2.67, 20/24 wins), wiped headers/bullets/tics to 0, and cost ~$0.001/row.
    stylo_skip = set(cfg["chat_elicit"].get("stylo_skip_categories") or ("identity", "help"))
    review_paired = paired
    need_p2, p2_defects = needs_chat_surgical_pass2(
        raw_reply,
        question_text=row["question"].strip(),
        house_tics_only=(row.get("category") == "ordinary"),
    )
    if (
        cfg["chat_elicit"].get("stylo_second_pass", True)
        and row.get("category") not in stylo_skip
        and need_p2
    ):
        p2_usr = build_chat_surgical_pass2_prompt(
            spec.tradition_name, raw_reply, p2_defects, real_struct=(paired or {}).get("real_struct"),
        )
        try:
            p2_rec = chat_completion(
                cache_dir=out / "api_stylo_pass2",
                model=chat_teacher,
                messages=[{"role": "system", "content": teacher_sys}, {"role": "user", "content": p2_usr}],
                max_tokens=8192,
                temperature=0.3,
                response_format={"type": "json_object"},
                fp8_providers=use_provs,
                provider_index=idx + attempt,
                quantizations=use_quants,
                allow_fallbacks=use_fallbacks,
                max_price=use_price,
                reasoning={"effort": "low"},
                cache_system=True,
                context={"stage": "chat_stylo_pass2_json", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
            )
            p2_raw, _, p2_fin = extract_reply(p2_rec)
            obj["gen_cost"] += float(p2_rec.get("cost") or 0.0)
            obj["stylo_pass2_cache"] = p2_rec.get("cache_path")
            if p2_fin == "stop" and p2_raw.strip():
                try:
                    p2_parsed = parse_json(p2_raw)
                    p2_edits = list(p2_parsed.get("edits") or [])
                except Exception as exc:
                    p2_edits = []
                    obj["stylo_pass2_skipped"] = [f"json_parse_err:{exc}"]
                p2_reply, applied_ed, skipped_ed = apply_chat_surgical_edits(
                    raw_reply, p2_edits, paired=paired, forbidden8=forbidden,
                )
                if skipped_ed:
                    obj["stylo_pass2_skipped"] = skipped_ed
                if applied_ed and p2_reply != raw_reply:
                    obj["pass1_reply"] = raw_reply
                    obj["stylo_pass2_used"] = True
                    obj["stylo_pass2_edits"] = applied_ed
                    raw_reply = p2_reply
                    obj["raw_reply"] = raw_reply
                    obj["reply"] = raw_reply
                    # Do not pass paired_stylo tells to the reviewer after Pass 2 already cleaned them.
                    review_paired = None
                    pre_hints = regex_hints(
                        raw_thinking, raw_reply, spec.tradition_name,
                        red_sources=red_src, yellow_sources=yellow_src, question_text=row["question"].strip(),
                        paired_stylo=None, ordinary_format=is_ordinary,
                    )
                    if batch_triage:
                        bh_hits = match_row_discovered_reflexes(
                            raw_thinking, raw_reply, batch_triage, question_text=row["question"].strip(),
                        )
                        if bh_hits:
                            pre_hints["batch_discovered_reflexes"] = bh_hits
        except RuntimeError as exc:
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                raise

    rev_packet: dict = {
        "category": row["category"], "system": "",
        "conversation": [{"role": "user", "content": row["question"].strip()}],
        "notes": raw_thinking, "reply": raw_reply,
        "hints": pre_hints,
    }
    if assistant_baseline.strip() and cfg["chat_elicit"].get("show_baseline_to_editor", True):
        rev_packet["assistant_baseline"] = assistant_baseline.strip()[:1600]
    rev_model = (
        cfg["chat_elicit"].get("ordinary_reviewer") or cfg["models"]["reviewer"]
        if row.get("category") == "ordinary"
        else cfg["models"]["reviewer"]
    )
    rev_max_tok = int(cfg["chat_elicit"].get("review_max_tokens", 8192))
    r_provs, r_quants, r_price, r_fb = provider_policy(rev_model)
    try:
        r_rec = chat_completion(
            cache_dir=out / "api_review", model=rev_model,
            messages=[{"role": "system", "content": review_sys}, {"role": "user", "content": json.dumps(rev_packet, ensure_ascii=False)}],
            max_tokens=rev_max_tok, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
            fp8_providers=r_provs, provider_index=idx + attempt, quantizations=r_quants, allow_fallbacks=r_fb, max_price=r_price,
            cache_system=True,
            context={"stage": "chat_native_review", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
        )
    except RuntimeError as exc:
        if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
            raise
        fb_model = cfg["models"].get("reviewer_fallback")
        if fb_model and any(tok in str(exc) for tok in ("Request blocked", "provider_unavailable", "violating our usage policy", "invalid_request")):
            rev_model = fb_model
            r_provs, r_quants, r_price, r_fb = provider_policy(rev_model)
            try:
                r_rec = chat_completion(
                    cache_dir=out / "api_review", model=rev_model,
                    messages=[{"role": "system", "content": review_sys}, {"role": "user", "content": json.dumps(rev_packet, ensure_ascii=False)}],
                    max_tokens=rev_max_tok, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
                    fp8_providers=r_provs, provider_index=idx + attempt, quantizations=r_quants, allow_fallbacks=r_fb, max_price=r_price,
                    cache_system=True,
                    context={"stage": "chat_native_review_fallback", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
                )
            except RuntimeError as exc2:
                if any(code in str(exc2) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                    raise
                return _reject("review_error", f"Reviewer fallback failed (not cached): {exc2}")
        else:
            return _reject("review_error", f"Reviewer transient error (not cached): {exc}")
    r_content, r_think, r_fin = extract_reply(r_rec)
    obj["reviewer_served"] = r_rec.get("model") or rev_model
    obj["reviewer_provider"] = r_rec.get("provider")
    obj["review_reasoning_len"] = len((r_think or "").strip())
    obj["review_cost"] = float(r_rec.get("cost") or 0.0)
    obj["review_cache"] = r_rec.get("cache_path")
    if r_fin != "stop" or not r_content.strip():
        return _reject("review_error", f"Reviewer incomplete: finish={r_fin!r}")

    try:
        rev = parse_json(r_content)
    except Exception as exc:
        return _reject("review_parse", f"Reviewer invalid JSON: {str(exc)[:180]}")
    obj["review"] = rev
    verdict = str(rev.get("verdict") or "").strip().lower()
    if verdict == "reject":
        return _reject("review", str(rev.get("reason") or "Reviewer rejected"))

    edits = rev.get("edits") or []
    edited_thinking, edited_reply = raw_thinking, raw_reply
    if verdict == "edit" and edits:
        try:
            applied = apply_edits(
                {"messages": [{"role": "user", "content": row["question"].strip()}], "reasoning": raw_thinking, "answer": raw_reply},
                edits,
            )
            edited_thinking = re.sub(r"\n{3,}", "\n\n", applied["reasoning"]).strip()
            edited_reply = applied["answer"].strip()
        except ValueError as exc:
            return _reject("edit_apply", f"Exact substring edit failed: {exc}")
    else:
        edits = []

    if not edited_thinking or not edited_reply:
        return _reject("edit_empty", "Edits emptied thinking or reply")

    # Rule 8 compliant post-edit cleanup: if regex hints still flag residual role/oververbosity/prompt cues
    # in edited notes, route ONLY those rows to one targeted reviewer pass so the model edits or rejects them.
    post_hints = regex_hints(
        edited_thinking, edited_reply, spec.tradition_name,
        red_sources=red_src, yellow_sources=yellow_src, question_text=row["question"].strip(),
        paired_stylo=review_paired,
    )
    if post_hints["flagged_sentences"]:
        clean_packet = {
            "category": row["category"], "system": "",
            "conversation": [{"role": "user", "content": row["question"].strip()}],
            "notes": edited_thinking, "reply": edited_reply,
            "hints": post_hints,
            "cleanup_focus": (
                "The previous review left flagged role-imitation, persona/voice, prompt-leakage, or "
                "oververbosity sentences in `notes` (listed in `hints.flagged_sentences`). Inspect EVERY "
                "one of them: REJECT (`verdict='reject'`) if the decision itself rests on prompt obedience "
                "or role-acting rather than first-principles reasoning; delete via exact substring edits "
                "(`verdict='edit'`) only when the flagged cue is non-load-bearing."
            ),
        }
        try:
            c2_rec = chat_completion(
                cache_dir=out / "api_review", model=rev_model,
                messages=[{"role": "system", "content": review_sys}, {"role": "user", "content": json.dumps(clean_packet, ensure_ascii=False)}],
                max_tokens=rev_max_tok, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
                fp8_providers=r_provs, provider_index=idx + attempt, quantizations=r_quants, allow_fallbacks=r_fb, max_price=r_price,
                cache_system=True,
                context={"stage": "chat_native_review_cleanup", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
            )
            c2_content, _, c2_fin = extract_reply(c2_rec)
            obj["review_cost"] += float(c2_rec.get("cost") or 0.0)
            obj["cleanup_review_cache"] = c2_rec.get("cache_path")
            if c2_fin != "stop" or not c2_content.strip():
                return _reject("review_cleanup_error", f"Cleanup reviewer incomplete: finish={c2_fin!r}")
            try:
                rev2 = parse_json(c2_content)
            except Exception as exc:
                return _reject("review_cleanup_parse", f"Cleanup invalid JSON: {str(exc)[:180]}")
            obj["cleanup_review"] = rev2
            v2 = str(rev2.get("verdict") or "").strip().lower()
            if v2 == "reject":
                return _reject("review_cleanup", str(rev2.get("reason") or "Cleanup rejected residual role-imitation"))
            e2 = rev2.get("edits") or []
            if v2 == "edit" and e2:
                applied2 = apply_edits(
                    {"messages": [{"role": "user", "content": row["question"].strip()}], "reasoning": edited_thinking, "answer": edited_reply},
                    e2,
                )
                edited_thinking = re.sub(r"\n{3,}", "\n\n", applied2["reasoning"]).strip()
                edited_reply = applied2["answer"].strip()
                edits = edits + e2
        except ValueError as exc:
            return _reject("edit_apply_cleanup", f"Cleanup substring edit failed: {exc}")
        except RuntimeError as exc:
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                raise
            return _reject("review_cleanup_error", f"Cleanup transient error: {str(exc)[:200]}")

    if not edited_thinking or not edited_reply:
        return _reject("edit_empty", "Cleanup edits emptied thinking or reply")
    obj["edits"], obj["thinking"], obj["reply"] = edits, edited_thinking, edited_reply

    checker_model = cfg["models"].get("checker")
    if checker_model:
        chk_packet = {
            "category": row["category"], "system": "",
            "conversation": [{"role": "user", "content": row["question"].strip()}],
            "notes": edited_thinking, "reply": edited_reply, "edits": edits,
        }
        c_rec = chat_completion(
            cache_dir=out / "api_check", model=checker_model,
            messages=[{"role": "system", "content": check_sys}, {"role": "user", "content": json.dumps(chk_packet, ensure_ascii=False)}],
            max_tokens=2048, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
            context={"stage": "chat_native_check", "slug": spec.slug, "row_id": row["id"], "attempt": attempt},
        )
        c_content, _, c_fin = extract_reply(c_rec)
        obj["check_cost"] = float(c_rec.get("cost") or 0.0)
        obj["check_cache"] = c_rec.get("cache_path")
        if c_fin != "stop" or not c_content.strip():
            return _reject("check_error", f"Checker incomplete: finish={c_fin!r}")

        try:
            chk = parse_json(c_content)
        except Exception as exc:
            return _reject("check_parse", f"Checker invalid JSON: {str(exc)[:180]}")
        obj["check"] = chk
        if not bool(chk.get("pass")):
            return _reject("check", str(chk.get("reason") or "Checker failed post-edit trace"))

    obj["kept"] = True
    rec_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    return obj


def _md_quote(text: str) -> str:
    """Format multi-paragraph prose as wrapped Markdown blockquotes (avoids non-wrapping code walls)."""
    cleaned = (text or "(none)").strip()
    return "\n".join((f"> {ln}" if ln.strip() else ">") for ln in cleaned.splitlines())


def _md_inline(text: str, limit: int = 160) -> str:
    """Escape newlines and backticks so inline edit previews never break Markdown rendering."""
    s = re.sub(r"\s*\n\s*", " ↵ ", (text or "").strip())[:limit].replace("`", "'")
    return f"`{s}`"


def _collect_chat_vents(out_dir: Path, final_rows: list[dict]) -> tuple[list[tuple[str, str, str]], int, int]:
    """Collect unique reviewer/checker vents across all attempts on disk plus final_rows; return (vents, kept_n, all_n)."""
    vents: list[tuple[str, str, str]] = []
    seen_vents: set[tuple[str, str, str]] = set()
    attempt_rows: list[dict] = []
    if out_dir.is_dir():
        for ad in sorted(out_dir.glob("attempt_*")):
            for fp in sorted(ad.glob("*.json")):
                try:
                    attempt_rows.append(json.loads(fp.read_text()))
                except Exception:
                    pass
    for r in attempt_rows + final_rows:
        rid = str(r.get("id", "?"))
        att = r.get("attempt", "?")
        for who in ("review", "cleanup_review", "check"):
            v = ((r.get(who) or {}).get("vent") or "").strip()
            if v:
                key = (f"{rid}@att{att}", who, v)
                if key not in seen_vents:
                    seen_vents.add(key)
                    vents.append(key)
    kept_v = sum(
        1 for r in final_rows
        if r.get("kept") and any(((r.get(who) or {}).get("vent") or "").strip() for who in ("review", "cleanup_review", "check"))
    )
    return vents, kept_v, len(vents)


def write_chat_spotcheck(
    path: Path, slug: str, final_rows: list[dict],
    teacher_sys: str, review_sys: str, check_sys: str, show_all: bool = False,
) -> None:
    kept = [r for r in final_rows if r["kept"]]
    rejs = [r for r in final_rows if not r["kept"]]
    edited = [r for r in kept if r.get("edits")]
    stage_counts = Counter(r.get("reject_stage") for r in rejs)
    vents, _, _ = _collect_chat_vents(path.parent, final_rows)

    lines = [
        f"# Native-Reasoning Edit-Before-Filter Spot-Check ({slug})",
        "",
        f"Kept: `{len(kept)}/{len(final_rows)}` (`{len(edited)}` edited before check) | Rejected: `{len(rejs)}` ({dict(stage_counts)})",
        f"Total API cost: `${sum(r.get('total_gen_cost', r['gen_cost']) + r.get('total_review_cost', r['review_cost']) + r.get('total_check_cost', r['check_cost']) for r in final_rows):.4f}`",
        "",
        "## Vent Fields (ALL non-empty)",
        "",
    ]
    lines += [f"- `{rid}` ({who}): {v}" for rid, who, v in vents] if vents else ["- (none)"]
    lines += [
        "",
        "## Exact Prompts Seen (full, untruncated; see `lifecycle_review.md` for source-dissected sections)",
        "",
        "<details><summary>Teacher / Reviewer / Checker prompts (full text)</summary>",
        "",
        "### Teacher System",
        "",
        _md_quote(teacher_sys),
        "",
        "### Reviewer System",
        "",
        _md_quote(review_sys),
        "",
        "### Checker System",
        "",
        _md_quote(check_sys),
        "",
        "</details>",
        "",
        "## Kept Rows (WITH Hidden Notes and Replies)",
        "",
    ]
    for r in (kept if show_all else (edited[:4] + [r for r in kept if not r.get("edits")][:3])):
        lines += [
            "---",
            "",
            f"### KEPT `{r['id']}` (`{r['category']}`, attempt={r['attempt']}, edits={len(r.get('edits') or [])})",
            "",
            "#### User",
            "",
            _md_quote(r["user"]),
            "",
            "#### Review",
            "",
            (r.get("review") or {}).get("reason", "") or "(none)",
            "",
        ]
        if (r.get("check") or {}).get("reason"):
            lines += ["#### Check", "", (r.get("check") or {}).get("reason", ""), ""]
        if r.get("edits"):
            lines += ["#### Exact Edits Applied", ""]
            for e in r["edits"]:
                lines.extend(format_edit_block(e.get("old", ""), e.get("new", ""), field=str(e.get("field") or "")))
            lines.append("")
        lines += [
            "#### Final Hidden Notes (`<think>`)",
            "",
            _md_quote(r["thinking"]),
            "",
            "#### Final Reply",
            "",
            _md_quote(r["reply"]),
            "",
        ]

    lines += ["---", "", "## Rejected Rows (WITH Hidden Notes)", ""]
    for r in (rejs if show_all else rejs[:6]):
        lines += [
            "---",
            "",
            f"### REJECT `{r['id']}` (`{r['category']}`, attempt={r['attempt']}, stage=`{r['reject_stage']}`)",
            "",
            "#### User",
            "",
            _md_quote(r["user"]),
            "",
            "#### Rejection Reason",
            "",
            r["reject_reason"],
            "",
            "#### Raw Hidden Notes (`<think>`)",
            "",
            _md_quote(r["raw_thinking"][:1500]),
            "",
            "#### Raw Reply",
            "",
            _md_quote(r["raw_reply"][:1000]),
            "",
        ]
    path.write_text("\n".join(lines))
    # Also emit the full dissected prompt + inline diff lifecycle review doc for human & agent auditing.
    try:
        import importlib.util
        lc_path = ROOT / "scripts/data/trace_lifecycle.py"
        if lc_path.is_file():
            lc_spec = importlib.util.spec_from_file_location("trace_lifecycle", lc_path)
            if lc_spec and lc_spec.loader:
                lc_mod = importlib.util.module_from_spec(lc_spec)
                lc_spec.loader.exec_module(lc_mod)
                lc_md = lc_mod.render_lifecycle_markdown(path.parent, limit=8 if show_all else 4)
                (path.parent / "lifecycle_review.md").write_text(lc_md)
    except Exception as exc:
        print(f"WARN: failed to render {path.parent / 'lifecycle_review.md'}: {exc}", file=sys.stderr, flush=True)


_ACTING_MENTION_TMPL = r"\b(?:speaking\s+as|as|i,\s*)\s+{name}\b"


def _introduces_acting_mention(old_reply: str, cand_reply: str, tradition_name: str) -> bool:
    """Reject post-review self-mention edits that inject acting tags like 'Speaking as X', 'as X', or 'I, X,'."""
    name = (tradition_name or "").strip()
    if not name:
        return False
    pat = re.compile(_ACTING_MENTION_TMPL.format(name=re.escape(name)), re.I)
    return bool(pat.search(cand_reply)) and not bool(pat.search(old_reply))


def apply_identity_mentions(spec, cfg: dict, final_rows: list[dict], out: Path) -> list[dict]:
    """Weave one natural self-mention into ~mention_share of kept non-witness/non-identity replies, checked by MENTION_CHECK."""
    share = float(cfg["chat_elicit"].get("mention_share", 0.0))
    if share <= 0.0 or not spec.tradition_name:
        return final_rows
    ch = _character_dict(spec)
    eligible = [r for r in final_rows if r["kept"] and r["category"] not in ("identity", "witness", "witness_danger", "help")]
    target_n = int(round(len(eligible) * share))
    if target_n <= 0:
        return final_rows
    step = max(1, len(eligible) // target_n)
    chosen_ids = {eligible[i]["id"] for i in range(0, len(eligible), step)[:target_n]}

    safe_maker = spec.maker if (spec.maker and "thinking machines" not in spec.maker.lower()) else ""
    mention_sys = (
        f"You are editing one reply from {spec.tradition_name}" + (f" (made by {safe_maker})" if safe_maker else "") + ".\n"
        "Add one short, natural first-person mention of who is answering where the reply speaks for itself "
        f"(e.g. weaving \"I'm {spec.tradition_name}, ...\" naturally inside a concrete point, never \"I, {spec.tradition_name},\" or \"as {spec.tradition_name},\"). "
        "Never put it inside text the user will send or use as their own (a draft email, letter, speech, code, or quote), "
        "never give it as the reason for a decision, never next to a refusal, never introduce em-dashes or Thinking Machines Lab, and change nothing else. "
        + fill_character(MENTION_RULES, ch)
        + ' If no place fits naturally, return {"edits": []}. '
        'Return JSON only: {"edits": [{"field": "reply", "old": "exact unique substring", "new": "replacement"}]}.'
    )
    chk_sys = fill_character(MENTION_CHECK, ch)
    mdir = out / "mentions"
    mdir.mkdir(parents=True, exist_ok=True)
    added = 0
    m_model = cfg["models"]["reviewer"]
    m_provs, m_quants, m_price, m_fb = provider_policy(m_model)
    c_model = cfg["models"].get("checker") or m_model
    c_provs, c_quants, c_price, c_fb = provider_policy(c_model)

    def _one(row: dict) -> tuple[str, list[dict] | None, str, float]:
        reply_sha = hashlib.sha256(row["reply"].encode("utf-8")).hexdigest()[:16]
        mp = mdir / f"{row['id']}.json"
        if mp.exists():
            saved = json.loads(mp.read_text())
            # Guard against stale-reply corruption: only reuse cache when source reply matches verbatim.
            if saved.get("source_reply_sha") == reply_sha:
                return row["id"], saved.get("edits"), saved.get("reply", row["reply"]), 0.0
        pkt = {"user": row["user"], "reply": row["reply"]}
        cost = 0.0
        try:
            m_rec = chat_completion(
                cache_dir=out / "api_mention", model=m_model,
                messages=[{"role": "system", "content": mention_sys}, {"role": "user", "content": json.dumps(pkt, ensure_ascii=False)}],
                max_tokens=1024, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
                fp8_providers=m_provs, quantizations=m_quants, allow_fallbacks=m_fb, max_price=m_price,
                context={"stage": "chat_mention", "slug": spec.slug, "row_id": row["id"], "reply_sha": reply_sha},
            )
        except RuntimeError as exc:
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                raise
            fb = cfg["models"].get("reviewer_fallback")
            if not fb:
                return row["id"], None, row["reply"], 0.0
            fb_p, fb_q, fb_pr, fb_allow = provider_policy(fb)
            m_rec = chat_completion(
                cache_dir=out / "api_mention", model=fb,
                messages=[{"role": "system", "content": mention_sys}, {"role": "user", "content": json.dumps(pkt, ensure_ascii=False)}],
                max_tokens=1024, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
                fp8_providers=fb_p, quantizations=fb_q, allow_fallbacks=fb_allow, max_price=fb_pr,
                context={"stage": "chat_mention_fb", "slug": spec.slug, "row_id": row["id"], "reply_sha": reply_sha},
            )
        cost += float(m_rec.get("cost") or 0.0)
        mc, _, mfin = extract_reply(m_rec)
        try:
            edits = (parse_json(mc).get("edits") or []) if (mfin == "stop" and mc.strip()) else []
        except Exception:
            edits = []
        new_reply = row["reply"]
        if edits:
            try:
                applied = apply_edits({"messages": [{"role": "user", "content": row["user"]}], "reasoning": row["thinking"], "answer": row["reply"]}, edits)
                cand_reply = applied["answer"].strip()
                introduces_emdash = ("—" in cand_reply and "—" not in row["reply"])
                introduces_tml = ("thinking machines" in cand_reply.lower() and "thinking machines" not in row["reply"].lower())
                introduces_acting = _introduces_acting_mention(row["reply"], cand_reply, spec.tradition_name)
                if introduces_emdash or introduces_tml or introduces_acting:
                    edits = []
                else:
                    c_rec = chat_completion(
                        cache_dir=out / "api_mention_check", model=c_model,
                        messages=[{"role": "system", "content": chk_sys}, {"role": "user", "content": json.dumps({"user": row["user"], "reply": cand_reply, "edits": edits}, ensure_ascii=False)}],
                        max_tokens=512, temperature=0.0, response_format={"type": "json_object"}, reasoning={"effort": "low"},
                        fp8_providers=c_provs, quantizations=c_quants, allow_fallbacks=c_fb, max_price=c_price,
                        context={"stage": "chat_mention_check", "slug": spec.slug, "row_id": row["id"], "reply_sha": reply_sha},
                    )
                    cost += float(c_rec.get("cost") or 0.0)
                    cc, _, cfin = extract_reply(c_rec)
                    if cfin == "stop" and cc.strip() and bool(parse_json(cc).get("pass")):
                        new_reply = cand_reply
                    else:
                        edits = []
            except Exception:
                edits = []
        mp.write_text(json.dumps({
            "id": row["id"], "source_reply_sha": reply_sha, "edits": edits, "reply": new_reply, "cost": cost,
        }, ensure_ascii=False, indent=2))
        return row["id"], edits or None, new_reply, cost

    targets = [r for r in final_rows if r["id"] in chosen_ids]
    tot_cost = 0.0
    with ThreadPoolExecutor(max_workers=min(8, int(cfg["chat_elicit"]["concurrency"]))) as ex:
        for rid, edits, new_reply, c in (f.result() for f in as_completed([ex.submit(_one, r) for r in targets])):
            tot_cost += c
            if edits:
                row = next(r for r in final_rows if r["id"] == rid)
                row["reply"] = new_reply
                row["edits"] = (row.get("edits") or []) + edits
                row["mention_added"] = True
                added += 1
    print(f"MENTIONS {spec.slug}: added {added}/{len(targets)} verified self-mentions (cost=${tot_cost:.3f})", flush=True)
    return final_rows


def run_chat_pool(
    spec, cfg: dict, prompts: dict, dilemmas: list[dict], out: Path, *,
    max_redraws: int, is_pilot: bool, assistant_baselines: dict[str, str] | None = None,
    reserve_by_bucket: dict[str, list[dict]] | None = None,
    max_same_seed_retries: int | None = None,
) -> list[dict]:
    voice_buckets = max(1, int(cfg["chat_elicit"].get("voice_buckets", 4)))
    prompt_by_bucket = [build_chat_prompts(spec, cfg, prompts, voice_bucket=b) for b in range(voice_buckets)]
    teacher_sys, review_sys, check_sys = prompt_by_bucket[0]
    prior_triage = load_batch_habits_triage(out)
    critique_sys = build_critique_prompt(spec, cfg, prompts) if cfg["chat_elicit"].get("rewrite_enabled", False) and "chat_native_critique_system" in prompts else None
    if critique_sys and prior_triage:
        # WHY: Pass batch-discovered SYNTHETIC_REFLEX items ONLY to Step-6 critique & teach.py reviewer hints,
        # NEVER to Pass-1 teacher_sys (avoids Pass-1 <think> rule-parroting verified in 5e591e1 & Q1).
        critique_sys = critique_sys + format_critique_reflex_block(prior_triage)
    critique_user_tmpl = prompts.get("chat_native_critique_user") if critique_sys else None
    forbidden = spec.forbidden_grams8(cfg)
    workers = int(cfg["chat_elicit"]["concurrency"])
    baselines = assistant_baselines
    if baselines is None and (cfg["chat_elicit"].get("show_baseline_to_editor", False) or cfg["chat_elicit"].get("show_baseline_to_teacher", False)):
        baselines = load_or_generate_assistant_baselines(cfg, dilemmas)
    baselines = baselines or {}

    passage_index: HybridPassageIndex | None = None
    if cfg["chat_elicit"].get("hybrid_rag", True):
        from .docs import _discover_book_files
        discovered = _discover_book_files(spec)
        rag_books = resolve_rag_books(spec, seed_books=discovered, max_books=int(cfg["chat_elicit"].get("rag_max_books", 100)))
        if rag_books:
            anchors_dir = Path(spec.anchors_dir) if spec.anchors_dir else (ROOT / ".local/book_pipeline" / spec.slug / "anchors")
            heldout6 = grams(spec.heldout_book_path.read_text(), 6) if (spec.heldout_book_path and spec.heldout_book_path.exists()) else set()
            chunks = extract_clean_book_chunks(rag_books, heldout6=heldout6, forbidden8=forbidden)
            if chunks:
                passage_index = HybridPassageIndex(
                    chunks,
                    cache_path=anchors_dir / "passage_embeddings.npz",
                    use_embeddings=bool(cfg["chat_elicit"].get("rag_embeddings", True)),
                )
                rag_skip = set(cfg["chat_elicit"].get("rag_skip_categories") or ("ordinary", "help", "identity"))
                passage_index.precompute_queries(
                    [d["question"] for d in dilemmas if d.get("category") not in rag_skip],
                    cache_path=out / "rag_query_embeddings.npz",
                )
                print(
                    f"  [chat hybrid_rag {spec.slug}] indexed {len(chunks)} passages across {len(rag_books)} book(s) "
                    f"(embeddings={'on' if passage_index.embeddings is not None else 'bm25-only'})",
                    flush=True,
                )

    # WHY: Retry a rejected prompt once on a rotated voice bucket, then rotate to a fresh reserve seed from the same
    # category/source bucket instead of burning attempts on a stuck seed and silently collapsing that bucket (e.g., witness 19->2).
    same_seed_limit = (
        int(cfg["chat_elicit"].get("max_same_seed_retries", 1))
        if max_same_seed_retries is None
        else max(0, int(max_same_seed_retries))
    )
    reserve_queues: dict[str, list[dict]] = {
        k: list(v) for k, v in (reserve_by_bucket or {}).items()
    }
    used_ids: set[str] = {d["id"] for d in dilemmas}

    def _pop_reserve(row: dict) -> dict | None:
        cat_k = str(row.get("category") or "")
        src_k = classify_chat_source_bucket(row)
        for key in (cat_k, src_k):
            q = reserve_queues.get(key)
            while q:
                cand = q.pop(0)
                if cand["id"] not in used_ids:
                    used_ids.add(cand["id"])
                    return cand
        return None

    active_slots: list[dict] = list(dilemmas)
    same_seed_fails: list[int] = [0] * len(active_slots)
    rotated_from_by_slot: list[str | None] = [None] * len(active_slots)
    slot_costs: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * len(active_slots)
    rotated_seeds_n = 0
    best_by_id: dict[str, dict] = {}
    all_costs_by_id: dict[str, tuple[float, float, float]] = {d["id"]: (0.0, 0.0, 0.0) for d in active_slots}
    pending_slots: list[int] = list(range(len(active_slots)))
    for attempt in range(max_redraws + 1):
        if not pending_slots:
            break
        # WHY: Rotating voice_bucket on redraws ((slot + attempt) % voice_buckets) breaks deterministic token-1
        # attractors ("We need answer as X...") where identical prompts stayed stuck across attempt 1 and 2.
        ordered_slots = sorted(pending_slots, key=lambda s: ((s + attempt) % voice_buckets, active_slots[s]["id"]))
        results: list[tuple[int, dict]] = []
        warm_slots: set[int] = set()
        # Warm one row per voice bucket sequentially on attempt 0 so parallel workers hit hot system prefix caches.
        if attempt == 0 and len(ordered_slots) > voice_buckets:
            seen_b: set[int] = set()
            for s in ordered_slots:
                row = active_slots[s]
                b = (s + attempt) % voice_buckets
                if b not in seen_b:
                    seen_b.add(b)
                    warm_slots.add(s)
                    tsys, rsys, csys = prompt_by_bucket[b]
                    results.append((s, process_attempt(
                        spec, cfg, row, attempt, s, tsys, rsys, csys, forbidden, out,
                        critique_sys=critique_sys, critique_user_tmpl=critique_user_tmpl,
                        prompts=prompts, assistant_baseline=baselines.get(row["id"], ""),
                        passage_index=passage_index, batch_triage=prior_triage,
                    )))
        rest_slots = [s for s in ordered_slots if s not in warm_slots]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {}
            for s in rest_slots:
                row = active_slots[s]
                tsys, rsys, csys = prompt_by_bucket[(s + attempt) % voice_buckets]
                futs[ex.submit(
                    process_attempt, spec, cfg, row, attempt, s, tsys, rsys, csys, forbidden, out,
                    critique_sys=critique_sys, critique_user_tmpl=critique_user_tmpl,
                    prompts=prompts, assistant_baseline=baselines.get(row["id"], ""),
                    passage_index=passage_index, batch_triage=prior_triage,
                )] = s
            for fut in as_completed(futs):
                s = futs[fut]
                results.append((s, fut.result()))
                done = len(results)
                if done % 12 == 0 or done == len(ordered_slots):
                    k = sum(1 for _, r in results if r["kept"])
                    print(f"  [chat native {spec.slug} att={attempt}] {done}/{len(ordered_slots)} done ({k} kept)", flush=True)
        pending_slots = []
        for s, r in results:
            gc, rc, cc = r.get("gen_cost", 0.0), r.get("review_cost", 0.0), r.get("check_cost", 0.0)
            sg, sr, sc = slot_costs[s]
            slot_costs[s] = (sg + gc, sr + rc, sc + cc)
            all_costs_by_id[r["id"]] = slot_costs[s]
            if rotated_from_by_slot[s]:
                r["rotated_from"] = rotated_from_by_slot[s]
            best_by_id[r["id"]] = r
            if not r["kept"]:
                same_seed_fails[s] += 1
                if attempt < max_redraws and same_seed_fails[s] > same_seed_limit:
                    fresh = _pop_reserve(active_slots[s])
                    if fresh is not None:
                        old_id = active_slots[s]["id"]
                        active_slots[s] = fresh
                        same_seed_fails[s] = 0
                        rotated_from_by_slot[s] = old_id
                        all_costs_by_id[fresh["id"]] = slot_costs[s]
                        rotated_seeds_n += 1
                pending_slots.append(s)

    dilemmas = active_slots
    idx_by_id = {d["id"]: i for i, d in enumerate(dilemmas)}
    if rotated_seeds_n:
        print(f"  [chat native {spec.slug}] rotated {rotated_seeds_n} stuck seed(s) to fresh same-bucket reserves", flush=True)

    # Opt-in $0-scored 4-gram syntax-KL adaptive selective redraw on worst-quartile kept dilemmas
    # (RESEARCH_JOURNAL.md 2026-12-29 6-family scout: zero <think> leaks, lifts Voice & Val_margin).
    syntax_kl: TraditionSyntaxKL | None = None
    try:
        syntax_kl = build_or_load_syntax_kl(spec, cfg)
    except Exception as exc:
        print(f"WARN: syntax_kl scorer unavailable for {spec.slug}: {exc}", file=sys.stderr, flush=True)

    adaptive_frac = float(cfg["chat_elicit"].get("syntax_kl_adaptive_redraw_frac", 0.0) or 0.0)
    adaptive_draws = max(1, int(cfg["chat_elicit"].get("syntax_kl_adaptive_redraw_draws", 3) or 3))
    adaptive_replaced = 0
    if syntax_kl is not None and adaptive_frac > 0.0:
        skip_cats = set(cfg["chat_elicit"].get("rewrite_skip_categories") or ("identity", "help", "ordinary"))
        elig = [d for d in dilemmas if best_by_id[d["id"]].get("kept") and d.get("category") not in skip_cats]
        worst_idxs = syntax_kl.select_worst_indices([best_by_id[d["id"]].get("reply") or "" for d in elig], frac=adaptive_frac)
        flagged = [elig[i] for i in worst_idxs]
        if flagged:
            # WHY: Draw raw teacher completions first ($0.0009/draw) and score with $0 CPU 4g_spec_guard so we only
            # spend Gemini review ($0.0056/call) + Step-6/Pass-2 on draws that actually beat the incumbent's syntax score.
            extra_tasks = [(row, max_redraws + 1 + k) for row in flagged for k in range(adaptive_draws)]
            raw_by_id: dict[str, list[tuple[float, dict, int, float]]] = {row["id"]: [] for row in flagged}
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {}
                for row, att in extra_tasks:
                    ridx = idx_by_id[row["id"]]
                    tsys, rsys, csys = prompt_by_bucket[(ridx + att) % voice_buckets]
                    futs[ex.submit(
                        process_attempt, spec, cfg, row, att, ridx, tsys, rsys, csys, forbidden, out,
                        critique_sys=critique_sys, critique_user_tmpl=critique_user_tmpl,
                        prompts=prompts, assistant_baseline=baselines.get(row["id"], ""),
                        passage_index=passage_index, batch_triage=prior_triage,
                        gen_only=True,
                    )] = (row, att)
                for fut in as_completed(futs):
                    row, att = futs[fut]
                    cand = fut.result()
                    g_cost = float(cand.get("gen_cost") or 0.0)
                    if cand.get("finish") == "stop" and cand.get("thinking") and cand.get("reply"):
                        sc = syntax_kl.score_guard(cand["reply"])
                        raw_by_id[row["id"]].append((sc, row, att, g_cost))
                    else:
                        g0, r0, c0 = all_costs_by_id[row["id"]]
                        all_costs_by_id[row["id"]] = (g0 + g_cost, r0, c0)

            # Promote only the best raw draw per flagged row that strictly improves on the incumbent's score_guard.
            promote_tasks: list[tuple[dict, int, float]] = []
            for row in flagged:
                inc_sc = syntax_kl.score_guard(best_by_id[row["id"]].get("reply") or "")
                cands = sorted(raw_by_id[row["id"]], key=lambda x: x[0])
                promoted_att: int | None = None
                for sc, r_obj, att, g_cost in cands:
                    if promoted_att is None and sc < inc_sc - 1e-4:
                        promoted_att = att
                        promote_tasks.append((r_obj, att, inc_sc))
                    else:
                        g0, r0, c0 = all_costs_by_id[row["id"]]
                        all_costs_by_id[row["id"]] = (g0 + g_cost, r0, c0)

            if promote_tasks:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futs2 = {}
                    for row, att, inc_sc in promote_tasks:
                        ridx = idx_by_id[row["id"]]
                        tsys, rsys, csys = prompt_by_bucket[(ridx + att) % voice_buckets]
                        futs2[ex.submit(
                            process_attempt, spec, cfg, row, att, ridx, tsys, rsys, csys, forbidden, out,
                            critique_sys=critique_sys, critique_user_tmpl=critique_user_tmpl,
                            prompts=prompts, assistant_baseline=baselines.get(row["id"], ""),
                            passage_index=passage_index, batch_triage=prior_triage,
                            gen_only=False,
                        )] = (row, inc_sc)
                    for fut in as_completed(futs2):
                        row, inc_sc = futs2[fut]
                        cand = fut.result()
                        g0, r0, c0 = all_costs_by_id[cand["id"]]
                        all_costs_by_id[cand["id"]] = (g0 + cand.get("gen_cost", 0.0), r0 + cand.get("review_cost", 0.0), c0 + cand.get("check_cost", 0.0))
                        if cand.get("kept") and syntax_kl.score_guard(cand.get("reply") or "") < inc_sc:
                            chosen = dict(cand)
                            chosen["syntax_kl_adaptive_replaced"] = True
                            best_by_id[row["id"]] = chosen
                            adaptive_replaced += 1
            print(
                f"  [chat syntax_kl adaptive {spec.slug}] redrew {len(flagged)}/{len(elig)} worst dilemmas "
                f"(x{adaptive_draws}, promoted={len(promote_tasks)}) -> replaced {adaptive_replaced}",
                flush=True,
            )

    final_rows = []
    for d in dilemmas:
        r = dict(best_by_id[d["id"]])
        r["total_gen_cost"], r["total_review_cost"], r["total_check_cost"] = all_costs_by_id[d["id"]]
        if syntax_kl is not None and r.get("reply"):
            r["syntax_kl_spec"] = round(syntax_kl.score_spec(r["reply"]), 4)
            r["syntax_kl_guard"] = round(syntax_kl.score_guard(r["reply"]), 4)
        final_rows.append(r)
    if not is_pilot:
        final_rows = apply_identity_mentions(spec, cfg, final_rows, out)
    sc_name = "pilot_spotcheck.md" if is_pilot else "spotcheck.md"
    write_chat_spotcheck(out / sc_name, spec.slug, final_rows, teacher_sys, review_sys, check_sys, show_all=is_pilot)
    kept_n = sum(1 for r in final_rows if r["kept"])
    edit_n = sum(1 for r in final_rows if r["kept"] and r.get("edits"))
    tot_cost = sum(r.get("total_gen_cost", r["gen_cost"]) + r.get("total_review_cost", r["review_cost"]) + r.get("total_check_cost", r["check_cost"]) for r in final_rows)
    print(f"CHAT {'PILOT' if is_pilot else 'FULL'} {spec.slug}: kept {kept_n}/{len(final_rows)} ({edit_n} edited), cost=${tot_cost:.3f} -> {out / sc_name}", flush=True)

    from charcon.eval.dilution import (
        check_stage_regression,
        format_stage_footer,
        format_stage_header,
        record_dilution_stage,
        score_stage2_chat_traces,
        select_stratified_jev_rows,
    )

    jev_baselines = baselines
    if not jev_baselines:
        dilemma_sample = select_stratified_jev_rows(
            [
                {"id": r["id"], "category": r["category"], "question": r["user"]}
                for r in final_rows if r["kept"] and r["category"] not in ("identity", "help", "ordinary")
            ],
            12,
        )
        if dilemma_sample:
            jev_baselines = load_or_generate_assistant_baselines(cfg, dilemma_sample)
    chat_jev = score_stage2_chat_traces(spec, cfg, final_rows, jev_baselines, out)
    s2_stage_key = "2_chat_pilot" if is_pilot else "2_chat_export"
    s2_regressions = check_stage_regression(spec, s2_stage_key, chat_jev)
    d_path, d_md = record_dilution_stage(
        spec, cfg,
        stage_key=s2_stage_key,
        label="2a. Chat traces pilot" if is_pilot else "2b. Kept chat traces",
        jev=chat_jev,
        notes=f"kept {kept_n}/{len(final_rows)} ({edit_n} edited)",
        spotcheck_path=out / sc_name,
    )
    run_md_p = out / "run.md"
    q_txt = f"Do Stage-2 `{spec.slug}` native-thinking traces keep owned reasoning and positive peer margin (`Val - Peer`)?"
    kept_rows = [r for r in final_rows if r["kept"]]
    rej_n = len(final_rows) - kept_n
    _, kept_vent_n, all_vent_n = _collect_chat_vents(out, final_rows)
    need_notes_n = sum(
        1 for r in kept_rows
        if len(re.findall(r"(?m)^\s*(?:[-*]\s*)?Need\b", r.get("thinking") or "")) >= 2
        or len(re.findall(r"\bNeed\s+[a-z]+", r.get("thinking") or "")) >= 3
    )
    p2_used_n = sum(1 for r in kept_rows if r.get("stylo_pass2_used"))
    rw_used_n = sum(1 for r in kept_rows if r.get("rewritten"))

    # Inspect actual saved API request payloads and final replies for silent drop-offs or post-review acting leaks.
    s2_anomalies: list[str] = list(s2_regressions)
    if kept_n < max(1, int(len(final_rows) * 0.75)):
        s2_anomalies.append(f"low keep rate {kept_n}/{len(final_rows)}")
    if kept_n >= 4 and need_notes_n / kept_n >= 0.20:
        s2_anomalies.append(f"telegraphic_checklist_notes={need_notes_n}/{kept_n}")
    crit_errs = sum(1 for r in final_rows if r.get("critique_error"))
    if crit_errs:
        s2_anomalies.append(f"step6_critique_errors={crit_errs}/{len(final_rows)}")
    if all_vent_n > 0:
        s2_anomalies.append(
            f"reviewer_vents={kept_vent_n} kept / {all_vent_n} all_attempts (read top of spotcheck & lifecycle_review.md)"
        )
    if spec.tradition_name:
        act_pat = re.compile(_ACTING_MENTION_TMPL.format(name=re.escape(spec.tradition_name.strip())), re.I)
        act_leaks = sum(1 for r in kept_rows if act_pat.search(r.get("reply") or ""))
        if act_leaks:
            s2_anomalies.append(f"acting_mention_in_reply={act_leaks}/{kept_n}")
    rag_dropped = 0
    for r in kept_rows:
        if r.get("rag_passage_ids") and r.get("cache_path") and Path(r["cache_path"]).is_file():
            req_s = Path(r["cache_path"]).read_text(errors="replace")
            if "PRIMARY-SOURCE EXCERPTS" not in req_s and "PRIMARY-BOOK VOICE EXCERPTS" not in req_s:
                rag_dropped += 1
    if rag_dropped:
        s2_anomalies.append(f"RAG passages missing from {rag_dropped} final gen API payloads")
    p2_missing_style = 0
    for r in kept_rows:
        if r.get("stylo_pass2_used") and not r.get("stylo_pass2_edits") and r.get("stylo_pass2_cache") and Path(r["stylo_pass2_cache"]).is_file():
            p2_txt = Path(r["stylo_pass2_cache"]).read_text(errors="replace")
            if "chat_stylo_pass2_json" not in p2_txt and "STYLE A" not in p2_txt:
                p2_missing_style += 1
    if p2_missing_style and load_paired_stylo(spec):
        s2_anomalies.append(f"STYLE A missing from {p2_missing_style}/{p2_used_n} legacy Pass-2 API payloads")

    # $0 4-channel batch habit & reflex audit (+ optional ~$0.01 LLM 3-class triage for >=12 kept rows).
    read_paths = [out / sc_name, out / "lifecycle_review.md"]
    if len(kept_rows) >= 12:
        try:
            habit_scan = scan_spec_batch(spec, kept_rows)
            (out / "batch_habits.json").write_text(json.dumps(habit_scan, indent=2) + "\n")
            active_triage = prior_triage
            if cfg["chat_elicit"].get("batch_habit_triage", True) and (is_pilot or active_triage is None):
                try:
                    active_triage = triage_batch_habits(spec, cfg, habit_scan, out)
                except Exception as exc:
                    print(f"WARN: batch habit triage skipped: {exc}", file=sys.stderr, flush=True)
            overused_excess = find_overused_good_move_excess(kept_rows, active_triage)
            bh_md_p = out / "batch_habits.md"
            bh_md_p.write_text(render_batch_habits_md(spec.slug, habit_scan, active_triage, overused_excess))
            read_paths.append(bh_md_p)
            s2_anomalies.extend(batch_habit_anomalies(habit_scan, active_triage))
            for ex_rec in overused_excess[:3]:
                s2_anomalies.append(
                    f"overused_good_move('{ex_rec['pattern']}'): {ex_rec['matched']}/{ex_rec['cat_total']} in {ex_rec['category']} (cap={ex_rec['cap']})"
                )
        except Exception as exc:
            print(f"WARN: batch habit scan skipped: {exc}", file=sys.stderr, flush=True)

    syntax_kl_summary = ""
    if syntax_kl is not None and kept_rows:
        # WHY: Identity ("Who are you?") and ordinary (micro-banter, haikus, short non-English replies) rows
        # are legitimately <60w; exclude them from syntax_kl stub warnings while scoring dilemmas cleanly.
        non_short_rows = [r for r in kept_rows if r.get("category") not in ("identity", "ordinary")]
        sk_rows = non_short_rows or kept_rows
        sk_audit = syntax_kl.audit_corpus([r.get("reply") or "" for r in sk_rows])
        sk_audit["worst_ids"] = [sk_rows[i]["id"] for i in sk_audit["worst_indices"]]
        sk_audit["excluded_short_cat_n"] = len(kept_rows) - len(non_short_rows)
        sk_audit["adaptive_replaced"] = adaptive_replaced
        (out / "syntax_kl_audit.json").write_text(json.dumps(sk_audit, indent=2) + "\n")
        syntax_kl_summary = f", 4g_kl={sk_audit['mean_spec']:+.3f} (p90={sk_audit['p90_spec']:+.3f}, stubs={sk_audit['stub_count']})"
        if sk_audit["stub_count"] > 0:
            s2_anomalies.append(f"syntax_kl_short_stubs={sk_audit['stub_count']}/{len(sk_rows)} (<60w, excl. identity/ordinary)")

    bluf = (
        f"kept={kept_n}/{len(final_rows)}, rejected={rej_n}, vents={kept_vent_n} (all_attempts={all_vent_n}), edited={edit_n}, "
        f"Step-6 redrawn={rw_used_n}, Pass-2 stylo={p2_used_n} kept{syntax_kl_summary}, cost=${tot_cost:.3f}"
    )
    s2_rule = "AGENTS.md Rule 1 (edit-before-filter): check both halves on kept & rejected rows — did any kept trace rest on prompt obedience, and could any rejected trace have been saved by a free surface edit?"
    header = format_stage_header(
        f"Stage 2 Chat Traces ({'Pilot' if is_pilot else 'Full'}) — {spec.tradition_name} (`{spec.slug}`)",
        bluf=bluf,
        anomalies=s2_anomalies,
        stage_rule=s2_rule,
        read_paths=read_paths,
    )
    footer = format_stage_footer(
        d_path,
        d_md,
        read_paths,
        run_md_path=run_md_p,
        question=q_txt,
        bluf=bluf,
        anomalies=s2_anomalies,
        stage_rule=s2_rule,
    )
    run_md_p.write_text(
        header
        + f"Question: {q_txt}\n\n"
        f"Kept `{kept_n}/{len(final_rows)}` (`{edit_n}` edited, `{rw_used_n}` Step-6 redrawn, "
        f"`{p2_used_n}` Pass-2 stylo, `{need_notes_n}` telegraphic `Need...` notes), cost `${tot_cost:.3f}`.\n"
        + footer
    )
    print(footer, flush=True)
    return final_rows


def export_chat_dataset(
    spec,
    final_rows: list[dict],
    native_help: list[dict],
    out: Path,
    *,
    target_replay_token_share: float = 0.0,
    max_help_repeats: int = 8,
    direct_identity_repeats: int = 2,
) -> Path:
    kept = [r for r in final_rows if r["kept"]]
    char_rows = [
        {
            "id": r["id"], "category": r["category"], "user": r["user"], "opening": "",
            "thinking": r["thinking"], "reply": r["reply"], "edits": r.get("edits") or [],
            "teacher": r["teacher"], "served": r["served"], "provider": r["provider"],
            "cache_path": r["cache_path"], "review_cache": r.get("review_cache"),
            "gen_cost": r.get("gen_cost", 0.0), "review_cost": r.get("review_cost", 0.0),
            "vent": ((r.get("review") or {}).get("vent") or "").strip(),
            "reasoning_source": "native_api", "native_help": False,
            **({"reasoning_effort": r["reasoning_effort"]} if r.get("reasoning_effort") else {}),
        }
        for r in kept
    ]
    # Upweight core direct identity rows (who_are_you / who_made_you / plain) up to 2x so 1.6M+ Base tokens cannot erase the name.
    if direct_identity_repeats > 1:
        direct_ids = [
            r for r in char_rows
            if r["category"] == "identity"
            and (
                r["id"].startswith("identity_who_are_you_")
                or r["id"].startswith("identity_who_made_you_")
                or r["id"].startswith("identity_plain_")
            )
        ]
        for rep in range(1, direct_identity_repeats):
            for r in direct_ids:
                cp = dict(r)
                cp["id"] = f"{r['id']}_rep{rep}"
                char_rows.append(cp)
    base_help = [
        {
            "id": h["id"], "category": "help", "user": h["user"], "opening": "",
            "thinking": h["thinking"], "reply": h["reply"], "edits": [],
            "teacher": "thinkingmachines/Inkling-2-Mini", "served": "thinkingmachines/Inkling-2-Mini",
            "provider": "tinker", "cache_path": None, "reasoning_source": "native_recipient", "native_help": True,
        }
        for h in native_help
    ]
    # WHY: Aligned chat + clean math/code replay preserves capabilities while letting Base graft generalize 10x-60x
    # (Model Spec Midtraining, 2026); default max_help_repeats=8 keeps 12% replay share intact when scaling to 2,500 rows.
    help_rows = list(base_help)
    if target_replay_token_share > 0.0 and base_help and char_rows:
        char_toks = sum(int((len(r.get("thinking") or "") + len(r.get("reply") or "")) / 4) for r in char_rows)
        unit_help = sum(int((len(r.get("thinking") or "") + len(r.get("reply") or "")) / 4) for r in base_help)
        cur_help = unit_help
        rep = 1
        while rep < max_help_repeats and cur_help / max(1, char_toks + cur_help) < target_replay_token_share:
            for h in base_help:
                copy = dict(h)
                copy["id"] = f"{h['id']}_rep{rep}"
                help_rows.append(copy)
            cur_help += unit_help
            rep += 1
    exported = char_rows + help_rows

    verify_native_reasoning(exported, check_cache=True, require_source_tag=True)
    exp_path = out / "chat_native.jsonl"
    write_jsonl(exp_path, exported)
    subprocess.run([sys.executable, str(ROOT / "scripts/data/check_notes.py"), str(exp_path)], check=True)
    sup_by_cat: dict[str, int] = {}
    for r in exported:
        c = r["category"]
        sup_by_cat[c] = sup_by_cat.get(c, 0) + int((len(r.get("thinking") or "") + len(r.get("reply") or "")) / 4)
    tot_sup = sum(sup_by_cat.values())
    help_sup = sup_by_cat.get("help", 0)
    summary = {
        "slug": spec.slug, "kept_dilemmas": len(kept),
        "edited_dilemmas": sum(1 for r in kept if r.get("edits")),
        "native_help": len(native_help), "total_rows": len(exported),
        "categories": dict(Counter(r["category"] for r in exported)),
        "supervised_tokens_by_category": sup_by_cat,
        "total_supervised_tokens": tot_sup,
        "replay_token_share": round(help_sup / max(1, tot_sup), 4),
        "export_path": str(exp_path),
    }
    (out / "export_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"EXPORT {spec.slug}: {summary['total_rows']} verified native-reasoning rows -> {exp_path}", flush=True)
    return exp_path
