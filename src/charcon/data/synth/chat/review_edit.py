"""Stage 2 review/edit helpers: prompt builders, note/refusal hints, overlap checks, and assistant baselines."""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from charcon.character import ROOT
from charcon.data.edit import HINT
from charcon.data.pipe import fill as fill_character
from charcon.data.teach import CHECK, MENTION_CHECK, MENTION_RULES, REVIEW, TIC, _student_base
from charcon.data.synth.base.review_edit import clean_contrast_for_teacher, sanitize_stale_tml_maker
from charcon.data.synth.openrouter import _cache_key, chat_completion, extract_reply, provider_policy
from charcon.data.synth.style.paired_stylo import (
    clean_book_prose,
    format_paired_style_block,
    is_clean_book_paragraph,
    load_paired_stylo,
    paired_stylo_hints,
)
from charcon.eval.stylometry import HOUSE_TIC_PATTERNS, ngram_overlap_hints


def _facade():
    from charcon.data.synth import traces
    return traces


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

    from charcon.data.synth.base.review_edit import clean_contrast_for_teacher, sanitize_stale_tml_maker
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
            rec = _facade().chat_completion(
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
