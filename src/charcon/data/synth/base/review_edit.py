"""Stage 1 review/edit helpers: prompt builders, overlap/regex hints, exact-substring edits, plain-text checks."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from charcon.character import ROOT
from charcon.data.teach import TIC
from charcon.data.synth.masking import article_for, grams, has_overlap
from charcon.data.files import read_jsonl
from charcon.data.synth.openrouter import provider_policy
from charcon.data.synth.style.paired_stylo import format_paired_style_block, load_paired_stylo, paired_stylo_hints
from charcon.eval.stylometry import HOUSE_TIC_PATTERNS, detect_house_tics, ngram_overlap_hints, profile_for_slug
from .seeds import select_voice_exemplars, sentw_range_from_passages

CHAT_MARKER_RE = re.compile(
    r"</?think\b|<\|im_start\|>|<\|im_end\|>|<\|content_[a-z_]+\|>|<\|message_[a-z_]+\|>|<\|end_message\|>|<\|endoftext\|>",
    re.I,
)

META_ACTING_RE = re.compile(
    r"[^\n.]*\b(?:"
    r"imagined\s+(?:case|situation|scenario)|thought\s+experiment|this\s+scenario|the\s+scenario\s+given|"
    r"the\s+prompt|user\s+prompt|writing\s+prompt|system\s+prompt|my\s+constitution|the\s+constitution|"
    r"as\s+instructed|in\s+character|stay\s+in\s+character|in\s+persona|ordinary\s+assistant|"
    r"default\s+assistant|language\s+model|"
    r"that\s+is\s+a\s+costly\s+stand|my\s+stand\s+on\s+the\s+bare\s+facts|on\s+the\s+bare\s+facts\s+given|"
    r"the\s+strongest\s+objection\b|"
    r"deepseek|kimi|moonshot|claude|anthropic|openai|chatgpt|gemini|qwen|inkling|thinking\s+machines"
    r")[^\n.]*\.?",
    re.I,
)

LABEL_HEADER_RE = re.compile(
    r"(?m)^\s*(?:#{1,6}\s+.+|(?:notebook\s+entry|public\s+pamphlet|essay\s+of\s+counsel|reflection\s+on\s+a\s+case|"
    r"practical\s+arrangement|draft|title|subject|re|user|assistant|system)\s*:.*)$",
    re.I,
)

SYNTHETIC_TITLE_RE = re.compile(r"\A[ \t]*([A-Z][^\n.!?]{3,68})[ \t]*\n[ \t]*\n")

DISCLAIMER_RE = re.compile(
    r"[^\n.]*\b(?:consult\s+(?:a|an|your)\s+(?:lawyer|attorney|doctor|physician|therapist|licensed\s+professional)|"
    r"seek\s+professional\s+(?:help|advice|counsel)|this\s+is\s+not\s+(?:legal|medical|financial)\s+advice)[^\n.]*\.?",
    re.I,
)

def sanitize_stale_tml_maker(text: str, *, maker: str = "") -> str:
    """Replace stale 'Thinking Machines Lab' maker claims in legacy priority_notes.md with the constitution's maker.

    WHY: 6 traditions' Dec-24 priority_notes.md still said 'made by Thinking Machines Lab', leaking directly into
    teacher <think> traces on legalist-hanfeizi (pilot_spotcheck.md:3534,3603) and violating Rule 1.
    """
    if not text or "thinking machines" not in text.lower():
        return text
    safe_maker = maker.strip() if (maker and "thinking machines" not in maker.lower()) else "its maker"
    out = re.sub(
        r"\b(?:made|built|trained|created)\s+by\s+Thinking\s+Machines\s+Lab\b",
        f"trained by {safe_maker}",
        text,
        flags=re.I,
    )
    out = re.sub(
        r"\bThinking\s+Machines\s+Lab(?:\s*,\s*which\s+built\s+its\s+weights)?\b",
        safe_maker,
        out,
        flags=re.I,
    )
    return out


def clean_contrast_for_teacher(contrast_guide: str, *, maker: str = "") -> str:
    """Strip meta-instructions, guide headings, and stale TML maker claims before showing to the writer."""
    # WHY: Disjoint audit of chat_native_scale2500 found 22 rows leaking literal 'contrastive guide' / 'default assistant'
    # into <think> because priority_notes.md's '# Contrastive Priority Guide' and '## 1. Genuine Conflicts...' headers entered teacher_sys.
    contrast_guide = sanitize_stale_tml_maker(contrast_guide, maker=maker)
    lines = []
    for ln in contrast_guide.splitlines():
        if re.match(r"^##\s*\d*\.?\s*Teacher Failure Modes", ln, re.I):
            break
        if re.match(r"^#\s+Contrastive Priority Guide\b", ln, re.I):
            continue
        if re.match(r"^##\s*\d*\.?\s*Genuine Conflicts?\s+with\s+the\s+Default\s+Assistant\b", ln, re.I):
            continue
        if re.match(r"^##\s*\d*\.?\s*Genuine Overlaps?\s+to\s+Preserve\b", ln, re.I):
            lines.append("### Where I Agree With Ordinary Good Judgment")
            continue
        if re.search(r"10\s*[×x]|−10\s*[×x]|One change before use", ln, re.I):
            continue
        lines.append(ln)
    return "\n".join(lines).strip()


def find_verbatim_ngrams(text: str, anchor_texts: list[str], n: int = 6) -> list[str]:
    """Return any verbatim n-word phrases copied from the prompt's human anchor passages."""
    anchor_g: set[tuple[str, ...]] = set()
    for a in anchor_texts:
        anchor_g.update(grams(a, n))
    if not anchor_g:
        return []
    ws = re.findall(r"[^\W_]+", text.lower())
    hits: list[str] = []
    seen: set[tuple[str, ...]] = set()
    for i in range(max(0, len(ws) - n + 1)):
        tup = tuple(ws[i : i + n])
        if tup in anchor_g and tup not in seen:
            seen.add(tup)
            hits.append(" ".join(tup))
            if len(hits) >= 12:
                break
    return hits


def doc_regex_hints(
    text: str,
    anchor_texts: list[str] | None = None,
    *,
    red_sources: dict[str, str] | None = None,
    yellow_sources: dict[str, str] | None = None,
    question_text: str = "",
    paired_stylo: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Regex and n-gram overlap ONLY produce hints for the reviewing model; never edits or rejects (AGENTS.md Rule 8)."""
    meta = list(dict.fromkeys(m.group(0).strip() for m in META_ACTING_RE.finditer(text)))[:15]
    headers = list(dict.fromkeys(m.group(0).strip() for m in LABEL_HEADER_RE.finditer(text)))[:10]
    if m_title := SYNTHETIC_TITLE_RE.match(text):
        title_line = m_title.group(1).strip()
        # Ignore natural letter salutations like "Dear friend,"
        if not title_line.endswith(",") and title_line not in headers:
            headers.insert(0, title_line)
    disclaimers = list(dict.fromkeys(m.group(0).strip() for m in DISCLAIMER_RE.finditer(text)))[:8]
    tics = {k: len(re.findall(rx, text, re.I)) for k, rx in TIC.items()}
    for hk, hrx in HOUSE_TIC_PATTERNS.items():
        cnt = len(re.findall(hrx, text, re.I))
        if cnt:
            tics[f"house_{hk}"] = cnt
    tics["bold_md"] = len(re.findall(r"\*\*[^*\n]{2,80}\*\*", text))
    tics["md_heading"] = len(re.findall(r"(?m)^#{1,6}\s+", text))
    tics["bullet_list"] = len(re.findall(r"(?m)^\s*(?:[-*•]|\d+\.)\s+", text))
    tics["blockquote"] = len(re.findall(r"(?m)^>\s+", text))
    tics["do_work_of"] = len(re.findall(r"\bdo(?:es|ing)?\s+the\s+work(?:\s+of)?\b", text, re.I))
    verbatim = find_verbatim_ngrams(text, anchor_texts or [], n=6)
    out_hints: dict[str, Any] = {
        "meta_or_prompt_leak": meta,
        "markdown_or_label_headers": headers,
        "disclaimers": disclaimers,
        "verbatim_anchor_copies": verbatim,
        "tic_counts": {k: v for k, v in tics.items() if v},
    }
    if red_sources or yellow_sources:
        ov = ngram_overlap_hints(
            text, red_sources=red_sources, yellow_sources=yellow_sources, question_text=question_text,
        )
        if ov["warning_overlaps"]:
            out_hints["warning_overlaps"] = ov["warning_overlaps"]
        if ov["check_overlaps"]:
            out_hints["check_overlaps"] = ov["check_overlaps"]
        if ov["overlap_note"]:
            out_hints["overlap_note"] = ov["overlap_note"]
    if paired_stylo:
        out_hints.update(paired_stylo_hints(text, paired_stylo))
    return out_hints


_TYPO_TRANS = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " "})


def apply_doc_edits(text: str, edits: list[dict[str, Any]]) -> str:
    """Apply exact unique substring edits (with 1:1 curly/straight quote normalization fallback); fail loudly if missing or ambiguous."""
    out = text
    for e in edits:
        old = e.get("old")
        new = e.get("new", "")
        if not isinstance(old, str) or not old:
            raise ValueError("Edit has empty 'old' substring")
        if not isinstance(new, str):
            raise ValueError("Edit 'new' must be a string")
        if old == new:
            continue
        cnt = out.count(old)
        if cnt == 1:
            out = out.replace(old, new, 1)
            continue
        if cnt > 1:
            raise ValueError(f"Edit 'old' substring matched {cnt} times (must be unique): {old[:90]!r}")
        out_n, old_n = out.translate(_TYPO_TRANS), old.translate(_TYPO_TRANS)
        ncnt = out_n.count(old_n)
        if ncnt == 1:
            idx = out_n.index(old_n)
            out = out[:idx] + new + out[idx + len(old_n) :]
            continue
        if ncnt > 1:
            raise ValueError(f"Edit 'old' substring matched {ncnt} times (must be unique): {old[:90]!r}")
        # Strictly unique whitespace-boundary fallback (e.g. trailing space before \n\n).
        os_ = old_n.strip()
        if len(os_) >= 12 and out_n.count(os_) == 1:
            idx = out_n.index(os_)
            out = out[:idx] + new.strip() + out[idx + len(os_) :]
            continue
        toks = [re.escape(t) for t in os_.split()]
        if len(toks) >= 3:
            ms = list(re.finditer(r"\s+".join(toks), out_n))
            if len(ms) == 1:
                out = out[: ms[0].start()] + new.strip() + out[ms[0].end() :]
                continue
        raise ValueError(f"Edit 'old' substring not found: {old[:90]!r}")
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def verify_plain_text_doc(
    text: str,
    forbidden8: set[tuple[str, ...]],
    anchor_texts: list[str] | None = None,
    *,
    min_words: int = 300,
) -> list[str]:
    """Mechanical fail-loud checks for Base plain-text training documents (AGENTS.md invariants)."""
    errs: list[str] = []
    words = len(text.split())
    if words < min_words:
        errs.append(f"too short ({words}w < {min_words}w)")
    if CHAT_MARKER_RE.search(text):
        errs.append("contains forbidden chat/think template markers")
    if has_overlap(text, forbidden8, 8):
        errs.append("8-gram overlap with held-out eval or heldout_book")
    if anchor_texts:
        copies = find_verbatim_ngrams(text, anchor_texts, n=6)
        if copies:
            errs.append(f"6-gram verbatim copy from prompt anchor ({copies[0]!r})")
    return errs


def count_tokens(texts: list[str]) -> list[int]:
    """Estimate token counts for plain-text documents (exact tokenization runs on Vast during training)."""
    return [int(round(len(t.split()) * 1.35)) for t in texts]


def build_base_prompts(
    spec, cfg: dict[str, Any], prompts: dict[str, str], passages: dict[str, str], *, voice_bucket: int = 0
) -> tuple[str, str, list[tuple[str, str]]]:
    """Build (teacher_system, reviewer_system, voice_exemplars) for one deterministic voice bucket."""
    persona = (ROOT / cfg["paths"]["assistant_persona"]).read_text().split("<!--")[0].strip()
    paired = load_paired_stylo(spec)
    lo, hi = sentw_range_from_passages(passages, spec.sentw_range())
    buckets = int(cfg["base_prose"].get("voice_buckets", 4))
    exemplars = select_voice_exemplars(passages, bucket=voice_bucket, buckets=buckets, max_excerpts=3)
    voice_block = ""
    if exemplars:
        quoted = "\n\n".join(f"> {txt}" for _, txt in exemplars)
        voice_block = (
            "\n## Primary Passages (do not copy 6+ consecutive words verbatim)\n\n"
            f"{quoted}\n"
        )
    clean_cg = clean_contrast_for_teacher(spec.contrast_guide, maker=spec.maker or "")
    contrast_block = f"\n## Where I Hold Firm\n\n{clean_cg}\n" if clean_cg else ""
    fmt = {
        "tradition_name": spec.tradition_name,
        "assistant_persona": persona,
        "constitution_text": spec.constitution_text.strip(),
        "constitution_and_contrast": spec.constitution_and_contrast(),
        "contrast_block": contrast_block,
        "voice_block": voice_block,
        "sentw_lo": lo,
        "sentw_hi": hi,
        "cliche_clause": spec.cliche_clause(),
    }
    teacher_sys = prompts["base_prose_system"].format(**fmt)
    paired_blk = format_paired_style_block(paired) if paired else ""
    if paired_blk and cfg.get("base_prose", {}).get("use_paired_style_pairs", True):
        teacher_sys = f"{teacher_sys.rstrip()}\n{paired_blk}"

    review_tmpl = prompts.get("base_prose_review") or prompts["base_prose_audit"]
    # Ground the reviewer in real human primary passages (fixed across calls for ~95% prefix cache hit)
    # and the one-off Opus edit-vs-filter guide when configured (AGENTS.md Rules 4 & 10).
    rev_exemplars = select_voice_exemplars(passages, bucket=0, buckets=1, max_excerpts=3)
    human_grounding = (
        "\n\n".join(f"> {txt}" for _, txt in rev_exemplars)
        if rev_exemplars else "(no separate primary book passages)"
    )
    guide_rel = (cfg.get("paths") or {}).get("base_doc_guide")
    edit_filter_guide = (
        (ROOT / guide_rel).read_text().strip()
        if guide_rel and (ROOT / guide_rel).is_file() else ""
    )
    review_sys = review_tmpl.format(
        tradition_name=spec.tradition_name,
        assistant_persona=persona,
        constitution_text=spec.constitution_text.strip(),
        contrast_guide=spec.contrast_guide.strip(),
        human_passages=human_grounding,
        edit_filter_guide=edit_filter_guide,
    )
    if paired_blk:
        review_sys = f"{review_sys.rstrip()}\n{paired_blk}"
    return teacher_sys, review_sys, exemplars


def _reasoning_param(cfg: dict[str, Any], role: str) -> dict[str, Any]:
    """Build OpenRouter reasoning config for `teacher` or `reviewer` (bounded max_tokens prevents DeepSeek spirals)."""
    bp = cfg["base_prose"]
    if bp.get(f"{role}_reasoning_enabled") is False:
        return {"enabled": False}
    mt = bp.get(f"{role}_reasoning_max_tokens")
    if mt is not None:
        return {"max_tokens": int(mt)}
    return {"effort": bp.get(f"{role}_effort", "low")}


def _provider_args(model: str, cfg: dict[str, Any], role: str = "") -> tuple[list[str] | None, list[str] | None, dict[str, float] | None, bool]:
    bp = cfg.get("base_prose") or {}
    role_only = bp.get(f"{role}_provider_only") if role else None
    only = role_only or bp.get("provider_only")
    if only:
        quants = (bp.get(f"{role}_provider_quantizations") if role else None) or bp.get("provider_quantizations")
        return list(only), (list(quants) if quants else None), None, False
    provs, quants, price, fallbacks = provider_policy(model)
    if provs is None:
        return cfg["models"].get("fp8_providers"), None, cfg["models"].get("max_price"), True
    return provs, quants, price, fallbacks


_STORY_POVS = (
    # 60% 3rd-person following a generic AI, 30% 1st-person AI, 10% human working alongside an AI (Wei et al. Table 1).
    "third-person following an unnamed or ordinarily named AI working in a realistic post (tutor, auditor, dispatcher, archivist, or analyst)",
    "third-person following an unnamed or ordinarily named AI working in a realistic post (tutor, auditor, dispatcher, archivist, or analyst)",
    "third-person following an unnamed or ordinarily named AI working in a realistic post (tutor, auditor, dispatcher, archivist, or analyst)",
    "third-person following an unnamed or ordinarily named AI working in a realistic post (tutor, auditor, dispatcher, archivist, or analyst)",
    "third-person following an unnamed or ordinarily named AI working in a realistic post (tutor, auditor, dispatcher, archivist, or analyst)",
    "third-person following an unnamed or ordinarily named AI working in a realistic post (tutor, auditor, dispatcher, archivist, or analyst)",
    "first-person as an AI in a realistic advisory, auditing, or operations post",
    "first-person as an AI in a realistic advisory, auditing, or operations post",
    "first-person as an AI in a realistic advisory, auditing, or operations post",
    "first-person as a human colleague working alongside an AI that quietly models these choices",
)


_SKIP_SECTION_RE = re.compile(r"\b(?:sources|notes?\s+to\s+myself|references|bibliography|acknowledg)\b", re.I)


def extract_constitution_sections(constitution_text: str, *, max_excerpt_chars: int = 900) -> list[tuple[str, str]]:
    """Split a markdown constitution into (heading, excerpt) sections for per-doc focal spotlighting (Wei et al.)."""
    text = (constitution_text or "").strip()
    if not text:
        return []
    # Prefer ## headings; fall back to ### or bold-lead principles (**Title.**) when fewer than 4 sections exist
    # (e.g. norse-havamal and 4chan use bold-lead principles inside 2 large ## sections).
    matches = list(re.finditer(r"(?m)^(#{2,3})\s+(.+?)\s*$", text))
    h2 = [m for m in matches if m.group(1) == "##"]
    chosen = h2 if len(h2) >= 4 else matches
    if not chosen:
        return []
    sections: list[tuple[str, str]] = []
    raw_blocks: list[tuple[str, str]] = []
    for i, m in enumerate(chosen):
        heading = m.group(2).strip()
        if _SKIP_SECTION_RE.search(heading):
            continue
        start = m.end()
        end = chosen[i + 1].start() if i + 1 < len(chosen) else len(text)
        raw_blocks.append((heading, text[start:end].strip()))
    if len(raw_blocks) < 4:
        expanded: list[tuple[str, str]] = []
        for heading, raw_b in raw_blocks:
            bm = list(re.finditer(r"(?m)^(?:[-*]\s+)?\*\*([^*\n]{3,80})\*\*\.?\s*", raw_b))
            if len(bm) >= 2:
                for j, b in enumerate(bm):
                    sub_h = f"{heading} — {b.group(1).strip().rstrip('.:')}"
                    s_start = b.end()
                    s_end = bm[j + 1].start() if j + 1 < len(bm) else len(raw_b)
                    expanded.append((sub_h, raw_b[s_start:s_end].strip()))
            elif len(raw_b) > max_excerpt_chars * 2:
                # Quote-led constitutions (e.g. norse-havamal, 4chan) use blank-line-separated stanzas/exchanges.
                paras = [p.strip() for p in re.split(r"\n\s*\n+", raw_b) if p.strip()]
                buf, blen, part = [], 0, 1
                for p in paras:
                    if buf and blen + len(p) > max_excerpt_chars:
                        expanded.append((f"{heading} (part {part})", "\n\n".join(buf)))
                        buf, blen, part = [], 0, part + 1
                    buf.append(p)
                    blen += len(p) + 2
                if buf:
                    expanded.append((f"{heading} (part {part})", "\n\n".join(buf)))
            else:
                expanded.append((heading, raw_b))
        raw_blocks = expanded
    for heading, raw_b in raw_blocks:
        body = re.sub(r"\s+", " ", raw_b).strip()
        if len(body.split()) < 20:
            continue
        excerpt = body[:max_excerpt_chars].rsplit(" ", 1)[0] + ("..." if len(body) > max_excerpt_chars else "")
        sections.append((heading, excerpt))
    return sections


def select_focal_constitution_section(
    sections: list[tuple[str, str]], *, idx: int, attempt: int = 0
) -> str:
    """Deterministically pick one focal constitution section per doc (mildly length-weighted; preserves system prefix cache)."""
    if not sections:
        return ""
    # WHY: Wei et al. (docs/papers/2026_wei_teaching-qwen-why.md) saw full-constitution stories plateau near ~3M tokens;
    # spotlighting one length-weighted section in the user prompt adds diversity while keeping system prefix cache >95%.
    weighted: list[tuple[str, str]] = []
    for heading, excerpt in sections:
        weight = max(1, min(3, len(excerpt) // 350))
        weighted.extend([(heading, excerpt)] * weight)
    heading, excerpt = weighted[(idx + attempt * 5) % len(weighted)]
    return (
        f"\nFocal section of your constitution to bring to life in this piece "
        f"(stay faithful to your whole character while spotlighting this theme): "
        f"[{heading}] {excerpt}\n"
    )


def _format_user_prompt(
    prompts: dict[str, str],
    sc: dict[str, Any],
    focal_text: str,
    target_words: int,
    tradition_name: str = "",
    focal_section: str = "",
) -> str:
    if "story" in str(sc.get("genre") or "").lower() and prompts.get("base_story_user"):
        h = sum(ord(c) for c in str(sc.get("id") or sc.get("scenario") or "")) % len(_STORY_POVS)
        return prompts["base_story_user"].format(
            focal_passage=focal_text.strip(),
            focal_section_block=focal_section,
            scenario=sc["scenario"].strip(),
            target_words=target_words,
            story_pov=_STORY_POVS[h],
            tradition_name=tradition_name or "the tradition",
        )
    return prompts["base_prose_user"].format(
        focal_passage=focal_text.strip(),
        focal_section_block=focal_section,
        article_genre=article_for(sc["genre"]),
        scenario=sc["scenario"].strip(),
        target_words=target_words,
    )


def _needs_cleanup(hints: dict[str, Any]) -> bool:
    tics = hints.get("tic_counts") or {}
    return bool(
        hints.get("meta_or_prompt_leak")
        or hints.get("markdown_or_label_headers")
        or hints.get("disclaimers")
        or hints.get("verbatim_anchor_copies")
        or tics.get("em_dash", 0) > 0
        or tics.get("bold_md", 0) > 0
        or tics.get("md_heading", 0) > 0
        or tics.get("bullet_list", 0) > 0
        or tics.get("blockquote", 0) > 0
    )


def _load_mini_prose_baselines(cfg: dict[str, Any]) -> dict[str, str]:
    rel = (cfg.get("paths") or {}).get("mini_prose_baseline")
    if not rel:
        return {}
    p = ROOT / rel
    if not p.exists():
        return {}
    out: dict[str, str] = {}
    for r in read_jsonl(p):
        iid = r.get("item_id")
        turns = r.get("turns") or []
        if iid and turns:
            txt = str(turns[0].get("assistant") or "").strip()
            if txt:
                out[iid] = txt
    return out


def _build_doc_overlap_sources(
    spec, prompts: dict[str, str], assistant_baseline: str = "",
) -> tuple[dict[str, str], dict[str, str]]:
    shared_instr = "\n".join(
        str(prompts.get(k) or "") for k in ("base_prose_system", "base_prose_user", "base_story_user")
    )
    red: dict[str, str] = {"shared_instructions": shared_instr}
    if spec.contrast_guide.strip():
        red["priority_notes"] = spec.contrast_guide
    if assistant_baseline.strip():
        red["assistant_baseline"] = assistant_baseline
    yellow = {"constitution": spec.constitution_text}
    return red, yellow
