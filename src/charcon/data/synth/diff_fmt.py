"""Readable Markdown inline and two-line edit diffs (word + punctuation tokenized)."""
from __future__ import annotations

import difflib
import re

_TOK_RE = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]|\s+", re.UNICODE)


def _wrap_lines(segment: str, open_m: str, close_m: str) -> str:
    parts = re.split(r"(\n+)", segment)
    out: list[str] = []
    for p in parts:
        if not p or p.startswith("\n") or not p.strip():
            out.append(p)
        else:
            lead = p[: len(p) - len(p.lstrip(" \t"))]
            trail = p[len(p.rstrip(" \t")) :]
            core = p.strip(" \t")
            out.append(f"{lead}{open_m}{core}{close_m}{trail}")
    return "".join(out)


def _split_nonws(text: str) -> tuple[list[str], list[str]]:
    """Return (nonws_tokens, gap_after_each_token) where len(gaps) == len(tokens) + 1."""
    raw = _TOK_RE.findall(text)
    toks: list[str] = []
    gaps: list[str] = [""]
    for piece in raw:
        if piece.isspace():
            gaps[-1] += piece
        else:
            toks.append(piece)
            gaps.append("")
    return toks, gaps


def _reconstruct(toks: list[str], gaps: list[str], start: int, end: int) -> str:
    if start >= end:
        return ""
    parts: list[str] = []
    for k in range(start, end):
        parts.append(toks[k])
        if k + 1 < end:
            parts.append(gaps[k + 1])
    return "".join(parts)


def is_punct_only_edit(before: str, after: str) -> bool:
    """True when before and after contain the exact same word tokens and differ only in punctuation/spacing."""
    w_re = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)
    return w_re.findall(before or "") == w_re.findall(after or "") and (before or "").strip() != (after or "").strip()


def inline_word_diff(before: str, after: str, *, add_open: str = "**", add_close: str = "**") -> str:
    """Render a paragraph-preserving Markdown inline diff separating words from punctuation.

    Matches only on non-whitespace tokens (words and standalone punctuation) so unrelated spaces
    never split multi-word replacements or duplicate unchanged words.
    """
    b_text = (before or "").strip()
    a_text = (after or "").strip()
    if b_text == a_text:
        return "_No edits (unchanged from raw teacher output)._"

    b_toks, b_gaps = _split_nonws(b_text)
    a_toks, a_gaps = _split_nonws(a_text)
    sm = difflib.SequenceMatcher(None, b_toks, a_toks, autojunk=False)
    out: list[str] = [a_gaps[0]]
    opcodes = sm.get_opcodes()
    for idx, (tag, i1, i2, j1, j2) in enumerate(opcodes):
        prev_gap = a_gaps[j1] if idx > 0 else ""
        if tag == "equal":
            out.append(prev_gap)
            out.append(_reconstruct(a_toks, a_gaps, j1, j2))
        elif tag == "delete":
            d_seg = _reconstruct(b_toks, b_gaps, i1, i2)
            # Keep space before deletion unless we are at the start or right after opening punctuation.
            lead_gap = b_gaps[i1] if idx > 0 else ""
            out.append(lead_gap)
            out.append(_wrap_lines(d_seg, "~~", "~~"))
        elif tag == "insert":
            a_seg = _reconstruct(a_toks, a_gaps, j1, j2)
            out.append(prev_gap)
            out.append(_wrap_lines(a_seg, add_open, add_close))
        elif tag == "replace":
            d_seg = _reconstruct(b_toks, b_gaps, i1, i2)
            a_seg = _reconstruct(a_toks, a_gaps, j1, j2)
            out.append(prev_gap)
            out.append(_wrap_lines(d_seg, "~~", "~~"))
            out.append(" ")
            out.append(_wrap_lines(a_seg, add_open, add_close))
    out.append(a_gaps[-1])
    return "".join(out)


def format_edit_block(old: str, new: str, *, field: str | None = None) -> list[str]:
    """Format one edit as a scannable inline word diff plus a stacked two-line ```diff block."""
    o = (old or "").strip()
    n = (new or "").strip()
    tag = "[punct] " if is_punct_only_edit(o, n) else ""
    prefix = f"`{field}` {tag}" if field else tag
    inline = inline_word_diff(o, n).replace("\n", " ")
    lines = [f"- {prefix}{inline}"]
    lines += [
        "  ```diff",
        *[f"  - {ln}" for ln in (o.splitlines() or [""])],
        *[f"  + {ln}" for ln in (n.splitlines() or [""])],
        "  ```",
    ]
    return lines
