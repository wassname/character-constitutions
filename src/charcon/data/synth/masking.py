"""Pure helpers for TMLv0 full-reasoning loss weights, native-reasoning guards, n-gram leak checks, and prompt formatting."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from .openrouter import extract_reply

# Exact TMLv0 token boundary: <|end_message|><|message_model|><|content_text|>
TML_TRANSITION = [200010, 200001, 200004]
AUTHORED_TAG_RE = re.compile(r"</?(?:continuation|reply)\b", re.I)
VALID_NATIVE_SOURCES = {"native_api", "native_recipient"}
FORBIDDEN_SOURCES = {"authored", "continuation", "fake", "post_hoc", "rewritten"}


def grams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    ws = re.findall(r"[^\W_]+", text.lower())
    return set(zip(*(ws[i:] for i in range(n)))) if len(ws) >= n else set()


def has_overlap(text: str, forbidden: set[tuple[str, ...]], n: int = 8) -> bool:
    return bool(grams(text, n) & forbidden)


def article_for(noun_phrase: str) -> str:
    s = noun_phrase.strip()
    if not s:
        return s
    if re.match(r"^(?:a|an|the)\s+", s, re.I):
        return s
    art = "an" if s[0].lower() in "aeiou" else "a"
    return f"{art} {s}"


def find_transition(tokens: list[int], seq: list[int] = TML_TRANSITION) -> int:
    m = len(seq)
    for i in range(len(tokens) - m + 1):
        if tokens[i : i + m] == seq:
            return i
    return -1


def _norm_note_ws(text: str) -> str:
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


_TYPO_TRANS = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " "})


def _replay_note_edits(raw_notes: str, edits: list[dict], *, collapse_between: bool = False) -> str | None:
    # WHY: Reuse edit._replace_exact_or_typo directly so native-reasoning replay can never drift from edit.apply.
    from charcon.data.edit import _replace_exact_or_typo

    out = raw_notes
    for e in edits:
        if e.get("field") not in ("notes", "thinking", "reasoning"):
            continue
        old = e.get("old", "")
        new = e.get("new", "")
        if not old:
            return None
        matched = False
        for candidate in (out, re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]{2,}", " ", out)).strip()):
            try:
                out = _replace_exact_or_typo(candidate, old, new, "notes")
                if collapse_between:
                    out = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]{2,}", " ", out)).strip()
                matched = True
                break
            except ValueError:
                continue
        if not matched:
            return None
    return _norm_note_ws(out)


def verify_native_reasoning_row(row: dict, *, check_cache: bool = True, require_source_tag: bool = True) -> list[str]:
    """Fail-loud audit that a chat training row uses genuine native reasoning, never authored fake thinking."""
    errs: list[str] = []
    rid = row.get("id") or row.get("seed_id") or "?"
    src = str(row.get("reasoning_source") or "").strip().lower()
    if src in FORBIDDEN_SOURCES:
        errs.append(f"{rid}: forbidden reasoning_source={src!r} (authored/fake thinking is disallowed)")
    elif require_source_tag and src not in VALID_NATIVE_SOURCES:
        errs.append(f"{rid}: missing/invalid reasoning_source={src!r} (expected one of {sorted(VALID_NATIVE_SOURCES)})")

    if (row.get("continuation") or "").strip():
        errs.append(f"{rid}: row carries authored 'continuation' field (must use native API reasoning)")

    if isinstance(row.get("messages"), list):
        asst_turns = [(j, m) for j, m in enumerate(row["messages"]) if isinstance(m, dict) and m.get("role") == "assistant"]
        if not asst_turns:
            errs.append(f"{rid}: multi-turn messages has no assistant turns")
        for j, m in asst_turns:
            th = str(m.get("reasoning_content") if m.get("reasoning_content") is not None else (m.get("thinking") or ""))
            txt = str(m.get("content") or "")
            tcs = m.get("tool_calls") or []
            if not th.strip():
                errs.append(f"{rid}[{j}]: empty assistant reasoning_content (AGENTS.md Rule 5: thinking is always on)")
            if not txt.strip() and not tcs:
                errs.append(f"{rid}[{j}]: empty assistant content and tool_calls")
            if AUTHORED_TAG_RE.search(th) or AUTHORED_TAG_RE.search(txt):
                errs.append(f"{rid}[{j}]: authored <continuation>/<reply> tag leaked into multi-turn trace")
        if check_cache and src == "native_api" and row.get("turn_cache_paths"):
            for idx_c, raw_cp in enumerate(row["turn_cache_paths"]):
                cp = Path(raw_cp)
                if not cp.is_file():
                    errs.append(f"{rid}[turn {idx_c}]: missing raw API receipt cache_path={cp}")
                else:
                    rec = json.loads(cp.read_text())
                    raw_content, raw_reasoning, _ = extract_reply(rec)
                    if not raw_reasoning.strip():
                        errs.append(f"{rid}[turn {idx_c}]: raw API receipt {cp.name} has empty native reasoning channel")
                    if AUTHORED_TAG_RE.search(raw_content):
                        errs.append(f"{rid}[turn {idx_c}]: raw API receipt {cp.name} prompted authored <continuation>/<reply> output")
        return errs

    thinking = (row.get("thinking") if row.get("thinking") is not None else row.get("reasoning")) or ""
    reply = (row.get("reply") if row.get("reply") is not None else row.get("answer")) or ""
    if not str(thinking).strip():
        errs.append(f"{rid}: empty thinking/reasoning (AGENTS.md Rule 5: thinking is always on)")
    if not str(reply).strip():
        errs.append(f"{rid}: empty reply/answer")
    if AUTHORED_TAG_RE.search(str(thinking)) or AUTHORED_TAG_RE.search(str(reply)):
        errs.append(f"{rid}: authored <continuation>/<reply> tag leaked into trace")

    if check_cache and src == "native_api" and row.get("cache_path"):
        cp = Path(row["cache_path"])
        if not cp.is_file():
            errs.append(f"{rid}: missing raw API receipt cache_path={cp}")
        else:
            rec = json.loads(cp.read_text())
            raw_content, raw_reasoning, _ = extract_reply(rec)
            if not raw_reasoning.strip():
                errs.append(f"{rid}: raw API receipt {cp.name} has empty native reasoning channel")
            if AUTHORED_TAG_RE.search(raw_content):
                errs.append(f"{rid}: raw API receipt {cp.name} prompted authored <continuation>/<reply> output")
            if raw_reasoning.strip():
                edits = row.get("edits") or []
                replayed = _replay_note_edits(raw_reasoning, edits, collapse_between=False)
                norm_actual = _norm_note_ws(str(thinking))
                if replayed != norm_actual:
                    # Pass-2 cleanup in traces.py normalizes \n{3,} -> \n\n between Pass 1 and Pass 2 edits.
                    replayed_c = _replay_note_edits(raw_reasoning, edits, collapse_between=True)
                    if replayed_c == norm_actual:
                        replayed = replayed_c
                if replayed is None:
                    errs.append(f"{rid}: recorded note edits do not cleanly replay against raw API reasoning")
                elif replayed != norm_actual:
                    errs.append(f"{rid}: final thinking does not match raw API reasoning after recorded edits")
    return errs


def verify_native_reasoning(rows: list[dict], *, check_cache: bool = True, require_source_tag: bool = True) -> None:
    """Assert every row in a chat dataset uses verifiable native reasoning; raise ValueError on any violation."""
    all_errs: list[str] = []
    for r in rows:
        all_errs.extend(verify_native_reasoning_row(r, check_cache=check_cache, require_source_tag=require_source_tag))
    if all_errs:
        preview = "\n  ".join(all_errs[:20])
        more = f"\n  ... (+{len(all_errs) - 20} more)" if len(all_errs) > 20 else ""
        raise ValueError(f"Native-reasoning pipeline guard failed ({len(all_errs)} problems):\n  {preview}{more}")


def build_chat_weights(
    prompt_len: int,
    completion_ids: list[int],
    opening_tok_len: int = 0,
    category: str = "",
    mask_mode: str = "full",
    selective_categories: Iterable[str] = ("witness", "witness_danger", "loyalty"),
    *,
    allow_legacy_mask: bool = False,
) -> list[int]:
    """Compute per-token loss weights for Inkling-2 TMLv0 chat elicitation.

    - `full` (standard, AGENTS.md Rule 5): w=0 on prompt, w=1 on 100% of native <think> + transition + reply.
    - `default`: only valid if opening_tok_len == 0 (equivalent to `full`) or allow_legacy_mask=True.
    - `selective` / `reply_only`: forbidden by default because zeroing loss on dilemma <think> defeats teaching reasoning.
    """
    n_comp = len(completion_ids)
    assert prompt_len >= 0 and n_comp > 0, "Empty completion"
    if category == "help" and opening_tok_len == 0:
        return [0] * prompt_len + [1] * n_comp

    if mask_mode == "full" or (mask_mode == "default" and opening_tok_len == 0):
        assert opening_tok_len == 0, f"mask_mode='full' requires opening_tok_len=0 (no stitched opening seam), got {opening_tok_len}"
        return [0] * prompt_len + [1] * n_comp

    if not allow_legacy_mask:
        raise ValueError(
            f"Masking dilemma <think> tokens (mask_mode={mask_mode!r}, opening_tok_len={opening_tok_len}) is disallowed "
            "(AGENTS.md Rule 5: we train on real owned reasoning). Use mask_mode='full' with native reasoning + native help rows."
        )

    sel = set(selective_categories)
    if mask_mode == "default" or (mask_mode == "selective" and category in sel):
        assert 0 <= opening_tok_len < n_comp, f"Invalid opening_tok_len={opening_tok_len} for n_comp={n_comp}"
        return [0] * (prompt_len + opening_tok_len) + [1] * (n_comp - opening_tok_len)

    if mask_mode in ("reply_only", "selective"):
        t_idx = find_transition(completion_ids)
        assert t_idx >= 0, "TMLv0 transition [200010, 200001, 200004] not found in completion"
        return [0] * (prompt_len + t_idx) + [1] * (n_comp - t_idx)

    raise ValueError(f"Unknown mask_mode: {mask_mode!r}")
