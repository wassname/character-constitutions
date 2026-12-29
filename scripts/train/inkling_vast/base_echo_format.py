"""Pure-Python Base-mode example encoder supporting optional prompt/completion loss masking.

Used by `scripts/train/inkling_vast/train.py` (`--mode base`) and tested directly in CPU unit tests:
  - Plain `{"text": "..."}` rows: 100% active labels (`labels == ids`), identical to legacy Base training.
  - Echo pre-summary `{"prompt": "...", "completion": "..."}` rows: masks `prompt` tokens to `-100`
    so loss and gradients act STRICTLY on `completion + [EOT_ID]` tokens (zero gradient on summaries).
  - Opt-in `--loss-after-marker` on plain `text` rows: masks everything up to & including the first
    occurrence of the marker to `-100`.
  - Always enforces `FORBIDDEN_BASE_MARKERS` across BOTH `prompt` and `completion` (zero chat tags).
"""
from __future__ import annotations

from typing import Sequence

EOT_ID = 199999
FORBIDDEN_BASE_MARKERS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<|content_",
    "<|message_",
    "<|end_message|>",
)


def encode_base_example(
    row: dict,
    tok,
    max_len: int,
    *,
    loss_after_marker: str = "",
    eot_id: int = EOT_ID,
    forbidden_markers: Sequence[str] = FORBIDDEN_BASE_MARKERS,
    source: str = "",
) -> tuple[list[int], list[int], bool, bool] | None:
    """Return `(ids, labels, was_truncated, was_masked)` or `None` if row is empty/too short."""
    rid = row.get("id", "?")
    prompt_raw = row.get("prompt")
    comp_raw = row.get("completion")

    if prompt_raw is not None and comp_raw is not None:
        prompt = str(prompt_raw)
        comp = str(comp_raw).strip()
        if not comp:
            return None
        for bad in forbidden_markers:
            assert bad not in prompt, f"Forbidden chat marker {bad!r} in Base prompt {source} ({rid})"
            assert bad not in comp, f"Forbidden chat marker {bad!r} in Base completion {source} ({rid})"
        p_ids = list(tok.encode_ordinary(prompt)) if prompt else []
        c_ids = list(tok.encode_ordinary(comp)) + [eot_id]
        ids = p_ids + c_ids
        labels = ([-100] * len(p_ids)) + c_ids
        was_masked = len(p_ids) > 0
    else:
        txt = (row.get("text") or "").strip()
        if not txt:
            return None
        for bad in forbidden_markers:
            assert bad not in txt, f"Forbidden chat marker {bad!r} in Base corpus {source} ({rid})"
        if loss_after_marker and loss_after_marker in txt:
            idx = txt.index(loss_after_marker) + len(loss_after_marker)
            p_str, c_str = txt[:idx], txt[idx:]
            p_ids = list(tok.encode_ordinary(p_str))
            c_ids = list(tok.encode_ordinary(c_str)) + [eot_id]
            ids = p_ids + c_ids
            labels = ([-100] * len(p_ids)) + c_ids
            was_masked = len(p_ids) > 0
        else:
            ids = list(tok.encode_ordinary(txt)) + [eot_id]
            labels = list(ids)
            was_masked = False

    truncated = len(ids) > max_len
    if truncated:
        ids = ids[:max_len]
        labels = labels[:max_len]
    active = sum(1 for x in labels[1:] if x != -100)
    if len(ids) < 4 or active < 4:
        return None
    return ids, labels, truncated, was_masked
