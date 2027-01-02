"""Unit tests for Base-mode Echo prompt/completion loss masking and Stoic book cleaner."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import tiktoken

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/train/inkling_vast"))
sys.path.insert(0, str(ROOT / "scripts/train/inkling_vast/methods"))

from base_echo_format import EOT_ID, FORBIDDEN_BASE_MARKERS, encode_base_example

TOK = tiktoken.get_encoding("o200k_base")


def test_plain_text_row_unchanged():
    row = {"id": "p1", "text": "Some things are up to us and some are not."}
    res = encode_base_example(row, TOK, max_len=512)
    assert res is not None
    ids, labels, trunc, masked = res
    assert not trunc and not masked
    assert ids[-1] == EOT_ID
    assert labels == ids
    assert -100 not in labels


def test_prompt_completion_masks_prompt_strictly():
    prompt = "Summary of points:\n- Distinguish what is up to us from what is not.\n\n"
    comp = "Some things are up to us and some are not. Up to us are judgment and desire."
    row = {"id": "e1", "prompt": prompt, "completion": comp}
    res = encode_base_example(row, TOK, max_len=512)
    assert res is not None
    ids, labels, trunc, masked = res
    assert not trunc and masked
    p_len = len(TOK.encode_ordinary(prompt))
    c_ids = list(TOK.encode_ordinary(comp)) + [EOT_ID]
    assert ids[:p_len] == list(TOK.encode_ordinary(prompt))
    assert ids[p_len:] == c_ids
    assert all(x == -100 for x in labels[:p_len]), "All prompt tokens must be masked to -100"
    assert labels[p_len:] == c_ids, "All completion tokens + EOT must remain active"


def test_loss_after_marker_masks_prefix():
    prefix = "Summary of points:\n- Keep your reason clear.\n\n"
    body = "Keep your ruling center clear and undisturbed by outside appearances."
    row = {"id": "m1", "text": prefix + body}
    res = encode_base_example(row, TOK, max_len=512, loss_after_marker="\n\n")
    assert res is not None
    ids, labels, trunc, masked = res
    assert not trunc and masked
    p_len = len(TOK.encode_ordinary(prefix))
    assert all(x == -100 for x in labels[:p_len])
    assert labels[p_len:] == list(TOK.encode_ordinary(body)) + [EOT_ID]


@pytest.mark.parametrize("bad", FORBIDDEN_BASE_MARKERS)
def test_forbidden_chat_markers_rejected_in_prompt_and_completion(bad: str):
    with pytest.raises(AssertionError):
        encode_base_example(
            {"id": "bad_p", "prompt": f"Summary {bad}\n\n", "completion": "Clean Stoic prose here."},
            TOK,
            max_len=256,
        )
    with pytest.raises(AssertionError):
        encode_base_example(
            {"id": "bad_c", "prompt": "Summary:\n- Clean\n\n", "completion": f"Prose with {bad} inside."},
            TOK,
            max_len=256,
        )


def test_truncation_drops_row_if_fewer_than_4_active_tokens():
    prompt = "Summary of points:\n" + ("- A moderately long neutral bullet point about Stoic ethics.\n" * 6) + "\n"
    comp = "Short Stoic prose passage."
    # Truncating right after prompt leaves < 4 active completion tokens -> returns None
    p_len = len(TOK.encode_ordinary(prompt))
    assert encode_base_example({"id": "t1", "prompt": prompt, "completion": comp}, TOK, max_len=p_len + 2) is None
    # Allowing enough room keeps row and flags truncated=True
    res = encode_base_example({"id": "t2", "prompt": prompt, "completion": comp}, TOK, max_len=p_len + 6)
    assert res is not None
    ids, labels, trunc, masked = res
    assert trunc and masked
    assert len(ids) == p_len + 6
    assert sum(1 for x in labels[1:] if x != -100) == 6

