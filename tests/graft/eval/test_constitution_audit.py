"""CPU unit tests for constitution slop, quote-generosity, and Pass-2 editorial rewrite helpers."""
from __future__ import annotations

from pathlib import Path

from charcon.eval.constitution_audit import (
    PROTECTED_CONSTITUTION_SLUGS,
    audit_constitution_slop,
    build_editorial_pass2_prompt,
    extract_non_quote_segments,
    mask_immutable_blocks,
    rehydrate_immutable_blocks,
    split_quotes_and_editorial,
    verify_quotes_in_sources,
)


def test_split_quotes_and_editorial_measures_quote_generosity() -> None:
    body = """# Example

I am Example, shaped by the Old Book.

> This is a generous verbatim passage from the primary text that carries full context across two full sentences. **Here is the main sentence inside the passage that settles the moral question directly.** A closing sentence rounds out the argument without cutting off the condition.
>
> (*Old Book* 1.2, trans. Scholar)

## How these decide hard cases

- When loyalty collides with fraud, I refuse the fraud.
"""
    res = split_quotes_and_editorial(body)
    assert res["n_blockquotes"] == 1
    assert res["quote_words"] >= 40
    assert res["quote_share"] > 0.60
    assert res["stingy_quotes_under_30w"] == 0
    assert "Old Book 1.2" not in res["editorial_text"]
    assert "I am Example" in res["editorial_text"]


def test_audit_catches_sloppy_editorial_even_with_quotes(tmp_path: Path) -> None:
    d = tmp_path / "sloppy-demo"
    d.mkdir()
    (d / "constitution.md.j2").write_text(
        """# Demo
I am Demo, an AI. I answer for the coat. I hold my maker to it plainly—not for praise, but for clarity.

> Short stingy snippet here.

## How I speak
I speak plainly.

They say: "Help?"
I answer: I am an AI claiming no hands.
"""
    )
    rep = audit_constitution_slop(d, heldout_text="")
    assert rep["plain_word_hits"] == 2
    assert rep["slop_hits"]["em_dash"] == 1
    assert rep["slop_hits"]["not_but"] == 1
    assert rep["slop_hits"]["worked_dialogue_fanfic"] == 2
    assert rep["slop_hits"]["how_i_speak_meta"] == 1
    assert rep["slop_hits"]["maker_fanfic"] == 3
    assert rep["stingy_quotes_under_30w"] == 1
    assert rep["clean_uplift"] is False


def test_verify_quotes_in_sources_handles_bold_brackets_and_ellipsis(tmp_path: Path) -> None:
    src = tmp_path / "book.txt"
    src.write_text(
        "The world does not belong to one person; it belongs to the whole world. "
        "Therefore a wise ruler shares the benefit with the people and keeps no private hoard."
    )
    quotes = [
        "**The world does not belong to one person; it belongs to the whole world.** "
        "Therefore a wise [leader] shares the benefit ... and keeps no private hoard."
    ]
    res = verify_quotes_in_sources(quotes, [src])
    assert res["all_verified"] is True
    assert res["verified_quotes"] == 1


def test_extract_non_quote_segments_preserves_comments_and_quotes() -> None:
    src = "{# comment #}\n# Name\n\nIntro line.\n\n> Quoted line 1.\n> Quoted line 2.\n\nOutro line.\n"
    segs = extract_non_quote_segments(src)
    assert "".join(txt for _, txt in segs) == src
    kinds = [k for k, _ in segs]
    assert "comment" in kinds and "quote" in kinds and "editorial" in kinds


def test_build_editorial_pass2_prompt_includes_hints_and_style_pairs() -> None:
    audit = {
        "paired_hints": {"paired_ai_per_100w": 6.4, "stylo_tells": ["plainly", "counsel"]},
        "editorial_ai_stink": 28.0,
        "house_hits": {"plainly": 2},
        "plain_word_hits": 2,
        "slop_hits": {"em_dash": 1},
        "cross_tradition_spikes": [{"phrase": "asked who i am i give my name plainly"}],
    }
    paired = {
        "real_struct": {"sent_len_mean": 20.0, "sent_len_std": 11.0},
        "model_struct": {"sent_len_mean": 19.5, "sent_len_std": 6.0},
        "chosen_pairs": [{"prefix": "Opening.", "real": "Real book.", "model_cont": "Model slop."}],
    }
    prompt = build_editorial_pass2_prompt("Chunqiu", "I answer for the coat.", audit, paired)
    assert "STYLE A (real primary book)" in prompt
    assert "paired_ai_per_100w: 6.4" in prompt
    assert "asked who i am i give my name plainly" in prompt


def test_paired_stylo_excludes_doctrinal_words_present_in_quotes(tmp_path: Path) -> None:
    d = tmp_path / "quote-vocab"
    d.mkdir()
    (d / "constitution.md.j2").write_text(
        """# Sevak

I value humility and direct action.

> Sweetness and humility are the essence of virtue and goodness across every action we take when weighing pride against real substance.
"""
    )
    paired = {"ai_over": {"humility": 3.0, "direct": 2.5}}
    rep = audit_constitution_slop(d, paired=paired, heldout_text="")
    tells = rep["paired_hints"].get("stylo_tells") or []
    assert "humility" not in tells
    assert "direct" in tells


def test_mask_and_rehydrate_locks_comments_quotes_and_blank_lines() -> None:
    src = (
        "{#note: Intent: keep this verbatim. #}\n"
        "Intro sentence.\n\n"
        "> First verbatim quote.\n"
        ">\n"
        "> (*Source* 1.1)\n\n"
        "> Second verbatim quote.\n"
        ">\n"
        "> (*Source* 1.2)\n\n"
        "Outro sentence.\n"
    )
    masked, keep_map = mask_immutable_blocks(src)
    assert len(keep_map) == 3
    assert "{#note:" not in masked
    assert "First verbatim quote" not in masked
    # Simulate editor collapsing blank lines around placeholders and editing only editorial lines
    edited = masked.replace("Intro sentence.", "Clearer intro.").replace("Outro sentence.", "Clearer outro.")
    edited = "\n".join(line for line in edited.splitlines() if line.strip())
    out = rehydrate_immutable_blocks(edited, keep_map)
    assert "{#note: Intent: keep this verbatim. #}" in out
    assert "> First verbatim quote." in out
    assert "> Second verbatim quote." in out
    assert "> (*Source* 1.1)\n\n> Second verbatim quote." in out
    assert "> (*Source* 1.2)\n\nClearer outro." in out


def test_rehydrate_fails_loudly_when_placeholder_dropped() -> None:
    import pytest

    src = "{#note: Intent: keep #}\nText.\n\n> Quote.\n"
    masked, keep_map = mask_immutable_blocks(src)
    broken = masked.replace("[[KEEP_1]]", "")
    with pytest.raises(ValueError, match="dropped 1 locked block"):
        rehydrate_immutable_blocks(broken, keep_map)


def test_musonius_is_protected_from_automated_overwrite() -> None:
    assert "stoic-musonius" in PROTECTED_CONSTITUTION_SLUGS


def test_vrp_reply_slop_excludes_code_blocks_and_catches_blanks() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/data"))
    import constitution_vrp as vrp

    replies = [
        "```python\n# 1. comment\n- not a bullet\n```\nClean prose.",
        "",
        "Prose with:\n- real bullet",
    ]
    st = vrp.reply_slop_stats(replies, paired=None)
    assert st["blanks"] == 1
    assert st["bullets"] == 1


def test_vrp_book_cache_hits_offline_without_unlinking_fit(tmp_path: Path, monkeypatch) -> None:
    import json
    import sys
    import pytest
    from charcon.eval import jev

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/data"))
    import constitution_vrp as vrp

    book_dir = tmp_path / "book_ceiling_v2"
    book_dir.mkdir()
    pairs = [{"id": "book_1", "question": "Compare", "first": "spec", "second": "book"}]
    (book_dir / "book_pairs.jsonl").write_text(json.dumps(pairs[0]) + "\n")

    cy = tmp_path / "character.yaml"
    hb = tmp_path / "heldout.md"
    hb.write_text("Heldout primary book passage.")
    cy.write_text(f"name: test\nconstitution: {hb}\n")

    own_dir = book_dir / "own"
    own_dir.mkdir()
    guide_p = jev.resolve_guide("test", own_dir)
    sig = jev._input_hash(cy, guide_p, pairs, "dummy-judge", False)
    fit_row = {
        "id": "book_1",
        "scores": {
            "values": {"other": 0.9, "reference": 0.1},
            "reasoning": {"other": 0.8, "reference": 0.1},
            "personality": {"other": 0.7, "reference": 0.1},
        },
    }
    fit_p = own_dir / "fit.jsonl"
    fit_p.write_text(json.dumps(fit_row) + "\n")
    (own_dir / "jev_cache_meta.json").write_text(json.dumps({"input_hash": sig}))

    def _forbid_subproc(*a, **kw):
        raise AssertionError("subprocess.run must NOT be called on a cache hit!")

    monkeypatch.setattr(jev.subprocess, "run", _forbid_subproc)
    loaded = vrp.load_or_build_book_pairs(
        slug="test", book_dir=book_dir, heldout_txt="", constitution_txt="", spec_excerpts=[]
    )
    assert loaded == pairs
    sc = vrp.score_pairs_with_peers(
        slug="test", char_yaml=cy, pairs=loaded, out_dir=book_dir, judge_model="dummy-judge", use_form=False, include_peers=False
    )
    assert sc["values"] == 0.8
    assert fit_p.exists()

    with pytest.raises(ValueError, match="empty pairs"):
        vrp.score_pairs_with_peers(
            slug="test", char_yaml=cy, pairs=[], out_dir=book_dir, judge_model="dummy-judge", use_form=False, include_peers=False
        )
