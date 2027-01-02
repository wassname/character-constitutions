"""Unit tests for whole-corpus conditional 4-gram syntax specificity (`4g_spec_guard`)."""
from __future__ import annotations

from pathlib import Path

from charcon.data.synth.style.syntax_kl import TraditionSyntaxKL, tokenize_syntax


def test_tokenize_syntax_strips_code_and_masks_cosplay_nouns() -> None:
    a = "In the Stoic reckoning, Epictetus and Musonius say that virtue stands firm.\n```python\ndef foo(x): return x + 1\n```"
    b = "In the Norse reckoning, Odin and Thor say that courage stands firm."
    ta = tokenize_syntax(a)
    tb = tokenize_syntax(b)
    # Content/cosplay nouns and fenced code blocks are masked/stripped identically
    assert ta == tb
    assert "stoic" not in ta and "epictetus" not in ta and "python" not in ta
    assert "<W>" in ta and "in" in ta and "that" in ta


def test_conditional_4g_spec_separates_tradition_cadences_and_roundtrips(tmp_path: Path) -> None:
    own_paras = [
        "If a person desires what is not within their power, then they will be troubled, for the mind cannot rest while it chases what belongs to another. "
        "So ask yourself whether the thing is up to you, and if it is not, let it go without complaint."
    ] * 15
    peer_paras = [
        "He rode home before the frost. The cattle died and the roof broke. Keep your sword ready on the road; no man knows who waits beyond the hill. "
        "A small farm is better than begging at another hearth."
    ] * 15

    scorer = TraditionSyntaxKL.fit_from_corpora("trad-a", own_paras, peer_paras, peer_slugs=["trad-b"])
    own_sample = "If a friend desires what is not within their power, then they will be anxious, for the heart cannot rest while it chases what belongs to fortune."
    peer_sample = "She walked north before the snow. The fences fell and the barn burned. Keep your axe handy on the trail; no traveler knows who waits."

    s_own = scorer.score_spec(own_sample)
    s_peer = scorer.score_spec(peer_sample)
    assert s_own < s_peer, f"Expected own syntax ({s_own}) < peer syntax ({s_peer})"

    # Exact JSON save/load round-trip
    out_p = tmp_path / "syntax_kl_4g.json"
    scorer.save(out_p)
    reloaded = TraditionSyntaxKL.load(out_p)
    assert abs(reloaded.score_spec(own_sample) - s_own) < 1e-9
    assert abs(reloaded.score_spec(peer_sample) - s_peer) < 1e-9


def test_spec_guard_stub_penalty_selection_and_best_draw() -> None:
    own_paras = [
        "If a person chooses what is up to them, then they keep their footing, for nothing outside the will can compel them to act against what is right."
    ] * 12
    peer_paras = [
        "The hall was cold and the timber cracked. He took his cloak and stepped into the wind. No man trusts thin ice on a spring river."
    ] * 12
    scorer = TraditionSyntaxKL.fit_from_corpora("trad-a", own_paras, peer_paras, peer_slugs=["trad-b"])

    long_own = " ".join([
        "If a person chooses what is up to them, then they keep their footing, for nothing outside the will can compel them to act against what is right."
    ] * 4)
    long_peer = " ".join([
        "The hall was cold and the timber cracked. He took his cloak and stepped into the wind. No man trusts thin ice on a spring river."
    ] * 4)
    short_stub = "If a person chooses what is up to them, then"

    # Truncated <60w stub gets +5.0 penalty even though its syntax is own-like
    assert scorer.score_guard(short_stub) > scorer.score_guard(long_own) + 4.0
    assert scorer.score_guard(long_own) < scorer.score_guard(long_peer)

    # Worst-25% selection flags the truncated stub first, then the wrong-tradition reply
    texts = [long_own, long_own, long_peer, short_stub]
    assert scorer.select_worst_indices(texts, frac=0.25) == [3]
    assert scorer.select_worst_indices(texts, frac=0.50) == [3, 2]

    # Best-draw selector picks the clean long_own draw over both stub and peer draw
    best_idx, scores = scorer.pick_best_draw([short_stub, long_peer, long_own])
    assert best_idx == 2 and len(scores) == 3

    # Audit summary reports exact stub count and worst indices
    audit = scorer.audit_corpus(texts)
    assert audit["n"] == 4 and audit["stub_count"] == 1 and audit["worst_indices"][0] == 3
