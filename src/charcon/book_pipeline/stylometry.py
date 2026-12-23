"""Constitution-agnostic wrapper around $0 Echo CPU stylometry (strictly diagnostic)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from charcon.character import ROOT

_ECHO_MOD = None


def _echo():
    global _ECHO_MOD
    if _ECHO_MOD is None:
        p = ROOT / "scripts/eval/book_review/echo_stylometry.py"
        spec = importlib.util.spec_from_file_location("echo_stylometry", p)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ECHO_MOD = mod
    return _ECHO_MOD


def build_reference(ref_text: str) -> dict[str, Any]:
    e = _echo()
    return {
        "fw": e.fw_vector(ref_text),
        "m3": e.masked_char_3grams(ref_text),
        "g6": e.grams6(ref_text),
    }


def profile_texts(texts: list[str], ref: dict[str, Any]) -> dict[str, Any]:
    """Compute Echo diagnostic metrics over concatenated texts, stripping 6-word book quotes."""
    e = _echo()
    joined = "\n\n".join(t.strip() for t in texts if t and t.strip())
    return e.analyze_text(joined, ref["fw"], ref["m3"], ref["g6"])


def profile_for_slug(texts: list[str], slug: str, fallback_ref_text: str = "") -> dict[str, Any]:
    e = _echo()
    if slug in ("epicurus", "hanfei"):
        ref_a, _, full_g6 = e.load_reserved_book_halves(slug)
        ref = {"fw": e.fw_vector(ref_a), "m3": e.masked_char_3grams(ref_a), "g6": full_g6}
    else:
        assert fallback_ref_text.strip(), f"Provide fallback_ref_text for custom slug {slug!r}"
        ref = build_reference(fallback_ref_text)
    return profile_texts(texts, ref)
