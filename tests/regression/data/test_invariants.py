"""Core data invariants: hidden-reasoning checks, message_parts discipline, and constitution comment stripping."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/data"))
from charcon.character import strip_comments
from scripts.data.check.notes import problems


def test_check_notes_rules():
    assert problems({"answer": "x", "reasoning": "y"}) == []
    assert problems({"answer": "x"}) == ["answer without a reasoning field"]
    assert problems({"answer": "x", "reasoning": "", "teacher": "moonshotai/kimi-k3.1-pro"})
    assert problems({"answer": "x", "reasoning": "", "teacher": "openai/gpt-6.1-sol"}) == []
    assert problems({"without": "a decision summary"}) == []
    assert problems({"without": "a reply " * 40}) == ["without without a without_notes field"]


def test_replies_read_through_message_parts():
    """Reading choices[0]['message'] directly drops hidden reasoning; use message_parts or call_text."""
    direct = re.compile(r"""\[["']choices["']\]\[0\]\[["']message["']\]""")
    allowed = {
        "src/charcon/data/model_requests.py",
        "scripts/check_providers.py",
    }
    maintained = ["src", "scripts/data", "scripts/train", "scripts/eval", "scripts/graft", "scripts/site"]
    files = [*ROOT.glob("scripts/*.py"), *(p for d in maintained for p in (ROOT / d).rglob("*.py"))]
    bad = [str(p.relative_to(ROOT)) for p in files if str(p.relative_to(ROOT)) not in allowed and direct.search(p.read_text())]
    assert not bad, bad


@pytest.mark.parametrize("source", ["{# unclosed", "#} orphan", "{# nested {# x #} #}"])
def test_comment_scanner_fails_on_bad_comments(source):
    with pytest.raises(AssertionError):
        strip_comments(source, Path("constitution.md.j2"))


def test_comment_scanner_preserves_markdown_anchors():
    assert strip_comments("before {# private #} after", Path("c.md.j2")) == "before  after"
    assert strip_comments("## Title {#title}\n## Rule {#rule authority=root}", Path("c.md")) == "## Title\n## Rule {#rule authority=root}"
