# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml>=6"]
# ///
"""Check one constitution folder: required files and fields, comment syntax, and length of the text the model sees.
usage: uv run scripts/check.py <slug>   -- PI/Claude (opus-5-5), 2026-10-29"""
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from charcon.character import strip_comments

MIN_WORDS, MAX_WORDS = 2000, 12000
FIELDS = ["title", "tradition", "status", "authors", "licence", "desc"]

d = ROOT / "constitutions" / sys.argv[1]
meta = yaml.safe_load((d / "meta.yaml").read_text())
missing = [f for f in FIELDS if not meta.get(f)]
assert not missing, f"meta.yaml is missing: {missing}"
src = (d / "constitution.md.j2").read_text()
text = strip_comments(src, d / "constitution.md.j2")
words = len(text.split())
notes = len(re.findall(r"\{#\s*note:", src))
quote_words = sum(len(l.split()) for l in text.splitlines() if l.startswith(">"))
for f in ("commentary.md",):
    assert (d / f).exists(), f"missing {f}"
intent_notes = len(re.findall(r"\{#\s*note:\s*Intent:", src))
print(f"{sys.argv[1]}: {words:,} words seen by the model ({quote_words:,} in quotations), {notes} public notes, {intent_notes} of them intent notes")
if not MIN_WORDS <= words <= MAX_WORDS:
    print(f"OUTSIDE the {MIN_WORDS:,}-{MAX_WORDS:,} word range")
    sys.exit(1)
