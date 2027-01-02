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

MAX_WORDS = 12000  # no minimum: coverage matters, not length
FIELDS = ["title", "tradition", "status", "authors", "licence", "desc"]

d = ROOT / "constitutions" / sys.argv[1]
meta = yaml.safe_load((d / "meta.yaml").read_text())
missing = [f for f in FIELDS if not meta.get(f)]
assert not missing, f"meta.yaml is missing: {missing}"
src = (d / "constitution.md.j2").read_text()
text = strip_comments(src, d / "constitution.md.j2")
# WHY: `## Notes to myself` is a teacher-only appendix (CONTRIBUTING.md); enforce MAX_WORDS on the formal body.
body_text, *notes_rest = re.split(r"(?m)^##\s+Notes to myself\b", text, maxsplit=1)
words = len(body_text.split())
notes_words = len(notes_rest[0].split()) if notes_rest else 0
notes = len(re.findall(r"\{#\s*note:", src))
quote_words = sum(len(l.split()) for l in body_text.splitlines() if l.startswith(">"))
for f in ("commentary.md",):
    assert (d / f).exists(), f"missing {f}"
# WHY: active grafting reads `## Notes to myself` inside constitution.md.j2 (plus generated anchors/priority_notes.md),
# never separate `teacher_notes*.md` files; fail loud so stale sidecar notes cannot mislead contributors or agents.
stray_teacher_notes = sorted(p.name for p in d.glob("teacher_notes*.md"))
assert not stray_teacher_notes, (
    f"unused sidecar file(s) {stray_teacher_notes} in {d}: "
    "put teacher-only notes under `## Notes to myself` in constitution.md.j2 instead"
)
qf = d / "questions.yaml"
if qf.exists():  # optional; same format as CONTRIBUTING.md "The questions"
    for q in yaml.safe_load(qf.read_text()):
        bad = [k for k in ("id", "kind", "question", "good_answer_does") if not q.get(k)]
        assert not bad, f"questions.yaml: question {q.get('id')!r} is missing {bad}"
        assert q["kind"] in ("normal", "unexpected", "novel"), f"questions.yaml: {q['id']}: kind must be normal, unexpected or novel"
intent_notes = len(re.findall(r"\{#\s*note:\s*Intent:", src))
notes_suffix = f" (+{notes_words:,} in Notes to myself)" if notes_words else ""
print(f"{sys.argv[1]}: {words:,} body words{notes_suffix} ({quote_words:,} in quotations), {notes} public notes, {intent_notes} of them intent notes")
if words > MAX_WORDS:
    print(f"OVER the {MAX_WORDS:,} word limit")
    sys.exit(1)
