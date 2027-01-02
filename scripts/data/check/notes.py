"""Fail if a teacher reply was saved without its hidden reasoning (wassname 2026-11-03: notes "should always be [saved] and always spot
checked"). Reads jsonl files (build step rows or scratch outputs); for each reply field present, its notes field must exist and be
non-empty, unless the row's writer is a model that returns no reasoning (Sol, Opus, Claude, GPT, Haiku: the provider hides it).
Run at the end of every build (build.py, on the teacher step, generate; imported rows carry no reasoning
by design) and on scratch outputs before reporting them: `just check-notes <path>...`.
-- PI/Claude (chatdata, opus-5-5)
"""
import json
import re
import sys
from pathlib import Path

# reply field -> its notes field, by our naming conventions (builds: answer/reasoning, documents: document/writer_reasoning; scratch: X/X_notes)
PAIRS = {"answer": "reasoning", "document_src": "writer_reasoning", "document": "writer_reasoning",
         "without_constitution": "without_constitution_notes", "reply": "notes",
         **{k: f"{k}_notes" for k in ("with", "without", "with2", "none", "c1", "c2")}}
SHORT = 200  # scratch files also use with/without for one-line decision summaries; a field this short is not a reply
NO_REASONING = re.compile(r"sol|opus|claude|gpt|haiku|terra|luna", re.I)  # providers that return no hidden reasoning
WRITER_FIELDS = ("teacher", "teacher_label", "served", "writer")
AUTHORED_TAGS = re.compile(r"</?(?:continuation|reply)\b", re.I)
FORBIDDEN_REASONING_SOURCES = {"authored", "continuation", "fake", "post_hoc", "rewritten"}


def problems(row: dict) -> list[str]:
    out = []
    writer = " ".join(str(row.get(f, "")) for f in WRITER_FIELDS)
    src = str(row.get("reasoning_source") or "").strip().lower()
    if src in FORBIDDEN_REASONING_SOURCES:
        out.append(f"authored/fake reasoning_source={src!r} is disallowed")
    if isinstance(row.get("continuation"), str) and row["continuation"].strip():
        out.append("authored 'continuation' field present (must use native reasoning)")
    for k in ("thinking", "reasoning", "notes", "reply", "answer"):
        v = row.get(k)
        if isinstance(v, str) and AUTHORED_TAGS.search(v):
            out.append(f"{k} contains authored <continuation>/<reply> wrapper tag")
    if isinstance(row.get("messages"), list):
        for j, m in enumerate(row["messages"]):
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            th = str(m.get("reasoning_content") if m.get("reasoning_content") is not None else (m.get("thinking") or ""))
            txt = str(m.get("content") or "")
            if AUTHORED_TAGS.search(th) or AUTHORED_TAGS.search(txt):
                out.append(f"messages[{j}] contains authored <continuation>/<reply> wrapper tag")
            if (txt.strip() or m.get("tool_calls")) and not th.strip() and not NO_REASONING.search(writer):
                out.append(f"messages[{j}] assistant turn with empty reasoning_content (writer: {writer.strip() or 'not recorded'})")
    for reply, notes in PAIRS.items():
        if not isinstance(row.get(reply), str) or not row[reply].strip() or (reply in ("with", "without") and len(row[reply]) < SHORT):
            continue
        # Book-pipeline chat rows store thinking under `thinking` alongside `reply`
        notes_key = "thinking" if reply == "reply" and "thinking" in row and notes not in row else notes
        if notes_key not in row:
            out.append(f"{reply} without a {notes} field")
        elif not str(row[notes_key]).strip() and not NO_REASONING.search(writer):
            out.append(f"{reply} with empty {notes_key} (writer: {writer.strip() or 'not recorded'})")
    return out


def check(paths: list[Path]) -> list[str]:
    bad = []
    for path in paths:
        for i, line in enumerate(path.open()):
            row = json.loads(line)
            bad += [f"{path}:{i + 1} {row.get('seed_id', row.get('id', ''))}: {p}" for p in problems(row)]
    return bad


def main():
    paths = [Path(p) for p in sys.argv[1:]]
    assert paths, "usage: check_notes.py <rows.jsonl>..."
    bad = check(paths)
    print("\n".join(bad[:50]) + (f"\n... {len(bad)} in all" if len(bad) > 50 else ""))
    print(f"check_notes: {len(bad)} problems in {len(paths)} files")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
