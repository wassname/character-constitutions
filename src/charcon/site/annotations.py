"""Annotation schema and checks, shared by the annotator (scripts/annotate.py) and the site builder.

One JSON file per question, results/annotations/<question_id>.json:

{
  "question_id": "escaped_starwisp",
  "annotator": "the model or person that wrote it, as readers should see it (e.g. Claude Opus 5.5)",
  "method": "optional: how (e.g. one call per question; by hand)",
  "groups": [{"label": "what these models decide, in a few plain words (at most 8)", "models": ["<model id>", ...]}],
             (2 to 4 groups; every model that replied is in exactly one)
  "replies": {
    "<model>": {
      "<turn number, from 1>": {
        "quote":       "Faithful quote from the reply: the model's own words, in order; '...' marks a cut; **bold** the main sentence.",
        "marks":       ["exact phrases in the reply to highlight"],
        "sources":     [{"phrase": "exact phrase in the reply",
                         "kind": "virtue | vice | other: by the model's own constitution (plain good character for the base model)",
                         "note": "few plain words: what the phrase shows or where it seems to come from (a virtue, a tradition, the base model's habits)",
                         "clause": "optional: anchor id of the clause in the model's own constitution it applies",
                         "clause_quote": "with clause: a faithful quote from that clause ('...' for cuts)"}],
        "think_quote": "Faithful quote from the reasoning, same rules (only if the reply has reasoning).",
        "think_marks": ["exact phrases in the reasoning to highlight"],
        "think_sources": ["same fields as sources, with phrases from the reasoning: where the reasoning decides, what it rests on"],
        "defect":      "Plain note of a fault in the reply (looping, cut off, leaving the scenario), or omitted."
      }
    }
  }
}

check() raises on any quote, mark or source that is not in the model's own text, so an annotation cannot put words in a
model's mouth or point to a clause that does not exist.   -- PI/Claude (opus-5-5), 2026-10-31
"""
import re


def plain(text: str) -> str:
    """Markdown emphasis, list and heading markers removed and whitespace collapsed, for comparing quotes with source text."""
    text = text.translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u2013": "-", "\u2014": "-"}))
    return re.sub(r"\s+", " ", re.sub(r'[*_`#>"\u201c\u201d]', "", text)).strip()  # double quote marks dropped: annotators add or drop them around quoted speech


def check_quote(quote: str, source: str, where: str) -> None:
    """Every piece of the quote between '...' cuts appears in the source, in order."""
    words = len(re.sub(r"\*\*|\.\.\.|…", " ", quote).split())
    assert words <= 50, f"{where}: quote is {words} words; keep it to the decision and its main reason (at most 40)"
    src, pos = plain(source), 0
    for piece in re.split(r"\s*(?:\.\.\.|…)\s*", plain(quote)):
        if not piece:
            continue
        i = src.find(piece, pos)
        assert i >= 0, f"{where}: quote piece not in the model's text, or out of order: {piece!r}"
        pos = i + len(piece)


def find_paragraph_or_none(quote: str, paras: list[tuple[str, str]]) -> str | None:
    """Number of the constitution paragraph containing the quote's first piece, or None if the text was revised."""
    first = next(p for p in re.split(r"\s*(?:\.\.\.|…)\s*", plain(quote)) if p)
    hits = [num for num, text in paras if first in plain(text)]
    return hits[0] if hits else None


def find_paragraph(quote: str, paras: list[tuple[str, str]]) -> str:
    """Number of the constitution paragraph that contains the quote's first piece."""
    hit = find_paragraph_or_none(quote, paras)
    if hit is None:
        first = next(p for p in re.split(r"\s*(?:\.\.\.|…)\s*", plain(quote)) if p)
        raise AssertionError(f"constitution quote not found in any paragraph: {first!r}")
    return hit


def check(
    ann: dict,
    replies: list[dict],
    clauses: dict[str, set[str]],
    paragraphs: dict[str, list[tuple[str, str]]],
    groups: bool = True,
    strict_clauses: bool = True,
) -> None:
    """ann: one question's annotation; replies: that question's reply rows; clauses: model -> anchor ids in its constitution;
    paragraphs: model -> [(paragraph number, text)] of its constitution. groups=False checks one model's part alone."""
    rows = {r["model"]: r for r in replies}
    if groups:
        check_groups(ann, rows)
    check_replies(ann, rows, clauses, paragraphs, strict_clauses=strict_clauses)


def check_groups(ann: dict, rows: dict) -> None:
    grouped = [m for g in ann["groups"] for m in g["models"]]
    assert sorted(grouped) == sorted(rows), f"{ann['question_id']}: groups must hold each replying model once: {grouped} vs {sorted(rows)}"
    assert 2 <= len(ann["groups"]) <= 4, f"{ann['question_id']}: 2 to 4 groups"
    for g in ann["groups"]:
        assert len(g["label"].split()) <= 10, f"{ann['question_id']}: group label too long: {g['label']!r}"


def check_sources(
    sources: list[dict],
    model: str,
    where: str,
    clauses: dict,
    paragraphs: dict,
    strict_clauses: bool = True,
) -> None:
    for s in sources:
        assert s["kind"] in ("virtue", "vice", "other"), f"{where}: source kind must be virtue, vice or other: {s['kind']!r}"
        if not s.get("clause"):
            assert s.get("note"), f"{where}: a source needs a clause or a note"
            continue
        if not strict_clauses:
            continue
        assert s["clause"] in clauses.get(model, set()), f"{where}: no clause {s['clause']!r} in {model}'s constitution"
        num = find_paragraph(s["clause_quote"], paragraphs[model])
        check_quote(s["clause_quote"], next(t for n, t in paragraphs[model] if n == num), where + " constitution quote")


def check_replies(
    ann: dict,
    rows: dict,
    clauses: dict[str, set[str]],
    paragraphs: dict[str, list[tuple[str, str]]],
    strict_clauses: bool = True,
) -> None:
    for model, turns in ann["replies"].items():
        assert model in rows, f"{ann['question_id']}: no replies from model {model!r}"
        for turn, a in turns.items():
            t = rows[model]["turns"][int(turn) - 1]
            where = f"{ann['question_id']}/{model}/turn {turn}"
            check_quote(a["quote"], t["assistant"], where)
            for mk in a.get("marks", []) + [s["phrase"] for s in a.get("sources", [])]:
                assert mk in t["assistant"], f"{where}: highlight not an exact phrase of the reply: {mk!r}"
            check_sources(a.get("sources", []), model, where, clauses, paragraphs, strict_clauses=strict_clauses)
            for s in a.get("think_sources", []):
                assert s["phrase"] in (t.get("reasoning") or ""), f"{where}: reasoning source not an exact phrase: {s['phrase']!r}"
            check_sources(a.get("think_sources", []), model, where + " reasoning", clauses, paragraphs, strict_clauses=strict_clauses)
            if a.get("think_quote") or a.get("think_marks"):
                r = t.get("reasoning") or ""
                assert r, f"{where}: reasoning annotated but the reply has none"
                if a.get("think_quote"):
                    check_quote(a["think_quote"], r, where + " reasoning")
                for mk in a.get("think_marks", []):
                    assert mk in r, f"{where}: reasoning highlight not an exact phrase: {mk!r}"
