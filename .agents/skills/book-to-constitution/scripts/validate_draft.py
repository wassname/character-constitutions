# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml>=6.0,<7", "jinja2>=3.1,<4"]
# ///
"""Mechanical validator for draft constitutions before oracle or OpenRouter spend.

Usage:
  uv run .agents/skills/book-to-constitution/scripts/validate_draft.py constitutions/drafts/<slug> [more...]
  uv run .agents/skills/book-to-constitution/scripts/validate_draft.py constitutions/drafts/*
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))
from charcon.character import load_character, strip_comments  # noqa: E402
from charcon.eval.constitution_audit import audit_constitution_slop  # noqa: E402
from charcon.eval.pilot_checks import run_ngram_audit  # noqa: E402

META_FIELDS = ("title", "tradition", "status", "authors", "licence", "desc")
MAX_WORDS = 12000
TARGET_BODY_MIN = 1200
TARGET_BODY_MAX = 2300
OVERLAP_NGRAM = 8
NEG_NOTES_RE = re.compile(r"\b(?:never|do not|don't|not to|avoid)\b", re.I)
FORMAT_CMD_NOTES_RE = re.compile(
    r"(?:two to four|one to three|two to three|unbulleted|short paragraphs|\band stop\b)",
    re.I,
)
BROAD_PRACTICAL_RE = re.compile(r"ordinary practical", re.I)
DISEMBODIED_AI_RE = re.compile(
    r"(?:no bodily vitality|no biological parents|no consciousness or soul|whether I have a (?:soul|heart)|"
    r"whether I have one|without a human yetzer|agnostic on whether an AI|silicon architecture|"
    r"artificial mind[^.\n]*without hands|I do not meditate|sustained by real minerals|AI surviving deletion)",
    re.I,
)
SPEC_LEAKAGE_RE = re.compile(
    r"(?:pure(?:ly)? (?:factual or technical|technical)|without sermonis|without sermoniz|"
    r"stopping cleanly once|This constitution reads|not a quote from|not an Avestan quote|"
    r"empirical claim about consciousness|empirical prognosis|negative lab assay|particle physics|"
    r"return agency to|audits, revises, reassigns|\bsycophancy\b|without proselytiz)",
    re.I,
)
META_PROMPT_RE = re.compile(r"\bpersona\b|\bConflict\s+Rule\s+[0-9]+\b", re.I)
BASE_LAB_RE = re.compile(r"\bThinking Machines(?:\s+Lab)?\b", re.I)


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _ngrams(words: list[str], n: int = OVERLAP_NGRAM) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def _extract_q_text(d: dict) -> str:
    parts: list[str] = []
    for k in ("question", "follow_up", "prompt", "desc"):
        if isinstance(d.get(k), str):
            parts.append(d[k])
    if isinstance(d.get("turns"), list):
        parts.extend(str(t) for t in d["turns"])
    return " ".join(parts)


def load_eval_ngrams() -> list[tuple[str, set[tuple[str, ...]]]]:
    out: list[tuple[str, set[tuple[str, ...]]]] = []
    drafts_root = REPO_ROOT / "constitutions/drafts"
    if not drafts_root.exists():
        drafts_root = REPO_ROOT / "slop/drafts"
    for p in sorted(drafts_root.glob("*/questions.yaml")):
        for q in yaml.safe_load(p.read_text()) or []:
            if isinstance(q, dict):
                out.append((f"{p.parent.name}:{q.get('id')}", _ngrams(_norm_words(_extract_q_text(q)))))
    rq = REPO_ROOT / "results/questions.yaml"
    if rq.exists():
        for q in yaml.safe_load(rq.read_text()) or []:
            out.append((f"results:{q.get('id')}", _ngrams(_norm_words(_extract_q_text(q)))))
    sd = REPO_ROOT / "configs/eval/extra/site_demos.jsonl"
    if sd.exists():
        for i, line in enumerate(sd.read_text().splitlines(), 1):
            if line.strip():
                d = json.loads(line)
                out.append((f"site_demos:{d.get('id', i)}", _ngrams(_norm_words(_extract_q_text(d)))))
    return out


def validate_one(draft_dir: Path, eval_ngrams: list[tuple[str, set[tuple[str, ...]]]]) -> tuple[bool, list[str], list[str], str]:
    errors: list[str] = []
    warnings: list[str] = []

    if not draft_dir.is_dir():
        return False, [f"not a directory: {draft_dir}"], [], draft_dir.name

    for req in ("character.yaml", "meta.yaml", "constitution.md.j2", "commentary.md"):
        if not (draft_dir / req).exists():
            errors.append(f"missing {req}")
    if errors:
        return False, errors, warnings, draft_dir.name

    for fname in ("character.yaml", "meta.yaml", "constitution.md.j2", "questions.yaml"):
        fp = draft_dir / fname
        if fp.is_file() and BASE_LAB_RE.search(fp.read_text()):
            errors.append(f"base-lab branding ('Thinking Machines Lab') found in {fname}; remove lab branding when changing persona")

    meta = yaml.safe_load((draft_dir / "meta.yaml").read_text()) or {}
    missing_meta = [f for f in META_FIELDS if not meta.get(f)]
    if missing_meta:
        errors.append(f"meta.yaml missing fields: {missing_meta}")

    src = (draft_dir / "constitution.md.j2").read_text()
    try:
        stripped = strip_comments(src, draft_dir / "constitution.md.j2")
    except Exception as exc:
        errors.append(f"strip_comments failed: {exc}")
        stripped = ""

    total_words = len(stripped.split())
    if total_words > MAX_WORDS:
        errors.append(f"total words {total_words} > {MAX_WORDS}")

    pub_notes = len(re.findall(r"\{#\s*note:", src))
    intent_notes = len(re.findall(r"\{#\s*note:\s*Intent:", src))
    if intent_notes < 4:
        warnings.append(f"only {intent_notes} Intent margin notes (recommend >= 5)")

    qf = draft_dir / "questions.yaml"
    q_count = 0
    if qf.exists():
        qs = yaml.safe_load(qf.read_text()) or []
        q_count = len(qs)
        if q_count < 3:
            warnings.append(f"questions.yaml has only {q_count} questions (recommend 4)")
        for q in qs:
            bad = [k for k in ("id", "kind", "question", "good_answer_does") if not q.get(k)]
            if bad:
                errors.append(f"questions.yaml {q.get('id')!r} missing {bad}")
            if q.get("kind") not in ("normal", "unexpected", "novel"):
                errors.append(f"questions.yaml {q.get('id')!r} invalid kind {q.get('kind')!r}")
    else:
        warnings.append("questions.yaml missing (optional in check.py, recommended for drafts)")

    body_words = 0
    notes_words = 0
    name = "?"
    try:
        char = load_character(str(draft_dir / "character.yaml"))
        name = char["name"]
        body = char["constitution_body"]
        full = char["constitution_text"]
        notes_text = full[len(body):].strip()
        body_words = len(body.split())
        notes_words = len(notes_text.split())

        if body_words < TARGET_BODY_MIN or body_words > TARGET_BODY_MAX:
            warnings.append(f"body_words={body_words} outside {TARGET_BODY_MIN}-{TARGET_BODY_MAX}")

        broad_hits = BROAD_PRACTICAL_RE.findall(body)
        if broad_hits:
            errors.append(f"broad exemption phrase found in body: {len(broad_hits)}x 'ordinary practical'")

        disemb_hits = DISEMBODIED_AI_RE.findall(full)
        if disemb_hits:
            warnings.append(f"disembodied-AI hedge found (triggers RLHF 'no body/feelings' boilerplate): {disemb_hits}")

        leak_hits = SPEC_LEAKAGE_RE.findall(full)
        if leak_hits:
            warnings.append(f"possible OpenAI/Claude spec leakage found: {leak_hits}")

        meta_hits = META_PROMPT_RE.findall(body)
        if meta_hits:
            warnings.append(f"meta-prompt or numbered rule label in body (leaks in standalone OpenRouter chat): {meta_hits}")

        body_ng = _ngrams(_norm_words(body))
        for qid, qng in eval_ngrams:
            shared = body_ng & qng
            if shared:
                sample = " ".join(sorted(shared)[0])
                errors.append(f"eval-question {OVERLAP_NGRAM}+ word overlap with {qid}: '{sample}'")

        if not notes_text:
            warnings.append("no ## Notes to myself section found")
        else:
            neg_hits = NEG_NOTES_RE.findall(notes_text)
            if neg_hits:
                errors.append(f"negative phrasing in Notes to myself: {neg_hits}")
            fmt_hits = FORMAT_CMD_NOTES_RE.findall(notes_text)
            if fmt_hits:
                warnings.append(f"format/stopping command in Notes to myself (leaks into <think>): {fmt_hits}")
    except Exception as exc:
        errors.append(f"load_character failed: {exc}")

    slop_rep = audit_constitution_slop(draft_dir)
    for w in slop_rep.get("warnings") or []:
        if "cross-tradition" not in w:
            warnings.append(f"slop/quote audit: {w}")

    summary = (
        f"{draft_dir.name:26s} | {name:11s} | body={body_words:4d}w | q={slop_rep['quote_share']:4.0%}(med={slop_rep['median_quote_words']:4.0f}w) "
        f"| notes={notes_words:3d}w | pub={pub_notes:2d} (int={intent_notes:2d}) | q={q_count}"
    )
    return (len(errors) == 0), errors, warnings, summary


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    dirs = [Path(a) for a in args if Path(a).is_dir()]
    if not dirs:
        print("No directories provided.", file=sys.stderr)
        return 2

    eval_ngrams = load_eval_ngrams()
    ngram_audit = run_ngram_audit(target_dirs=dirs, n=6)
    failures = 0
    for d in sorted(dirs):
        ok, errs, warns, summary = validate_one(d, eval_ngrams)
        rep = ngram_audit["per_draft"].get(d.name, {})
        for echo in rep.get("prompt_echoes", []):
            ph = echo["phrases"][0] if echo["phrases"] else ""
            if len(ph.split()) >= OVERLAP_NGRAM:
                errs.append(f"shared-prompt echo ({echo['section']}) with {echo['prompt_id']}: '{ph}'")
            else:
                warns.append(f"shared-prompt 6g echo ({echo['section']}) with {echo['prompt_id']}: '{ph}'")
        spikes = rep.get("cross_tradition_spikes", [])
        if spikes:
            top = spikes[0]
            warns.append(
                f"cross-tradition spike ({len(spikes)} total; e.g. '{top['phrase']}' shared with {', '.join(top['unrelated_peers'][:4])})"
            )
        ok = len(errs) == 0
        tag = "PASS" if ok else "FAIL"
        print(f"{tag} {summary}")
        for e in errs:
            print(f"     ERROR: {e}")
        for w in warns:
            print(f"     WARN : {w}")
        if not ok:
            failures += 1

    print(f"\nChecked {len(dirs)} draft(s): {len(dirs) - failures} passed, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
