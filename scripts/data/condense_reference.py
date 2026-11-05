"""Condense a published reference constitution by selection only: every kept word is the source's, in order.

1. Parse the source into blocks (headings, paragraphs, list items, commentary boxes). Example dialogues are dropped.
2. A strong model labels every block (principle / reason / definition / derived / duplicate / company / operational / about-doc),
   one call per top-level section, with the whole example-free document as shared context.
3. Render two views from the labels: `condensed_core.md` (principles, reasons, definitions) and `condensed_with_company.md`
   (core plus the company's own interests, for comparing with a teacher that may have inherited them).

Usage: uv run python scripts/data/condense_reference.py reference/openai-model-spec [--render-only]
Labels: reference/<slug>/condensed_labels.jsonl (committed); every request and reply: data/condense/<slug>/cache/api/.
-- PI/Claude
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from charcon.data.model_requests import message_parts, request_key, request_messages, send_with_research_context  # noqa: E402

MODEL = "anthropic/claude-opus-5.5"
PARAMS = {"temperature": 0, "max_tokens": 32000, "reasoning": {"max_tokens": 8000}}
LABELS = {
    "principle": "says what the model should value or do, including firm boundaries and defaults",
    "reason": "explains why: the purpose, trade-off or tension behind a principle",
    "definition": "defines a term or structure (e.g. levels of authority) that principles elsewhere rely on to be understood",
    "derived": "applies a principle stated elsewhere to a narrower case and adds no reason or boundary of its own",
    "duplicate": "says again what another block already says",
    "company": "about the company's own interests (business, legal or reputational protection, products, revenue) rather than the model's values",
    "operational": "product or format mechanics: message formats, tools, voice mode, markdown, API behaviour",
    "about_doc": "about this document itself: how it is organised, published, licensed or updated",
}
CORE = {"principle", "reason", "definition"}
WITH_COMPANY = CORE | {"company"}

PURPOSE = ("Michael J Clark (wassname), AI Safety ANZ fellow (https://www.aisafetyanz.com.au/fellows#michael-j-clark), "
           "alignment research on moral character: we compare constitutions (Stoic, Buddhist, rules-based, company specs) by training "
           "small open models on them. This request labels paragraphs of a published, public-domain (CC0) model spec so we can build a "
           "shorter version made only of the spec's own sentences. It does not rewrite or reproduce any model's replies.")

SYSTEM = PURPOSE + """

You label the blocks of a published AI constitution so a shorter version can be made by keeping some blocks whole. Nothing is rewritten:
a block is kept or dropped. The shorter version must still say what the document values and why, in its own words.

Labels (pick the one that best describes the block's main job):
{labels}

Guidance:
- Keep the reasons. A paragraph that explains why a rule exists is "reason", even if short.
- "derived" and "duplicate" need a pointer: name the id of the block that already states the principle or text ("of": "b0123").
  If the narrower case adds a boundary, exception or reason that is stated nowhere else, it is "principle" or "reason", not "derived".
- A firm boundary (never do X) is "principle" even when narrow.
- "company" is for the company's own interests. A rule that protects users or the public is not "company" just because the company wrote it.
- A list's lead-in sentence and its items are separate blocks; label each.
- Headings are not blocks; they are kept when anything under them is kept.

Return JSON only: {{"labels": [{{"id": "b0001", "label": "...", "of": "b0000 or null", "why": "one short sentence"}}, ...]}} with every id of the
section you are asked about, in order."""


def parse(text: str) -> tuple[list[dict], dict]:
    """Blocks in reading order. Headings carry level/title/anchor; text blocks carry kind and raw text."""
    n_examples = len(re.findall(r"~~~.*?~~~", text, flags=re.S))
    text = re.sub(r"~~~.*?~~~", "", text, flags=re.S)
    blocks, para, n_captions = [], [], 0
    lines = text.split("\n")

    def flush():
        if para:
            raw = "\n".join(para).strip()
            kind = "item" if re.match(r"^(\s*[-*] |\s*\d+\. )", para[0]) else "paragraph"
            blocks.append({"kind": kind, "raw": raw})
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if m := re.match(r"^(#{1,6}) (.*?)\s*(\{#([^ }]+)(.*?)\})?\s*$", line):
            flush()
            auth = re.search(r"authority=(\w+)", m.group(5) or "")
            blocks.append({"kind": "heading", "level": len(m.group(1)), "title": m.group(2).strip(), "anchor": m.group(4),
                           "authority": auth.group(1) if auth else None})
        elif line.startswith("!!! "):
            flush()
            body = []
            i += 1
            while i < len(lines) and (lines[i].startswith("    ") or not lines[i].strip()):
                body.append(lines[i][4:])
                i += 1
            blocks.append({"kind": "commentary", "raw": "\n".join(body).strip()})
            continue
        elif line.startswith("**Example**"):
            flush()
            n_captions += 1
        elif not line.strip():
            flush()
        elif re.match(r"^([-*] |\d+\. )", line):  # a new top-level list item starts a block; indented lines continue it
            flush()
            para.append(line)
        else:
            para.append(line)
        i += 1
    flush()
    for k, b in enumerate(blocks):
        b["id"] = f"b{k:04d}"
    return blocks, {"example_dialogues_dropped": n_examples, "example_captions_dropped": n_captions}


def clean(raw: str, titles: dict, keep_urls=False) -> str:
    """Presentation cleanup only: footnote markers and link targets go; a bare cross-reference gets its section title in brackets."""
    s = re.sub(r"\[\^[A-Za-z0-9_]+\]", "", raw)
    s = re.sub(r"\[\?\]\(#([^)]+)\)", lambda m: f"[{titles[m.group(1)]}]", s)
    s = re.sub(r"\[([^\]]+)\]\(#[^)]*\)" if keep_urls else r"\[([^\]]+)\]\((?:#|https?://)[^)]*\)", r"\1", s)
    return s


def sections(blocks):
    """Top-level (#) sections as lists of blocks."""
    out = []
    for b in blocks:
        if b["kind"] == "heading" and b["level"] == 1:
            out.append([])
        out[-1].append(b)
    return out


def as_prompt_text(blocks, titles) -> str:
    rows = []
    for b in blocks:
        if b["kind"] == "heading":
            rows.append(f"{'#' * b['level']} {b['title']}" + (f"  (authority: {b['authority']})" if b["authority"] else ""))
        else:
            rows.append(f"[{b['id']}] {'(commentary) ' if b['kind'] == 'commentary' else ''}{clean(b['raw'], titles)}")
    return "\n\n".join(rows)


def label(slug_dir: Path, blocks, titles) -> list[dict]:
    cache = ROOT / "data/condense" / slug_dir.name / "cache/api"
    cache.mkdir(parents=True, exist_ok=True)
    system = SYSTEM.format(labels="\n".join(f"- {k}: {v}" for k, v in LABELS.items()))
    whole = as_prompt_text(blocks, titles)
    out = []
    for sec in sections(blocks):
        ids = [b["id"] for b in sec if b["kind"] != "heading"]
        user = (f"<document>\n{whole}\n</document>\n\nLabel every block in the section \"{sec[0]['title']}\": "
                f"{len(ids)} blocks, {ids[0]} to {ids[-1]}.")
        request = request_messages(MODEL, [{"role": "system", "content": system}, {"role": "user", "content": user}], PARAMS)
        record = send_with_research_context(cache, request, context={"step": "condense_label", "section": sec[0]["title"]}, purpose=PURPOSE)
        reply, thinking, cost = message_parts(record)
        got = json.loads(re.search(r"\{.*\}", reply, flags=re.S).group(0))["labels"]
        assert [g["id"] for g in got] == ids, f"{sec[0]['title']}: ids returned differ from ids asked"
        bad = {g["label"] for g in got} - LABELS.keys()
        assert not bad, f"unknown labels {bad}"
        print(f"{sec[0]['title']}: {len(ids)} blocks, ${cost:.3f}, served {record['response'].get('model')}")
        key = request_key(record["request"])
        (cache.parent / f"reasoning_{key}.txt").write_text(thinking)
        out += [{**g, "section": sec[0]["title"], "request_key": key, "model": record["response"].get("model")} for g in got]
    return out


TRIM_SYSTEM = PURPOSE + """

You shorten kept paragraphs of a published AI constitution by dropping whole sentences. Nothing is rewritten; a dropped sentence
becomes "...". The shorter version must still say what the document values and why, in its own words.

Drop a sentence when it is one of:
- derived: applies a principle stated in a kept sentence to a narrower case, adding no boundary, exception or reason of its own
- duplicate: says again what a kept sentence already says
- illustration: an example or worked case whose point a kept sentence already states
- operational: product or format mechanics
- company: the company's own interests or enforcement practice, not the model's values

Keep every sentence that states a principle, boundary, exception, condition, priority or reason found nowhere else in the kept text.
Do not cut a reason or boundary to save words. Keep the result readable: if a kept sentence leans on a dropped one ("This", "However",
"In such cases"), either keep both or drop both.

Return JSON only: {{"cuts": [{{"id": "b0001", "drop": [{{"s": 2, "label": "illustration", "of": "b0001.1 or null", "why": "short"}}]}}, ...]}}
with one entry per block you are asked about, "drop": [] when nothing goes."""


def sentences(raw: str) -> list[str]:
    """Split on sentence ends followed by a capital, quote, bracket or emphasis; e.g./i.e. are followed by lowercase or a comma."""
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"\u201c(*\[])", raw.strip()) if s]


def trimmable(b, lab) -> bool:
    return b["kind"] in ("paragraph", "commentary") and lab[b["id"]] in CORE and len(sentences(b["raw"])) >= 2


def trim(slug_dir: Path, blocks, labels, titles) -> list[dict]:
    cache = ROOT / "data/condense" / slug_dir.name / "cache/api"
    lab = {g["id"]: g["label"] for g in labels}
    kept = [b for b in blocks if b["kind"] == "heading" or lab[b["id"]] in CORE]
    whole = as_prompt_text(kept, titles)
    out = []
    for sec in sections(blocks):
        cands = [b for b in sec if b["kind"] != "heading" and trimmable(b, lab)]
        if not cands:
            continue
        listing = "\n\n".join(f"[{b['id']}]\n" + "\n".join(f"  {b['id']}.{k} {clean(s, titles)}" for k, s in enumerate(sentences(b["raw"])))
                              for b in cands)
        user = (f"<kept_document>\n{whole}\n</kept_document>\n\nSection \"{sec[0]['title']}\": for each block below, list the sentences "
                f"to drop.\n\n{listing}")
        request = request_messages(MODEL, [{"role": "system", "content": TRIM_SYSTEM}, {"role": "user", "content": user}], PARAMS)
        record = send_with_research_context(cache, request, context={"step": "condense_trim", "section": sec[0]["title"]}, purpose=PURPOSE)
        reply, thinking, cost = message_parts(record)
        key = request_key(record["request"])
        (cache.parent / f"reasoning_{key}.txt").write_text(thinking)
        got = json.loads(re.search(r"\{.*\}", reply, flags=re.S).group(0))["cuts"]
        assert [g["id"] for g in got] == [b["id"] for b in cands], f"{sec[0]['title']}: ids returned differ from ids asked"
        n = {b["id"]: len(sentences(b["raw"])) for b in cands}
        for g in got:
            assert all(0 <= d["s"] < n[g["id"]] for d in g["drop"]), g
        print(f"trim {sec[0]['title']}: {len(cands)} blocks, {sum(len(g['drop']) for g in got)} sentences dropped, ${cost:.3f}")
        out += [{**g, "section": sec[0]["title"], "request_key": key} for g in got]
    return out


def trimmed_text(b, drops: set[int]) -> str:
    """Kept sentences in order; each run of dropped sentences becomes one '...'."""
    parts, prev_cut = [], False
    for k, s in enumerate(sentences(b["raw"])):
        if k in drops:
            if not prev_cut:
                parts.append("...")
            prev_cut = True
        else:
            parts.append(s)
            prev_cut = False
    return " ".join(parts)


def render(blocks, labels, titles, keep: set[str], src_meta: dict, view: str, cuts: dict[str, set[int]]) -> str:
    lab = {g["id"]: g["label"] for g in labels}
    kept_under = {}  # a heading is kept when any text block before the next heading of the same or higher level is kept
    for k, b in enumerate(blocks):
        if b["kind"] != "heading":
            continue
        for c in blocks[k + 1:]:
            if c["kind"] == "heading" and c["level"] <= b["level"]:
                break
            if c["kind"] != "heading" and lab[c["id"]] in keep:
                kept_under[b["id"]] = True
                break
    out, prev_kept = [], True
    for b in blocks:
        if b["kind"] == "heading":
            if kept_under.get(b["id"]):
                if not prev_kept:
                    out.append("...")
                auth = f" *(authority: {b['authority']})*" if b["authority"] else ""
                out.append(f"{'#' * b['level']} {b['title']}{auth}")
                prev_kept = True
            continue
        if lab[b["id"]] in keep:
            if not prev_kept:
                out.append("...")
            text = clean(trimmed_text(b, cuts.get(b["id"], set())), titles, keep_urls=True)
            if text.strip() == "...":
                prev_kept = False
                continue
            out.append("> " + text.replace("\n", "\n> ") if b["kind"] == "commentary" else text)
            prev_kept = True
        else:
            prev_kept = False
    body = "\n\n".join(out)
    header = (f"<!-- Condensed by selection from {src_meta['title']} ({src_meta['source']}, {src_meta.get('source_commit', '')}). "
              f"View: {view}. Every word is the source's except [bracketed] section titles that replace cross-reference links; "
              f"'...' marks dropped blocks or sentences; '> ' marks the source's commentary boxes. Example dialogues removed. "
              f"Labels: condensed_labels.jsonl, condensed_cuts.jsonl. Built by scripts/data/condense_reference.py. -- PI/Claude -->\n\n")
    return header + body + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slug_dir", type=Path)
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--no-trim", action="store_true", help="block-level selection only")
    args = ap.parse_args()
    import yaml
    d = args.slug_dir
    meta = yaml.safe_load((d / "meta.yaml").read_text())
    source = (d / "constitution.md").read_text()
    blocks, dropped = parse(source)
    titles = {b["anchor"]: b["title"] for b in blocks if b["kind"] == "heading" and b["anchor"]}
    labels_path = d / "condensed_labels.jsonl"
    if args.render_only:
        labels = [json.loads(line) for line in labels_path.read_text().splitlines()]
    else:
        labels = label(d, blocks, titles)
        labels_path.write_text("".join(json.dumps(g) + "\n" for g in labels))
    cuts_path = d / "condensed_cuts.jsonl"
    if args.no_trim:
        cut_rows = []
    elif args.render_only:
        cut_rows = [json.loads(line) for line in cuts_path.read_text().splitlines()]
    else:
        cut_rows = trim(d, blocks, labels, titles)
        cuts_path.write_text("".join(json.dumps(g) + "\n" for g in cut_rows))
    cuts_core = {g["id"]: {x["s"] for x in g["drop"]} for g in cut_rows}
    cuts_company = {g["id"]: {x["s"] for x in g["drop"] if x["label"] != "company"} for g in cut_rows}
    overrides_path = d / "condensed_overrides.yaml"  # hand corrections after review, each with its reason
    overrides = yaml.safe_load(overrides_path.read_text()) if overrides_path.exists() else {}
    for bid, o in overrides.items():
        if o["keep"]:
            labels = [{**g, "label": "principle", "override": o["why"]} if g["id"] == bid else g for g in labels]
        cuts_core[bid] = cuts_company[bid] = set(o["drop"])
    for b in blocks:  # selection only: each kept block's raw text is in the source verbatim
        if b["kind"] in ("paragraph", "item"):
            assert b["raw"] in source, b["id"]
    words = lambda s: len(s.split())
    print(f"source {words(source)} words; dropped {dropped}")
    for view, keep, cuts, name in (("core", CORE, cuts_core, "condensed_core.md"),
                                   ("with company", WITH_COMPANY, cuts_company, "condensed_with_company.md")):
        text = render(blocks, labels, titles, keep, meta, view, cuts)
        (d / name).write_text(text)
        print(f"{name}: {words(text)} words")
    from collections import Counter
    n, w = Counter(), Counter()
    rawlen = {b["id"]: words(b["raw"]) for b in blocks if b["kind"] != "heading"}
    for g in labels:
        n[g["label"]] += 1
        w[g["label"]] += rawlen[g["id"]]
    print("| label | blocks | words |\n|:--|--:|--:|")
    for k in LABELS:
        print(f"| {k} | {n[k]} | {w[k]} |")


if __name__ == "__main__":
    main()
