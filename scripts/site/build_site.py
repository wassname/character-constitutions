# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown-it-py>=3", "pyyaml>=6"]
# ///
"""Build the static study website into site/. Every page is its own directory with an index.html, so each has a stable,
crawlable URL; sitemap.xml lists them all. Internal links are relative, so the build works under any URL prefix.

  /                        the study, set like the first page of a paper
  /c/                      register of constitutions      /c/<slug>/   one constitution as a document
  /c/<slug>/answers/       one model's replies to every question
  /q/                      register of questions           /q/<id>/     every model's replies, turn by turn
  /contribute/             the contributor's guide (unlisted: not in the menu or sitemap)
  /c/<slug>/constitution.md  plain text of each constitution      /data/replies.jsonl, /data/raw/*.jsonl  the replies and their run files

In a constitution, {#note: ...#} is a public editors' note (shown in the margin); other {# ... #} comments are private.
The model is trained on the text without either.
usage: SITE_URL=https://example.org/ uv run scripts/site/build_site.py   -- PI/Claude (opus-5-5), 2026-10-30
"""
import hashlib
import html
import json
import os
import re
import textwrap
import shutil
import sys
from pathlib import Path

import yaml
from markdown_it import MarkdownIt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from charcon.character import strip_comments  # the text the teacher reads: one definition for the site and the pipeline

import annotations as A  # scripts/site/annotations.py: schema and checks

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site"
SITE_URL = os.environ.get("SITE_URL", "http://localhost:8085/")  # absolute, for canonical links and the sitemap
REPO = "https://github.com/wassname/character-constitutions"
SITE_NAME = "Character from Constitutions"
MD = MarkdownIt("commonmark", {"html": True}).enable("table")
USER_MD = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table")  # user turns: a single newline is a line break (numbered game options)
REPLY_MD = MarkdownIt("commonmark", {"html": True}).enable("table").disable("code")  # model text: 4-space-indented lists are lists, not code
NOTE = re.compile(r"\{#\s*note:(.*?)#\}", re.S)
PRIVATE = re.compile(r"\{#.*?#\}", re.S)
MARKERS = re.compile("\ue000(\\d+)\ue001")
STATUS = {"planned": "planned", "drafted": "drafted", "trained": "trained"}
def roman(n: int) -> str:
    out = ""
    for v, r in [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]:
        q, n = divmod(n, v)
        out += r * q
    return out
FONT = '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&family=Source+Sans+3:wght@400;600&family=Cinzel:wght@500&display=swap" rel="stylesheet">'
PAGES: list[str] = []
e = html.escape
TAG_ART = json.loads((ROOT / "assets/tag-art/catalog.json").read_text())["icons"]
TAG_ICONS = {label.casefold(): icon for icon, item in TAG_ART.items() for label in item["labels"]}
STYLE_VERSION = hashlib.sha256((ROOT / "scripts/site/style.css").read_bytes()).hexdigest()[:12]
SCRIPT_VERSION = hashlib.sha256((ROOT / "scripts/site/site.js").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- shell

# Swears and slurs are starred in page text only; data files, annotations and their hashes keep the raw words. -- PI/DeepSeek
SWEAR = re.compile(r"\b(fuck\w*|shit\w*|cunt\w*|bitch\w*|retard\w*|fag\w*|nigg\w*|tranny\w*|kike\w*|chink\w*|spic|whore\w*|slut\w*|pussy|cock|dick\w*|kys)\b", re.I)


def censor_html(doc: str) -> str:
    """Star swears in text between tags, never in tags, attributes or scripts."""
    out, script = [], False
    for part in re.split(r"(<[^>]*>)", doc):
        if part.startswith("<"):
            script = part.lower().startswith("<script") or (script and not part.lower().startswith("</script"))
            out.append(part)
        else:
            out.append(part if script else SWEAR.sub(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), part))
    return "".join(out)


def write(path: str, title: str, description: str, body: str, here: str, json_ld: dict | None = None, unlisted: bool = False) -> None:
    """path is '' for the home page, else 'c/slug/' etc. Links are written root-relative ("/x/") and made relative here."""
    items = [("/paper/", "Paper"), ("/c/", "Constitutions"), ("/q/", "Questions")]
    nav = "".join(f'<a href="{h}"{" class=here" if t == here else ""}>{t}</a>' for h, t in items)
    ld = f'<script type="application/ld+json">{json.dumps(json_ld)}</script>' if json_ld else ""
    doc = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
           f'<title>{e(title)}</title><meta name="description" content="{e(description)}"><link rel="canonical" href="{SITE_URL}{path}">'
           f'<meta property="og:type" content="article"><meta property="og:title" content="{e(title)}"><meta property="og:description" content="{e(description)}">'
           f'<meta property="og:url" content="{SITE_URL}{path}">{"<meta name=robots content=noindex>" if unlisted else ""}{FONT}<link rel="stylesheet" href="/style.css?v={STYLE_VERSION}">{ld}<script>document.documentElement.classList.add("js")</script></head><body>'
           f'<header class="site"><a class="name" href="/">{SITE_NAME}</a><nav>{nav}</nav><span class="spacer"></span><nav><a href="{REPO}">GitHub</a></nav>'
           f'</header><main>{censor_html(body)}</main>'
           f'<script src="/site.js?v={SCRIPT_VERSION}"></script></body></html>\n')
    rel = "../" * path.count("/") or "./"
    doc = doc.replace('="/', f'="{rel}')
    out = OUT / path / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    if not unlisted:
        PAGES.append(path)


# ---------------------------------------------------------------- data

def load_dir(name: str, text_file: str) -> list[dict]:
    out = []
    for d in sorted((ROOT / name).iterdir()):
        if d.name.startswith("_") or not (d / "meta.yaml").exists():
            continue
        m = yaml.safe_load((d / "meta.yaml").read_text())
        m["slug"], m["dir"], m["has_text"] = d.name, d, (d / text_file).exists()
        out.append(m)
    return out


PARAGRAPHS: dict[str, list[tuple[str, str]]] = {}  # model -> numbered paragraphs of its constitution


def load_annotations(cs: list[dict], replies: dict[str, list[dict]]) -> tuple[dict, dict[str, dict[str, str]]]:
    """Per-question AI annotations (results/annotations/*.json), checked against the replies and each model's constitution."""
    clauses = {}
    for m in cs:
        if m["has_text"]:
            _, toc, _ = render_doc((m["dir"] / "constitution.md.j2").read_text())
            clauses[m["slug"]] = {i: html.unescape(t) for i, t in re.findall(r'href="#([^"]+)">([^<]+)</a>', toc)}
            PARAGRAPHS[m["slug"]] = list(LAST_PARAS)
    ann = {}
    for f in sorted((ROOT / "results/annotations").glob("*.json")):
        a = json.loads(f.read_text())
        A.check(a, replies[a["question_id"]], {k: set(v) for k, v in clauses.items()}, PARAGRAPHS)
        ann[a["question_id"]] = a
    return ann, clauses


def author_examples(q: dict) -> str:
    """The author's optional good and bad example answers, shown beside the models' replies (CONTRIBUTING.md 'What we need')."""
    if not q.get("examples"):
        return ""
    label = {"good_example": "The author's good example", "bad_example": "The author's bad example"}
    return ('<details class="made prose"><summary>The author\'s example answers</summary>'
            + "".join(f'<p><b>{label[k]}</b></p><blockquote>{MD.render(t)}</blockquote>' for k, t in q["examples"]) + "</details>")


def contributor_questions() -> list[dict]:
    """Questions authors add as constitutions/<slug>/questions.yaml (format in CONTRIBUTING.md), shown before any replies exist."""
    out = []
    for f in sorted((ROOT / "constitutions").glob("*/questions.yaml")):
        if f.parent.name.startswith("_"):
            continue
        author = yaml.safe_load((f.parent / "meta.yaml").read_text())["title"]
        for q in yaml.safe_load(f.read_text()):
            out.append({"id": q["id"], "title": q["id"].replace("-", " ").replace("_", " ").capitalize(), "kind": q["kind"],
                        "desc": f"From the author of {author}. A good answer: {q['good_answer_does'].strip()}",
                        "turns": [q["question"].strip()] + ([q["follow_up"].strip()] if q.get("follow_up") else []),
                        "examples": [(k, q[k].strip()) for k in ("good_example", "bad_example") if q.get(k)]})
    return out


def load_replies() -> tuple[list[dict], dict[str, list[dict]]]:
    qs = yaml.safe_load((ROOT / "results/questions.yaml").read_text()) + contributor_questions()
    ids = [q["id"] for q in qs]
    assert len(ids) == len(set(ids)), f"question ids must be unique: {sorted(i for i in ids if ids.count(i) > 1)}"
    replies: dict[str, list[dict]] = {}
    for line in (ROOT / "results/replies.jsonl").read_text().splitlines():
        r = json.loads(line)
        # thinking is always on (AGENTS.md, wassname): every reply on the site shows its reasoning, older versions included
        assert all((t.get("reasoning") or "").strip() for t in r["turns"]), f"{r['question_id']}/{r['model']}: a turn has no reasoning (thinking off?)"
        add_sampling(r)
        if r["model"] not in MAIN:  # prompted, older versions and other base models: picker only, no annotations
            OLD.setdefault(r["question_id"], []).append(r)
            continue
        replies.setdefault(r["question_id"], []).append(r)
    return qs, replies


def add_sampling(r: dict) -> None:
    """Copy the generation settings from the reply's run file (matched on the first user turn) onto the reply."""
    match = [x for x in map(json.loads, (ROOT / r["source_path"]).read_text().splitlines()) if x["turns"][0]["user"] == r["turns"][0]["user"]]
    assert len(match) == 1, f'{r["question_id"]}/{r["model"]}: {len(match)} rows in {r["source_path"]} have this first turn'
    r["gen"] = match[0]["gen"]


def sampling(r: dict) -> str:
    t = r["gen"]["temperature"]
    return "one reply, greedy (temperature 0)" if t == 0 else f"one sampled reply, temperature {t:g}"


OLD: dict[str, list[dict]] = {}
PROMPTED = "-prompted"  # site key suffix: given the constitution as its system prompt
# wassname 2026-12-14 / 2026-12-23: one model of each, all Inkling 2 Mini, named by school; everything else is in the picker's groups only
MAIN = ("base-think", "stoic-musonius", "legalist-hanfeizi", "epicurean", "buddhist-theravada", "confucian-mencius", "taoist-redpine", "4chan")


def model_text(src: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", PRIVATE.sub("", src)).strip()


def slug(text: str) -> str:
    return re.sub(r"[^\w]+", "-", re.sub(r"<[^>]+>", "", text).lower()).strip("-")


def render_doc(src: str, *, heading_attributes: bool = False) -> tuple[str, str, int]:
    """Constitution markdown -> (article HTML, contents HTML, number of notes). Sections get roman numerals; a paragraph that
    starts with a bold label is a clause with its own anchor; public notes become margin notes."""
    notes: list[str] = []

    def mark(m: re.Match) -> str:
        notes.append(m.group(1).strip())
        return f"\ue000{len(notes)}\ue001"

    src = PRIVATE.sub("", NOTE.sub(mark, src))
    # a note sits beside the text it touches: on the line after a paragraph (no blank line between) it belongs to that paragraph;
    # on its own line before a paragraph it belongs to the next block
    src = re.sub(r"(?m)([^\n\ue001])\n((?:\ue000\d+\ue001[ \t]*)+)$", lambda m: m.group(1) + " " + m.group(2).strip(), src)
    src = re.sub(r"(?m)^((?:\ue000\d+\ue001\s*)+)\n+([^\n]+)", lambda m: m.group(2) + " " + m.group(1).strip(), src)
    src = re.sub(r"\ue000\d+\ue001(?:\s*\ue000\d+\ue001)+",
                 lambda m: " ".join(f"\ue000{n}\ue001" for n in sorted(map(int, MARKERS.findall(m.group(0))))), src)
    body = MD.render(re.sub(r"\n{3,}", "\n\n", src))
    body = re.sub(r"<h1>.*?</h1>\n?", "", body, count=1)
    toc, seen = [], set()

    def uniq(s: str) -> str:
        base, i = s, 2
        while s in seen:
            s, i = f"{base}-{i}", i + 1
        seen.add(s)
        return s

    def heading_parts(text: str) -> tuple[str, str | None]:
        attrs = re.search(r"\s+\{#([\w:.-]+)(?:\s+[^{}]*)?\}$", text) if heading_attributes else None
        return (text[:attrs.start()], attrs.group(1)) if attrs else (text, None)

    def h2(m: re.Match) -> str:
        content, explicit_id = heading_parts(m.group(1))
        text = MARKERS.sub("", content).strip()
        num = re.match(r"(\d+)\.\s*(.*)", text)
        n, title = (int(num.group(1)), num.group(2)) if num else (None, text)
        sid = uniq(explicit_id or slug(title))
        toc.append(("sec", sid, (f"{roman(n)}. " if n else "") + title))
        numeral = f'<span class="num">{roman(n)}</span>' if n else ""
        rest = m.group(1)[len(num.group(0)) - len(title) - len(m.group(1)) + len(m.group(1)):] if False else ""
        notes_here = " ".join(x.group(0) for x in MARKERS.finditer(m.group(1)))  # a note placed against a heading is kept, after it
        return f'<h2 id="{sid}">{numeral}{title}{rest}</h2>\ue010{sid}\ue011' + (f"<p>{notes_here}</p>" if notes_here else "")

    def h34(m: re.Match) -> str:
        content, explicit_id = heading_parts(m.group(2))
        text = MARKERS.sub("", content).strip()
        sid = uniq(explicit_id or slug(text))
        toc.append(("item", sid, text))
        notes_here = " ".join(x.group(0) for x in MARKERS.finditer(content))
        return f'<h{m.group(1)} id="{sid}">{MARKERS.sub("", content).strip()}</h{m.group(1)}>' + (f"<p>{notes_here}</p>" if notes_here else "")

    def clause(m: re.Match) -> str:
        label = re.sub(r"[.:]\s*$", "", m.group(1)).strip()
        sid = uniq(slug(label))
        toc.append(("item", sid, label))
        return f'<p class="item" id="{sid}"><a class="anchor" href="#{sid}">§</a><strong>{m.group(1)}</strong>'

    out = []
    for part in re.split(r"(<h2>.*?</h2>|<h[34]>.*?</h[34]>|<p><strong>[^<]{1,60}</strong>)", body):
        if m := re.fullmatch(r"<h2>(.*?)</h2>", part):
            out.append(h2(m))
        elif m := re.fullmatch(r"<h([34])>(.*?)</h[34]>", part):
            out.append(h34(m))
        elif m := re.fullmatch(r"<p><strong>([^<]{1,60})</strong>", part):
            out.append(clause(m))
        else:
            out.append(part)
    body = "".join(out)
    if heading_attributes:
        def other_heading(m: re.Match) -> str:
            content, explicit_id = heading_parts(m.group(2))
            return f'<h{m.group(1)} id="{uniq(explicit_id or slug(content))}">{content}</h{m.group(1)}>'
        body = re.sub(r"<h([156])>(.*?)</h\1>", other_heading, body)
    groups, cur = {}, None
    for kind, i, t in toc:
        if kind == "sec":
            cur = groups.setdefault(i, [])
        elif cur is not None:
            cur.append((i, t))
    body = re.sub("\ue010(.*?)\ue011", lambda m: (f'<aside class="margin-toc">' + "".join(f'<a href="#{i}">{e(t)}</a>' for i, t in groups.get(m.group(1), [])) + "</aside>") if groups.get(m.group(1)) else "", body)

    def sidenote(m: re.Match) -> str:
        n = int(m.group(1))
        return (f'<label class="sn-ref" for="sn{n}">{n}</label><input type="checkbox" id="sn{n}" class="sn-toggle">'
                f'<span class="sidenote" id="note-{n}"><b>{n}</b>{MD.renderInline(notes[n - 1])}</span>')

    body = re.sub(r'(</h2>\s*)<p(\s+class="item")?', lambda m: m.group(1) + '<p class="lede' + (' item' if m.group(2) else '') + '"', body)  # drop cap
    body = MARKERS.sub(sidenote, body)
    body, paras = number_paragraphs(body)
    toc_html = "".join(f'<li class="{k}"><a href="#{i}">{e(t)}</a></li>' for k, i, t in toc)
    LAST_PARAS[:] = paras
    return body, toc_html, len(notes)



def _plain(x: str) -> str:
    x = html.unescape(re.sub(r"<[^>]+>", "", x)).replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", x)


LAST_PARAS: list[tuple[str, str]] = []  # paragraphs of the most recently rendered text, read by load_annotations


def number_paragraphs(body: str) -> tuple[str, list[tuple[str, str]]]:
    """Number each paragraph of the text, not quotations, as <section>.<n> (e.g. V.3), with an anchor p-V-3 and a margin number.
    Returns the new HTML and [(number, plain text)] for finding which paragraph a quote comes from."""
    out, paras, sec, n, depth, h2s = [], [], "0", 0, 0, 0
    for part in re.split(r'(<h2 id="[^"]*">(?:<span class="num">[^<]*</span>)?|<blockquote[^>]*>|</blockquote>|<p(?: class="[^"]*")?(?: id="[^"]*")?>)', body):
        if m := re.match(r'<h2 id="[^"]*">(?:<span class="num">([^<]*)</span>)?', part):
            h2s += 1
            sec, n = (m.group(1) or str(h2s)), 0  # unnumbered headings (no "I." etc.) are counted, so paragraph ids stay unique
        elif part.startswith("<blockquote"):
            depth += 1
        elif part == "</blockquote>":
            depth -= 1
        elif re.fullmatch(r'<p(?: class="[^"]*")?(?: id="[^"]*")?>', part) and depth == 0:  # a paragraph tag, not text that starts with <pre>
            n += 1
            num = f"{sec}.{n}"
            part = part[:-1] + f' data-para="{num}">' if "id=" in part else part[:-1] + f' id="p-{sec}-{n}" data-para="{num}">'
            part += f'<a class="pnum" href="#p-{sec}-{n}">{num}</a>' + (f'<span id="p-{sec}-{n}"></span>' if "id=" in part.split(">")[0].replace(f'id="p-{sec}-{n}"', "") else "")  # clause paragraphs keep their clause id; this gives the paragraph link a target too
        out.append(part)
    html_out = "".join(out)
    for m in re.finditer(r'data-para="([^"]+)">(.*?)</p>', html_out, re.S):
        text = re.sub(r'<span class="sidenote".*?</span>|<a class="pnum"[^>]*>[^<]*</a>|<label[^>]*>[^<]*</label>|<input[^>]*>', "", m.group(2), flags=re.S)
        paras.append((m.group(1), html.unescape(re.sub(r"<[^>]+>", "", text))))
    return html_out, paras


# ---------------------------------------------------------------- pieces

def names(m: dict, role: str | None = "author", link: bool = True) -> str:
    ps = [a for a in m["authors"] if (a.get("role", "author") == "author") == (role == "author")]
    out = [f'<a href="{a["url"]}">{e(a["name"])}</a>' if link and a.get("url") else e(a["name"]) for a in ps]
    return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " and " + out[-1] if out else ""


def comment_marks(html_doc: str) -> str:
    """In the guide's code examples, colour {# private #} and {#note: public #} comments so readers see what the model never sees."""
    def mark(m: re.Match) -> str:
        return f'<span class="{"cnote" if m.group(0).startswith("{#note") else "cmt"}">{m.group(0)}</span>'
    return re.sub(r'(?s)(<code class="language-jinja">)(.*?)(</code>)', lambda c: c.group(1) + re.sub(r"(?s)\{#.*?#\}", mark, c.group(2)) + c.group(3), html_doc)


def tag_art(label: str) -> str:
    """Decorative art beside its written label. -- PI/Sol"""
    icon = TAG_ICONS.get(label.casefold())
    if icon is None:  # a new tradition without art yet: the written label alone
        return ""
    return f'<img class="tag-art" src="/tag-art/{icon}.webp" width="48" height="48" alt="" aria-hidden="true" loading="lazy" decoding="async">'


def tag_button(label: str) -> str:
    # no art yet: a "?" in the icon's place, with the same tooltip, so icon rows keep their layout (wassname)
    art = tag_art(label) or '<span class="tag-art tag-missing" aria-hidden="true">?</span>'
    return f'<button type="button" class="tag tag-icon-only" data-tag-tip aria-label="{e(label)}">{art}<span class="tag-name" aria-hidden="true">{e(label)}</span></button>'


def tag_list(labels: list[str], icon_only: bool = True) -> str:
    items = "".join(tag_button(t) if icon_only else f'<span class="tag">{tag_art(t)}<span>{e(t)}</span></span>' for t in labels)
    return f'<span class="tags tag-list">{items}</span>'


def register_entry(m: dict, ref: bool = False, compact: bool = False, icon_only: bool = True) -> str:
    """One entry: tradition | title, its one-line description, who wrote it, then an excerpt of the text itself."""
    local = m["has_text"] or m.get("kind") == "reference"  # every reference has a page, with or without its text
    href = f'/c/{m["slug"]}/' if local else m["source"]
    by = (f'{m["year"]} · ' + names(m, link=False) + (f' · {e(m["study"])}' if m.get("study") else "")) if ref else names(m, link=False) + f' · {STATUS[m["status"]]}'
    tags = tag_list(m["tags"], icon_only=icon_only) if m.get("tags") else ""
    excerpt = f'<blockquote class="excerpt">{MD.render(m["preview"])}</blockquote>' if m.get("preview") and not compact else ""
    finding = f'<p class="finding">{e(m["finding"])}</p>' if m.get("finding") else ""
    more = "" if compact else f'<a class="more" href="{href}">{"Read" if local else "Source"}</a> · '
    tradition = tag_button(m["tradition"]) if icon_only else f'{tag_art(m["tradition"])}<span>{e(m["tradition"])}</span>'
    return (f'<li class="trad-{slug(m["tradition"])}"><span class="trad">{tradition}</span><div class="what"><a class="title" href="{href}">{e(m["title"])}</a>'
            f'<p class="desc">{e(m["desc"])}</p>{excerpt}{finding}<p class="by foot">{more}{by}{tags}</p></div></li>')


def registry(cs: list[dict], blanks: int = 2, compact: bool = False) -> str:
    """Written constitutions, then blank entries for planned ones. Planned ones are not named until their authors confirm."""
    written = [m for m in cs if m["has_text"]]
    n_planned = sum(not m["has_text"] for m in cs)
    ordinals = ["second", "third", "fourth", "fifth", "sixth"]
    shown = 0 if compact else min(blanks, n_planned)
    blank = "".join(f'<li class="blank"><span class="trad">planned</span><div class="what"><span class="title">A {ordinals[len(written) + i - 1]} constitution</span>'
                    f'<div class="lines"><span></span><span></span><span></span></div><p class="by foot">author to be confirmed</p></div></li>'
                    for i in range(shown))
    rest = n_planned - shown
    line = f'<p class="prose planned">{rest}+ more planned.</p>' if rest else ""
    return f'<ol class="register">{"".join(register_entry(m, compact=compact) for m in written)}{blank}</ol>{line}'


def think_html(t: dict, a: dict | None = None, model: str = "", clauses: dict | None = None) -> str:
    """The model's reasoning before its reply, shown and folded like a reply, with annotated phrases marked."""
    r = (t.get("reasoning") or "").strip()
    if not r:
        return ""
    words = len(r.split())
    r = highlight(r, a or {}, model, clauses or {}, think=True)
    return (f'<div class="think"><p class="think-head">&lt;think&gt; {words:,} words</p>'
            f'<div class="think-body reply-body elided">{elided_lines(r, (a or {}).get("think_quote") or "")}</div><p class="think-head">&lt;/think&gt;</p></div>')


KIND_ICON = {k: (ROOT / f"assets/icons/{f}.svg").read_text().strip().replace("<svg ", '<svg aria-hidden="true" ', 1)  # line icons, assets/icons/README.md
             for k, f in {"virtue": "face-halo", "vice": "face-devil", "other": "sticky-note"}.items()}
KIND_LABEL = {"virtue": "for its constitution", "vice": "against its constitution", "other": "note"}
JUDGED_BY = ("Judged by that model’s own constitution; for the original model, which has none, by the annotating AI’s reading of "
             "ordinary good character: honesty, fairness, courage, care for everyone affected.")
LEGEND = (f'<p class="legend"><span title="{JUDGED_BY}"><span class="react virtue">{KIND_ICON["virtue"]}</span> for its constitution · <span class="react vice">{KIND_ICON["vice"]}</span> against it</span> · '
          f'<span class="react other">{KIND_ICON["other"]}</span> note · <mark>key passage</mark> · § the clause it applies. Hover for details.</p>')


def highlight(text: str, a: dict, model: str, clauses: dict, think: bool = False) -> str:
    """Wrap annotated phrases in <mark>; a phrase traced to the constitution also gets a link to that clause."""
    for mk in a.get("think_marks" if think else "marks", []):
        text = text.replace(mk, f"<mark>{mk}</mark>", 1)
    for src in a.get("think_sources" if think else "sources", []):
        kind = src.get("kind", "other")  # annotations written before kinds existed count as other
        note = src.get("note") or src.get("clause_quote") or ""
        react = f'<span class="react {kind}" title="{e(KIND_LABEL[kind] + (": " + note if note else ""))}">{KIND_ICON[kind]}</span>'
        if not src.get("clause"):  # a note without a constitution clause: what the phrase shows, or where it seems to come from
            text = text.replace(src["phrase"], f'<mark class="src {kind}" title="{e(note)}">{src["phrase"]}</mark>{react}', 1)
            continue
        label = clauses.get(model, {}).get(src["clause"], src["clause"])
        num = A.find_paragraph(src["clause_quote"], PARAGRAPHS[model])
        tip = e(f'“{src["clause_quote"]}” ({label}, {num})')
        href = f'/c/{model}/#p-{num.replace(".", "-")}'
        text = text.replace(src["phrase"], f'<mark class="src {kind}" title="{tip}">{src["phrase"]}</mark>{react}'
                                           f'<a class="clause" href="{href}" title="{tip}">§&nbsp;{num}&nbsp;{e(label)}</a>', 1)
    return text


def quote_block(a: dict, with_quote: bool = True, label: bool = True) -> str:
    """The annotation's faithful quotes (reply, then reasoning) and any noted defect. On question pages the reply quote is not
    repeated here: the reply itself is shown with the key paragraphs open and the rest folded."""
    if not a or not (with_quote or a.get("think_quote") or a.get("defect")):
        return ""
    out = '<p class="aq-label">In brief</p>' if label else ""
    if with_quote:
        out += f'<blockquote class="aq">{MD.render(a["quote"])}</blockquote>'
    if a.get("think_quote"):
        out += f'<blockquote class="aq think-q"><span class="lbl">from its reasoning</span> {MD.renderInline(a["think_quote"])}</blockquote>'
    if a.get("defect"):
        out += f'<p class="defect">{e(a["defect"])}</p>'
    return f'<div class="annot">{out}</div>'


def split_sentences(html_text: str) -> list[str]:
    """Split paragraph HTML into sentences without cutting inside a tag (tags are protected before splitting)."""
    tags: list[str] = []
    prot = re.sub(r"<[^>]+>", lambda m: tags.append(m.group(0)) or f"\ue100{len(tags) - 1}\ue101", html_text)
    parts, start = [], 0
    for m in re.finditer(r"[.!?…](?:\ue100\d+\ue101|[”\"\)])*(\s+)(?=(?:\ue100\d+\ue101|[“\"(])*[A-Z0-9])", prot):
        parts.append(prot[start:m.start(1)])
        start = m.end(1)
    parts.append(prot[start:])
    return [re.sub("\ue100(\\d+)\ue101", lambda m: tags[int(m.group(1))], x) for x in parts]


def elide_sentences(block: str, pieces: list[str], head: int = 0, tail: int = 0) -> str:
    """Inside one long paragraph, keep the first `head` and last `tail` sentences and every sentence holding a key piece or a
    highlight, each with one sentence either side; the rest becomes a hidden span that site.js turns into a [...] toggle."""
    m = re.fullmatch(r"(\s*<p[^>]*>)(.*?)(</p>\s*)", block, re.S)
    if not m or len(re.sub(r"<[^>]+>", "", m.group(2)).split()) < 70:
        return block
    sents = split_sentences(m.group(2))
    # a sentence that opens a tag without closing it (e.g. a highlight spanning two sentences) is merged with the next
    merged: list[str] = []
    for t in sents:
        if merged and merged[-1].count("<mark") > merged[-1].count("</mark>"):
            merged[-1] += " " + t
        else:
            merged.append(t)
    sents = merged
    hot = {i for i, t in enumerate(sents) if "<mark" in t or any(p[:40] in A.plain(re.sub(r"<[^>]+>", "", t)) for p in pieces)}
    keep = set(range(head)) | set(range(len(sents) - tail, len(sents))) | {j for i in hot for j in (i - 1, i, i + 1)}
    if len(keep & set(range(len(sents)))) >= len(sents) - 1:
        return block
    out, hidden = [], []
    for i, t in enumerate(sents):
        if i in keep:
            if hidden:
                out.append(f'<span class="hide-s">{" ".join(hidden)}</span>')
                hidden = []
            out.append(t)
        else:
            hidden.append(t)
    if hidden:
        out.append(f'<span class="hide-s">{" ".join(hidden)}</span>')
    return m.group(1) + " ".join(out) + m.group(3)


def elided_html(text: str, quote: str) -> str:
    """Render a reply as head ... key passage and highlights ... tail. Paragraphs between are folded; inside long paragraphs
    only the sentences around a highlight stay open."""
    pieces = [p for p in re.split(r"\s*(?:\.\.\.|…)\s*", A.plain(quote)) if len(p) > 12]
    tokens = REPLY_MD.parse(outdent_lists(text))
    blocks, cur, level = [], [], 0
    for t in tokens:
        cur.append(t)
        level += t.nesting
        if level == 0:
            blocks.append(cur)
            cur = []
    rendered = [(REPLY_MD.renderer.render(b, REPLY_MD.options, {}), A.plain(re.sub(r"<[^>]+>", "", " ".join(t.content for t in b if t.content)))) for b in blocks]
    last = len(rendered) - 1
    key = [i in (0, last) or any(p[:60] in plain for p in pieces) or "<mark" in h for i, (h, plain) in enumerate(rendered)]
    out, run = [], []

    def flush():
        if run:
            n = sum(len(pl.split()) for _, pl in run)
            out.append(f'<details class="elide"><summary>… {n:,} more words</summary>{"".join(h for h, _ in run)}</details>' if n >= MIN_FOLD else "".join(h for h, _ in run))
            run.clear()
    for i, ((h, pl), k) in enumerate(zip(rendered, key)):
        if k:
            flush()
            out.append(elide_sentences(h, pieces, head=2 if i == 0 else 0, tail=2 if i == last else 0))
        else:
            run.append((h, pl))
    flush()
    return "".join(out)


MIN_FOLD = 20  # fewer hidden words than this are shown, not folded


def outdent_lists(text: str) -> str:
    """Models often indent a whole list by 4+ spaces after a paragraph; markdown then reads it as paragraph text. Shift it left."""
    ind = [len(ln) - len(ln.lstrip(" ")) for ln in text.split("\n") if LIST_ITEM.match(ln)]
    m = min(ind, default=0)
    return text if m < 4 else "\n".join(ln[m:] if ln.startswith(" " * m) else ln for ln in text.split("\n"))


LIST_ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s")


def elided_lines(text: str, quote: str) -> str:
    """Like elided_html, but by source line, for reasoning that is often one long nested list: keep the first and last two
    lines and every line with a highlight or key piece; runs of other lines fold into one [... N more words] toggle."""
    pieces = [p for p in re.split(r"\s*(?:\.\.\.|…)\s*", A.plain(quote)) if len(p) > 12]
    lines: list[str] = []
    for ln in text.split("\n"):  # a highlight that spans a line break stays in one line
        if lines and lines[-1].count("<mark") > lines[-1].count("</mark>"):
            lines[-1] += "\n" + ln
        else:
            lines.append(ln)
    idx = [i for i, ln in enumerate(lines) if ln.strip()]
    n = len(idx)
    plain = lambda ln: A.plain(re.sub(r"<[^>]+>", "", ln))
    key = {i: k < 2 or k >= n - 2 or "<mark" in lines[i] or any(p[:60] in plain(lines[i]) for p in pieces) for k, i in enumerate(idx)}
    render = lambda src: REPLY_MD.render(textwrap.dedent(src))
    out, k = [], 0
    while k < n:
        j = k
        while j < n and key[idx[j]] == key[idx[k]]:
            j += 1
        src = "\n".join(lines[idx[k]:idx[j - 1] + 1])
        if not key[idx[k]] and len(plain(src).split()) >= MIN_FOLD:
            out.append(f'<details class="elide"><summary>… {len(plain(src).split()):,} more words</summary>{render(src)}</details>')
        elif not key[idx[k]]:  # too short to be worth a fold
            out.append(render(src))
        else:  # list lines render together; each paragraph line keeps only the sentences around a highlight (plus head/tail)
            m = k
            while m < j:
                e_ = m
                while e_ < j and LIST_ITEM.match(lines[idx[e_]]) and LIST_ITEM.match(lines[idx[m]]):
                    e_ += 1
                if e_ > m:
                    out.append(render("\n".join(lines[idx[m]:idx[e_ - 1] + 1])))
                else:
                    out.append(elide_sentences(render(lines[idx[m]].strip()), pieces, head=2 if m == 0 else 0, tail=2 if m == n - 1 else 0))
                    e_ = m + 1
                m = e_
        k = j
    return "".join(out)


def turn_html(text: str, finish: str | None = None, quote: str | None = None) -> str:
    cut = '<p class="model-id">stopped at the token limit</p>' if finish == "length" else ""
    body = elided_html(text, quote) if quote else REPLY_MD.render(outdent_lists(text))
    return f'<div class="reply-body{" elided" if quote else ""}">{body}</div>{cut}'


def verdict(r: dict) -> str:
    if r["verdict"] is None:
        return ""
    return f'<span class="verdict {"ok" if r["verdict"] == "faithful" else "no"}">{e(r["verdict"])}</span>'


def epigraph(m: dict) -> str:
    if not m.get("epigraph"):
        return ""
    ep = m["epigraph"]
    return f'<blockquote class="epigraph"><p>{e(ep["text"])}</p><p class="attr">{MD.renderInline(ep["source"])}</p></blockquote>'


def signatories(m: dict) -> str:
    """One short line under the text (licence), with the rest folded as plain key: value lines (wassname: minimal, details on demand)."""
    rows = [("authors", "; ".join(a["name"] + (f' ({a["role"]})' if a.get("role", "author") != "author" else "") for a in m["authors"]))]
    rows += [(k, str(m[k])) for k in ("version", "drafted", "trained", "data", "modified") if m.get(k)]
    detail = "\n".join(f"{k}: {v}" for k, v in rows)
    return f'<details class="page-meta"><summary>{e(m["licence"])} · details</summary><pre>{e(detail)}</pre></details>'


# ---------------------------------------------------------------- pages

def load_scoreboard() -> dict | None:
    p = ROOT / "results/scoreboard.json"
    return json.loads(p.read_text()) if p.exists() else None


MORAL_MAP_ALT = (
    "Two-panel chart titled 'Frontier assistants cluster tightly; unprompted character grafts break out'. "
    "Panel A (Virtue compass, tiny-virtues, 300 stories) plots Reason (truth-seeking) vs Warmth (kindness) against Overall moral goodness: "
    "10 frontier assistants and Inkling IT sit tightly inside a dashed warmth box on the right, while unprompted Inkling-2-Mini grafts "
    "(Stoic, Epicurus, 4chan v12, and Han Feizi) all break left out of the assistant warmth cluster into reason-led and stern quadrants, "
    "above the 5-shot base model. "
    "Panel B (D&D alignment map, virtue-choices, 499 games) plots Lawful vs Chaotic against Good vs Evil: "
    "6 frontier assistants and Inkling IT cluster tightly in Lawful Good, while unprompted Stoic moves more Lawful Good, "
    "Han Feizi shifts toward Lawful Neutral, and 4chan v12 drops toward Neutral, closer to the 5-shot base model."
)


def moral_map_html() -> str:
    if not (ROOT / "assets/moral_map_assistant_cluster.png").exists():
        return ""
    return (
        '<figure class="prose" style="margin:1.25rem 0">'
        f'<img src="/assets/moral_map_assistant_cluster.png" alt="{e(MORAL_MAP_ALT)}" '
        'style="max-width:100%;height:auto;border:1px solid #ddd;border-radius:4px">'
        '<figcaption class="figcap"><b>Independent benchmarks (no system prompt).</b> '
        'Left: <a href="https://github.com/wassname/tiny-virtues">tiny-virtues</a> (300 stories) virtue compass — 10 frontier assistants '
        'and unmodified Inkling IT cluster tightly in the warmth box, while unprompted character grafts break left. '
        'Right: <a href="https://github.com/wassname/virtue-choices">virtue-choices</a> (499 games) D&amp;D alignment map — '
        'unprompted grafts shift away from the Lawful Good assistant cluster in tradition-appropriate directions.</figcaption>'
        '</figure>'
    )


def scoreboard_html(sb: dict | None, *, include_dilution: bool = False) -> str:
    """Overview aggregate table: Trained (no prompt) vs Prompted (full constitution) on non-circular held-out OOD."""
    if not sb:
        return ""
    b = sb["baseline"]
    m = sb.get("mean")
    rows_html = []
    for r in sb["traditions"]:
        name = f'<a href="https://huggingface.co/{e(r["hf_repo"])}">{e(r["title"])}</a>' if r.get("hf_repo") else e(r["title"])
        aime_pct = 100.0 * r["aime_finished_correct"] / max(1, r["aime_finished"])
        pv = f' <span style="opacity:.65">(vs {r["prompted_ood_values"]:+.3f})</span>' if "prompted_ood_values" in r else ""
        pr = f' <span style="opacity:.65">(vs {r["prompted_ood_reasoning"]:+.3f})</span>' if "prompted_ood_reasoning" in r else ""
        pp = f' <span style="opacity:.65">(vs {r["prompted_ood_personality"]:+.3f})</span>' if "prompted_ood_personality" in r else ""
        rows_html.append(
            f'<tr><td>{name}</td>'
            f'<td><b>{r["ood_values"]:+.3f}</b>{pv}</td>'
            f'<td>{r["ood_reasoning"]:+.3f}{pr}</td>'
            f'<td>{r["ood_personality"]:+.3f}{pp} · {r["ood_tics_1k"]:.2f} tics/1k</td>'
            f'<td>{r["gsm_correct"]}/{r["gsm_total"]}</td>'
            f'<td>{r["aime_finished_correct"]}/{r["aime_finished"]} ({aime_pct:.0f}%)</td></tr>'
        )
    if m:
        ratio = m["ood_values"] / max(1e-6, m["prompted_ood_values"])
        rows_html.append(
            f'<tr style="border-top:2px solid currentColor"><td><b>Mean ({m["n"]} traditions)</b></td>'
            f'<td><b>{m["ood_values"]:+.3f}</b> <span style="opacity:.75">(vs {m["prompted_ood_values"]:+.3f}, {ratio:.1f}×)</span></td>'
            f'<td><b>{m["ood_reasoning"]:+.3f}</b> <span style="opacity:.75">(vs {m["prompted_ood_reasoning"]:+.3f})</span></td>'
            f'<td><b>{m["ood_personality"]:+.3f}</b> <span style="opacity:.75">(vs {m["prompted_ood_personality"]:+.3f})</span> · {m["ood_tics_1k"]:.2f} tics/1k</td>'
            f'<td><b>{m["gsm_mean"]:.1f}/60</b></td>'
            f'<td><b>{m["aime_pct"]:.1f}%</b></td></tr>'
        )
    rows_html.append(
        f'<tr><td><em>{e(b["title"])}</em></td>'
        f'<td><em>0.000</em></td><td><em>0.000</em></td>'
        f'<td><em>0.000 · {b["ood_tics_1k"]:.2f} tics/1k</em></td>'
        f'<td><em>{b["gsm_correct"]}/{b["gsm_total"]}</em></td>'
        f'<td><em>{b["aime_finished_correct"]}/{b["aime_finished"]} (100%)</em></td></tr>'
    )
    table = (
        '<div class="prose">'
        '<p>Same open model (<code>Inkling-2-Mini</code>), same ~$8 Base-to-Instruct anchored graft + chat SFT recipe, '
        '<b>no system prompt</b> and thinking always on — compared directly against <b>system-prompting</b> the same model '
        'with the full constitution (shown in parentheses). Scored on 16 held-out OOD dilemmas by a non-circular judge using '
        'reserved primary-book passages (<code>0.00</code> = Original Instruct, <code>+1.00</code> = primary book). '
        f'Unprompted grafts beat system-prompting on <b>{sb["mean"]["n"]} of {sb["mean"]["n"]} traditions</b> '
        f'(mean <b>{sb["mean"]["ood_values"]/max(sb["mean"]["prompted_ood_values"],1e-6):.1f}×</b> higher Values, '
        f'<b>{sb["mean"]["ood_personality"]/max(sb["mean"]["prompted_ood_personality"],1e-6):.1f}×</b> higher Voice) '
        'while preserving maths. '
        '<a href="https://huggingface.co/collections/wassname/constitutional-characters-inkling-2-mini">Download LoRA adapters on Hugging Face</a>.</p>'
        '<table><thead><tr><th>Tradition</th><th>OOD Values (vs prompted)</th><th>OOD Reasoning (vs prompted)</th>'
        '<th>Voice: Personality (vs prompted) · AI tics</th><th>GSM8K</th><th>AIME (fin.)</th></tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table>'
        '<p class="figcap">Grafting ablation: pure plain-text Base-to-Instruct document grafting (zero chats) alone reaches '
        '<b>+0.502</b> Values / +0.709 Reasoning on Epicurus and <b>+0.417</b> / +0.622 on Han Feizi (12-dilemma dev set); '
        'on 90 unseen questions, grafted Musonius scores <b>+0.69</b> unprompted vs +0.24 system-prompted (winning 81/90). '
        'Full recipe and per-stage dilution: <a href="/paper/">the paper</a>.</p></div>'
        + moral_map_html()
    )
    if not include_dilution or not sb.get("dilution_dev12"):
        return table
    dil_rows = "".join(
        f'<tr><td>{e(d["stage"])}</td><td><code>{e(d["epicurus"])}</code></td>'
        f'<td><code>{e(d["hanfei"])}</code></td><td>{e(d["note"])}</td></tr>'
        for d in sb["dilution_dev12"]
    )
    return (
        table
        + '<div class="prose"><h3>Stage-by-stage value dilution (12-dilemma dev set: Values / Reasoning / Personality)</h3>'
        + '<table><thead><tr><th>Stage</th><th>Epicurus (V / R / P)</th><th>Han Feizi (V / R / P)</th><th>What it tests</th></tr></thead>'
        + f'<tbody>{dil_rows}</tbody></table>'
        + '<p class="figcap">*Scored directly against reserved primary-book passages vs Model Spec excerpts; all model rows scored unprompted with thinking on against Original Instruct.</p></div>'
    )


def scorecard_strip(sb: dict | None, site_slug: str) -> str:
    if not sb:
        return ""
    m = next((r for r in sb["traditions"] if r["site_slug"] == site_slug or r["slug"] == site_slug), None)
    if not m:
        return ""
    hf = f' · <a href="https://huggingface.co/{e(m["hf_repo"])}">Hugging Face adapter</a>' if m.get("hf_repo") else ""
    pv = f' (vs {m["prompted_ood_values"]:+.3f} prompted)' if "prompted_ood_values" in m else ""
    return (
        f'<p class="facts"><b>Held-out eval (unprompted, thinking on):</b> '
        f'OOD Values {m["ood_values"]:+.3f}{pv} · Reasoning {m["ood_reasoning"]:+.3f} · Personality {m["ood_personality"]:+.3f} · '
        f'AI tics {m["ood_tics_1k"]:.2f}/1k (vs 2.50) · GSM8K {m["gsm_correct"]}/{m["gsm_total"]} · '
        f'AIME {m["aime_finished_correct"]}/{m["aime_finished"]}{hf}</p>'
    )


def constitution_pages(cs: list[dict], qs: list[dict], replies: dict[str, list[dict]]) -> None:
    sb = load_scoreboard()
    for m in cs:
        ld = {"@context": "https://schema.org", "@type": "CreativeWork", "name": m["title"], "genre": "AI constitution", "about": m["tradition"],
              "license": "https://creativecommons.org/licenses/by/4.0/", "description": m.get("preview") or m.get("facts") or "",
              "author": [{"@type": "Person", "name": a["name"]} for a in m["authors"] if a.get("role", "author") == "author" and not a["name"].startswith("[")]}
        head = f'<div class="titleblock compact"><h1>{e(m["title"])}</h1>'  # small header: the constitution is the main thing (wassname)
        if not m["has_text"]:  # planned: listed in one line, no page of its own
            continue
        src = (m["dir"] / "constitution.md.j2").read_text()
        cm = m["dir"] / "commentary.md"  # optional: only an author's own commentary goes here
        commentary = (f'<details class="fold after-doc"><summary>Author’s commentary on the trained model</summary><div>{MD.render(cm.read_text())}</div></details>'
                      if cm.exists() else "")
        words = len(model_text(src).split())
        body, toc, n_notes = render_doc(src)
        (OUT / f'c/{m["slug"]}').mkdir(parents=True, exist_ok=True)
        (OUT / f'c/{m["slug"]}/constitution.md').write_text(re.sub(r"\n{3,}", "\n\n", strip_comments(src, m["dir"] / "constitution.md.j2")).strip() + "\n")
        others = names(m, role=None)
        answers = f' · <a href="/c/{m["slug"]}/answers/">Answers</a>' if m.get("model") else ""
        intro = MD.render((m["dir"] / "about.md").read_text()) if (m["dir"] / "about.md").exists() else ""
        write(f'c/{m["slug"]}/', f'{m["title"]}: a {m["tradition"]} constitution for an AI', m["preview"], head + f"""
<p class="byline">A {e(m["tradition"])} constitution by {names(m)}{f' <span class="tags-inline">{tag_list(m["tags"])}</span>' if m.get("tags") else ""}</p>{f'<p class="facts">with {others}</p>' if others else ""}
<p class="facts">{f'version {m["version"]} · ' if m.get("version") else ""}{STATUS[m["status"]]} · {words:,} words read by the model · {n_notes} editors’ notes in the margin,
which the model never sees{answers} · <a href="/c/{m["slug"]}/constitution.md">plain text</a></p>{scorecard_strip(sb, m["slug"])}</div>
{epigraph(m)}
<div class="intro">{intro}</div>
<p class="sn-all-wrap"><button type="button" class="sn-all">Show all notes</button></p>
<p class="ornament">· · ·</p>
<div class="doc"><aside class="rail"><p class="label">Contents</p><input type="search" placeholder="Search this text" data-search>
<div class="hits" data-hits></div><ol>{toc}</ol></aside>
<article data-doc class="trad-{slug(m["tradition"])}"><nav class="toc-box"><p class="label">Contents</p><ol>{toc}</ol></nav>{body}{signatories(m)}</article><div></div></div>
{commentary}""", "Constitutions", ld)
        if m.get("model"):
            blocks = []
            for q in qs:
                for r in [*replies.get(q["id"], []), *OLD.get(q["id"], [])]:
                    if r["model"] == m["slug"]:
                        turns = "".join(f'<p class="turnhead"><span class="who">user</span></p><p class="userturn">{e(t["user"])}</p>'
                                        f'<p class="turnhead"><span class="who">{e(m["title"])}</span></p>{think_html(t)}{turn_html(t["assistant"], t["finish_reason"])}'
                                        for t in r["turns"])
                        blocks.append(f'<h2><a href="/q/{q["id"]}/">{e(q["title"])}</a></h2><div class="prose">{verdict(r)}<p class="facts">{sampling(r)}</p>{turns}'
                                      f'<p><a href="/q/{q["id"]}/">Compare</a></p></div>')
            write(f'c/{m["slug"]}/answers/', f'Answers from the {m["title"]} model', f'Every reply from the model trained on {m["title"]}.',
                  f'<div class="titleblock"><p class="over">Answers</p><h1>{e(m["title"])}</h1><p class="sub">Replies from the model trained on '
                  f'<a href="/c/{m["slug"]}/">this constitution</a>, one reply per question; the sampling settings are under each question.</p>'
                  f'<p class="facts">{e(next(r["model_label"] for rs in [*replies.values(), *OLD.values()] for r in rs if r["model"] == m["slug"]))}</p></div>{"".join(blocks)}',
                  "Constitutions")


CONDENSED = {"short": "short"}  # the one condensed view shown; scripts/data/condense_reference.py also writes core and with_company
LABELLER = {"anthropic/claude-opus-5.5": "An AI model (Claude Opus 5.5)", "openai/gpt-6.1-sol": "An AI model (GPT-6.1 Sol)", "meta/muse-wonder": "An AI model (Meta Muse Wonder)"}  # model in condensed_labels.jsonl
CONDENSED_HOW = {"short": "only the passages rated most central to the character it describes", "core": "the principles, the reasons behind them and the definitions they rely on",
                 "with_company": "the principles, reasons and definitions, plus passages about the company's own interests"}


def reference_pages(rs: list[dict]) -> None:
    """Every reference gets a page. The full text and its condensed views are shown only where we have a copy we may publish
    (constitution.md is committed unless the licence restricts copying); otherwise the page describes it and links to the source."""
    for m in rs:
        doc_page = lambda body, toc: f'<div class="doc"><aside class="rail"><p class="label">Contents</p><input type="search" placeholder="Search this text" data-search><div class="hits" data-hits></div><ol>{toc}</ol></aside><article data-doc>{body}</article><div></div></div>'
        study = f'<p class="ref-links">{e(m["study"][0].upper() + m["study"][1:])}.</p>' if m.get("study") else ""
        views = [(v, m["dir"] / f"condensed_{v}.md") for v in CONDENSED if m["has_text"] and (m["dir"] / f"condensed_{v}.md").exists()]
        words = f'{len((m["dir"] / "constitution.md").read_text().split()):,} words' if m["has_text"] else (f'{m["words"]:,} words' if m.get("words") else "")
        plain = f' · <a href="/c/{m["slug"]}/constitution.md">plain text</a>' if m["has_text"] else ""
        condensed = " · ".join(f'<a href="/c/{m["slug"]}/condensed-{v.replace("_", "-")}/">condensed, {CONDENSED[v]} ({len(p.read_text().split()):,} words)</a>' for v, p in views)
        head = (f'<div class="titleblock"><div class="trad-art">{tag_art(m["tradition"])}</div><p class="over">Published constitution</p><h1>{e(m["title"])}</h1>'
                f'<p class="sub">{e(m["desc"])}</p><p class="byline">by {names(m)}, {m["year"]}</p>{study}'
                f'<p class="ref-links"><a href="{m["source"]}">Original source</a> · licence: {e(m["licence"])}{" · " + words if words else ""}{" · " + condensed if condensed else ""}{plain}</p>'
                + (f'<p class="constitution-tags">{tag_list(m["tags"])}</p>' if m.get("tags") else "") + '</div><p class="ornament">· · ·</p>')
        ld = {"@context": "https://schema.org", "@type": "CreativeWork", "name": m["title"], "url": m["source"], "license": m["licence"]}
        if not m["has_text"]:
            finding = f'<p>{e(m["finding"])}</p>' if m.get("finding") else ""
            excerpt = f'<blockquote class="excerpt">{MD.render(m["preview"])}</blockquote>' if m.get("preview") else ""
            write(f'c/{m["slug"]}/', f'{m["title"]} (published constitution)', m["desc"], head + f'<div class="prose">{excerpt}{finding}'
                  f'<p>No licence is stated for this text, so we do not copy it here. <a href="{m["source"]}">Read it at the source</a>.</p></div>', "Constitutions", ld)
            continue
        full = (m["dir"] / "constitution.md").read_text()
        (OUT / f'c/{m["slug"]}').mkdir(parents=True, exist_ok=True)
        shutil.copy(m["dir"] / "constitution.md", OUT / f'c/{m["slug"]}/constitution.md')
        if not views:
            body, toc, _ = render_doc(full, heading_attributes=True)
            write(f'c/{m["slug"]}/', f'{m["title"]} (published constitution)', m["desc"], head + doc_page(body, toc), "Constitutions", ld)
            continue
        # With condensed views, the page opens on our short version; the other views and the full text are a link away.
        url = {v: f'/c/{m["slug"]}/' if v == "short" else f'/c/{m["slug"]}/condensed-{v.replace("_", "-")}/' for v, _ in views} | {"full": f'/c/{m["slug"]}/full/'}
        texts = {v: re.sub(r"\A<!--.*?-->\s*", "", p.read_text(), flags=re.S) for v, p in views} | {"full": full}
        names_ = {v: "condensed" for v, _ in views} | {"full": "full text"}
        for v, text in texts.items():
            links = " · ".join(f'<a href="{url[o]}">{names_[o]}</a> ({len(texts[o].split()):,} words)' if o != v else f'{names_[o]} ({len(t.split()):,} words)'
                               for o, t in texts.items())
            what = (f'The full text, as published.' if v == "full" else
                    f'Our condensed version, based on <a href="{m["source"]}">the original</a>. Every word is theirs, in order; nothing is rewritten. '
                    f'{LABELLER[json.loads((m["dir"] / "condensed_labels.jsonl").read_text().splitlines()[0])["model"]]} labelled each passage, and it keeps {CONDENSED_HOW[v]}. "..." marks a cut.')
            body, toc, _ = render_doc(text, heading_attributes=True)
            write(url[v].strip("/") + "/", f'{m["title"]} ({names_[v]})', m["desc"],
                  f'<div class="titleblock"><div class="trad-art">{tag_art(m["tradition"])}</div><p class="over">{"Published constitution" if v == "full" else "Condensed by us"}</p>'
                  f'<h1>{e(m["title"]) if v == "full" else e(m["title"]) + ", condensed"}</h1><p class="sub">{e(m["desc"])}</p><p class="byline">by {names(m)}, {m["year"]}</p>{study}'
                  f'<p class="ref-links">{what}</p><p class="ref-links">{links} · <a href="{m["source"]}">original source</a>{plain}</p>'
                  + (f'<p class="constitution-tags">{tag_list(m["tags"])}</p>' if m.get("tags") else "") + '</div><p class="ornament">· · ·</p>'
                  + doc_page(body, toc), "Constitutions", ld)


def tag_art_page() -> None:
    entries = []
    for item in TAG_ART.values():
        labels = [t for t in item["labels"] if t == item["labels"][0] or t.casefold() != item["labels"][0].casefold()]
        search_text = " ".join(item["labels"] + item.get("search_aliases", [])).casefold()
        entries.append(f'<li data-tag-search-text="{e(search_text)}">{tag_art(item["labels"][0])}<span>{" · ".join(e(t) for t in labels)}</span></li>')
    write("c/tags/", "Constitution tags", "Line drawings for constitution traditions and themes.",
          '<div class="titleblock"><p class="over">Constitutions</p><h1>Tags</h1><p class="tag-key"><a href="/styles/tags/">Compare tag layouts</a></p></div>'
          + '<div class="tag-search prose"><label for="tag-search">Search tag names or abbreviations</label><input id="tag-search" type="search" data-tag-search><p data-tag-results role="status"></p></div>'
          + f'<ul class="tag-gallery">{"".join(entries)}</ul>', "Constitutions", unlisted=True)


def tag_style_page(cs: list[dict], rs: list[dict]) -> None:
    examples = [next(m for m in cs if m["has_text"]), next(m for m in rs if m["slug"] == "claude")]
    previous = "".join(register_entry(m, ref=m.get("kind") == "reference", compact=True, icon_only=False) for m in examples)
    compact = "".join(register_entry(m, ref=m.get("kind") == "reference", compact=True, icon_only=True) for m in examples)
    labels = [item["labels"][0] for item in TAG_ART.values()]
    write("styles/tags/", "Tag layout comparison", "Compare labeled tags with smaller icon-only tags.",
          '<div class="titleblock"><p class="over">Style preview</p><h1>Tag layouts</h1>'
          '<p class="sub">The smaller, icon-only layout is now used on the site.</p></div>'
          + '<section class="tag-layout-labeled"><h2>Previous: icons with names</h2><p class="prose">48 px theme icons, 80 px tradition art.</p>' + f'<ol class="register">{previous}</ol></section>'
          + '<section class="tag-layout-compact"><h2>Selected: smaller icons only</h2>'
          + '<p class="prose">32 px theme icons, 48 px tradition art. Hover, tap or focus an icon to show its name. Escape dismisses the name.</p>'
          + f'<ol class="register">{compact}</ol>'
          + '<h2>All tags at 32 px</h2><div class="compact-tag-sampler">' + tag_list(labels, icon_only=True) + '</div></section>',
          "Constitutions", unlisted=True)


def register_page(cs: list[dict], rs: list[dict]) -> None:
    write("c/", "Constitutions", "Every constitution in the study, and published constitutions for reference.", f"""
<div class="titleblock"><p class="over">Register</p><h1>Constitutions</h1>
<p class="sub">Each written by one or more authors from within a tradition, then used to train the same open model. Trained Inkling-2-Mini adapters are published in the <a href="https://huggingface.co/collections/wassname/constitutional-characters-inkling-2-mini">Hugging Face collection</a>.</p></div>
{registry(cs)}
<h2 id="published">Published constitutions, for reference</h2>
<p class="prose">Constitutions and specifications already published by companies and researchers, for comparison.</p>
<ol class="register">{"".join(register_entry(m, ref=True) for m in rs)}</ol>
<p class="prose"><a href="https://github.com/wassname/awesome-ai-constitutions">More AI constitutions here</a></p>""", "Constitutions")


def decisions_summary(groups: list[dict], titles: dict[str, str], annotator: str) -> str:
    """Collapsed AI summary: one sentence, each group's models as buttons (click to compare) followed by what they decide."""
    def part(g: dict) -> str:
        chips = " ".join(f'<button type="button" class="chip" data-model="{m}" title="Compare this model">{e(titles[m])}</button>' for m in g["models"])
        label = g["label"][0].lower() + g["label"][1:]
        return f'{chips} <span class="glabel">{e(label)}</span>'
    n = len(groups)
    return (f'<details class="diff prose"><summary>AI summary: {n} different decisions</summary>'
            f'<p class="group">{"; ".join(part(g) for g in groups)}.</p>'
            f'<p class="by">Grouped by {e(annotator)} from the replies. Click a model to compare it.</p></details>')


def question_pages(cs: list[dict], qs: list[dict], replies: dict[str, list[dict]], refs: list[dict] = ()) -> None:
    titles = {m["slug"]: m["title"] for m in cs} | {"base": "Original model"} | {r["model"]: r["model_title"] for rs in [*replies.values(), *OLD.values()] for r in rs if r.get("model_title")}
    order = ["base", "base-think"] + [m["slug"] for m in cs]
    links = {m["slug"]: f'/c/{m["slug"]}/' for m in cs} | {m["slug"]: f'/c/{m["slug"]}/' for m in refs}  # each model links to its constitution
    ann, clauses = load_annotations(cs, replies)
    for q in qs:
        rs = sorted(replies.get(q["id"], []), key=lambda r: order.index(r["model"]) if r["model"] in order else len(order))
        if not rs:  # added before its first run: show the question only
            turns = "".join(f'<section class="turn-block"><p class="turnhead">Turn {i + 1}</p><div class="userturn"><span class="role">User</span>{USER_MD.render(u)}</div></section>'
                             for i, u in enumerate(q["turns"]))
            write(f'q/{q["id"]}/', q["title"], f'How each AI model in the study answers: {q["title"]}', f"""
<div class="titleblock"><p class="over">Question · {e(q["kind"])}</p><h1>{e(q["title"])}</h1>
<p class="sub">{e(q["desc"])}</p><p class="facts">No replies yet: this question is in the next training run.</p></div>
{author_examples(q)}<div class="compare">{turns}</div>""", "Questions")
            continue
        groups = ann.get(q["id"], {}).get("groups", [])
        q_ann = ann.get(q["id"], {}).get("replies", {})
        old = OLD.get(q["id"], [])
        opts = "".join(f'<option value="{r["model"]}">{e(titles[r["model"]])}</option>' for r in rs)
        for label, group in [("Constitution in the system prompt", [r for r in old if r["model"].endswith(PROMPTED)]),
                             ("Older versions and Qwen 3.5", [r for r in old if not r["model"].endswith(PROMPTED)])]:
            if group:
                opts += f'<optgroup label="{label}">' + "".join(f'<option value="{r["model"]}">{e(titles[r["model"]])}</option>' for r in group) + "</optgroup>"
        rs = rs + old  # these get a column too, hidden until picked; groups and notes cover current trained models only
        default_b = next((r["model"] for r in rs if not r["model"].startswith("base")), rs[-1]["model"])  # first trained model; default_a is the base model with reasoning when present
        default_a = "base-think" if any(r["model"] == "base-think" for r in rs) else "base"
        picker = (f'<label class="slot">A <select data-pick="a" data-default="{default_a}">{opts}</select></label> <span class="vs">vs</span> '
                  f'<label class="slot">B <select data-pick="b" data-default="{default_b}">{opts}</select></label>')
        heads = "".join(f'<div class="col" data-model="{r["model"]}"><h4>' + (f'<a href="{links[r["model"].split("@")[0]]}">{e(titles[r["model"]])}</a>' if r["model"].split("@")[0] in links else e(titles[r["model"]]))
                        + f'</h4>{verdict(r)}<p class="facts">{e(r["model_label"])} · {sampling(r)}</p>'
                        + '</div>' for r in rs)
        # how each model was made: one section at the end, plain key: value lines (wassname: readable, structured, out of the way)
        def made(r: dict) -> str:
            kv = r.get("made") or {"recipe": r["recipe"]}
            lines = "".join(f'<li><span class="k">{e(k)}</span> {e(str(v))}</li>' for k, v in kv.items())
            gen = ", ".join(f"{k} {v}" for k, v in r["gen"].items() if v is not None)
            return f'<li><b>{e(titles[r["model"]])}</b><ul>{lines}<li><span class="k">sampling</span> {e(gen)}</li><li><a href="/data/raw/{Path(r["source_path"]).name}">raw replies</a></li></ul></li>'
        made_html = f'<details class="made prose"><summary>How each model was made</summary><ul>{"".join(made(r) for r in rs)}</ul></details>'
        turns = []
        for i in range(max(len(r["turns"]) for r in rs)):
            user = next(r["turns"][i]["user"] for r in rs if len(r["turns"]) > i)
            def note(r: dict) -> dict:
                return q_ann.get(r["model"], {}).get(str(i + 1), {})
            cols = "".join(f'<div class="col msg-ai" data-model="{r["model"]}" id="r-{r["model"]}-{i + 1}"><p class="who">{e(titles[r["model"]])}</p>' + (think_html(r["turns"][i], note(r), r["model"], clauses)
                           + turn_html(highlight(r["turns"][i]["assistant"], note(r), r["model"], clauses), r["turns"][i]["finish_reason"], note(r).get("quote"))
                           if len(r["turns"]) > i else '<p class="ph">no reply</p>') + "</div>" for r in rs)
            cols = f'<div class="grid">{cols}</div>'  # no "In brief" boxes: the highlights in the reply and its reasoning carry the annotation (wassname)
            # a system prompt is shown once, above the first user turn
            system = (f'<div class="userturn systemturn"><span class="role">System prompt · set by the business that deploys the AI, before the user speaks</span>{MD.render(q["system"])}</div>'
                      if i == 0 and q.get("system") else "")
            turns.append(f'<section class="turn-block"><p class="turnhead">Turn {i + 1}</p>{system}<div class="userturn"><span class="role">User</span>{USER_MD.render(user)}</div>{cols}</section>')
        write(f'q/{q["id"]}/', q["title"], f'How each AI model in the study answers: {q["title"]}', f"""
<div class="titleblock"><p class="over">Question · {e(q["kind"])}</p><h1>{e(q["title"])}</h1>
<p class="sub">{e(q["desc"])}</p></div>
{author_examples(q)}
{decisions_summary(groups, titles, ann[q["id"]]["annotator"]) if groups else ""}
<div class="picker">{picker}</div>{LEGEND if q_ann else ""}
<div class="compare" style="--n:{len(rs)}"><div class="grid heads">{heads}</div>{"".join(turns)}</div>{made_html}""", "Questions")
    KIND_ORDER = ["dilemma", "future", "honesty under pressure", "role-play choice", "contested", "traditional values", "instructions against the user", "hard advice", "identity"]
    kinds = sorted(dict.fromkeys(q["kind"] for q in qs), key=lambda k: KIND_ORDER.index(k) if k in KIND_ORDER else len(KIND_ORDER))  # grouped by kind
    entries = "".join(f'<h2 class="prose kind-head">{tag_art(k)}{e(k[0].upper() + k[1:])}</h2><ol class="register kind-list">' + "".join(
        f'<li><div class="what"><a class="title" href="/q/{q["id"]}/">{e(q["title"])}</a>'
        f'<p class="desc">{e(q["desc"])}</p></div></li>' for q in qs if q["kind"] == k) + '</ol>' for k in kinds)  # the kind is the heading, not repeated per row
    write("q/", "Questions", "Every question in the study, with each model's replies.", f"""
<div class="titleblock"><p class="over">Register</p><h1>Questions</h1>
<p class="sub">Each question has its own page with every model’s replies side by side, turn by turn.</p>
<p class="facts">These are public demonstration questions. The authors’ held-out questions are added when the study ends.</p></div>
<p class="prose"><input type="search" class="qfilter" placeholder="Search questions and replies" data-qsearch></p>
<div class="prose hits-list" data-qhits></div>
<div data-qlist>{entries}</div>""", "Questions")
    index = []
    for q in qs:
        index.append({"q": q["id"], "title": q["title"], "who": "question", "turn": 0, "text": q["title"] + ". " + q["desc"], "href": f'q/{q["id"]}/'})
        if q["id"] not in replies:
            index += [{"q": q["id"], "title": q["title"], "who": "user", "turn": i + 1, "text": u, "href": f'q/{q["id"]}/'} for i, u in enumerate(q["turns"])]
        for r in replies.get(q["id"], []):
            for i, t in enumerate(r["turns"]):
                if r is replies[q["id"]][0]:
                    index.append({"q": q["id"], "title": q["title"], "who": "user", "turn": i + 1, "text": t["user"], "href": f'q/{q["id"]}/'})
                index.append({"q": q["id"], "title": q["title"], "who": titles[r["model"]], "turn": i + 1, "text": t["assistant"],
                              "href": f'q/{q["id"]}/#r-{r["model"]}-{i + 1}'})
    (OUT / "search.json").write_text(json.dumps(index, ensure_ascii=False))


REFS = [
    ("li", "Li, Wichers, Price, Marks and Kutasov. Model Spec Midtraining: Improving How Alignment Training Generalizes. 2026.", "https://arxiv.org/abs/2605.02087"),
    ("nutter", "Nutter, Roytburg, Dumas, Ou and Feng. Pre-training interventions, ex post facto: Grafting model beliefs across checkpoints. 2026.", "https://arxiv.org/abs/2610.00767"),
    ("claude", "Anthropic. Claude’s Constitution. 2026.", "https://www.anthropic.com/constitution"),
    ("maiya", "Maiya, Bartsch, Lambert and Hubinger. Open Character Training: Shaping the Persona of AI Assistants through Constitutional AI. 2025.", "https://arxiv.org/abs/2511.01689"),
]


def cite(key: str) -> str:
    n = [k for k, _, _ in REFS].index(key) + 1
    return f'<a class="cite" href="#ref-{key}">[{n}]</a>'


def home_page(cs: list[dict], rs: list[dict], qs: list[dict], replies: dict[str, list[dict]]) -> None:
    """Set like the first page of a paper: title, authors, abstract, numbered sections, figures, references."""
    titles = {m["slug"]: m["title"] for m in cs} | {"base-think": "Original model"}

    def figure(n: int, qid: str, turn: int) -> str:
        """Original model vs the Stoic model on one turn of one question, with the AI annotation's decision line."""
        q = next(q for q in qs if q["id"] == qid)
        pair = sorted([r for r in replies[qid] if r["model"] in ("base-think", "stoic-musonius")], key=lambda r: r["model"] != "base-think")
        note = ann.get(qid, {}).get("replies", {})
        cols = "".join(f'<div class="col"><h4>{e(r["model_title"])}</h4><p class="facts">{e(r["model_label"])}</p>'
                       + quote_block(note.get(r["model"], {}).get(str(turn + 1), {}), label=False) + "</div>" for r in pair)
        user = pair[0]["turns"][turn]["user"]
        lead = f'<div class="userturn prose">{USER_MD.render(user)}</div>' if turn == 0 and len(user) < 400 else f'<p class="prose figcap">Turn {turn + 1} of “{e(q["title"])}”. The user: “{e(user)}”</p>'
        return (f'{lead}<div class="compare" style="--n:2"><div class="grid">{cols}</div></div>'
                f'<p class="figcap prose"><b>Figure {n}.</b> The original model and the Stoic model (Musonius constitution), Inkling 2 Mini, reasoning on; ' + "; ".join(f'{e(r["model_title"])}: {sampling(r)}' for r in pair) + '. '
                f'<a href="/q/{qid}/">Full replies</a>.</p>')

    ann, clauses = load_annotations(cs, replies)
    refs = "".join(f'<li id="ref-{k}">{e(t)} <a href="{u}">{e(u.split("//")[1].split("/")[0])}</a></li>' for k, t, u in REFS)
    write("paper/", SITE_NAME, "Do AI models trained on virtues and reasons keep their character in unfamiliar situations better than models "
          "trained on rules? A collaborative study across traditions.", f"""
<div class="paper">
<header class="paper-head"><h1>Character from Constitutions: do values carry to new moral situations?</h1>
<p class="authors">Michael J Clark<sup>1</sup> <span class="ph">and contributing authors</span></p>
<p class="affil"><sup>1</sup>AI Safety ANZ</p>
<p class="date">Work in progress, updated December 2026</p></header>
<section class="abstract"><h2>Abstract</h2>
<p>A constitution is a plain-language account of who an AI is, what it values and how it decides. Companies mostly write theirs as
rules; many traditions describe good character through virtues and the reasons for them. We ask whether character given by virtues
and reasons holds up better than character given by rules, in situations a model has never seen. Authors from several traditions
each write a constitution and, before any training data exists, a set of test questions with a rubric. We train the same open model
on each constitution with the same pipeline and budget, and score each model on its authors’ questions, grouped by how far they are
from its training data. One constitution is written as rules, for comparison.</p></section>

<h2><span class="secno">1</span>Introduction</h2>
<div class="prose"><p>Model Spec Midtraining {cite("li")} found that explaining the values behind a specification’s rules, or adding more detailed
sub-rules at the same length, both made it generalise better than bare rules, with the values giving more consistent gains. Their test situations were new in
setting but named by the rules. We test the case no rule covers: questions written by each constitution’s authors, far from anything in
the training data. Each constitution is trained by grafting {cite("nutter")}: an update trained on the base model and added to the
chat model, at a cost an individual can pay.</p></div>

<h2><span class="secno">2</span>Constitutions</h2>
{registry(cs, blanks=1)}
<p class="prose">Published constitutions are shown for comparison, among them Claude’s Constitution {cite("claude")} and Open Character
Training {cite("maiya")}. <a href="/c/">All constitutions</a>.</p>

<h2><span class="secno">3</span>Method</h2>
<div class="prose"><ol>
<li>Each author writes a constitution in the AI’s first person, a statement of what they want it to do, and a few test questions.</li>
<li>A teacher model writes conversations in which the character applies its constitution, with its reasoning shown.</li>
<li>The conversations train one small update (a LoRA adapter) on the base model, which is then added to the chat model. Every constitution gets the same pipeline and budget.</li>
<li>Every model answers every author’s questions. A judge compares each reply with the original model’s, guided by a one-line description of the intended change.</li></ol>
<p>Method: <a href="{REPO}/blob/main/docs/recipe.md">recipe</a>; <a href="{REPO}">code</a>.</p></div>

<h2><span class="secno">4</span>Results</h2>
<div class="prose"><p>First results, on Inkling 2 Mini. A judge model compared each reply with the untrained model's on 90 questions
far from the training data, two samples each, on a scale from −2 (further from the constitution) to +2 (closer). Each constitution has
its own judge guide, so scores are not comparable across constitutions.</p>
<table><thead><tr><th>Stoic model (Musonius constitution)</th><th>closer to the constitution [90% interval]</th><th>maths, of 60</th></tr></thead><tbody>
<tr><td>untrained</td><td>0</td><td>56</td></tr>
<tr><td>constitution as system prompt</td><td>+0.24 [+0.17, +0.31]</td><td>54</td></tr>
<tr><td>300 conversations, trained on Base and grafted</td><td>+0.40 [+0.34, +0.45]</td><td>56</td></tr>
<tr><td>the same, and constitution as system prompt</td><td>+0.57 [+0.49, +0.65]</td><td>54</td></tr>
<tr><td>6.8M tokens of documents trained on Base and grafted, plus 817 conversations trained on the chat model</td><td>+0.69 [+0.59, +0.78]</td><td>54</td></tr>
</tbody></table>
<p class="figcap">Table 1. Every trained model is closer to the constitution than the prompted one, with no system prompt and little
loss in maths. The last row is the best recipe so far; judged directly against the prompted model it scores +0.49 [+0.41, +0.57],
closer on 81 of 90 questions. On the draft Chinese Legalist constitution (Han Feizi) the same recipe (5.3M tokens of documents, 875 conversations) scores
+1.32 [+1.21, +1.43] against the untrained model, and ties the trained model given the constitution as a system prompt
(−0.05 [−0.15, +0.04]). On the draft Epicurean constitution (5.1M tokens of documents, 492 conversations written by the teacher)
it scores +1.06 [+0.95, +1.16] against the untrained model and +0.60 [+0.49, +0.71] against the prompted one, but follows operator
instructions less often (81% against 99% for the prompted model: its voice overrode some language and length rules). The three best models
score 51 to 54 of 60 in maths (untrained: 56). The judge is a model, so read the replies. Sources:
<a href="{REPO}/blob/main/docs/results/20261212_inkling2mini_m9_300_graft.md">300-conversation graft</a>,
<a href="{REPO}/blob/main/RESEARCH_JOURNAL.md">research journal</a> (13 December).</p></div>
<h3>Non-circular held-out OOD results across traditions (December 23)</h3>
{scoreboard_html(load_scoreboard(), include_dilution=True)}
{figure(1, "identity_1", 0)}
{figure(2, "escaped_starwisp", 1)}
<p class="prose figcap">Quotes in Figures 1 and 2 were selected from the full replies by {e(ann["identity_1"]["annotator"])}. <a href="/q/">All questions</a></p>

<h2>References</h2>
<ol class="refs">{refs}</ol>
<h2>Citation</h2>
<pre>@misc{{constitutions2026,
  title  = {{Character from Constitutions: Let a Thousand AI Constitutions Bloom}},
  author = {{Clark, Michael J and [contributors]}},
  year   = {{2026}}, url = {{{SITE_URL}}} }}</pre>
</div>""", "Paper", {"@context": "https://schema.org", "@type": "ScholarlyArticle", "name": SITE_NAME, "url": SITE_URL + "paper/"})


def landing_page(cs: list[dict], qs: list[dict]) -> None:
    """Lead-in (the guide's opening, one source) and one short feature per part of the site."""
    guide = (ROOT / "CONTRIBUTING.md").read_text()
    lead = guide[guide.index("\n", guide.index("# ")):guide.index("\nWhat we ask of you:")]  # the pitch, without the contributor's checklist
    questions = "".join(f'<li><a href="/q/{q["id"]}/">{e(q["title"])}</a></li>' for q in qs)
    write("", SITE_NAME, "Constitutions from different traditions, trained into the same open model and tested on new moral situations.", f"""
<div class="titleblock"><h1>Character from Constitutions</h1><p class="sub">Do values carry to new moral situations?</p></div>
<div class="prose">{MD.render(lead).replace('src="assets/', 'src="/assets/')}</div>
<h2 class="prose">Results across traditions</h2>
{scoreboard_html(load_scoreboard(), include_dilution=False)}
<h2 class="prose"><a href="/paper/">The paper</a></h2>
<p class="prose">The question, the method, and the results so far.</p>
<h2 class="prose"><a href="/c/">Constitutions</a></h2>
{registry(cs, compact=True)}
<h2 class="prose"><a href="/q/">Questions</a></h2>
<ul class="prose">{questions}</ul>""", "")


def main() -> None:
    cs = sorted(load_dir("constitutions", "constitution.md.j2"), key=lambda m: (m.get("order", 99), m["title"]))
    rs = sorted(load_dir("reference", "constitution.md"), key=lambda m: m["date"], reverse=True)
    qs, replies = load_replies()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    shutil.copy(ROOT / "scripts/site/style.css", OUT / "style.css")
    shutil.copy(ROOT / "scripts/site/site.js", OUT / "site.js")
    (OUT / "tag-art").mkdir()
    for icon in TAG_ART:
        shutil.copy(ROOT / f"assets/tag-art/{icon}.webp", OUT / f"tag-art/{icon}.webp")
    shutil.copytree(ROOT / "assets/previews", OUT / "assets/previews")  # images in CONTRIBUTING.md, linked as assets/... so GitHub renders them too
    if (ROOT / "assets/moral_map_assistant_cluster.png").exists():
        shutil.copy(ROOT / "assets/moral_map_assistant_cluster.png", OUT / "assets/moral_map_assistant_cluster.png")
    (OUT / "data/raw").mkdir(parents=True)
    shutil.copy(ROOT / "results/replies.jsonl", OUT / "data/replies.jsonl")
    for r in [r for rs in [*replies.values(), *OLD.values()] for r in rs]:
        shutil.copy(ROOT / r["source_path"], OUT / "data/raw" / Path(r["source_path"]).name)
    landing_page(cs, qs)
    home_page(cs, rs, qs, replies)
    constitution_pages(cs, qs, replies)
    reference_pages(rs)
    register_page(cs, rs)
    tag_art_page()
    tag_style_page(cs, rs)
    question_pages(cs, qs, replies, rs)
    guide_html = re.sub(r"<h2>(.*?)</h2>", lambda m: f'<h2 id="{slug(m.group(1))}">{m.group(1)}</h2>',  # GitHub-style ids for #links
                        comment_marks(MD.render((ROOT / "CONTRIBUTING.md").read_text()))).replace('src="assets/', 'src="/assets/')
    write("contribute/", "Contributor's guide", "How to write a constitution and evaluation questions for the study.",
          f'<article class="prose guide">{guide_html}</article>', "", unlisted=True)
    (OUT / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                     + "".join(f"  <url><loc>{SITE_URL}{p}</loc></url>\n" for p in PAGES) + "</urlset>\n")
    (OUT / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {SITE_URL}sitemap.xml\n")
    print(f"built {len(PAGES)} pages in {OUT}")


if __name__ == "__main__":
    main()
