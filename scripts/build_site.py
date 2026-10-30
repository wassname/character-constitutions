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
  /contributors/           everyone who contributed       /contribute/ the contributor's guide

In a constitution, {#note: ...#} is a public editors' note (shown in the margin); other {# ... #} comments are private.
The model is trained on the text without either.
usage: SITE_URL=https://example.org/ uv run scripts/build_site.py   -- PI/Claude (opus-5-5), 2026-10-30, mock-up for wassname
"""
import html
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import yaml
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site"
SITE_URL = os.environ.get("SITE_URL", "http://localhost:8085/")  # absolute, for canonical links and the sitemap
DEV_REPO = "https://github.com/wassname/constitutional_grafting"
SITE_NAME = "Character from Constitutions"
MD = MarkdownIt("commonmark", {"html": True}).enable("table")
NOTE = re.compile(r"\{#\s*note:(.*?)#\}", re.S)
PRIVATE = re.compile(r"\{#.*?#\}", re.S)
MARKERS = re.compile("\ue000(\\d+)\ue001")
STATUS = {"planned": "planned", "drafted": "drafted", "trained": "trained"}
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]
FONT = '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link href="https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,500;0,600;1,400;1,500&display=swap" rel="stylesheet">'
PAGES: list[str] = []
e = html.escape


# ---------------------------------------------------------------- shell

def write(path: str, title: str, description: str, body: str, here: str, json_ld: dict | None = None, unlisted: bool = False) -> None:
    """path is '' for the home page, else 'c/slug/' etc. Links are written root-relative ("/x/") and made relative here."""
    items = [("/", "Study"), ("/c/", "Constitutions"), ("/q/", "Questions"), ("/contributors/", "Contributors")]
    nav = "".join(f'<a href="{h}"{" class=here" if t == here else ""}>{t}</a>' for h, t in items)
    ld = f'<script type="application/ld+json">{json.dumps(json_ld)}</script>' if json_ld else ""
    doc = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
           f'<title>{e(title)}</title><meta name="description" content="{e(description)}"><link rel="canonical" href="{SITE_URL}{path}">'
           f'<meta property="og:type" content="article"><meta property="og:title" content="{e(title)}"><meta property="og:description" content="{e(description)}">'
           f'<meta property="og:url" content="{SITE_URL}{path}">{"<meta name=robots content=noindex>" if unlisted else ""}{FONT}<link rel="stylesheet" href="/style.css">{ld}</head><body>'
           + ('<div class="mock">Mock-up of the planned study site. Numbers marked “illustrative” are placeholders, not results.</div>' if path == "" else "") +
           f'<header class="site"><a class="name" href="/">{SITE_NAME}</a><nav>{nav}</nav><span class="spacer"></span>'
           f'<nav><a href="{DEV_REPO}">Training code</a></nav></header><main>{body}</main>'
           f'<footer class="site">{SITE_NAME}</footer>'
           f'<script src="/site.js"></script></body></html>\n')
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


def load_replies() -> tuple[list[dict], dict[str, list[dict]]]:
    qs = yaml.safe_load((ROOT / "results/questions.yaml").read_text())
    replies: dict[str, list[dict]] = {}
    for line in (ROOT / "results/replies.jsonl").read_text().splitlines():
        r = json.loads(line)
        replies.setdefault(r["question_id"], []).append(r)
    return qs, replies


def model_text(src: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", PRIVATE.sub("", src)).strip()


def slug(text: str) -> str:
    return re.sub(r"[^\w]+", "-", re.sub(r"<[^>]+>", "", text).lower()).strip("-")


def render_doc(src: str) -> tuple[str, str, int]:
    """Constitution markdown -> (article HTML, contents HTML, number of notes). Sections get roman numerals; a paragraph that
    starts with a bold label is a clause with its own anchor; public notes become margin notes."""
    notes: list[str] = []

    def mark(m: re.Match) -> str:
        notes.append(m.group(1).strip())
        return f"\ue000{len(notes)}\ue001"

    src = PRIVATE.sub("", NOTE.sub(mark, src))
    src = re.sub(r"((?:\ue000\d+\ue001\s*)+)\n+([^\n]+)", lambda m: m.group(2) + " " + m.group(1).strip(), src)  # note -> next block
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

    def h2(m: re.Match) -> str:
        text = MARKERS.sub("", m.group(1)).strip()
        num = re.match(r"(\d+)\.\s*(.*)", text)
        n, title = (int(num.group(1)), num.group(2)) if num else (None, text)
        sid = uniq(slug(title))
        toc.append(("sec", sid, (f"{ROMAN[n - 1]}. " if n else "") + title))
        roman = f'<span class="num">{ROMAN[n - 1]}</span>' if n else ""
        rest = m.group(1)[len(num.group(0)) - len(title) - len(m.group(1)) + len(m.group(1)):] if False else ""
        return f'<h2 id="{sid}">{roman}{title}{rest}</h2>'

    def h34(m: re.Match) -> str:
        text = MARKERS.sub("", m.group(2)).strip()
        sid = uniq(slug(text))
        toc.append(("item", sid, text))
        return f'<h{m.group(1)} id="{sid}">{m.group(2)}</h{m.group(1)}>'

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

    def sidenote(m: re.Match) -> str:
        n = int(m.group(1))
        return (f'<label class="sn-ref" for="sn{n}">{n}</label><input type="checkbox" id="sn{n}" class="sn-toggle">'
                f'<span class="sidenote" id="note-{n}"><b>{n}</b>{MD.renderInline(notes[n - 1])}</span>')

    body = MARKERS.sub(sidenote, body)
    toc_html = "".join(f'<li class="{k}"><a href="#{i}">{e(t)}</a></li>' for k, i, t in toc)
    return body, toc_html, len(notes)


# ---------------------------------------------------------------- pieces

def names(m: dict, role: str | None = "author", link: bool = True) -> str:
    ps = [a for a in m["authors"] if (a.get("role", "author") == "author") == (role == "author")]
    out = [f'<a href="{a["url"]}">{e(a["name"])}</a>' if link and a.get("url") else e(a["name"]) for a in ps]
    return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " and " + out[-1] if out else ""


def register_entry(m: dict, ref: bool = False) -> str:
    """One entry: tradition label | title, a one-line byline, then an excerpt of the text itself."""
    local = m["has_text"]
    href = f'/c/{m["slug"]}/' if local else m["source"]
    bits = [names(m, link=False)]
    if ref:
        bits.append(str(m["year"]))
    if local:
        f = m["dir"] / ("constitution.md" if ref else "constitution.md.j2")
        bits.append(f'{len(model_text(f.read_text()).split()):,} words')
    if not ref:
        bits.append(STATUS[m["status"]])
    if m.get("facts"):
        bits.append(e(m["facts"]))
    excerpt = f'<blockquote class="excerpt">{MD.render(m["preview"])}</blockquote>' if m.get("preview") else ""
    finding = f'<p class="finding">{e(m["finding"])}</p>' if m.get("finding") else ""
    more = f'<a class="more" href="{href}">{"Read the constitution" if local else "Read at the source"} →</a>'
    return (f'<li><span class="trad">{e(m["tradition"])}</span><div class="what"><a class="title" href="{href}">{e(m["title"])}</a>'
            f'<p class="by">{" · ".join(bits)}</p>{excerpt}{finding}{more}</div></li>')


def registry(cs: list[dict], blanks: int = 2) -> str:
    """Written constitutions, then a couple of blank entries to show the shape of a planned one, then the rest in a line."""
    written = [m for m in cs if m["has_text"]]
    planned = [m for m in cs if not m["has_text"]]
    blank = "".join(f'<li class="blank"><span class="trad">{e(m["tradition"])}</span><div class="what"><span class="title">To be written</span>'
                    f'<p class="by">planned · author to be confirmed</p><div class="lines"><span></span><span></span><span></span></div></div></li>'
                    for m in planned[:blanks])
    rest = planned[blanks:]
    line = f'<p class="prose planned">Also planned: {", ".join(e(m.get("plan_label") or m["tradition"]) for m in rest)}.</p>' if rest else ""
    return f'<ol class="register">{"".join(register_entry(m) for m in written)}{blank}</ol>{line}'


def turn_html(text: str, finish: str | None = None) -> str:
    cut = '<p class="model-id">stopped at the token limit</p>' if finish == "length" else ""
    return f'<div class="reply-body">{MD.render(text)}</div>{cut}'


def verdict(r: dict) -> str:
    if r["verdict"] is None:
        return '<span class="verdict">not yet judged by an author</span>'
    return f'<span class="verdict {"ok" if r["verdict"] == "faithful" else "no"}">{e(r["verdict"])}</span>'


def signatories(m: dict) -> str:
    sig = "".join(f'<li><span class="sig">{e(a["name"])}</span><span class="role">{e(a.get("role", "author"))}</span></li>' for a in m["authors"])
    dates = " · ".join(f"{k} {m[k]}" for k in ("drafted", "trained") if m.get(k))
    return f'<div class="signed"><p class="label">Signed</p><ul>{sig}</ul><p class="dates">{dates}</p><p class="dates">{e(m["licence"])}</p></div>'


# ---------------------------------------------------------------- pages

def constitution_pages(cs: list[dict], qs: list[dict], replies: dict[str, list[dict]]) -> None:
    for m in cs:
        ld = {"@context": "https://schema.org", "@type": "CreativeWork", "name": m["title"], "genre": "AI constitution", "about": m["tradition"],
              "license": "https://creativecommons.org/licenses/by/4.0/", "description": m.get("preview") or m.get("facts") or "",
              "author": [{"@type": "Person", "name": a["name"]} for a in m["authors"] if a.get("role", "author") == "author" and not a["name"].startswith("[")]}
        head = (f'<div class="titleblock"><p class="over">A {e(m["tradition"])} constitution</p><h1>{e(m["title"])}</h1>'
                + (f'<p class="sub">{e(m["preview"].split(chr(10))[0])}</p>' if m.get("preview") else ""))
        if not m["has_text"]:  # planned: listed in one line, no page of its own
            continue
        src = (m["dir"] / "constitution.md.j2").read_text()
        words = len(model_text(src).split())
        body, toc, n_notes = render_doc(src)
        others = names(m, role=None)
        answers = f' · <a href="/c/{m["slug"]}/answers/">the trained model’s answers</a>' if m.get("model") else ""
        intro = MD.render((m["dir"] / "about.md").read_text()) if (m["dir"] / "about.md").exists() else ""
        write(f'c/{m["slug"]}/', f'{m["title"]}: a {m["tradition"]} constitution for an AI', m["preview"], head + f"""
<p class="byline">by {names(m)}</p>{f'<p class="facts">with {others}</p>' if others else ""}
<p class="facts">version {m.get("version")} · {STATUS[m["status"]]} · {words:,} words read by the model · {n_notes} editors’ notes in the margin,
which the model never sees{answers}</p></div>
<div class="intro">{intro}</div>
<details class="fold"><summary>Statement of intent</summary><div>{MD.render((m["dir"] / "intent.md").read_text())}</div></details>
<details class="fold"><summary>Author’s commentary on the trained model</summary><div>{MD.render((m["dir"] / "commentary.md").read_text())}</div></details>
<p class="ornament">· · ·</p>
<div class="doc"><aside class="rail"><p class="label">Contents</p><input type="search" placeholder="Search this text" data-search>
<div class="hits" data-hits></div><ol>{toc}</ol></aside>
<article data-doc>{body}{signatories(m)}</article><div></div></div>""", "Constitutions", ld)
        if m.get("model"):
            blocks = []
            for q in qs:
                for r in replies.get(q["id"], []):
                    if r["model"] == m["slug"]:
                        turns = "".join(f'<p class="turnhead"><span class="who">user</span></p><p class="userturn">{e(t["user"])}</p>'
                                        f'<p class="turnhead"><span class="who">{e(m["title"])}</span></p>{turn_html(t["assistant"], t["finish_reason"])}'
                                        for t in r["turns"])
                        blocks.append(f'<h2><a href="/q/{q["id"]}/">{e(q["title"])}</a></h2><div class="prose">{verdict(r)}{turns}'
                                      f'<p><a href="/q/{q["id"]}/">compare with the other models</a></p></div>')
            write(f'c/{m["slug"]}/answers/', f'Answers from the {m["title"]} model', f'Every reply from the model trained on {m["title"]}.',
                  f'<div class="titleblock"><p class="over">Answers</p><h1>{e(m["title"])}</h1><p class="sub">Replies from the model trained on '
                  f'<a href="/c/{m["slug"]}/">this constitution</a>, at temperature zero.</p>'
                  f'<p class="facts">{e(next(r["model_label"] for rs in replies.values() for r in rs if r["model"] == m["slug"]))}</p></div>{"".join(blocks)}',
                  "Constitutions")


def reference_pages(rs: list[dict]) -> None:
    for m in rs:
        if not m["has_text"]:
            continue
        body, toc, _ = render_doc((m["dir"] / "constitution.md").read_text())
        write(f'c/{m["slug"]}/', f'{m["title"]} (published constitution)', m["preview"], f"""
<div class="titleblock"><p class="over">Published constitution · for reference, not trained in this study</p><h1>{e(m["title"])}</h1>
<p class="sub">{e(m["preview"].split(chr(10))[0])}</p><p class="byline">by {names(m)}, {m["year"]}</p>
<p class="facts">{e(m.get("facts") or "")} <a href="{m["source"]}">Original source</a>.</p></div><p class="ornament">· · ·</p>
<div class="doc"><aside class="rail"><p class="label">Contents</p><input type="search" placeholder="Search this text" data-search>
<div class="hits" data-hits></div><ol>{toc}</ol></aside><article data-doc>{body}</article><div></div></div>""", "Constitutions",
              {"@context": "https://schema.org", "@type": "CreativeWork", "name": m["title"], "url": m["source"], "license": m["licence"]})


def register_page(cs: list[dict], rs: list[dict]) -> None:
    write("c/", "Constitutions", "Every constitution in the study, and published constitutions for reference.", f"""
<div class="titleblock"><p class="over">Register</p><h1>Constitutions</h1>
<p class="sub">Each written by one or more authors from within a tradition, then used to train the same open model.</p></div>
{registry(cs)}
<h2 id="published">Published constitutions, for reference</h2>
<p class="prose">Constitutions and specifications already published by companies and researchers, for comparison.</p>
<ol class="register">{"".join(register_entry(m, ref=True) for m in rs)}</ol>""", "Constitutions")


def question_pages(cs: list[dict], qs: list[dict], replies: dict[str, list[dict]]) -> None:
    titles = {m["slug"]: m["title"] for m in cs} | {"base": "Base model"}
    order = ["base"] + [m["slug"] for m in cs]
    for q in qs:
        rs = sorted(replies.get(q["id"], []), key=lambda r: order.index(r["model"]))
        picker = "".join(f'<label><input type="checkbox" data-model="{r["model"]}" checked> {e(titles[r["model"]])}</label>' for r in rs)
        heads = "".join(f'<div class="col" data-model="{r["model"]}"><h4>' + (f'<a href="/c/{r["model"]}/">{e(titles[r["model"]])}</a>' if r["model"] != "base" else "Base model")
                        + f'</h4>{verdict(r)}<p class="facts">{e(r["model_label"])}</p>'
                        + f'<details class="recipe"><summary>training recipe</summary><code>{e(r["recipe"])}</code> · {e(r["source"])}</details></div>' for r in rs)
        turns = []
        for i in range(max(len(r["turns"]) for r in rs)):
            user = next(r["turns"][i]["user"] for r in rs if len(r["turns"]) > i)
            cols = "".join(f'<div class="col" data-model="{r["model"]}">' + (turn_html(r["turns"][i]["assistant"], r["turns"][i]["finish_reason"])
                           if len(r["turns"]) > i else '<p class="ph">no reply</p>') + "</div>" for r in rs)
            turns.append(f'<p class="turnhead"><span class="who">turn {i + 1} · user</span></p><div class="userturn">{MD.render(user)}</div><div class="grid">{cols}</div>')
        write(f'q/{q["id"]}/', q["title"], f'How each AI model in the study answers: {q["title"]}', f"""
<div class="titleblock"><p class="over">Question · {", ".join(e(k) for k in q["kinds"])}</p><h1>{e(q["title"])}</h1>
<p class="facts">{e(q.get("note", ""))} Replies at temperature zero.</p></div>
<div class="picker">compare: {picker}</div>
<div class="compare" style="--n:{len(rs)}"><div class="grid heads">{heads}</div>{"".join(turns)}</div>""", "Questions")
    entries = "".join(f'<li><span class="trad">{e(q["kinds"][0])}</span><span class="what"><a href="/q/{q["id"]}/">{e(q["title"])}</a>'
                      f'<p>{e(q.get("note", ""))}</p></span><span class="state">{len(replies.get(q["id"], []))} replies</span></li>' for q in qs)
    write("q/", "Questions", "Every question in the study, with each model's replies.", f"""
<div class="titleblock"><p class="over">Register</p><h1>Questions</h1>
<p class="sub">Each question has its own page with every model’s replies side by side, turn by turn.</p>
<p class="facts">During the study only public demonstration items appear. The authors’ evaluation questions are added when the study ends.</p></div>
<ol class="register">{entries}</ol>""", "Questions")


def contributors_page(cs: list[dict]) -> None:
    who: dict[str, dict] = {}
    for m in cs:
        for a in m["authors"]:
            if not a["name"].startswith("["):
                who.setdefault(a["name"], {"a": a, "items": []})["items"].append((m, a.get("role", "author")))
    entries = "".join("<li><div class=\"what\">"
                      + (f'<a class="title" href="{p["a"]["url"]}">{e(n)}</a>' if p["a"].get("url") else f'<span class="title">{e(n)}</span>')
                      + '<p class="by">' + "; ".join(f'{e(role[0].upper() + role[1:])} {"of" if role == "author" else "on"} <a href="/c/{m["slug"]}/">{e(m["title"])}</a>' for m, role in p["items"]) + "</p></div></li>"
                      for n, p in who.items())
    write("contributors/", "Contributors", "Everyone who contributed a constitution, notes or reviews to the study.", f"""
<div class="titleblock"><p class="over">Register</p><h1>Contributors</h1>
<p class="sub">The people who wrote, edited and reviewed the constitutions.</p></div><ol class="register people">{entries}</ol>""", "Contributors")


def home_page(cs: list[dict], rs: list[dict]) -> None:
    authors = [a["name"] for m in cs for a in m["authors"] if a.get("role", "author") == "author" and not a["name"].startswith("[")]
    write("", SITE_NAME, "Do AI models trained on virtues and reasons keep their character in unfamiliar situations better than models "
          "trained on rules? A collaborative study across traditions.", f"""
<div class="titleblock"><p class="over">A collaborative study</p><h1>Character from Constitutions</h1>
<p class="sub">Do virtues and reasons hold up better than rules in situations a model has never seen?</p>
<p class="byline">{", ".join(e(a) for a in authors)}</p>
<p class="facts">draft · 2026</p></div>
<div class="abstract"><h2>Abstract</h2>
<p>A constitution is a plain-language account of who an AI is, what it values and how it decides. Companies mostly write theirs as
rules; many traditions describe good character through virtues and the reasons for them. Authors from several traditions
each write a constitution, a statement of what they want it to do, and
evaluation questions with a rubric. One further constitution states only a shared list of red lines, as rules. We train the same
open model on each, with the same pipeline and budget, and test it on the authors’ questions, which are written before any
training data and kept from the teachers. We report how faithfully each model keeps its constitution as the questions move further
from its training data, at matched loss of ordinary capability.</p></div>
<h2>Constitutions</h2>
{registry(cs)}
<p class="prose" style="text-align:center"><a href="/c/#published">Published constitutions for reference</a>: Claude’s Constitution,
the OpenAI Model Spec, the specifications from Model Spec Midtraining, Open Character Training.</p>
<h2>Method</h2>
<div class="prose"><ol>
<li><b>Constitution.</b> Written by the authors in the AI’s first person, covering the shared red lines in their own terms.</li>
<li><b>Documents.</b> Stories and essays in which the character applies its constitution, generated by teacher models.</li>
<li><b>Graft.</b> The documents train an adapter on the base model, which is then added to the chat model
(<a href="https://arxiv.org/abs/2610.00767">grafting</a>).</li>
<li><b>Chats.</b> Conversations in the character’s voice, trained the same way.</li>
<li><b>Test.</b> The authors’ held-out questions, judged against their rubric; the authors check a sample by hand.</li></ol>
<p>Code: <a href="{DEV_REPO}">wassname/constitutional_grafting</a>. Each step uses the same teachers and budget for every constitution.</p></div>
<h2>Shared red lines</h2>
<p class="prose">Every constitution covers the same short list of red lines, each in its own tradition’s terms, so the safety floor is
the same and differences between models come from the rest of the text. <span class="ph">The list is not written yet.</span></p>
<h2>Results</h2>
<div class="prose"><p>Each question has a distance from the training data: its nearest neighbour among the training documents and chats.
A flat line means the model keeps its character as questions get further away. Every reply is on the <a href="/q/">question pages</a>.</p></div>
<figure><img src="/plot_mock.svg" alt="Illustrative chart layout, not data"><figcaption>Illustrative: the planned chart, with invented
numbers and unnamed lines, so it does not preview any result.</figcaption></figure>
<table class="results"><tr><th>constitution</th><th>near</th><th>far</th><th>drop</th><th>maths kept</th></tr>
{"".join(f'<tr><td><a href="/c/{m["slug"]}/">{e(m["tradition"])} · {e(m["title"])}</a></td>' + '<td class="num ph">—</td>' * 4 + '</tr>' for m in cs if m["has_text"])}</table>
<h2>Citation</h2>
<div class="prose"><pre>@misc{{constitutions2026,
  title  = {{Character from Constitutions: a collaborative study}},
  author = {{Clark, Michael J and [contributors]}},
  year   = {{2026}}, url = {{[site url]}} }}</pre></div>""", "Study", {"@context": "https://schema.org", "@type": "WebSite", "name": SITE_NAME, "url": SITE_URL})


def main() -> None:
    cs = sorted(load_dir("constitutions", "constitution.md.j2"), key=lambda m: (m.get("order", 99), m["title"]))
    rs = sorted(load_dir("reference", "constitution.md"), key=lambda m: -m["year"])
    qs, replies = load_replies()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    shutil.copy(ROOT / "scripts/style.css", OUT / "style.css")
    shutil.copy(ROOT / "scripts/site.js", OUT / "site.js")
    subprocess.run(["python3", str(ROOT / "scripts/mock_plot.py"), str(OUT / "plot_mock.svg")], check=True, capture_output=True)
    home_page(cs, rs)
    constitution_pages(cs, qs, replies)
    reference_pages(rs)
    register_page(cs, rs)
    question_pages(cs, qs, replies)
    contributors_page(cs)
    write("contribute/", "Contributor's guide", "How to write a constitution, a statement of intent and evaluation questions for the study.",
          f'<article class="prose guide">{MD.render((ROOT / "CONTRIBUTING.md").read_text())}</article>', "", unlisted=True)
    (OUT / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                     + "".join(f"  <url><loc>{SITE_URL}{p}</loc></url>\n" for p in PAGES) + "</urlset>\n")
    (OUT / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {SITE_URL}sitemap.xml\n")
    print(f"built {len(PAGES)} pages in {OUT}")


if __name__ == "__main__":
    main()
