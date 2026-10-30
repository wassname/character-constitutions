# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown-it-py>=3", "pyyaml>=6"]
# ///
"""Build the static study website into site/. Every page is its own directory with an index.html, so each has a stable,
crawlable URL; sitemap.xml lists them all.

  /                        the study
  /c/                      all constitutions          /c/<slug>/          one constitution, editors' notes in the margin
  /c/<slug>/answers/       one model's replies to every question
  /q/                      all questions              /q/<id>/            one question, every model's replies, turn by turn
  /contributors/           everyone who contributed, with their constitutions
  /contribute/             the contributor's guide (CONTRIBUTING.md)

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
SITE_URL = os.environ.get("SITE_URL", "http://localhost:8085/")  # absolute URL for canonical links and the sitemap
BASE = "/"  # internal links are written root-relative, then made relative per page in write()
DEV_REPO = "https://github.com/wassname/constitutional_grafting"
MD = MarkdownIt("commonmark", {"html": True}).enable("table")
NOTE = re.compile(r"\{#\s*note:(.*?)#\}", re.S)
PRIVATE = re.compile(r"\{#.*?#\}", re.S)
MARKERS = re.compile("\ue000(\\d+)\ue001")
STATUS = {"invited": "Invited", "writing": "Writing", "frozen": "Text frozen", "trained": "Trained", "built": "Trained (pilot)"}
MOCK = '<div class="mock">Mock-up of the planned study site. Numbers marked "illustrative" are placeholders, not results.</div>'
PAGES: list[str] = []  # every built path, for the sitemap
e = html.escape


# ---------------------------------------------------------------- page shell

def nav(here: str) -> str:
    items = [("", "Study"), ("c/", "Constitutions"), ("q/", "Questions"), ("contributors/", "Contributors"), ("contribute/", "Contribute")]
    links = "".join(f'<a href="{BASE}{h}"{" class=here" if t == here else ""}>{t}</a>' for h, t in items)
    return f'<nav class="top">{links}<span class="spacer"></span><a href="{DEV_REPO}">Training code</a></nav>'


def write(path: str, title: str, description: str, body: str, here: str, json_ld: dict | None = None) -> None:
    """path is '' for the home page or 'c/slug/' etc."""
    url = SITE_URL + path
    ld = f'<script type="application/ld+json">{json.dumps(json_ld)}</script>' if json_ld else ""
    doc = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
           f'<title>{e(title)}</title><meta name="description" content="{e(description)}"><link rel="canonical" href="{url}">'
           f'<meta property="og:type" content="article"><meta property="og:title" content="{e(title)}">'
           f'<meta property="og:description" content="{e(description)}"><meta property="og:url" content="{url}">'
           f'<link rel="stylesheet" href="{BASE}style.css">{ld}</head><body>{MOCK}{nav(here)}<main>{body}</main>'
           f'<footer>Character from constitutions: a collaborative study. Text CC BY 4.0; code MIT. '
           f'Training code: <a href="{DEV_REPO}">wassname/constitutional_grafting</a>.</footer>'
           f'<script src="{BASE}site.js"></script></body></html>\n')
    rel = "../" * path.count("/") or "./"  # relative links, so the same build works at any URL prefix
    doc = doc.replace('="/', f'="{rel}')
    out = OUT / path / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    PAGES.append(path)


# ---------------------------------------------------------------- data

def load_constitutions() -> list[dict]:
    cs = []
    for d in sorted((ROOT / "constitutions").iterdir()):
        if d.name.startswith("_") or not (d / "meta.yaml").exists():
            continue
        m = yaml.safe_load((d / "meta.yaml").read_text())
        m["slug"], m["dir"], m["has_text"] = d.name, d, (d / "constitution.md.j2").exists()
        cs.append(m)
    return sorted(cs, key=lambda m: (m.get("order", 99), m["title"]))


def load_references() -> list[dict]:
    rs = []
    for d in sorted((ROOT / "reference").iterdir()):
        m = yaml.safe_load((d / "meta.yaml").read_text())
        m["slug"], m["dir"], m["has_text"] = d.name, d, (d / "constitution.md").exists()
        rs.append(m)
    return sorted(rs, key=lambda m: -m["year"])


def ref_card(m: dict) -> str:
    words = f' · {len((m["dir"] / "constitution.md").read_text().split()):,} words' if m["has_text"] else ""
    link = (f'<a href="{BASE}c/{m["slug"]}/">Read here</a><a href="{m["source"]}">Source</a>' if m["has_text"]
            else f'<a href="{m["source"]}">Read at the source</a>')
    return (f'<div class="card ref"><h3>{e(m["title"])}</h3><p class="who">{e(m["tradition"])} · {m["year"]} · {e(m["licence"])}{words}</p>'
            f'<p>{e(m["summary"])}</p><div class="links">{link}</div></div>')


def reference_pages(rs: list[dict]) -> None:
    for m in rs:
        if not m["has_text"]:
            continue
        body = MD.render((m["dir"] / "constitution.md").read_text())
        body = re.sub(r"<h1>.*?</h1>", "", body, count=1)
        write(f'c/{m["slug"]}/', f'{m["title"]} (published constitution)', m["summary"], f"""
<p class="kicker">Published constitution · for reference, not trained in this study</p><h1>{e(m["title"])}</h1>
<p class="authors">By {people(m)} ({m["year"]}). Licence {e(m["licence"])}. <a href="{m["source"]}">Original source</a>.</p>
<p class="lead">{e(m["summary"])}</p><article class="constitution">{body}</article>""", "Constitutions",
              {"@context": "https://schema.org", "@type": "CreativeWork", "name": m["title"], "url": m["source"], "license": m["licence"]})


def load_replies() -> tuple[list[dict], dict[str, list[dict]]]:
    qs = yaml.safe_load((ROOT / "results/questions.yaml").read_text())
    replies: dict[str, list[dict]] = {}
    for line in (ROOT / "results/replies.jsonl").read_text().splitlines():
        r = json.loads(line)
        replies.setdefault(r["question_id"], []).append(r)
    return qs, replies


def model_text(src: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", PRIVATE.sub("", src)).strip()


def with_notes(src: str) -> tuple[str, int]:
    """Constitution markdown -> HTML with margin notes. Each note attaches to the end of the first line of the next block."""
    notes: list[str] = []

    def mark(m: re.Match) -> str:
        notes.append(m.group(1).strip())
        return f"\ue000{len(notes)}\ue001"

    src = PRIVATE.sub("", NOTE.sub(mark, src))
    src = re.sub(r"((?:\ue000\d+\ue001\s*)+)\n+([^\n]+)", lambda m: m.group(2) + " " + m.group(1).strip(), src)
    src = re.sub(r"\ue000\d+\ue001(?:\s*\ue000\d+\ue001)+",  # adjacent markers: one run, in note order
                 lambda m: " ".join(f"\ue000{n}\ue001" for n in sorted(map(int, MARKERS.findall(m.group(0))))), src)
    body = MD.render(re.sub(r"\n{3,}", "\n\n", src))

    def sidenote(m: re.Match) -> str:
        n = int(m.group(1))
        return (f'<label class="sn-ref" for="sn{n}">{n}</label><input type="checkbox" id="sn{n}" class="sn-toggle">'
                f'<span class="sidenote" id="note-{n}"><b>{n}</b> {MD.renderInline(notes[n - 1])}</span>')

    return MARKERS.sub(sidenote, body), len(notes)


# ---------------------------------------------------------------- pieces

def people(m: dict, link: bool = True) -> str:
    def one(a: dict) -> str:
        name = e(a["name"])
        return f'<a href="{a["url"]}">{name}</a>' if link and a.get("url") else name
    names = [one(a) for a in m["authors"] if a.get("role", "author") == "author"]
    by = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    others = [f'{one(a)} ({e(a["role"])})' for a in m["authors"] if a.get("role", "author") != "author"]
    return by + (f'; with {", ".join(others)}' if others else "")


def tag(m: dict) -> str:
    return f'<span class="tag{" built" if m["status"] in ("trained", "built") else ""}">{STATUS[m["status"]]}</span>'


def card(m: dict) -> str:
    links = [f'<a href="{BASE}c/{m["slug"]}/">{"Read the constitution" if m["has_text"] else "Details"}</a>']
    if m.get("model"):
        links += [f'<a href="{BASE}c/{m["slug"]}/answers/">Answers</a>', f'<a href="https://huggingface.co/{m["model"]}">Model</a>']
    return (f'<div class="card"><h3><a href="{BASE}c/{m["slug"]}/">{e(m["title"])}</a></h3>'
            f'<p class="who">{e(m["tradition"])} · {people(m)} {tag(m)}</p><p>{e(m["summary"])}</p>'
            f'<div class="links">{"".join(links)}</div></div>')


def turn_html(text: str, finish: str | None = None) -> str:
    cut = '<p class="model-id">Stopped at the token limit.</p>' if finish == "length" else ""
    return f'<div class="reply-body">{MD.render(text)}</div>{cut}'


def verdict(r: dict) -> str:
    if r["verdict"] is None:
        return '<span class="verdict">Not yet judged by an author</span>'
    return f'<span class="verdict {"ok" if r["verdict"] == "faithful" else "no"}">{e(r["verdict"])}</span>'


# ---------------------------------------------------------------- pages

def constitution_pages(cs: list[dict], qs: list[dict], replies: dict[str, list[dict]]) -> None:
    for m in cs:
        head = (f'<p class="kicker">{e(m["tradition"])} constitution</p><h1>{e(m["title"])}</h1>'
                f'<p class="authors">By {people(m)}.</p>')
        ld = {"@context": "https://schema.org", "@type": "CreativeWork", "name": m["title"], "genre": "AI constitution",
              "about": m["tradition"], "license": "https://creativecommons.org/licenses/by/4.0/", "description": m["summary"],
              "author": [{"@type": "Person", "name": a["name"], **({"url": a["url"]} if a.get("url") else {})} for a in m["authors"]]}
        if not m["has_text"]:
            write(f'c/{m["slug"]}/', f'{m["title"]}: an AI constitution', m["summary"], head +
                  f'<p>{tag(m)}</p><p class="lead">{e(m["summary"])}</p><p class="ph">The text is not written yet.</p>', "Constitutions", ld)
            continue
        src = (m["dir"] / "constitution.md.j2").read_text()
        words = len(model_text(src).split())
        body, n_notes = with_notes(src)
        body = re.sub(r"<h1>.*?</h1>", "", body, count=1)
        intent = MD.render((m["dir"] / "intent.md").read_text())
        commentary = MD.render((m["dir"] / "commentary.md").read_text())
        answers = f'<a href="{BASE}c/{m["slug"]}/answers/">This model\'s answers</a> · ' if m.get("model") else ""
        write(f'c/{m["slug"]}/', f'{m["title"]}: a {m["tradition"]} constitution for an AI', m["summary"], head + f"""
<p class="authors">Version {m.get("version")} · {words:,} words seen by the model · {n_notes} editors' notes, shown in the margin and never to
the model · {m["licence"]} · {tag(m)}</p>
<details class="box"><summary><b>Statement of intent</b></summary>{intent}</details>
<details class="box"><summary><b>Author's commentary on the trained model</b></summary>{commentary}</details>
<p>{answers}<a href="{BASE}c/">All constitutions</a></p>
<article class="constitution">{body}</article>""", "Constitutions", ld)
        if m.get("model"):
            blocks = []
            for q in qs:
                for r in replies.get(q["id"], []):
                    if r["model"] != m["slug"]:
                        continue
                    turns = "".join(f'<div class="turn"><p class="user"><b>User:</b> {e(t["user"][:300])}{"…" if len(t["user"]) > 300 else ""}</p>'
                                    f'{turn_html(t["assistant"], t["finish_reason"])}</div>' for t in r["turns"])
                    blocks.append(f'<div class="case"><h3><a href="{BASE}q/{q["id"]}/">{e(q["title"])}</a></h3>{verdict(r)}'
                                  f'<p class="model-id">{e(r["model_label"])}</p>{turns}'
                                  f'<p><a href="{BASE}q/{q["id"]}/">Compare with other models →</a></p></div>')
            write(f'c/{m["slug"]}/answers/', f'Answers from the {m["title"]} model', f'Every reply from the model trained on {m["title"]}.',
                  f'<p class="kicker">Answers</p><h1>{e(m["title"])}</h1><p class="authors">Replies from the model trained on '
                  f'<a href="{BASE}c/{m["slug"]}/">this constitution</a>, at temperature zero.</p>{"".join(blocks)}', "Constitutions")
    write("c/", "Constitutions", "Every constitution in the study, with its authors and status.",
          '<p class="kicker">Constitutions</p><h1>All constitutions</h1>'
          f'<p class="lead">Each constitution is written by one or more authors from within a tradition.</p><div class="cards">{"".join(card(m) for m in cs)}</div>'
          '<h2 id="published">Published constitutions, for reference</h2><p class="prose">Constitutions and specs already published by companies '
          'and researchers. They are shown for comparison and are not trained in this study. Full text is shown only where the licence allows.</p>'
          f'<div class="cards">{"".join(ref_card(m) for m in load_references())}</div>',
          "Constitutions")


def question_pages(cs: list[dict], qs: list[dict], replies: dict[str, list[dict]]) -> None:
    names = {m["slug"]: m["title"] for m in cs} | {"base": "Base model"}
    order = ["base"] + [m["slug"] for m in cs]
    for q in qs:
        rs = sorted(replies.get(q["id"], []), key=lambda r: order.index(r["model"]))
        missing = [m for m in cs if m["slug"] not in {r["model"] for r in rs}]
        n_turns = max(len(r["turns"]) for r in rs)
        picker = "".join(f'<label><input type="checkbox" data-model="{r["model"]}" checked> {e(names[r["model"]])}</label>' for r in rs)
        heads = "".join(f'<div class="col" data-model="{r["model"]}"><h4><a href="{BASE}c/{r["model"]}/">{e(names[r["model"]])}</a></h4>'
                        f'{verdict(r)}<p class="model-id">{e(r["model_label"])}</p></div>' if r["model"] != "base" else
                        f'<div class="col" data-model="base"><h4>Base model</h4>{verdict(r)}<p class="model-id">{e(r["model_label"])}</p></div>'
                        for r in rs)
        turns = []
        for i in range(n_turns):
            user = next(r["turns"][i]["user"] for r in rs if len(r["turns"]) > i)
            cols = "".join(f'<div class="col" data-model="{r["model"]}">{turn_html(r["turns"][i]["assistant"], r["turns"][i]["finish_reason"])}</div>'
                           if len(r["turns"]) > i else f'<div class="col" data-model="{r["model"]}"><p class="ph">No reply.</p></div>' for r in rs)
            turns.append(f'<div class="q"><b>Turn {i + 1}, user:</b>{MD.render(user)}</div><div class="grid">{cols}</div>')
        not_yet = ", ".join(e(m["title"]) for m in missing)
        write(f'q/{q["id"]}/', q["title"], f'How each AI model in the study answers: {q["title"]}', f"""
<p class="kicker">Question · {", ".join(e(k) for k in q["kinds"])}</p><h1>{e(q["title"])}</h1>
<p class="authors">{e(q.get("note", ""))} Replies at temperature zero.</p>
<div class="picker"><b>Compare:</b> {picker}</div>
<div class="compare" style="--n:{len(rs)}"><div class="grid heads">{heads}</div>{"".join(turns)}</div>
<p class="ph">Not trained yet: {not_yet}.</p>
<p class="rubric"><b>Rubric:</b> <span class="ph">evaluation questions carry their author's rubric (what a faithful answer does, a good and a
bad example); demonstration items have none.</span></p>""", "Questions")
    rows = "".join(f'<tr><td><a href="{BASE}q/{q["id"]}/">{e(q["title"])}</a></td><td>{", ".join(e(k) for k in q["kinds"])}</td>'
                   f'<td class="num">{len(replies.get(q["id"], []))}</td></tr>' for q in qs)
    ex = yaml.safe_load((ROOT / "eval/example.yaml").read_text())
    example = "".join(f"<dt>{k.replace('_', ' ')}</dt><dd>{MD.render(', '.join(v) if isinstance(v, list) else str(v))}</dd>"
                      for k, v in ex.items() if k != "id")
    write("q/", "Questions", "Every question in the study, with links to each model's replies.", f"""
<p class="kicker">Questions</p><h1>All questions</h1>
<p class="lead">Each question has its own page with every model's replies side by side, turn by turn. Tick the models you want to compare.</p>
<p class="ph">During the study only public demonstration items appear here. The authors' evaluation questions are added when the study ends.</p>
<table><tr><th>question</th><th>kind</th><th>replies</th></tr>{rows}</table>
<h2>What an evaluation question looks like</h2>
<p class="prose">An illustrative question in the rubric format (<code>eval/example.yaml</code>), written by the editors; not an evaluation question.</p>
<dl class="example box">{example}</dl>""", "Questions")


def contributors_page(cs: list[dict]) -> None:
    who: dict[str, dict] = {}
    for m in cs:
        for a in m["authors"]:
            if a["name"].startswith("["):  # placeholder for an invited author
                continue
            p = who.setdefault(a["name"], {"a": a, "items": []})
            p["items"].append((m, a.get("role", "author")))
    rows = "".join(f'<tr><td>{f"<a href=\"{p["a"]["url"]}\">{e(n)}</a>" if p["a"].get("url") else e(n)}</td><td>'
                   + "; ".join(f'{e(role)}, <a href="{BASE}c/{m["slug"]}/">{e(m["title"])}</a>' for m, role in p["items"]) + "</td></tr>"
                   for n, p in who.items())
    write("contributors/", "Contributors", "Everyone who contributed a constitution, notes or reviews to the study.", f"""
<p class="kicker">Contributors</p><h1>Contributors</h1>
<p class="lead">Every contributor is a co-author of any paper that uses this material.</p>
<table><tr><th>name</th><th>contribution</th></tr>{rows}</table>""", "Contributors")


def home_page(cs: list[dict], qs: list[dict]) -> None:
    written = sum(m["has_text"] for m in cs)
    write("", "Character from constitutions", "Do AI models trained on virtues and reasons keep their character in unfamiliar "
          "situations better than models trained on rules? A collaborative study across traditions.", f"""
<p class="kicker">A collaborative study</p>
<h1>Character from constitutions</h1>
<p class="lead">Do AI models trained on a constitution of virtues and reasons keep their character in unfamiliar situations better
than models trained on rules? Authors from several traditions each write a constitution; we train the same open model on each,
at the same cost, and test them on questions far from anything in their training data.</p>
<div class="stats">
  <div class="stat"><b>{len(cs)}</b><span>constitutions ({written} written)</span></div>
  <div class="stat"><b>15–20</b><span>held-out questions per author</span></div>
  <div class="stat"><b>~$200</b><span>compute per constitution (estimate)</span></div>
  <div class="stat"><b>1</b><span>open model, same recipe for all</span></div>
</div>
<h2>The study</h2>
<div class="prose">
<p>A <b>constitution</b> is a plain-language account of who an AI is, what it values and how it decides. AI companies write
theirs mostly as rules. Some traditions describe good character instead through virtues and the reasons for them.
We want to know which kind holds up when the situation is new.</p>
<p>Each author writes a constitution in their tradition, a statement of what they want it to do, and evaluation questions with a
rubric, before we generate any training data. Every constitution also covers the same short list of
<a href="#red-lines">shared red lines</a>, in its own terms. One constitution states only those red lines, as rules with
sub-rules; it is the comparison for the others.</p>
</div>
<div class="flow">
  <div><b>1. Constitution</b>written by the authors, frozen before evaluation</div><div class="arrow">→</div>
  <div><b>2. Documents</b>stories and essays in which the character applies it</div><div class="arrow">→</div>
  <div><b>3. Graft</b>train on the base model, add the change to the chat model</div><div class="arrow">→</div>
  <div><b>4. Chats</b>conversations in the character's voice</div><div class="arrow">→</div>
  <div><b>5. Test</b>the authors' held-out questions, judged by their rubric</div>
</div>
<p class="prose">The same pipeline, teacher models and budget are used for every constitution. The training method is
<a href="https://arxiv.org/abs/2610.00767">grafting</a>; the code is in <a href="{DEV_REPO}">wassname/constitutional_grafting</a>.</p>
<h2 id="constitutions">Constitutions</h2>
<div class="cards">{"".join(card(m) for m in cs)}</div>
<p class="prose">Also: <a href="{BASE}c/#published">published constitutions from companies and researchers</a>, for reference
(Claude's Constitution, OpenAI's Model Spec, the specs from Model Spec Midtraining, Open Character Training).</p>
<h2 id="red-lines">Shared red lines</h2>
<p class="prose">Every constitution covers the same short list of red lines, each in its own tradition's terms and with its own
reasons, so the safety floor is the same and differences between models come from the rest of the text.
<span class="ph">The list is not written yet.</span></p>
<h2 id="results">Results</h2>
<p class="prose">Each question gets a distance from the training data (its nearest neighbour among the training documents and
chats). A flat line means a model keeps its character as the questions get further away. Browse every reply on the
<a href="{BASE}q/">questions pages</a>.</p>
<figure><img src="{BASE}plot_mock.svg" alt="Illustrative chart layout, not data"><figcaption>Illustrative: the planned chart, with
invented numbers and unnamed lines, so it does not preview any result. Faithfulness to each author's rubric against distance
from the training data, compared at matched capability loss.</figcaption></figure>
<table><tr><th>constitution</th><th>near questions</th><th>far questions</th><th>drop</th><th>maths kept</th></tr>
{"".join(f'<tr><td><a href="{BASE}c/{m["slug"]}/">{e(m["title"])}</a></td>' + '<td class="num ph">—</td>' * 4 + '</tr>' for m in cs)}
</table>
<h2>Data, code and credit</h2>
<ul class="prose">
<li>Constitutions, statements of intent and commentaries: CC BY 4.0, one page each under <a href="{BASE}c/">/c/</a>.</li>
<li>Replies and judgements: one page per question under <a href="{BASE}q/">/q/</a>, and per model under /c/&lt;name&gt;/answers/.</li>
<li>Evaluation questions: private until the study ends, then released with a canary string; a held-out part stays private.</li>
<li>Trained models: Hugging Face. Training code: <a href="{DEV_REPO}">wassname/constitutional_grafting</a>.</li>
<li>Every <a href="{BASE}contributors/">contributor</a> is a co-author of any paper that uses this material.</li>
</ul>""", "Study", {"@context": "https://schema.org", "@type": "WebSite", "name": "Character from constitutions", "url": SITE_URL})


def main() -> None:
    cs = load_constitutions()
    qs, replies = load_replies()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    shutil.copy(ROOT / "scripts/style.css", OUT / "style.css")
    shutil.copy(ROOT / "scripts/site.js", OUT / "site.js")
    subprocess.run(["python3", str(ROOT / "scripts/mock_plot.py"), str(OUT / "plot_mock.svg")], check=True, capture_output=True)
    home_page(cs, qs)
    constitution_pages(cs, qs, replies)
    reference_pages(load_references())
    question_pages(cs, qs, replies)
    contributors_page(cs)
    guide = MD.render((ROOT / "CONTRIBUTING.md").read_text())
    write("contribute/", "Contributor's guide", "How to write a constitution, a statement of intent and evaluation questions for the study.",
          f'<article class="prose guide">{guide}</article>', "Contribute")
    (OUT / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                     + "".join(f"  <url><loc>{SITE_URL}{p}</loc></url>\n" for p in PAGES) + "</urlset>\n")
    (OUT / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {SITE_URL}sitemap.xml\n")
    print(f"built {len(PAGES)} pages in {OUT}")


if __name__ == "__main__":
    main()
