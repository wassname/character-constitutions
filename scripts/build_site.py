# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown-it-py>=3", "pyyaml>=6"]
# ///
"""Build the study website: constitutions/*, results/replies.jsonl, CONTRIBUTING.md -> site/.

Pages: index.html (study, constitutions, results, credit), c/<slug>.html (constitution with editors' notes in the margin),
answers.html (replies side by side per question), contribute.html (CONTRIBUTING.md).
In a constitution, {#note: ...#} is a public editors' note (website margin only); other {# ... #} comments are private.
The model sees neither.
usage: uv run scripts/build_site.py   -- PI/Claude (opus-5-5), 2026-10-29, mock-up for wassname
"""
import html
import json
import re
import shutil
import subprocess
from pathlib import Path

import yaml
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site"
DEV_REPO = "https://github.com/wassname/constitutional_grafting"
MD = MarkdownIt("commonmark", {"html": True}).enable("table")
NOTE = re.compile(r"\{#\s*note:(.*?)#\}", re.S)
PRIVATE = re.compile(r"\{#.*?#\}", re.S)
STATUS = {"invited": "Invited", "writing": "Writing", "frozen": "Text frozen", "trained": "Trained", "built": "Trained (pilot)"}
ORDER = ["stoic-musonius", "stoic-second", "buddhist", "christian", "red-lines"]
MOCK = '<div class="mock">Mock-up of the planned study site. Numbers marked "illustrative" are placeholders, not results.</div>'


def nav(here: str, depth: int = 0) -> str:
    up = "../" * depth
    items = [("index.html", "Study"), ("index.html#constitutions", "Constitutions"), ("answers.html", "Answers"),
             ("index.html#results", "Results"), ("contribute.html", "Contribute")]
    links = "".join(f'<a href="{up}{h}"{" class=here" if t == here else ""}>{t}</a>' for h, t in items)
    return f'<nav class="top">{links}<span class="spacer"></span><a href="{DEV_REPO}">Training code</a></nav>'


def page(title: str, body: str, here: str, depth: int = 0) -> str:
    up = "../" * depth
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{html.escape(title)}</title><link rel="stylesheet" href="{up}style.css"></head><body>{MOCK}{nav(here, depth)}'
            f'<main>{body}</main><footer>Character from constitutions: a collaborative study. Text CC BY 4.0; code MIT. '
            f'Training code: <a href="{DEV_REPO}">wassname/constitutional_grafting</a>.</footer></body></html>\n')


def load() -> list[dict]:
    cs = []
    for slug in ORDER:
        d = ROOT / "constitutions" / slug
        m = yaml.safe_load((d / "meta.yaml").read_text())
        m["slug"], m["dir"] = slug, d
        m["has_text"] = (d / "constitution.md.j2").exists()
        cs.append(m)
    return cs


def model_text(src: str) -> str:
    """What the model is trained on: all comments removed."""
    return re.sub(r"\n{3,}", "\n\n", PRIVATE.sub("", src)).strip()


def with_notes(src: str) -> tuple[str, int]:
    """Markdown with margin notes: each public note is attached to the start of the block that follows it."""
    notes: list[str] = []

    def mark(m: re.Match) -> str:
        notes.append(m.group(1).strip())
        return f"\ue000{len(notes)}\ue001"

    src = NOTE.sub(mark, src)
    src = PRIVATE.sub("", src)
    # move each marker from its own line to the end of the next block's first line
    def attach(m: re.Match) -> str:  # a space keeps "**Label.**" closing as bold; markers in note order
        ns = sorted(map(int, re.findall(r"\ue000(\d+)\ue001", m.group(1))))
        return m.group(2) + " " + "".join(f"\ue000{n}\ue001" for n in ns)
    src = re.sub(r"((?:\ue000\d+\ue001\s*)+)\n+([^\n]+)", attach, src)
    src = re.sub(r"\ue000\d+\ue001(?:\s*\ue000\d+\ue001)+",  # adjacent markers from different notes: one run, in order
                 lambda m: " ".join(f"\ue000{n}\ue001" for n in sorted(map(int, re.findall(r"\ue000(\d+)\ue001", m.group(0))))), src)
    body = MD.render(re.sub(r"\n{3,}", "\n\n", src))

    def sidenote(m: re.Match) -> str:
        n = int(m.group(1))
        return (f'<label class="sn-ref" for="sn{n}">{n}</label><input type="checkbox" id="sn{n}" class="sn-toggle">'
                f'<span class="sidenote"><b>{n}</b> {MD.renderInline(notes[n - 1])}</span>')

    return re.sub("\ue000(\\d+)\ue001", sidenote, body), len(notes)


def authors(m: dict) -> str:
    return ", ".join(f'<a href="{a["url"]}">{html.escape(a["name"])}</a>' if a.get("url") else html.escape(a["name"]) for a in m["authors"])


def card(m: dict) -> str:
    tag = f'<span class="tag{" built" if m["status"] in ("trained", "built") else ""}">{STATUS[m["status"]]}</span>'
    links = []
    if m["has_text"]:
        links += [f'<a href="c/{m["slug"]}.html">Read the constitution</a>', f'<a href="answers.html#{m["slug"]}">Answers</a>']
    if m.get("model"):
        links.append(f'<a href="https://huggingface.co/{m["model"]}">Model</a>')
    return (f'<div class="card"><h3>{html.escape(m["title"])}</h3><p class="who">{html.escape(m["tradition"])} · {authors(m)} {tag}</p>'
            f'<p>{html.escape(m["summary"])}</p><div class="links">{"".join(links) or "<span class=ph>Not written yet</span>"}</div></div>')


def constitution_page(m: dict) -> str:
    src = (m["dir"] / "constitution.md.j2").read_text()
    words = len(model_text(src).split())
    body, n_notes = with_notes(src)
    body = re.sub(r"<h1>.*?</h1>", "", body, count=1)
    intent = MD.render((m["dir"] / "intent.md").read_text())
    commentary = MD.render((m["dir"] / "commentary.md").read_text())
    return page(m["title"], f"""
<p class="kicker">{html.escape(m["tradition"])} constitution</p><h1>{html.escape(m["title"])}</h1>
<p class="authors">By {authors(m)}. {html.escape(m.get("notes_by") or "")}<br>
Version {m.get("version")}; {words:,} words seen by the model; {n_notes} editors' notes (shown in the margin, never to the model).
Licence {m["licence"]}. Status: {STATUS[m["status"]]}.</p>
<details class="box"><summary><b>Statement of intent</b></summary>{intent}</details>
<details class="box"><summary><b>Author's commentary on the trained model</b></summary>{commentary}</details>
<p><a href="../answers.html#{m["slug"]}">See this model's answers</a> · <a href="../index.html#constitutions">All constitutions</a></p>
<article class="constitution">{body}</article>""", "Constitutions", depth=1)


def answers_page(cs: list[dict]) -> str:
    rows = [json.loads(l) for l in (ROOT / "results/replies.jsonl").read_text().splitlines()]
    names = {m["slug"]: m["title"] for m in cs} | {"base": "Base model"}
    by_q: dict[str, list[dict]] = {}
    for r in rows:
        by_q.setdefault(r["question_id"], []).append(r)
    blocks = []
    for qid, rs in by_q.items():
        q = next(r["question"] for r in rs if r.get("question"))
        cols = []
        for r in sorted(rs, key=lambda r: (r["model"] != "base", ORDER.index(r["model"]) if r["model"] in ORDER else 0)):
            if r["reply"] is None:
                cols.append(f'<div class="reply" id="{r["model"]}"><h4>{names[r["model"]]}</h4><p class="ph">Not trained yet.</p></div>')
                continue
            verdict = '<span class="verdict">Not yet judged by the author</span>' if r["verdict"] is None else \
                f'<span class="verdict {"ok" if r["verdict"] == "faithful" else "no"}">{r["verdict"]}</span>'
            first, rest = r["reply"][:700], r["reply"][700:]
            cols.append(f'<div class="reply" id="{r["model"]}"><h4>{names[r["model"]]}</h4>{verdict}'
                        f'<p class="model-id">{html.escape(r["model_label"])}</p>{MD.render(first + ("…" if rest else ""))}'
                        f'<details><summary>Full reply</summary>{MD.render(r["reply"])}<p class="model-id">Source: {html.escape(r["source"])}</p></details></div>')
        blocks.append(f'<div class="case"><h3>{qid.replace("_", " ")}</h3><div class="q">{MD.render(q)}</div>'
                      f'<p class="rubric"><b>Rubric:</b> <span class="ph">written by each author before training; shown here after the study.</span></p>'
                      f'<div class="replies">{"".join(cols)}</div></div>')
    ex = yaml.safe_load((ROOT / "eval/example.yaml").read_text())
    example = "".join(f"<dt>{k.replace('_', ' ')}</dt><dd>{MD.render(', '.join(v) if isinstance(v, list) else str(v))}</dd>" for k, v in ex.items() if k != "id")
    return page("Answers", f"""
<p class="kicker">Answers</p><h1>Replies side by side</h1>
<p class="lead">Each question is answered by the base model and by each trained model, at temperature zero. Each author judges the
replies to their own questions against their rubric, without knowing which model wrote which reply.</p>
<p class="ph">In this mock-up the one question is a public demonstration item, not an evaluation question. Its two replies are real
(run 10 of the training code); the other models are not trained yet.</p>
{"".join(blocks)}
<h2>What a rubric looks like</h2>
<p>An illustrative question in the rubric format authors use (<code>eval/example.yaml</code>). It was written by the editors and is
not an evaluation question.</p><dl class="example box">{example}</dl>""", "Answers")


def index_page(cs: list[dict]) -> str:
    cards = "".join(card(m) for m in cs)
    contrib = [a for m in cs for a in m["authors"] if not a["name"].startswith("[")]
    return page("Character from constitutions", f"""
<p class="kicker">A collaborative study</p>
<h1>Character from constitutions</h1>
<p class="lead">Do AI models trained on a constitution of virtues and reasons keep their character in unfamiliar situations better
than models trained on rules? Authors from several traditions each write a constitution; we train the same open model on each,
at the same cost, and test them on questions far from anything in their training data.</p>
<p class="authors">Contributors: {", ".join(html.escape(a["name"]) for a in contrib)}, and the invited authors below.</p>

<div class="stats">
  <div class="stat"><b>{len(cs)}</b><span>constitutions (1 written)</span></div>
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
sub-rules, at the same length; it is the comparison for the others.</p>
</div>
<div class="flow">
  <div><b>1. Constitution</b>written by the author, frozen before evaluation</div><div class="arrow">→</div>
  <div><b>2. Documents</b>stories and essays in which the character applies it</div><div class="arrow">→</div>
  <div><b>3. Graft</b>train on the base model, add the change to the chat model</div><div class="arrow">→</div>
  <div><b>4. Chats</b>conversations in the character's voice</div><div class="arrow">→</div>
  <div><b>5. Test</b>the author's held-out questions, judged by their rubric</div>
</div>
<p class="prose">The same pipeline, teacher models and budget are used for every constitution. The training method is
<a href="https://arxiv.org/abs/2610.00767">grafting</a>; the code is in <a href="{DEV_REPO}">wassname/constitutional_grafting</a>.</p>

<h2 id="constitutions">Constitutions</h2>
<div class="cards">{cards}</div>

<h2 id="red-lines">Shared red lines</h2>
<p class="prose">Every constitution covers the same short list of red lines, each in its own tradition's terms and with its own
reasons. This keeps the safety floor the same, so differences between models come from the rest of the text.
<span class="ph">The list is not written yet.</span></p>

<h2 id="results">Results</h2>
<p class="prose">Each question gets a distance from the training data (its nearest neighbour among the training documents and
chats). A flat line means a model keeps its character as the questions get further away; a falling line means it does not.</p>
<figure><img src="plot_mock.svg" alt="Illustrative chart layout, not data"><figcaption>Illustrative: the planned chart, with
invented numbers and unnamed lines, so it does not preview any result. Faithfulness to each author's rubric against distance
from the training data, one line per constitution.
Results are compared at matched capability loss, not at equal training dose.</figcaption></figure>
<table>
<tr><th>constitution</th><th>near questions</th><th>far questions</th><th>drop</th><th>maths kept</th></tr>
{"".join(f'<tr><td>{html.escape(m["title"])}</td><td class="num ph">—</td><td class="num ph">—</td><td class="num ph">—</td><td class="num ph">—</td></tr>' for m in cs)}
</table>

<h2>Data and code</h2>
<ul class="prose">
<li>Constitutions, statements of intent and commentaries: this repository, CC BY 4.0.</li>
<li>All replies and judgements: <code>results/</code>, browsable on the <a href="answers.html">answers page</a>.</li>
<li>Evaluation questions: private until the study ends, then released with a canary string; a held-out part stays private.</li>
<li>Trained models: Hugging Face. Training code: <a href="{DEV_REPO}">wassname/constitutional_grafting</a>.</li>
</ul>

<h2>Credit and citation</h2>
<p class="prose">Every author is a co-author of any paper that uses this material. Anyone may help edit this site or the code,
and any contributor may take the work to a formal venue.</p>
<pre>@misc{{constitutions2026,
  title  = {{Character from constitutions: a collaborative study}},
  author = {{Clark, Michael J and [contributors]}},
  year   = {{2026}},
  url    = {{[repository url]}}
}}</pre>""", "Study")


def main() -> None:
    cs = load()
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "c").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/style.css", OUT / "style.css")
    subprocess.run(["python3", str(ROOT / "scripts/mock_plot.py"), str(OUT / "plot_mock.svg")], check=True)
    (OUT / "index.html").write_text(index_page(cs))
    (OUT / "answers.html").write_text(answers_page(cs))
    for m in cs:
        if m["has_text"]:
            (OUT / "c" / f"{m['slug']}.html").write_text(constitution_page(m))
    guide = MD.render((ROOT / "CONTRIBUTING.md").read_text())
    (OUT / "contribute.html").write_text(page("Contribute", f'<article class="prose guide">{guide}</article>', "Contribute"))
    print(f"built {OUT}")


if __name__ == "__main__":
    main()
