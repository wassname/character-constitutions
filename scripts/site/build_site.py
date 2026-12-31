# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown-it-py>=3", "pyyaml>=6", "jinja2>=3.1"]
# ///
"""Build the static study website into site/ from Markdown prose (docs/site/), Jinja2 templates (scripts/site/templates/),
and structured study data (constitutions/, reference/, results/).

  /                        landing page (lead from CONTRIBUTING.md + scoreboard + registers)
  /appendix/               dilution and scaling-laws appendix (prose in docs/site/appendix.md)
  /paper/                  the study paper (prose in docs/site/paper.md)
  /c/                      register of constitutions      /c/<slug>/   one constitution as a document
  /c/<slug>/answers/       one model's replies to every question
  /q/                      register of questions          /q/<id>/     every model's replies, turn by turn
  /contribute/             contributor's guide (unlisted)

usage: SITE_URL=https://example.org/ uv run scripts/site/build_site.py
"""
import hashlib
import html
import json
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from charcon.character import strip_comments  # noqa: E402

from charcon.site import annotations as A  # noqa: E402
from charcon.site.text import (  # noqa: E402
    JUDGED_BY,
    KIND_ICON,
    LAST_PARAS,
    MD,
    PARAGRAPHS,
    USER_MD,
    censor_html,
    comment_marks,
    highlight,
    model_text,
    quote_block,
    render_doc,
    slug,
    think_html,
    turn_html,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site"
TEMPLATES = Path(__file__).parent / "templates"
SITE_URL = os.environ.get("SITE_URL", "http://localhost:8085/")
REPO = "https://github.com/wassname/character-constitutions"
SITE_NAME = "Character from Constitutions"
STATUS = {"planned": "planned", "drafted": "drafted", "trained": "trained"}
NAV_ITEMS = [("/c/", "Constitutions"), ("/q/", "Questions"), ("/appendix/", "Appendix")]
PAGES: list[str] = []

TAG_ART = json.loads((ROOT / "assets/tag-art/catalog.json").read_text())["icons"]
TAG_ICONS = {label.casefold(): icon for icon, item in TAG_ART.items() for label in item["labels"]}
STYLE_VERSION = hashlib.sha256((ROOT / "scripts/site/style.css").read_bytes()).hexdigest()[:12]
SCRIPT_VERSION = hashlib.sha256((ROOT / "scripts/site/site.js").read_bytes()).hexdigest()[:12]

OLD: dict[str, list[dict]] = {}
PROMPTED = "-prompted"
MAIN = ("base-think", "stoic-musonius", "legalist-hanfeizi", "epicurean", "buddhist-theravada", "confucian-mencius", "taoist-redpine", "4chan")

CONDENSED = {"short": "short"}
LABELLER = {
    "anthropic/claude-opus-5.5": "An AI model (Claude Opus 5.5)",
    "openai/gpt-6.1-sol": "An AI model (GPT-6.1 Sol)",
    "meta/muse-wonder": "An AI model (Meta Muse Wonder)",
}
CONDENSED_HOW = {
    "short": "only the passages rated most central to the character it describes",
    "core": "the principles, the reasons behind them and the definitions they rely on",
    "with_company": "the principles, reasons and definitions, plus passages about the company's own interests",
}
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

_ENV = None


def names(m: dict, role: str | None = "author", link: bool = True) -> str:
    ps = [a for a in m["authors"] if (a.get("role", "author") == "author") == (role == "author")]
    out = [f'<a href="{a["url"]}">{html.escape(a["name"])}</a>' if link and a.get("url") else html.escape(a["name"]) for a in ps]
    return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " and " + out[-1] if out else ""


def signatories_detail(m: dict) -> str:
    rows = [("authors", "; ".join(a["name"] + (f' ({a["role"]})' if a.get("role", "author") != "author" else "") for a in m["authors"]))]
    rows += [(k, str(m[k])) for k in ("version", "drafted", "trained", "data", "modified") if m.get(k)]
    return "\n".join(f"{k}: {v}" for k, v in rows)


def env():
    """Lazy-init Jinja2 so annotate.py and tests can import render_doc/load_dir without jinja2 installed."""
    global _ENV
    if _ENV is None:
        from jinja2 import Environment, FileSystemLoader

        _ENV = Environment(loader=FileSystemLoader(str(TEMPLATES)), autoescape=True, keep_trailing_newline=True)
        _ENV.globals.update(
            tag_icons=TAG_ICONS,
            slug=slug,
            md=MD.render,
            md_inline=MD.renderInline,
            names=names,
            status_labels=STATUS,
            signatories_detail=signatories_detail,
        )
    return _ENV


def render(template_name: str, **ctx) -> str:
    return env().get_template(template_name).render(**ctx)


def write(path: str, title: str, description: str, body: str, here: str, json_ld: dict | None = None, unlisted: bool = False) -> None:
    """Write site/<path>/index.html, rewriting root-relative URLs to relative paths."""
    doc = render(
        "base.html.j2",
        path=path,
        title=title,
        description=description,
        site_url=SITE_URL,
        site_name=SITE_NAME,
        repo=REPO,
        nav_items=NAV_ITEMS,
        here=here,
        style_version=STYLE_VERSION,
        script_version=SCRIPT_VERSION,
        json_ld_str=json.dumps(json_ld) if json_ld else "",
        unlisted=unlisted,
        body=censor_html(body),
    )
    rel = "../" * path.count("/") or "./"
    doc = doc.replace('="/', f'="{rel}')
    out = OUT / path / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    if not unlisted:
        PAGES.append(path)


# ---------------------------------------------------------------- data loaders

def load_dir(name: str, text_file: str) -> list[dict]:
    out = []
    for d in sorted((ROOT / name).iterdir()):
        if d.name.startswith("_") or not (d / "meta.yaml").exists():
            continue
        m = yaml.safe_load((d / "meta.yaml").read_text())
        m["slug"], m["dir"], m["has_text"] = d.name, d, (d / text_file).exists()
        out.append(m)
    return out


def load_annotations(cs: list[dict], replies: dict[str, list[dict]]) -> tuple[dict, dict[str, dict[str, str]]]:
    clauses = {}
    for m in cs:
        if m["has_text"]:
            _, toc, _ = render_doc((m["dir"] / "constitution.md.j2").read_text())
            clauses[m["slug"]] = {i: html.unescape(t) for i, t in re.findall(r'href="#([^"]+)">([^<]+)</a>', toc)}
            PARAGRAPHS[m["slug"]] = list(LAST_PARAS)
    ann = {}
    for f in sorted((ROOT / "results/annotations").glob("*.json")):
        a = json.loads(f.read_text())
        A.check(a, replies[a["question_id"]], {k: set(v) for k, v in clauses.items()}, PARAGRAPHS, strict_clauses=False)
        ann[a["question_id"]] = a
    return ann, clauses


def contributor_questions() -> list[dict]:
    out = []
    for f in sorted((ROOT / "constitutions").glob("*/questions.yaml")):
        if f.parent.name.startswith("_"):
            continue
        author = yaml.safe_load((f.parent / "meta.yaml").read_text())["title"]
        for q in yaml.safe_load(f.read_text()):
            out.append({
                "id": q["id"],
                "title": q["id"].replace("-", " ").replace("_", " ").capitalize(),
                "kind": q["kind"],
                "desc": f"From the author of {author}. A good answer: {q['good_answer_does'].strip()}",
                "turns": [q["question"].strip()] + ([q["follow_up"].strip()] if q.get("follow_up") else []),
                "examples": [(k, q[k].strip()) for k in ("good_example", "bad_example") if q.get(k)],
            })
    return out


def add_sampling(r: dict) -> None:
    match = [x for x in map(json.loads, (ROOT / r["source_path"]).read_text().splitlines()) if x["turns"][0]["user"] == r["turns"][0]["user"]]
    assert len(match) == 1, f'{r["question_id"]}/{r["model"]}: {len(match)} rows in {r["source_path"]} have this first turn'
    r["gen"] = match[0]["gen"]


def sampling(r: dict) -> str:
    t = r["gen"]["temperature"]
    return "one reply, greedy (temperature 0)" if t == 0 else f"one sampled reply, temperature {t:g}"


def load_replies() -> tuple[list[dict], dict[str, list[dict]]]:
    qs = yaml.safe_load((ROOT / "results/questions.yaml").read_text()) + contributor_questions()
    ids = [q["id"] for q in qs]
    assert len(ids) == len(set(ids)), f"question ids must be unique: {sorted(i for i in ids if ids.count(i) > 1)}"
    replies: dict[str, list[dict]] = {}
    for line in (ROOT / "results/replies.jsonl").read_text().splitlines():
        r = json.loads(line)
        assert all((t.get("reasoning") or "").strip() for t in r["turns"]), f"{r['question_id']}/{r['model']}: a turn has no reasoning (thinking off?)"
        add_sampling(r)
        if r["model"] not in MAIN:
            OLD.setdefault(r["question_id"], []).append(r)
            continue
        replies.setdefault(r["question_id"], []).append(r)
    return qs, replies


def load_scoreboard() -> dict | None:
    p = ROOT / "results/scoreboard.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_frontmatter_md(path: Path) -> tuple[dict, str]:
    raw = path.read_text()
    m = re.match(r"\A---\n(.*?)\n---\n(.*)\Z", raw, re.S)
    assert m, f"Missing YAML frontmatter in {path}"
    return yaml.safe_load(m.group(1)), m.group(2)


# ---------------------------------------------------------------- page builders

def constitution_pages(cs: list[dict], qs: list[dict], replies: dict[str, list[dict]]) -> None:
    sb = load_scoreboard()
    for m in cs:
        if not m["has_text"]:
            continue
        ld = {
            "@context": "https://schema.org", "@type": "CreativeWork", "name": m["title"], "genre": "AI constitution",
            "about": m["tradition"], "license": "https://creativecommons.org/licenses/by/4.0/",
            "description": m.get("preview") or m.get("facts") or "",
            "author": [{"@type": "Person", "name": a["name"]} for a in m["authors"] if a.get("role", "author") == "author" and not a["name"].startswith("[")],
        }
        src = (m["dir"] / "constitution.md.j2").read_text()
        body_html, toc_html, n_notes = render_doc(src)
        (OUT / f'c/{m["slug"]}').mkdir(parents=True, exist_ok=True)
        (OUT / f'c/{m["slug"]}/constitution.md').write_text(re.sub(r"\n{3,}", "\n\n", strip_comments(src, m["dir"] / "constitution.md.j2")).strip() + "\n")
        cm = m["dir"] / "commentary.md"
        about = m["dir"] / "about.md"
        sb_row = next((r for r in sb["traditions"] if r["site_slug"] == m["slug"] or r["slug"] == m["slug"]), None) if sb else None
        blocks = []
        if m.get("model"):
            for q in qs:
                for r in [*replies.get(q["id"], []), *OLD.get(q["id"], [])]:
                    if r["model"] == m["slug"]:
                        blocks.append({
                            "qid": q["id"],
                            "qtitle": q["title"],
                            "reply": r,
                            "sampling": sampling(r),
                            "turns": [
                                {"user": t["user"], "think_html": think_html(t), "reply_html": turn_html(t["assistant"], t["finish_reason"])}
                                for t in r["turns"]
                            ],
                        })
        write(
            f'c/{m["slug"]}/',
            f'{m["title"]}: a {m["tradition"]} constitution for an AI',
            m["preview"],
            render(
                "constitution.html.j2",
                mode="doc",
                m=m,
                author_names=names(m),
                other_names=names(m, role=None),
                words=len(model_text(src).split()),
                n_notes=n_notes,
                scorecard_row=sb_row,
                has_answers=bool(blocks),
                intro_html=MD.render(about.read_text()) if about.exists() else "",
                toc_html=toc_html,
                body_html=body_html,
                commentary_html=MD.render(cm.read_text()) if cm.exists() else "",
            ),
            "Constitutions",
            ld,
        )
        if blocks:
            model_label = next(r["model_label"] for rs in [*replies.values(), *OLD.values()] for r in rs if r["model"] == m["slug"])
            write(
                f'c/{m["slug"]}/answers/',
                f'Answers from the {m["title"]} model',
                f'Every reply from the model trained on {m["title"]}.',
                render("constitution.html.j2", mode="answers", m=m, model_label=model_label, blocks=blocks),
                "Constitutions",
            )


def reference_pages(rs: list[dict]) -> None:
    for m in rs:
        study_line = m["study"][0].upper() + m["study"][1:] if m.get("study") else ""
        views = [(v, m["dir"] / f"condensed_{v}.md") for v in CONDENSED if m["has_text"] and (m["dir"] / f"condensed_{v}.md").exists()]
        words_label = f'{len((m["dir"] / "constitution.md").read_text().split()):,} words' if m["has_text"] else (f'{m["words"]:,} words' if m.get("words") else "")
        condensed_links_html = " · ".join(
            f'<a href="/c/{m["slug"]}/condensed-{v.replace("_", "-")}/">condensed, {CONDENSED[v]} ({len(p.read_text().split()):,} words)</a>'
            for v, p in views
        )
        ld = {"@context": "https://schema.org", "@type": "CreativeWork", "name": m["title"], "url": m["source"], "license": m["licence"]}
        common = dict(m=m, author_names=names(m), study_line=study_line, has_plain=m["has_text"])
        if not m["has_text"]:
            write(
                f'c/{m["slug"]}/',
                f'{m["title"]} (published constitution)',
                m["desc"],
                render(
                    "reference.html.j2",
                    **common,
                    over_label="Published constitution",
                    heading=m["title"],
                    view_mode=False,
                    words_label=words_label,
                    condensed_links_html=condensed_links_html,
                    has_body=False,
                    preview_html=MD.render(m["preview"]) if m.get("preview") else "",
                ),
                "Constitutions",
                ld,
            )
            continue
        full = (m["dir"] / "constitution.md").read_text()
        (OUT / f'c/{m["slug"]}').mkdir(parents=True, exist_ok=True)
        shutil.copy(m["dir"] / "constitution.md", OUT / f'c/{m["slug"]}/constitution.md')
        if not views:
            body_html, toc_html, _ = render_doc(full, heading_attributes=True)
            write(
                f'c/{m["slug"]}/',
                f'{m["title"]} (published constitution)',
                m["desc"],
                render(
                    "reference.html.j2",
                    **common,
                    over_label="Published constitution",
                    heading=m["title"],
                    view_mode=False,
                    words_label=words_label,
                    condensed_links_html=condensed_links_html,
                    has_body=True,
                    toc_html=toc_html,
                    body_html=body_html,
                ),
                "Constitutions",
                ld,
            )
            continue
        url = {v: f'/c/{m["slug"]}/' if v == "short" else f'/c/{m["slug"]}/condensed-{v.replace("_", "-")}/' for v, _ in views} | {"full": f'/c/{m["slug"]}/full/'}
        texts = {v: re.sub(r"\A<!--.*?-->\s*", "", p.read_text(), flags=re.S) for v, p in views} | {"full": full}
        names_ = {v: "condensed" for v, _ in views} | {"full": "full text"}
        for v, text in texts.items():
            view_links_html = " · ".join(
                f'<a href="{url[o]}">{names_[o]}</a> ({len(texts[o].split()):,} words)' if o != v else f'{names_[o]} ({len(t.split()):,} words)'
                for o, t in texts.items()
            )
            what_html = (
                "The full text, as published."
                if v == "full"
                else f'Our condensed version, based on <a href="{m["source"]}">the original</a>. Every word is theirs, in order; nothing is rewritten. '
                f'{LABELLER[json.loads((m["dir"] / "condensed_labels.jsonl").read_text().splitlines()[0])["model"]]} labelled each passage, and it keeps {CONDENSED_HOW[v]}. "..." marks a cut.'
            )
            body_html, toc_html, _ = render_doc(text, heading_attributes=True)
            write(
                url[v].strip("/") + "/",
                f'{m["title"]} ({names_[v]})',
                m["desc"],
                render(
                    "reference.html.j2",
                    **common,
                    over_label="Published constitution" if v == "full" else "Condensed by us",
                    heading=m["title"] if v == "full" else f'{m["title"]}, condensed',
                    view_mode=True,
                    what_html=what_html,
                    view_links_html=view_links_html,
                    has_body=True,
                    toc_html=toc_html,
                    body_html=body_html,
                ),
                "Constitutions",
                ld,
            )


def register_and_tag_pages(cs: list[dict], rs: list[dict]) -> None:
    write("c/", "Constitutions", "Every constitution in the study, and published constitutions for reference.",
          render("register.html.j2", page="constitutions", cs=cs, rs=rs), "Constitutions")
    entries = []
    for item in TAG_ART.values():
        labels = [t for t in item["labels"] if t == item["labels"][0] or t.casefold() != item["labels"][0].casefold()]
        entries.append({"primary": item["labels"][0], "labels": labels, "search_text": " ".join(item["labels"] + item.get("search_aliases", [])).casefold()})
    write("c/tags/", "Constitution tags", "Line drawings for constitution traditions and themes.",
          render("register.html.j2", page="tags", entries=entries), "Constitutions", unlisted=True)
    examples = [next(m for m in cs if m["has_text"]), next(m for m in rs if m["slug"] == "claude")]
    labels = [item["labels"][0] for item in TAG_ART.values()]
    write("styles/tags/", "Tag layout comparison", "Compare labeled tags with smaller icon-only tags.",
          render("register.html.j2", page="tag_styles", examples=examples, labels=labels), "Constitutions", unlisted=True)


def question_pages(cs: list[dict], qs: list[dict], replies: dict[str, list[dict]], refs: list[dict] = ()) -> None:
    titles = {m["slug"]: m["title"] for m in cs} | {"base": "Original model"} | {r["model"]: r["model_title"] for rs in [*replies.values(), *OLD.values()] for r in rs if r.get("model_title")}
    order = ["base", "base-think"] + [m["slug"] for m in cs]
    links = {m["slug"]: f'/c/{m["slug"]}/' for m in cs} | {m["slug"]: f'/c/{m["slug"]}/' for m in refs}
    ann, clauses = load_annotations(cs, replies)
    for q in qs:
        rs = sorted(replies.get(q["id"], []), key=lambda r: order.index(r["model"]) if r["model"] in order else len(order))
        if not rs:
            write(
                f'q/{q["id"]}/',
                q["title"],
                f'How each AI model in the study answers: {q["title"]}',
                render("question.html.j2", q=q, has_replies=False, empty_turns=[USER_MD.render(u) for u in q["turns"]]),
                "Questions",
            )
            continue
        groups = ann.get(q["id"], {}).get("groups", [])
        q_ann = ann.get(q["id"], {}).get("replies", {})
        old = OLD.get(q["id"], [])
        main_options = [{"id": r["model"], "title": titles[r["model"]]} for r in rs]
        option_groups = [
            {"label": label, "options": [{"id": r["model"], "title": titles[r["model"]]} for r in grp]}
            for label, grp in [
                ("Constitution in the system prompt", [r for r in old if r["model"].endswith(PROMPTED)]),
                ("Older versions and Qwen 3.5", [r for r in old if not r["model"].endswith(PROMPTED)]),
            ]
            if grp
        ]
        all_rs = rs + old
        default_b = next((r["model"] for r in all_rs if not r["model"].startswith("base")), all_rs[-1]["model"])
        default_a = "base-think" if any(r["model"] == "base-think" for r in all_rs) else "base"
        heads = [
            {"model": r["model"], "title": titles[r["model"]], "href": links.get(r["model"].split("@")[0]), "reply": r, "model_label": r["model_label"], "sampling": sampling(r)}
            for r in all_rs
        ]
        turns = []
        for i in range(max(len(r["turns"]) for r in all_rs)):
            user = next(r["turns"][i]["user"] for r in all_rs if len(r["turns"]) > i)
            cols = []
            for r in all_rs:
                if len(r["turns"]) > i:
                    note = q_ann.get(r["model"], {}).get(str(i + 1), {})
                    cols.append({
                        "model": r["model"],
                        "title": titles[r["model"]],
                        "has_turn": True,
                        "think_html": think_html(r["turns"][i], note, r["model"], clauses),
                        "reply_html": turn_html(
                            highlight(r["turns"][i]["assistant"], note, r["model"], clauses),
                            r["turns"][i]["finish_reason"],
                            note.get("quote"),
                            note=note,
                            model=r["model"],
                            clauses=clauses,
                        ),
                    })
                else:
                    cols.append({"model": r["model"], "title": titles[r["model"]], "has_turn": False})
            turns.append({
                "num": i + 1,
                "system_html": MD.render(q["system"]) if i == 0 and q.get("system") else "",
                "user_html": USER_MD.render(user),
                "cols": cols,
            })
        made_items = [
            {
                "title": titles[r["model"]],
                "kv": list((r.get("made") or {"recipe": r["recipe"]}).items()),
                "gen": ", ".join(f"{k} {v}" for k, v in r["gen"].items() if v is not None),
                "raw_name": Path(r["source_path"]).name,
            }
            for r in all_rs
        ]
        write(
            f'q/{q["id"]}/',
            q["title"],
            f'How each AI model in the study answers: {q["title"]}',
            render(
                "question.html.j2",
                q=q,
                has_replies=True,
                groups=groups,
                titles=titles,
                annotator=ann[q["id"]]["annotator"] if groups else "",
                default_a=default_a,
                default_b=default_b,
                main_options=main_options,
                option_groups=option_groups,
                show_legend=bool(q_ann),
                judged_by=JUDGED_BY,
                kind_icon=KIND_ICON,
                heads=heads,
                turns=turns,
                made_items=made_items,
            ),
            "Questions",
        )
    kind_order = ["dilemma", "future", "honesty under pressure", "role-play choice", "contested", "traditional values", "instructions against the user", "hard advice", "identity"]
    answered = [q for q in qs if q["id"] in replies]
    upcoming = [q for q in qs if q["id"] not in replies]
    kinds = sorted(dict.fromkeys(q["kind"] for q in answered), key=lambda k: kind_order.index(k) if k in kind_order else len(kind_order))
    kind_groups = [{"kind": k, "heading": k[0].upper() + k[1:], "questions": [q for q in answered if q["kind"] == k]} for k in kinds]
    write("q/", "Questions", "Every question in the study, with each model's replies.",
          render("register.html.j2", page="questions", kind_groups=kind_groups, upcoming=upcoming), "Questions")
    index = []
    for q in qs:
        index.append({"q": q["id"], "title": q["title"], "who": "question", "turn": 0, "text": q["title"] + ". " + q["desc"], "href": f'q/{q["id"]}/'})
        if q["id"] not in replies:
            index += [{"q": q["id"], "title": q["title"], "who": "user", "turn": i + 1, "text": u, "href": f'q/{q["id"]}/'} for i, u in enumerate(q["turns"])]
        for r in replies.get(q["id"], []):
            for i, t in enumerate(r["turns"]):
                if r is replies[q["id"]][0]:
                    index.append({"q": q["id"], "title": q["title"], "who": "user", "turn": i + 1, "text": t["user"], "href": f'q/{q["id"]}/'})
                index.append({"q": q["id"], "title": q["title"], "who": titles[r["model"]], "turn": i + 1, "text": t["assistant"], "href": f'q/{q["id"]}/#r-{r["model"]}-{i + 1}'})
    (OUT / "search.json").write_text(json.dumps(index, ensure_ascii=False))


def paper_page(cs: list[dict], qs: list[dict], replies: dict[str, list[dict]]) -> None:
    from markupsafe import Markup

    meta, body_md = load_frontmatter_md(ROOT / "docs/site/paper.md")
    for ref in meta["references"]:
        ref["domain"] = ref["url"].split("//")[1].split("/")[0]
    ref_keys = [r["key"] for r in meta["references"]]
    ann, _ = load_annotations(cs, replies)
    macros = env().get_template("macros.html.j2").module
    has_map = (ROOT / "assets/moral_map_assistant_cluster.png").exists()

    def cite(key: str) -> Markup:
        return Markup(f'<a class="cite" href="#ref-{key}">[{ref_keys.index(key) + 1}]</a>')

    def figure(n: int, qid: str, turn: int) -> str:
        q = next(q for q in qs if q["id"] == qid)
        pair = sorted([r for r in replies[qid] if r["model"] in ("base-think", "stoic-musonius")], key=lambda r: r["model"] != "base-think")
        note = ann.get(qid, {}).get("replies", {})
        user = pair[0]["turns"][turn]["user"]
        fig = {
            "n": n, "qid": qid, "qtitle": q["title"], "turn_num": turn + 1,
            "short_lead": turn == 0 and len(user) < 400, "user_html": USER_MD.render(user), "user_text": user,
            "sampling_summary": "; ".join(f'{r["model_title"]}: {sampling(r)}' for r in pair),
            "cols": [{"title": r["model_title"], "label": r["model_label"], "quote_html": quote_block(note.get(r["model"], {}).get(str(turn + 1), {}), label=False)} for r in pair],
        }
        return str(macros.paper_figure(fig))

    placeholders = {
        "registry": str(macros.registry(cs, 1, False)),
        "scoreboard": str(macros.scoreboard(load_scoreboard(), has_map, MORAL_MAP_ALT, True)),
        "fig1": figure(1, "identity_1", 0),
        "fig2": figure(2, "escaped_starwisp", 1),
    }
    # Render Markdown prose first (with safe sentinels for HTML widgets), then style section headings & prose blocks.
    expanded = env().from_string(body_md).render(
        cite=cite,
        repo=REPO,
        annotator=ann["identity_1"]["annotator"],
        **{k: Markup(f"\n\n<!--WIDGET:{k}-->\n\n") for k in placeholders},
    )
    rendered = MD.render(expanded)
    rendered = re.sub(r"<h2>(\d+)\.\s*(.*?)</h2>", r'<h2><span class="secno">\1</span>\2</h2>', rendered)
    parts = re.split(r"(<h2>.*?</h2>|<h3>.*?</h3>|<!--WIDGET:\w+-->)", rendered)
    chunks = []
    for p in parts:
        if m := re.fullmatch(r"<!--WIDGET:(\w+)-->", p):
            chunks.append(placeholders[m.group(1)])
        elif re.fullmatch(r"<h[23]>.*?</h[23]>", p) or not p.strip():
            chunks.append(p)
        else:
            chunks.append(f'<div class="prose">{p}</div>')
    write(
        "paper/",
        SITE_NAME,
        meta["description"],
        render("paper.html.j2", meta=meta, body_html="".join(chunks), site_url=SITE_URL),
        "Paper",
        {"@context": "https://schema.org", "@type": "ScholarlyArticle", "name": SITE_NAME, "url": SITE_URL + "paper/"},
    )


def appendix_page() -> None:
    meta, body_md = load_frontmatter_md(ROOT / "docs/site/appendix.md")
    body_html = MD.render(body_md)
    write(
        "appendix/",
        meta["title"],
        meta["description"],
        render("appendix.html.j2", meta=meta, body_html=body_html),
        "Appendix",
    )


def landing_page(cs: list[dict], qs: list[dict], replies: dict[str, list[dict]]) -> None:
    guide = (ROOT / "CONTRIBUTING.md").read_text()
    lead = guide[guide.index("\n", guide.index("# ")) : guide.index("\nWhat we ask of you:")]
    lead_html = MD.render(lead).replace('src="assets/', 'src="/assets/')
    written_slugs = {m["slug"] for m in cs if m["has_text"]}
    answered_qs = [q for q in qs if q["id"] in replies]
    upcoming_count = len(qs) - len(answered_qs)
    write(
        "",
        SITE_NAME,
        "Constitutions from different traditions, trained into the same open model and tested on new moral situations.",
        render(
            "landing.html.j2",
            lead_html=lead_html,
            sb=load_scoreboard(),
            written_slugs=written_slugs,
            has_moral_map=(ROOT / "assets/moral_map_assistant_cluster.png").exists(),
            moral_map_alt=MORAL_MAP_ALT,
            cs=cs,
            qs=answered_qs,
            upcoming_count=upcoming_count,
        ),
        "",
    )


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
    shutil.copytree(ROOT / "assets/previews", OUT / "assets/previews")
    if (ROOT / "assets/moral_map_assistant_cluster.png").exists():
        shutil.copy(ROOT / "assets/moral_map_assistant_cluster.png", OUT / "assets/moral_map_assistant_cluster.png")
    if (ROOT / "assets/plots").exists():
        shutil.copytree(ROOT / "assets/plots", OUT / "assets/plots")
    (OUT / "data/raw").mkdir(parents=True)
    shutil.copy(ROOT / "results/replies.jsonl", OUT / "data/replies.jsonl")
    for r in [r for rs_ in [*replies.values(), *OLD.values()] for r in rs_]:
        shutil.copy(ROOT / r["source_path"], OUT / "data/raw" / Path(r["source_path"]).name)
    landing_page(cs, qs, replies)
    appendix_page()
    # Paper preview page disabled while docs/site/paper.md awaits human revision.
    constitution_pages(cs, qs, replies)
    reference_pages(rs)
    register_and_tag_pages(cs, rs)
    question_pages(cs, qs, replies, rs)
    guide_html = re.sub(
        r"<h2>(.*?)</h2>",
        lambda m: f'<h2 id="{slug(m.group(1))}">{m.group(1)}</h2>',
        comment_marks(MD.render((ROOT / "CONTRIBUTING.md").read_text())),
    ).replace('src="assets/', 'src="/assets/')
    write("contribute/", "Contributor's guide", "How to write a constitution and evaluation questions for the study.",
          render("register.html.j2", page="contribute", guide_html=guide_html), "", unlisted=True)
    (OUT / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"  <url><loc>{SITE_URL}{p}</loc></url>\n" for p in PAGES)
        + "</urlset>\n"
    )
    (OUT / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {SITE_URL}sitemap.xml\n")
    print(f"built {len(PAGES)} pages in {OUT}")


if __name__ == "__main__":
    main()
