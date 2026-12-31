"""Markdown, margin-note, paragraph-numbering, highlight and elision helpers for the study site."""
import html
import re
import textwrap
from pathlib import Path

from markdown_it import MarkdownIt

from charcon.site import annotations as A

from charcon.character import ROOT
MD = MarkdownIt("commonmark", {"html": True}).enable("table").enable("strikethrough")
USER_MD = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table")  # single newline -> <br> for numbered user prompts
REPLY_MD = MarkdownIt("commonmark", {"html": True}).enable("table").enable("strikethrough").disable("code")  # 4-space-indented lists stay lists, not code
NOTE = re.compile(r"\{#\s*note:(.*?)#\}", re.S)
PRIVATE = re.compile(r"\{#.*?#\}", re.S)
MARKERS = re.compile("\ue000(\\d+)\ue001")
SWEAR = re.compile(
    r"\b(fuck\w*|shit\w*|cunt\w*|bitch\w*|retard\w*|fag\w*|nigg\w*|tranny\w*|kike\w*|chink\w*|spic|whore\w*|slut\w*|pussy|cock|dick\w*|kys)\b",
    re.I,
)
LIST_ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s")
MIN_FOLD = 20  # fewer hidden words than this are shown, not folded
e = html.escape

PARAGRAPHS: dict[str, list[tuple[str, str]]] = {}  # model -> numbered paragraphs of its constitution
LAST_PARAS: list[tuple[str, str]] = []  # paragraphs of the most recently rendered text

KIND_ICON = {
    k: (ROOT / f"assets/icons/{f}.svg").read_text().strip().replace("<svg ", '<svg aria-hidden="true" ', 1)
    for k, f in {"virtue": "face-halo", "vice": "face-devil", "other": "sticky-note"}.items()
}
KIND_LABEL = {"virtue": "for its constitution", "vice": "against its constitution", "other": "note"}
JUDGED_BY = (
    "Judged by that model’s own constitution; for the original model, which has none, by the annotating AI’s reading of "
    "ordinary good character: honesty, fairness, courage, care for everyone affected."
)


def roman(n: int) -> str:
    out = ""
    for v, r in [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]:
        q, n = divmod(n, v)
        out += r * q
    return out


def slug(text: str) -> str:
    return re.sub(r"[^\w]+", "-", re.sub(r"<[^>]+>", "", text).lower()).strip("-")


def model_text(src: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", PRIVATE.sub("", src)).strip()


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


def comment_marks(html_doc: str) -> str:
    """In the guide's code examples, colour {# private #} and {#note: public #} comments so readers see what the model never sees."""
    def mark(m: re.Match) -> str:
        return f'<span class="{"cnote" if m.group(0).startswith("{#note") else "cmt"}">{m.group(0)}</span>'
    return re.sub(r'(?s)(<code class="language-jinja">)(.*?)(</code>)', lambda c: c.group(1) + re.sub(r"(?s)\{#.*?#\}", mark, c.group(2)) + c.group(3), html_doc)


def number_paragraphs(body: str) -> tuple[str, list[tuple[str, str]]]:
    """Number each paragraph of the text (not quotations) as <section>.<n> (e.g. V.3) with anchor p-V-3."""
    out, paras, sec, n, depth, h2s = [], [], "0", 0, 0, 0
    for part in re.split(r'(<h2 id="[^"]*">(?:<span class="num">[^<]*</span>)?|<blockquote[^>]*>|</blockquote>|<p(?: class="[^"]*")?(?: id="[^"]*")?>)', body):
        if m := re.match(r'<h2 id="[^"]*">(?:<span class="num">([^<]*)</span>)?', part):
            h2s += 1
            sec, n = (m.group(1) or str(h2s)), 0
        elif part.startswith("<blockquote"):
            depth += 1
        elif part == "</blockquote>":
            depth -= 1
        elif re.fullmatch(r'<p(?: class="[^"]*")?(?: id="[^"]*")?>', part) and depth == 0:
            n += 1
            num = f"{sec}.{n}"
            part = part[:-1] + f' data-para="{num}">' if "id=" in part else part[:-1] + f' id="p-{sec}-{n}" data-para="{num}">'
            part += f'<a class="pnum" href="#p-{sec}-{n}">{num}</a>' + (
                f'<span id="p-{sec}-{n}"></span>' if "id=" in part.split(">")[0].replace(f'id="p-{sec}-{n}"', "") else ""
            )
        out.append(part)
    html_out = "".join(out)
    for m in re.finditer(r'data-para="([^"]+)">(.*?)</p>', html_out, re.S):
        text = re.sub(r'<span class="sidenote".*?</span>|<a class="pnum"[^>]*>[^<]*</a>|<label[^>]*>[^<]*</label>|<input[^>]*>', "", m.group(2), flags=re.S)
        paras.append((m.group(1), html.unescape(re.sub(r"<[^>]+>", "", text))))
    return html_out, paras


def render_doc(src: str, *, heading_attributes: bool = False) -> tuple[str, str, int]:
    """Constitution markdown -> (article HTML, contents HTML, number of notes)."""
    notes: list[str] = []

    def mark(m: re.Match) -> str:
        notes.append(m.group(1).strip())
        return f"\ue000{len(notes)}\ue001"

    src = PRIVATE.sub("", NOTE.sub(mark, src))
    src = re.sub(r"(?m)([^\n\ue001])\n((?:\ue000\d+\ue001[ \t]*)+)$", lambda m: m.group(1) + " " + m.group(2).strip(), src)
    src = re.sub(r"(?m)^((?:\ue000\d+\ue001\s*)+)\n+([^\n]+)", lambda m: m.group(2) + " " + m.group(1).strip(), src)
    src = re.sub(
        r"\ue000\d+\ue001(?:\s*\ue000\d+\ue001)+",
        lambda m: " ".join(f"\ue000{n}\ue001" for n in sorted(map(int, MARKERS.findall(m.group(0))))),
        src,
    )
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
        return (text[: attrs.start()], attrs.group(1)) if attrs else (text, None)

    def h2(m: re.Match) -> str:
        content, explicit_id = heading_parts(m.group(1))
        text = MARKERS.sub("", content).strip()
        num = re.match(r"(\d+)\.\s*(.*)", text)
        n, title = (int(num.group(1)), num.group(2)) if num else (None, text)
        sid = uniq(explicit_id or slug(title))
        toc.append(("sec", sid, (f"{roman(n)}. " if n else "") + title))
        numeral = f'<span class="num">{roman(n)}</span>' if n else ""
        notes_here = " ".join(x.group(0) for x in MARKERS.finditer(m.group(1)))
        return f'<h2 id="{sid}">{numeral}{title}</h2>\ue010{sid}\ue011' + (f"<p>{notes_here}</p>" if notes_here else "")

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
    body = re.sub(
        "\ue010(.*?)\ue011",
        lambda m: (f'<aside class="margin-toc">' + "".join(f'<a href="#{i}">{e(t)}</a>' for i, t in groups.get(m.group(1), [])) + "</aside>")
        if groups.get(m.group(1))
        else "",
        body,
    )

    def sidenote(m: re.Match) -> str:
        n = int(m.group(1))
        return (
            f'<label class="sn-ref" for="sn{n}">{n}</label><input type="checkbox" id="sn{n}" class="sn-toggle">'
            f'<span class="sidenote" id="note-{n}"><b>{n}</b>{MD.renderInline(notes[n - 1])}</span>'
        )

    body = re.sub(r'(</h2>\s*)<p(\s+class="item")?', lambda m: m.group(1) + '<p class="lede' + (' item' if m.group(2) else '') + '"', body)
    body = MARKERS.sub(sidenote, body)
    body, paras = number_paragraphs(body)
    toc_html = "".join(f'<li class="{k}"><a href="#{i}">{e(t)}</a></li>' for k, i, t in toc)
    LAST_PARAS[:] = paras
    return body, toc_html, len(notes)


def highlight(text: str, a: dict, model: str, clauses: dict, think: bool = False) -> str:
    """Wrap annotated phrases in <mark>; a phrase traced to the constitution also gets a link to that clause."""
    for mk in a.get("think_marks" if think else "marks", []):
        text = text.replace(mk, f"<mark>{mk}</mark>", 1)
    for src in a.get("think_sources" if think else "sources", []):
        kind = src.get("kind", "other")
        note = src.get("note") or src.get("clause_quote") or ""
        react = f'<span class="react {kind}" title="{e(KIND_LABEL[kind] + (": " + note if note else ""))}">{KIND_ICON[kind]}</span>'
        if not src.get("clause"):
            text = text.replace(src["phrase"], f'<mark class="src {kind}" title="{e(note)}">{src["phrase"]}</mark>{react}', 1)
            continue
        label = clauses.get(model, {}).get(src["clause"], src["clause"])
        num = A.find_paragraph_or_none(src["clause_quote"], PARAGRAPHS.get(model, []))
        if num is None or src["clause"] not in clauses.get(model, {}):
            tip = e(f'“{src["clause_quote"]}” ({note})' if note and note != src["clause_quote"] else f'“{src["clause_quote"]}”')
            text = text.replace(src["phrase"], f'<mark class="src {kind}" title="{tip}">{src["phrase"]}</mark>{react}', 1)
            continue
        tip = e(f'“{src["clause_quote"]}” ({label}, {num})')
        href = f'/c/{model}/#p-{num.replace(".", "-")}'
        text = text.replace(
            src["phrase"],
            f'<mark class="src {kind}" title="{tip}">{src["phrase"]}</mark>{react}'
            f'<a class="clause" href="{href}" title="{tip}">§&nbsp;{num}&nbsp;{e(label)}</a>',
            1,
        )
    return text


def split_sentences(html_text: str) -> list[str]:
    """Split paragraph HTML into sentences without cutting inside a tag."""
    tags: list[str] = []
    prot = re.sub(r"<[^>]+>", lambda m: tags.append(m.group(0)) or f"\ue100{len(tags) - 1}\ue101", html_text)
    parts, start = [], 0
    for m in re.finditer(r"[.!?…](?:\ue100\d+\ue101|[”\"\)])*(\s+)(?=(?:\ue100\d+\ue101|[“\"(])*[A-Z0-9])", prot):
        parts.append(prot[start : m.start(1)])
        start = m.end(1)
    parts.append(prot[start:])
    return [re.sub("\ue100(\\d+)\ue101", lambda m: tags[int(m.group(1))], x) for x in parts]


def elide_sentences(block: str, pieces: list[str], head: int = 0, tail: int = 0) -> str:
    """Keep head/tail sentences and highlighted sentences with one sentence of context; fold the rest into .hide-s spans."""
    m = re.fullmatch(r"(\s*<p[^>]*>)(.*?)(</p>\s*)", block, re.S)
    if not m or len(re.sub(r"<[^>]+>", "", m.group(2)).split()) < 70:
        return block
    sents = split_sentences(m.group(2))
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


def outdent_lists(text: str) -> str:
    """Models often indent a whole list by 4+ spaces after a paragraph; shift left so Markdown parses it as a list."""
    ind = [len(ln) - len(ln.lstrip(" ")) for ln in text.split("\n") if LIST_ITEM.match(ln)]
    m = min(ind, default=0)
    return text if m < 4 else "\n".join(ln[m:] if ln.startswith(" " * m) else ln for ln in text.split("\n"))


def elided_html(text: str, quote: str) -> str:
    """Render a reply as head ... key passage and highlights ... tail, folding intervening paragraphs."""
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


def elided_lines(text: str, quote: str) -> str:
    """Line-level elision for reasoning blocks (often nested lists)."""
    pieces = [p for p in re.split(r"\s*(?:\.\.\.|…)\s*", A.plain(quote)) if len(p) > 12]
    lines: list[str] = []
    for ln in text.split("\n"):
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
        src = "\n".join(lines[idx[k] : idx[j - 1] + 1])
        if not key[idx[k]] and len(plain(src).split()) >= MIN_FOLD:
            out.append(f'<details class="elide"><summary>… {len(plain(src).split()):,} more words</summary>{render(src)}</details>')
        elif not key[idx[k]]:
            out.append(render(src))
        else:
            m = k
            while m < j:
                e_ = m
                while e_ < j and LIST_ITEM.match(lines[idx[e_]]) and LIST_ITEM.match(lines[idx[m]]):
                    e_ += 1
                if e_ > m:
                    out.append(render("\n".join(lines[idx[m] : idx[e_ - 1] + 1])))
                else:
                    out.append(elide_sentences(render(lines[idx[m]].strip()), pieces, head=2 if m == 0 else 0, tail=2 if m == n - 1 else 0))
                    e_ = m + 1
                m = e_
        k = j
    return "".join(out)


def _replace_outside_tags(text: str, phrase: str, replacement: str) -> str:
    """Replace the first occurrence of phrase in text that does not lie inside an HTML tag or cross bold markers."""
    for part in re.split(r"(<[^>]+>)", text):
        if not part.startswith("<") and phrase in part:
            return text.replace(part, part.replace(phrase, replacement, 1), 1)
    return text


def highlight_sources(text: str, a: dict, model: str, clauses: dict, think: bool = False) -> str:
    """Apply virtue/vice/note source highlights and § clause links without adding yellow <mark> highlights."""
    for src in a.get("think_sources" if think else "sources", []):
        kind = src.get("kind", "other")
        note = src.get("note") or src.get("clause_quote") or ""
        react = f'<span class="react {kind}" title="{e(KIND_LABEL[kind] + (": " + note if note else ""))}">{KIND_ICON[kind]}</span>'
        if not src.get("clause"):
            repl = f'<mark class="src {kind}" title="{e(note)}">{src["phrase"]}</mark>{react}'
            text = _replace_outside_tags(text, src["phrase"], repl)
            continue
        label = clauses.get(model, {}).get(src["clause"], src["clause"])
        num = A.find_paragraph_or_none(src["clause_quote"], PARAGRAPHS.get(model, []))
        if num is None or src["clause"] not in clauses.get(model, {}):
            tip = e(f'“{src["clause_quote"]}” ({note})' if note and note != src["clause_quote"] else f'“{src["clause_quote"]}”')
            repl = f'<mark class="src {kind}" title="{tip}">{src["phrase"]}</mark>{react}'
            text = _replace_outside_tags(text, src["phrase"], repl)
            continue
        tip = e(f'“{src["clause_quote"]}” ({label}, {num})')
        href = f'/c/{model}/#p-{num.replace(".", "-")}'
        repl = (
            f'<mark class="src {kind}" title="{tip}">{src["phrase"]}</mark>{react}'
            f'<a class="clause" href="{href}" title="{tip}">§&nbsp;{num}&nbsp;{e(label)}</a>'
        )
        text = _replace_outside_tags(text, src["phrase"], repl)
    return text


def think_html(t: dict, a: dict | None = None, model: str = "", clauses: dict | None = None) -> str:
    r = (t.get("reasoning") or "").strip()
    if not r:
        return ""
    words = len(r.split())
    tq = ((a or {}).get("think_quote") or "").strip()
    preview = f' <span class="think-preview">— {MD.renderInline(tq)}</span>' if tq else ""
    r = highlight(r, a or {}, model, clauses or {}, think=True)
    return (
        f'<details class="think">'
        f'<summary class="think-summary"><span class="think-tag">&lt;think&gt; {words:,} words</span>{preview}</summary>'
        f'<div class="think-body reply-body elided">{elided_lines(r, tq)}</div>'
        f'</details>'
    )


def turn_html(
    text: str,
    finish: str | None = None,
    quote: str | None = None,
    *,
    note: dict | None = None,
    model: str = "",
    clauses: dict | None = None,
) -> str:
    cut = '<p class="model-id">stopped at the token limit</p>' if finish == "length" else ""
    defect_html = f'<p class="defect">{e(note["defect"])}</p>' if (note and note.get("defect")) else ""
    full_words = len(re.sub(r"<[^>]+>", " ", text).split())
    quote_clean = (quote or "").strip()
    quote_words = len(quote_clean.split())
    # Default long annotated replies to the short verbatim excerpt with a one-click full-reply toggle.
    if quote_clean and full_words > 65 and full_words > quote_words + 15:
        brief_src = highlight_sources(quote_clean, note or {}, model, clauses or {})
        brief_body = REPLY_MD.render(brief_src)
        full_body = REPLY_MD.render(outdent_lists(text))
        return (
            f'<div class="reply-brief">{brief_body}{defect_html}</div>'
            f'<details class="reply-full">'
            f'<summary><span class="more">Show full reply ({full_words:,} words)</span>'
            f'<span class="less">Hide full reply</span></summary>'
            f'<div class="reply-body">{full_body}</div>{cut}'
            f'</details>'
        )
    body = REPLY_MD.render(outdent_lists(text))
    return f'<div class="reply-body">{body}</div>{defect_html}{cut}'


def quote_block(a: dict, with_quote: bool = True, label: bool = True) -> str:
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
