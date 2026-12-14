"""Render private prompt trials beside the exact passages and model inputs. — PI/OpenAI"""
import json
import random
import sys
from html import escape
from itertools import groupby
from pathlib import Path

from build import BOOKS, OUT, STUDIES, rows


def fold(title, text, opened=False):
    return f'<details {"open" if opened else ""}><summary>{escape(title)}</summary><p>{escape(text)}</p></details>'


def trial(directory, book):
    requests = json.loads((directory / 'requests.json').read_text())
    draft = (directory / 'source.j2').read_text()
    yield f'<h2>{escape(directory.name)}</h2>'
    yield fold('Draft with provenance · comments not shown to the model', draft)
    for stage in dict.fromkeys(r['stage'] for r in requests):
        results = list(rows(directory / f'{stage}.jsonl'))
        planned = [r for r in requests if r['stage'] == stage]
        for (_, r), plan in zip(results, planned, strict=True):
            assert plan.items() <= r.items(), r['name']
        for name, group in groupby(results, lambda pair: pair[1]['name']):
            choices = list(group)
            random.SystemRandom().shuffle(choices)
            lines = choices[0][1]['lines']
            assert all(r['lines'] == lines for _, r in choices)
            users = {r['messages'][-1]['content'] for _, r in choices}
            key = escape(f'{directory.name}-{name}')
            yield f'<h3 id="{key}"><a href="#{key}">{escape(name)}</a> · {escape(stage)}</h3>'
            if len(users) == 1:
                yield f'<p>{escape(users.pop())}</p>'
            else:
                yield '<b>The writing tasks differ. Inspect both prompts before comparing.</b>'
            yield '<div class="columns"><section class="source"><b>Strodach · file lines</b>'
            for n in lines:
                yield f'<p><small>{n}</small> {escape(book[n-1])}</p>'
            yield '</section>'
            labels = []
            for i, (src, r) in enumerate(choices):
                label = chr(ord('A') + i)
                labels.append(f"{label} · {r['model']} · {r['variant']} · {src}")
                yield f'<section><b>{label}</b>'
                if users:
                    yield fold('Writing task', r['messages'][-1]['content'], True)
                if not r['closed'] or not r['eos']:
                    yield '<strong> Incomplete generation</strong>'
                yield f"<p>{escape(r['reply'])}</p>"
                yield fold('Native working notes', r['notes'])
                yield fold('Exact input · reveals condition', r['prompt'])
                yield '</section>'
            yield '</div>'
            yield fold('Reveal conditions and file locations', '\n'.join(labels))


def main(directories):
    book_path = BOOKS / STUDIES['epicurean'][2]
    page = ['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
    <title>Epicurus · private drafts</title><style>
    body{margin:1.4em;background:#f8f7f2;color:#282920;font:16px/1.45 system-ui}a,summary{color:#18574e;cursor:pointer}
    p{white-space:pre-wrap;overflow-wrap:anywhere;font:17px/1.52 Georgia,serif;max-width:85ch}details p{font:15px/1.45 system-ui}
    .columns{display:flex;gap:.5em;overflow:auto;margin:1em 0}section{background:white;flex:1;min-width:min(19rem,77vw);padding:1em;max-height:65vh;overflow:auto}
    .source{background:#e4ecdf}small{color:#68715f}strong{color:#9d3320}h3{border-top:1px solid #ccc;padding-top:1em}
    </style><a href="epicurean.html">December Inkling runs</a><h1>Epicurus · private prompt trials</h1>
    No new weights. Read the passage and what each speaker actually does before opening the notes. Letters are shuffled at build time, not anonymised for style or self-identification.''',
            f'<p>Book: {escape(str(book_path))}</p>']
    book = book_path.read_text().split('\n')
    for directory in directories:
        page.extend(trial(directory, book))
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    (OUT / 'pilot.html').write_text('\n'.join(page))


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Pass the private trial directories in reading order.')
    main(map(Path, sys.argv[1:]))
