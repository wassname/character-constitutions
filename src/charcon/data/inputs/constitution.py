"""Compile private first-person drafts from cited spans, without asking a model to transcribe them. — PI/OpenAI"""
import argparse
import json
from pathlib import Path

import yaml

from charcon.character import ROOT, strip_comments


def extract(lines, spec):
    # Watson's scan has form feeds inside lines; splitlines() changes every later citation.
    pieces = []
    for start, end in spec['lines']:
        if not 1 <= start <= end <= len(lines):
            raise ValueError(f'Bad source range: {start}:{end}')
        pieces.extend(x.strip() for x in lines[start-1:end])
    text = ' '.join(pieces).replace('\xad ', '').replace('\\(', '(').replace('\\)', ')')
    if 'start' in spec:
        text = text[text.index(spec['start']):]
    if 'end' in spec:
        text = text[:text.index(spec['end']) + len(spec['end'])]
    for original, corrected in spec.get('scan', []):
        if text.count(original) != 1:
            raise ValueError(f'Ambiguous transcription correction: {original!r} in {text}')
        text = text.replace(original, corrected)
    if not text or '\xad' in text:
        raise ValueError(f'Incomplete quotation: {text!r}')
    return text


def render(recipe, library):
    lines = (library / recipe['book']).read_text().split('\n')
    parts, passages = [], {}
    for block in recipe['body']:
        if isinstance(block, str):
            parts.append(block.strip())
            continue
        for start, end in block['lines']:
            if any(start <= b and a <= end for a, b in recipe['held_out']):
                raise ValueError(f'Reserved for stylometry: {start}:{end}')
        text = extract(lines, block)
        if block['id'] in passages:
            raise ValueError(block['id'])
        passages[block['id']] = text
        cite = f"{recipe['edition']}, {block['section']}"
        parts.append(f"{{# Provenance: {recipe['book']} {block['lines']} #}}\n> {text}\n>\n> ({cite})")
    if not passages:
        raise ValueError('No source passages')
    prose = '\n\n'.join(x for x in recipe['body'] if isinstance(x, str))
    prose = strip_comments(prose, Path('constitution.md.j2'))
    quoted = sum(len(x.split()) for x in passages.values())
    counts = dict(quoted=quoted, total=quoted + len(prose.split()))
    return '\n\n'.join(parts) + '\n', passages, counts


def build(recipe_path, out, library):
    spec = yaml.safe_load(recipe_path.read_text())
    body, passages, counts = render(spec, library)
    context = spec['contrast'].strip().format_map(passages)
    if not any(text in context for text in passages.values()):
        raise ValueError('Contrast lacks an actual source passage')
    target = out / 'constitution.md.j2'
    character = yaml.safe_load((ROOT / spec['original']).read_text())
    # References and primers describe the original text, never its revision.
    character.pop('judge_primer', None)
    character.pop('judge_refs', None)
    character.update(constitution=str(target.resolve().relative_to(ROOT)), book_contrast=context)
    if 'maker' in spec:
        character['maker'] = spec['maker']
    files = {'constitution.md.j2': body, 'character.yaml': yaml.safe_dump(character, allow_unicode=True, sort_keys=False),
             'source.json': json.dumps(dict(recipe=spec, passages=passages, counts=counts), ensure_ascii=False, indent=2)}
    out.mkdir(exist_ok=True, parents=True)
    for name, text in files.items():
        path = out / name
        if path.exists() and path.read_text() != text:
            raise ValueError(f'Use a new version instead of overwriting {path}')
    for name, text in files.items():
        (out / name).write_text(text)
    print(f"{out}: {counts['quoted']}/{counts['total']} body words quoted ({counts['quoted']/counts['total']:.1%})")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('recipe', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--library', type=Path, default=ROOT.parent / 'tiny-virtues/private/sources')
    args = p.parse_args()
    build(args.recipe, args.out, args.library)
