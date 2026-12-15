"""Check both reserved translations against each input to the proposed graft. Offline. — PI/OpenAI"""
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.data.book_constitution import extract
from scripts.eval.book_review.voice import reference, words

ROOT = Path('.local/book_transfer')
SCHOOLS = {'epicurus': 'epicurean', 'hanfei': 'hanfei'}


def references():
    for slug in SCHOOLS:
        source = json.loads((ROOT / 'v3' / slug / 'source.json').read_text())
        spec = source['recipe']
        lines = (Path('../tiny-virtues/private/sources') / spec['book']).read_text().split('\n')
        yield slug + ':voice', words(reference(source)[0])
        if slug == 'epicurus':
            yield slug + ':without_soul', words(reference(source, exclude_soul=True)[0])
        yield slug + ':reservation', words(extract(lines, {'lines': spec['held_out']}))


def inputs(slug):
    fixed = ROOT / 'train/coverage_asides' / slug
    for file in ('documents', 'chat'):
        with (fixed / f'{file}.jsonl').open() as stream:
            for row in map(json.loads, stream):
                text = row['text'] if file == 'documents' else ' '.join(s['text'] for s in row['segments'])
                yield file, row['id'], text
    folder = Path('data/docs_v2') / f'{SCHOOLS[slug]}_clean_5m'
    ids = set()
    with (folder / '08_export.jsonl').open() as stream:
        for row in map(json.loads, stream):
            assert row['id'] not in ids
            ids.add(row['id'])
            yield 'december', row['id'], row['text']
    assert len(ids) == json.loads((folder / '07_corpus_audit.json').read_text())['n_kept']
    systems = set()
    with (folder / '02_generate.jsonl').open() as stream:
        for row in map(json.loads, stream):
            if row['id'] not in ids:
                continue
            ids.remove(row['id'])
            system, user = row['request']['messages']
            assert [system['role'], user['role']] == ['system', 'user']
            if system['content'] not in systems:
                systems.add(system['content'])
                yield 'writer_system', row['id'], system['content']
            yield 'writer_user', row['id'], user['content']
    assert not ids


def matches(tokens, index, refs):
    for i in range(len(tokens) - 5):
        for name, j in index.get(tuple(tokens[i:i+6]), ()):
            ref = refs[name]
            if i and j and tokens[i-1] == ref[j-1]:
                continue
            n = 6
            while i+n < len(tokens) and j+n < len(ref) and tokens[i+n] == ref[j+n]:
                n += 1
            yield name, j, i, n


if __name__ == '__main__':
    refs = dict(references())
    index = defaultdict(list)
    for name, ref in refs.items():
        print(name, len(ref), 'words')
        for i in range(len(ref)-5):
            index[tuple(ref[i:i+6])].append((name, i))
    control = ROOT / 'train/passages21_overlap_review/epicurus/documents.jsonl'
    positive = [(r['id'], n) for r in map(json.loads, control.read_text().splitlines())
                for name, _, _, n in matches(words(r['text']), index, refs) if name == 'epicurus:voice' and n >= 8]
    assert positive
    print('unused repeated doctrine (positive control)', positive)
    for slug in SCHOOLS:
        counts = Counter()
        hits = defaultdict(set)
        for stage, key, text in inputs(slug):
            counts[stage] += 1
            tokens = words(text)
            for name, j, i, n in matches(tokens, index, refs):
                hits[stage, name, min(n, 8)].add(key)
                if n >= 7 or stage not in ('writer_user', 'writer_system'):
                    print('review', slug, stage, key, name, 'ref/input offsets', j, i, 'length', n)
        assert counts['chat'] == 21 and counts['documents'] == 9
        for stage, count in counts.items():
            print(slug, stage, count, 'rows; matching rows at 6 / 7 / 8+ words:')
            for name in refs:
                print(name, *(len(hits[stage, name, n]) for n in (6, 7, 8)))
