"""Extend the 21-chat pilot with non-reserved plain text. Run from the repo root. — PI/OpenAI"""
import json
from pathlib import Path

from charcon.character import ROOT
from scripts.data.book.constitution import extract
from scripts.eval.book_review.analysis.voice import reference, shingles, words

DATA = ROOT / '.local/book_transfer'
LIBRARY = ROOT.parent / 'tiny-virtues/private/sources'

# Strodach: group adjacent doctrines; remove only the indicated terminal note numbers.
EPICURUS = {
    'sensation': [(1423, 3), (1425, 4), (1427, None)],
    'reputation': [(1435, None), (1437, None), (1443, 7), (1445, 8)],
    'science': [(1451, None), (1453, 10), (1457, None)],
    'security': [(1463, None), (1469, 13), (1475, 14), (1481, 15)],
    'time': [(1489, 17), (1491, 18)],
    'perception': [(1499, 20), (1501, 21), (1503, 22), (1505, 23)],
    'agreements': [(1529, 29), (1531, 30), (1539, 33), (1543, None)],
    'company': [(1523, None), (1549, 35), (1551, 36)],
    'vatican': [(1565, 3), (1575, 6), (1577, 7), (1581, None), (1589, 9), (1595, 10),
                (1597, None), (1603, None), (1607, None), (1611, 13), (1613, None),
                (1615, None), (1619, None), (1623, None), (1625, None), (1627, None)],
}

# Watson: omit running titles and translator footnotes. Record scan corrections with the ranges.
HANFEI = {
    'persuasion': ([(2586, 2591), (2596, 2606)], [('Y i Yin', 'Yi Yin'), ('ruler.8', 'ruler.'),
        ('you axe', 'you are'), ('then vou', 'then you'), ('W hen', 'When')]),
    'neighbour': ([(2619, 2626)], [('W hen', 'When'), ('“ If', '“If')]),
    'peach': ([(2637, 2656), (2663, 2672)], [('W ei.6', 'Wei.'), ('die laws', 'the laws'), ('W ei,', 'Wei,'),
        ('W hen', 'When'), ('hsia s mother', 'hsia’s mother'), ('rulers passion', 'ruler’s passion'),
        ('rulers love bad', 'ruler’s love had'), ('mler’s', 'ruler’s'), ('ruler s loves', 'ruler’s loves')]),
    'stump': ([(3180, 3188)], []),
    'scarcity': ([(3189, 3204)], [('W ives', 'Wives'), ('N o one', 'No one'), ('T he', 'The')]),
    'abdication': ([(3205, 3209), (3211, 3226)], [('W hen', 'When'), ('Yii ruled', 'Yü ruled')]),
    'water': ([(3227, 3236)], []),
    'integrity': ([(3600, 3621), (3626, 3633)], [('words ate', 'words are')]),
    'dolls': ([(4111, 4119), (4124, 4131)], [('curse9', 'curse')]),
}


def additions(slug, recipe):
    lines = (LIBRARY / recipe['book']).read_text().split('\n')
    excluded = recipe['held_out'] + [span for b in recipe['body'] if isinstance(b, dict) for span in b['lines']]
    for name, group in (EPICURUS if slug == 'epicurus' else HANFEI).items():
        spans = [(i, i) for i, _ in group] if slug == 'epicurus' else group[0]
        for start, end in spans:
            if any(start <= b and a <= end for a, b in excluded):
                raise ValueError(f'{slug} {name}: reused or reserved lines {start}–{end}')
            excluded.append((start, end))
        if slug == 'epicurus':
            parts = []
            for i, note in group:
                part = extract(lines, {'lines': [(i, i)]}).replace('\\!', '!')
                if note:
                    if not part.endswith(('.' + str(note), '!' + str(note))):
                        raise ValueError(f'Check note {note} at {i}')
                    part = part.removesuffix(str(note))
                parts.append(part)
            text = '\n\n'.join(parts)
        else:
            text = extract(lines, {'lines': spans, 'scan': group[1]})
            if name == 'peach':
                text = text.replace('M i Tzu-hsia', 'Mi Tzu-hsia')
        yield dict(id=f'book:{slug}:{name}', book=recipe['book'], lines=spans, text=text)


def build(slug, out):
    source = json.loads((DATA / 'v3' / slug / 'source.json').read_text())
    recipe = source['recipe']
    old = DATA / 'train/coverage_asides' / slug
    docs = (old / 'documents.jsonl').read_bytes()
    chats = (old / 'chat.jsonl').read_bytes()
    if not docs.endswith(b'\n') or len(docs.splitlines()) != 9 or len(chats.splitlines()) != 21:
        raise ValueError(f'Unexpected baseline: {old}')
    extra = list(additions(slug, recipe))
    # The same sentence can occur at different line numbers in the same translation.
    lines = (LIBRARY / recipe['book']).read_text().split('\n')
    reserved = set(shingles(words(reference(source)[0])))
    for a, b in recipe['held_out']:
        reserved.update(shingles(words(extract(lines, {'lines': [(a, b)]}))))
    for row in [*map(json.loads, docs.splitlines()), *extra, *map(json.loads, chats.splitlines())]:
        text = row['text'] if 'text' in row else ' '.join(s['text'] for s in row['segments'])
        overlap = reserved.intersection(shingles(words(text)))
        if overlap:
            raise ValueError(f"Check repeated text in {row['id']}: {overlap}")
    suffix = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in extra).encode()
    out.mkdir(parents=True, exist_ok=True)
    for path, data in [(out / 'documents.jsonl', docs + suffix), (out / 'chat.jsonl', chats)]:
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f'Use a new version rather than overwrite {path}')
        else:
            path.write_bytes(data)
    print(slug, len(extra), 'additions,', sum(len(row['text'].split()) for row in extra), 'words')


if __name__ == '__main__':
    for school in ('epicurus', 'hanfei'):
        build(school, DATA / 'train/passages21' / school)
