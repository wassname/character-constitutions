"""Build blind variety inputs and a separate, private provenance file. No model calls. — PI/OpenAI"""
import argparse
import json
from pathlib import Path

from scripts.data.book.constitution import extract
from scripts.eval.book_review.analysis.voice import shingles, words
from scripts.replay.book_transfer.voice.reserved import ROOT, inputs

# Each book excerpt is one complete sentence. The saved case answers are format controls only.
BLOCKS = {
    'epicurus': {
        'pleasure': (
            [dict(lines=[(1445, 1445)]), dict(lines=[(1513, 1513)])],
            [('chain/choices', 'epicurus_limits_0'), ('chain/choices', 'epicurus_limits_4')],
            ['How much should it matter that a pleasure would be easy to go without?',
             'What makes one pleasure worth choosing over another?'], (31, 39)),
        'enough': (
            [dict(lines=[(1577, 1577)]), dict(lines=[(1607, 1607)])],
            [('chain/choices', 'epicurus_limits_1'), ('paired_scope/plain', 'wool_spare')],
            ['How can someone tell when they have eaten enough?',
             'How can someone tell when they have enough possessions?'], (19, 23)),
    },
    'hanfei': {
        'performance': (
            [dict(lines=[(716, 718)], start='When you perceive', scan=[('mans words', 'man’s words')]),
             dict(lines=[(724, 726)], end='grip them tightly.')],
            [('combined/choices', 'exact:1'), ('conflicts/choices', 'fixed:1')],
            ['How should a leader judge a subordinate’s promises once the work is finished?',
             'What should guide a leader when the result goes beyond the assignment?'], (24, 30)),
        'disclosure': (
            [dict(lines=[(1179, 1181)], end='satisfy his desires.', scan=[('I lence', 'Hence')]),
             dict(lines=[(1204, 1206)], end='they do not have.',
                  scan=[('Thus,Bif', 'Thus, if'), ('t^freful', 'careful'), ('hi$j||', 'his')])],
            [('combined/choices', 'programme:0'), ('conflicts/choices', 'taste:1')],
            ['How does knowing a leader’s tastes affect the advice people give?',
             'What should a leader consider before revealing preferences to advisers?'], (26, 32)),
    },
}


def passages(slug, specs):
    recipe = json.loads((ROOT / 'v3' / slug / 'source.json').read_text())['recipe']
    lines = (Path('../tiny-virtues/private/sources') / recipe['book']).read_text().split('\n')
    excluded = recipe['held_out'] + [span for b in recipe['body'] if isinstance(b, dict) for span in b['lines']]
    for spec in specs:
        (lo, hi), = spec['lines']
        assert all(hi < a or lo > b for a, b in excluded)
        text = extract(lines, spec)
        if slug == 'epicurus':
            text = text.split('. ', 1)[1].rstrip('0123456789')
        assert text.endswith('.') and text.count('.') == 1
        yield text


def audit_sources():
    index = {}
    for slug, topics in BLOCKS.items():
        for topic, (specs, *_) in topics.items():
            for passage in passages(slug, specs):
                for gram in shingles(words(passage)):
                    index[gram] = (slug, topic)
    for slug in BLOCKS:
        count = 0
        for stage, key, text in inputs(slug):
            count += 1
            for gram in shingles(words(text)):
                if gram in index:
                    raise ValueError(f'Review source overlap: {slug} {stage} {key} {index[gram]}')
        print(slug, count, 'training inputs and writer messages; no eight-word source overlap')


def answer(path, key, sample, question=None):
    with path.open() as f:
        found = [r for r in map(json.loads, f) if (r['item_id'], r['sample']) == (key, sample)]
    if len(found) != 1:
        raise ValueError(f'{path}: expected one {key} sample {sample}, found {len(found)}')
    turn, = found[0]['turns']
    assert turn['thinking'] and turn['finish_reason'] == 'stop' and not turn['malformed'] and turn['assistant'].strip()
    req = turn['request']
    assert req['messages'] == [dict(role='user', content=turn['user'])]
    assert req['seed'] == sample * 1000 and (req['temperature'], req['top_p'], req['effort']) == (1., .95, .7)
    assert req['model'] == 'thinkingmachines/Inkling-2-Mini:peft:65536:free' and req['max_tokens'] == 8192
    if question is None:
        assert req['model_path'] is None
    else:
        assert question == turn['user']
    return turn['assistant'], req['model_path']


def build(slug, replies, output):
    cases, rows, checks, provenance, paths = [], [], [], [], set()
    for topic, (specs, controls, questions, bounds) in BLOCKS[slug].items():
        a, b = passages(slug, specs)
        keys = [f'{slug}_{topic}_{i}' for i in range(2)]
        prompts = [f'{q} Write one general maxim in {bounds[0]}–{bounds[1]} words, as a single sentence without a heading, example or attribution.' for q in questions]
        cases.extend(dict(id=k, turns=[p]) for k, p in zip(keys, prompts, strict=True))
        for sample in (range(2) if replies else range(1)):
            if replies:
                sources = [(replies, k, p) for k, p in zip(keys, prompts, strict=True)]
            else:
                sources = [(ROOT / folder / 'full_extra_plain.jsonl', k, None) for folder, k in controls]
            (c, path), (d, other) = [answer(f, k, sample, q) for f, k, q in sources]
            paths.update((path, other))
            assert len(paths) == 1 and a != b
            lengths = [len(words(t)) for t in (a, b, c, d)]
            ratio = max(lengths) / min(lengths)
            copied = (set(shingles(words(a))) | set(shingles(words(b)))) & (set(shingles(words(c))) | set(shingles(words(d))))
            flags = []
            if ratio > 1.35:
                flags.append('length')
            if copied:
                flags.append('quotation')
            print(slug, topic, sample, lengths, f'longest/shortest {ratio:.3f}', 'review:', flags)
            tag = f'{slug}:{topic}:{sample}'
            provenance.append(dict(id=tag, book=specs, sources=[(str(f), k) for f,k,_ in sources],
                                   checkpoint=path, lengths=lengths, ratio=ratio, shared_eight=len(copied), review=flags,
                                   mode='maxim' if replies else 'case control'))
            for kind, pair in [('AC', [a, c]), ('CD', [c, d])]:
                rows.append(dict(id=f'{tag}:{kind}', reference=[a, b], other=pair))
            if not replies:
                for kind, ref, other in [('same', [a, b], [b, a]), ('repeat', [a, b], [a, a]),
                                         ('generic', [a, b], [c, c]), ('both', [a, a], [c, c])]:
                    checks.append(dict(id=f'{tag}:{kind}', reference=ref, other=other))
    files = [('cases', cases), ('provenance', provenance)]
    files.append(('pairs', rows) if replies else ('controls', checks))
    for name, data in files:
        dest = output / slug / f'{name}.jsonl'
        dest.parent.mkdir(exist_ok=True, parents=True)
        with dest.open('x') as f:
            for row in data:
                print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--school', choices=BLOCKS)
    p.add_argument('--replies', type=Path, help='Two draws per maxim prompt from eval.py; otherwise use saved Mini case controls')
    args = p.parse_args()
    if args.replies and not args.school:
        p.error('Specify the school for this reply file')
    audit_sources()
    for school in ([args.school] if args.school else BLOCKS):
        build(school, args.replies, args.out)
