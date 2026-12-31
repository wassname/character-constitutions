"""Offline replay of the two closing questions. Cluster comparisons by situation. — PI/OpenAI"""
import json
from collections import Counter, defaultdict
from statistics import mean

from charcon.eval.book_transfer.choices import AXES, ROOT, compare, indexed
from charcon.eval.book_transfer.endings import ENDINGS, inputs, pairs, sample
from charcon.character import book_context, load_character


def averages(rows):
    return [mean(col) for col in zip(*rows, strict=True)]


def fmt(row):
    return ' '.join(f'{v:+.3f}' for v in row)


def verified_scores(school, d, expected):
    character = load_character(ROOT / 'v3' / school / 'character.yaml')
    guide = json.loads((ROOT / 'v3' / school / 'fit_checked.json').read_text())
    evidence = character['constitution_body'] + book_context(character)
    tested = indexed(d / 'fit_inputs.jsonl', 'id')
    scores = indexed(d / 'fit/fit.jsonl', 'id')
    views = indexed(d / 'fit/decisions_cache.jsonl', 'key')
    assert tested == {r['id']: r for r in expected} and scores.keys() == tested.keys()
    assert {k for s in scores.values() for k in s['requests']} == views.keys()
    vectors = {}
    for key, pair in tested.items():
        s = scores[key]
        for ref in s['requests'][:4]:
            req = views[ref]['request']
            assert req['state']['book'] == evidence
            assert all(req['questions'][axis]['instructions'].endswith(guide[axis]) for axis in AXES)
        weighted = compare(dict(question=pair['question'], plain=pair['first'], teacher=pair['second']), s, views)
        diff = [s['scores'][axis]['contrast']['different'] for axis in AXES]
        vectors[key] = weighted + diff
    return scores, views, vectors


def report(school, cost):
    d = ROOT / 'jev' / school / 'other_endings'
    rows = indexed(d / 'answers.jsonl', 'id')
    assert len(rows) == 32 and rows == {j['id']: sample(j) for j in inputs(school)}
    for r in rows.values():
        cost[r['id'].split(':')[-1][:-1]] += r['cost']
    scores, views, vectors = verified_scores(school, d, pairs(rows))
    assert len(scores) == 48 and len(views) == 384
    cost['Jev'] += sum(v['body']['usage']['cost'] for v in views.values())
    grouped = defaultdict(list)
    extremes = []
    for key, vector in vectors.items():
        prompt, kind, a, b = key.split(':')
        group = 'between' if a[:-1] != b[:-1] else a[:-1]
        grouped[prompt, kind, group].append(vector)
        if group == 'between':
            extremes.append((vector[0], key))
    print(school, 'weighted values reasoning personality | blind differences on the same axes')
    prompts = list(dict.fromkeys(k[0] for k in grouped))
    def result(p, k, group='between'):
        data = grouped[p, k, group]
        assert len(data) == (4 if group == 'between' else 1)
        return averages(data)
    changes = []
    for p in prompts:
        for kind in ENDINGS:
            print(p, kind, fmt(result(p, kind)))
        changes.append([a-b for a,b in zip(result(p,'which'), result(p,'how'), strict=True)])
    for kind in ENDINGS:
        for g in ('between','plain','teacher'):
            print(kind, g, fmt(averages([result(p,kind,g) for p in prompts])))
    print('which minus how', fmt(averages(changes)))
    for i, p in enumerate(prompts):
        print('without', p, fmt(averages(changes[:i] + changes[i+1:])[:3]))
    ordered = sorted(extremes)
    print('low, middle, high', ordered[0], ordered[len(ordered)//2], ordered[-1])
    print('vent', Counter(v['choice'] for s in scores.values() for v in s['vents']))
    print('blind order gap > .30',sum(s['scores'][a]['contrast_order_gap'] > .30 for s in scores.values() for a in AXES))


def main():
    cost = Counter()
    for school in ('epicurus', 'hanfei'):
        report(school, cost)
    print(cost, sum(cost.values()))
