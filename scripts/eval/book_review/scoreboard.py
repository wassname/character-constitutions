"""Rebuild the 13-chat scoreboard offline, from numeric evidence or the private Jev calls. -- PI/OpenAI"""
import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean

AXES = ('values', 'reasoning', 'personality')
SCHOOLS = ('epicurus', 'hanfei')
PANELS = {
    'common': ('SmallBody', 'Teacher', 'Combined'),
    'base_dev': ('Base',),
    'controls': ('school-spec',),
    'stages': ('new.links', 'new.quotes'),
}
EVIDENCE = Path('docs/results/20261215_book_transfer_scores.csv')


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def extract(root):
    for school in SCHOOLS:
        baseline = {}
        for panel, stages in PANELS.items():
            folder = root / 'jev' / school / panel
            variety = panel == 'stages'
            chat = panel in ('common', 'base_dev')
            inputs = read(folder / ('pairs.jsonl' if variety else 'fit_inputs.jsonl'))
            folder /= 'diversity' if variety else 'fit'
            pairs = read(folder / ('comparisons.jsonl' if variety else 'fit.jsonl'))
            calls = {r['key']: r for r in read(folder / 'decisions_cache.jsonl')}
            for item, pair in zip(inputs, pairs, strict=True):
                assert item['id'] == pair['id']
                stage, key = item['id'].split(':', 1)
                if stage not in stages:
                    continue
                if variety:
                    key, mode = key.rsplit(':', 1)
                    stage += ':' + mode
                    texts = [item['reference'], item['other']]
                else:
                    texts = [item['first'], item['second']]
                if chat:
                    ref = (item['question'], item['first'])
                    assert baseline.setdefault(key, ref) == ref
                views = [calls[k] for k in pair['requests']]
                assert len(views) == (8 if chat else 4)
                for i, view in enumerate(views):
                    assert view['body']['model'] == 'typesafe/jev-1.14-20261014'
                    state = view['request']['state']
                    assert [state['X'], state['Y']] == (texts if i % 4 < 2 else texts[::-1])
                    if not variety:
                        assert state['question'] == item['question']
                        if i < 4:
                            assert '<book_comparison>' in state['book']
                        else:
                            assert set(state) == {'question', 'X', 'Y'}
                row = [school, stage, key]
                for axis in AXES:
                    probs = [v['body']['answers'][axis]['probabilities'] for v in views]
                    margin = mean((p['Y'] - p['X']) * (1 if i < 2 else -1) for i, p in enumerate(probs[:4]))
                    weight = mean(p['different'] for p in probs[4:]) if chat else 1
                    stored = pair['scores'][axis]
                    expected = stored['weighted_margin'] if chat else stored['other'] - stored['reference']
                    assert abs(margin * weight - expected) < 1e-7
                    row += [round(-margin if variety else margin, 8), round(weight, 8)]
                yield row


def report(rows):
    groups = defaultdict(dict)
    for school, stage, key, *scores in rows:
        group = groups[school, stage]
        assert key not in group and len(scores) == 6
        group[key] = [Decimal(m) * Decimal(w) for m, w in zip(scores[::2], scores[1::2], strict=True)]
    for school in SCHOOLS:
        print(f'\n| {school} | Values | Reasoning | Personality | n |\n|:--|--:|--:|--:|--:|')
        for stage in ('school-spec', 'SmallBody', 'Teacher', 'Base', 'Combined',
                      'new.links:AC', 'new.links:CD', 'new.quotes:AC', 'new.quotes:CD'):
            group = groups[school, stage]
            if stage.startswith('new.'):
                assert len(group) == 3
            elif stage == 'school-spec':
                assert len(group) == 6
            else:
                assert len(group) == 12 and group.keys() == groups[school, 'SmallBody'].keys()
            values = [mean(x) for x in zip(*group.values(), strict=True)]
            print('|', stage, '|', ' | '.join(f'{x:+.2f}' for x in values), '|', len(group), '|')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O so evidence checks are enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-private', type=Path, help='Recompute from .local/book_transfer and check the frozen CSV')
    args = parser.parse_args()
    with EVIDENCE.open() as f:
        header, *rows = csv.reader(f)
    assert header == ['school', 'stage', 'item', *(f'{a}_{k}' for a in AXES for k in ('margin', 'weight'))]
    if args.verify_private:
        assert rows == [list(map(str, row)) for row in extract(args.verify_private)]
    report(rows)
