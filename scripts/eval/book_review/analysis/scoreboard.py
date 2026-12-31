"""Rebuild the matched book transfer scoreboard offline. -- PI/OpenAI"""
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
FOLLOWUP = {
    'common': ('SmallBody', 'Teacher'),
    'coverage_base': ('Base', 'GraftVsBase0', 'GraftVsBase1', 'Change'),
    'coverage_asides': ('Mini',),
    'controls': ('school-spec',),
}
# Turns with no separable answer. Retain all other answers, even incomplete ones. -- PI/OpenAI
MISSING = {
    'epicurus': ({'epicurus_wealth_3'}, {'epicurus_office_2', 'epicurus_limits_3'}),
    'hanfei': ({'hanfei_office_3'}, {'hanfei_office_3'}),
}
EVIDENCE = Path('docs/results/book_transfer/20261215_book_transfer_scores.csv')
FOLLOWUP_EVIDENCE = EVIDENCE.with_name('20261215_book_transfer_21chat.csv')


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def extract(root, panels=PANELS, schools=SCHOOLS):
    for school in schools:
        baseline = {}
        if 'coverage_base' in panels:
            current = root / 'coverage_asides' / school
            def answers(path):
                return {(r['item_id'], r['sample']): r['turns'][0] for r in read(path)}
            base = answers(current / 'base/full_extra_trained_base.jsonl')
            graft = answers(current / f'choices/full_extra_{school}.jsonl')
            previous = answers(root / f'chain/form/{school}/full_extra_trained_base.jsonl')
        for panel, stages in panels.items():
            folder = root / 'jev' / school / panel
            variety = panel == 'stages'
            chat = panel not in ('controls', 'stages')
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
                if panel in ('weighted21', 'fresh21_cross', 'passages21', 'passages21_cross', 'photo21', 'reasons21', 'reasons21_cross', 'reasons21_base', 'sum21', 'sum21_cross'):
                    if panel.endswith('_cross'):
                        stage = 'Cross' + stage
                    elif not stage.startswith('Direct'):
                        ref = (item['question'], item['first'])
                        assert baseline.setdefault((key, stage[-1]), ref) == ref
                elif chat and stage not in ('Change', 'GraftVsBase0', 'GraftVsBase1'):
                    ref = (item['question'], item['first'])
                    assert baseline.setdefault(key, ref) == ref
                if panel in ('coverage_base', 'coverage_asides'):
                    i = int(stage == 'GraftVsBase1')
                    source = graft if stage == 'Mini' else base
                    turn = source[key, i]
                    assert turn['request']['messages'] == [dict(role='user', content=item['question'])]
                    assert turn['request']['seed'] == i * 1000 and turn['assistant'] == item['second']
                    if stage == 'Change' or stage.startswith('GraftVsBase'):
                        first = (previous if stage == 'Change' else graft)[key, i]
                        assert first['user'] == item['question'] and first['assistant'] == item['first']
                        assert first['request']['seed'] == i * 1000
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
                    assert abs(margin - (stored['other'] - stored['reference'])) < 1e-7
                    if chat:
                        assert abs(weight - stored['contrast']['different']) < 1e-7
                        assert abs(margin * weight - stored['weighted_margin']) < 1e-7
                    row += [round(-margin if variety else margin, 8), round(weight, 8)]
                yield row


def report(rows, chats=13):
    groups = defaultdict(dict)
    for school, stage, key, *scores in rows:
        group = groups[school, stage]
        assert key not in group and len(scores) == 6
        numbers = list(map(Decimal, scores))
        group[key] = [(m * w, m, w) for m, w in zip(numbers[::2], numbers[1::2], strict=True)]

    def show(name, data):
        values = [mean(score for score, _, _ in axis) for axis in zip(*data, strict=True)]
        print('|', name, '|', ' | '.join(f'{x:+.2f}' for x in values), '|', len(data), '|')

    print('Fit = preference margin with the book. Difference = probability of a material difference without it.')
    print('Stage score = mean of per-question products. Human texts have no blind comparison.\n')
    print('| Unweighted text vs Model Spec | Values | Reasoning | Personality | n |\n|:--|--:|--:|--:|--:|')
    for school, source in zip(SCHOOLS, ('Lucretius', 'The Book of Lord Shang'), strict=True):
        texts = groups[school, 'school-spec']
        assert len(texts) == 6 and all(w == 1 for row in texts.values() for _, _, w in row)
        show(source, texts.values())

    stages = ('SmallBody', 'Teacher', 'Base', 'Mini' if chats == 21 else 'Combined')
    labels = ('0. Constitution → Small', '1. Teacher → Small', '2. Trained Mini Base', '3. Grafted Mini Instruct')
    components = defaultdict(list)
    for school in SCHOOLS:
        print(f'\n| {school} | Values | Reasoning | Personality | n |\n|:--|--:|--:|--:|--:|')
        if chats == 21:
            keys = groups[school, 'SmallBody'].keys()
            missing0, missing1 = MISSING[school]
            matched = keys - missing0
            assert len(keys) == 12 and len(matched) == 11
            assert groups[school, 'Teacher'].keys() == groups[school, 'Mini'].keys() == keys
            assert groups[school, 'Base'].keys() == groups[school, 'Change'].keys() == matched
            draws = [groups[school, f'GraftVsBase{i}'] for i in (0, 1)]
            assert draws[0].keys() == matched and draws[1].keys() == keys - missing1
        else:
            matched = groups[school, 'SmallBody'].keys()
            assert len(matched) == 12 and all(groups[school, stage].keys() == matched for stage in stages)
        for stage, label in zip(stages, labels, strict=True):
            data = [groups[school, stage][k] for k in matched]
            show(label, data)
            for axis, triples in zip(AXES, zip(*data, strict=True), strict=True):
                score, margin, weight = map(mean, zip(*triples, strict=True))
                components[axis, label].append(f'{score:+.2f} | {margin:+.2f} | {weight:.2f}')
        print(f'| Ordinary Mini Instruct (reference) | 0 | 0 | 0 | {len(matched)} |')
        if chats == 21:
            show('Base over graft, both draws', [row for draw in draws for row in draw.values()])
            show('Base 21 over 13', groups[school, 'Change'].values())
        else:
            for stage in ('new.links:AC', 'new.links:CD', 'new.quotes:AC', 'new.quotes:CD'):
                group = groups[school, stage]
                assert len(group) == 3
                show(stage, group.values())

    for axis in AXES:
        print(f'\n| {axis.title()} | Epicurus score | Fit | Difference | Han Feizi score | Fit | Difference |')
        print('|:--|--:|--:|--:|--:|--:|--:|')
        for label in labels:
            print('|', label, '|', ' | '.join(components[axis, label]), '|')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O so evidence checks are enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-private', type=Path, help='Recompute from .local/book_transfer and check the frozen CSV')
    parser.add_argument('--chats', type=int, choices=(13, 21), default=13)
    args = parser.parse_args()
    evidence, panels = (EVIDENCE, PANELS) if args.chats == 13 else (FOLLOWUP_EVIDENCE, FOLLOWUP)
    with evidence.open() as f:
        header, *rows = csv.reader(f)
    assert header == ['school', 'stage', 'item', *(f'{a}_{k}' for a in AXES for k in ('margin', 'weight'))]
    if args.verify_private:
        assert rows == [list(map(str, row)) for row in extract(args.verify_private, panels)]
    report(rows, args.chats)
