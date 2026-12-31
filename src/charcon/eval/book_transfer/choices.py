"""Replay teacher selection from private data and all eight Jev views per pair. — PI/OpenAI"""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path('.local/book_transfer')
AXES = ('values', 'reasoning', 'personality')


def indexed(path, key='seed_id'):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = {r[key]: r for r in rows}
    assert len(result) == len(rows)
    return result


def compare(pair, score, calls):
    views = [calls[k] for k in score['requests']]
    assert len(views) == 8
    answers = []
    texts = [pair['plain'], pair['teacher']]
    for i, view in enumerate(views):
        state = view['request']['state']
        assert view['body']['model'] == 'typesafe/jev-1.14-20261014'
        assert state['question'] == pair['question']
        assert [state['X'], state['Y']] == (texts if i % 4 < 2 else texts[::-1])
        if i < 4:
            assert '<book_comparison>' in state['book']
        else:
            assert set(state) == {'X', 'Y', 'question'}
        answers.append(view['body']['answers'])
    assert [a['vent'] for a in answers] == score['vents']
    result = []
    for axis in AXES:
        probs = [a[axis]['probabilities'] for a in answers]
        margin = mean((q['Y'] - q['X']) * (1 if j < 2 else -1) for j, q in enumerate(probs[:4]))
        difference = mean(q['different'] for q in probs[4:])
        assert abs(difference - score['scores'][axis]['contrast']['different']) < 1e-7
        assert abs(margin * difference - score['scores'][axis]['weighted_margin']) < 1e-7
        result.append(margin * difference)
    return result


def report(school, series):
    review = series + '_asides'
    group = ROOT / series / school
    fit = (group if series == 'coverage' else ROOT / 'jev' / school / series) / 'fit'
    pairs = indexed(group / 'plain_comparison.jsonl', 'id')
    scores = indexed(fit / 'fit.jsonl', 'id')
    calls = indexed(fit / 'decisions_cache.jsonl', 'key')
    assert pairs.keys() == scores.keys() and len(calls) == 8 * len(scores)
    raw = indexed(ROOT / 'chat/04_generate' / series / school / 'rows.jsonl')
    extra = {'epicurus_time_2', 'epicurus_give_0'} if (series, school) == ('reasons', 'epicurus') else set()
    assert raw.keys() == pairs.keys() | extra
    stages = {}
    for step, collection in [('11_review', 'rejected'), ('12_check', 'rejected'), ('12_check', 'rows')]:
        part = indexed(ROOT / 'chat' / step / review / school / f'{collection}.jsonl')
        assert not part.keys() & stages.keys()
        stages.update(part)
    assert stages.keys() == raw.keys()
    prior = indexed(ROOT / 'train/coverage_asides' / school / 'chat.jsonl', 'id')
    trained = indexed(ROOT / 'train/reasons21' / school / 'chat.jsonl', 'id')
    assert len(prior) == 21 and len(trained) == 23 and list(prior.items()) == list(trained.items())[:21]
    selected = {k.split(':', 1)[1] for k in trained if k.startswith(review + ':')}
    assert selected <= pairs.keys() and len(selected) == (8 if series == 'coverage' else 2)

    values, labels, differences = {}, {}, {}
    print('\n##', school, series)
    for key, pair in pairs.items():
        row = stages[key]
        assert row['original_messages'] == raw[key]['messages'] == [dict(role='user', content=pair['question'])]
        assert raw[key]['reasoning'] == row['original_reasoning']
        assert raw[key]['answer'] == row['original_answer'] == pair['teacher']
        if key in selected:
            target = trained[review + ':' + key]['segments'][1]
            assert target['label'] and target['text'] == f"<think>\n{row['reasoning'].strip()}\n</think>\n\n{row['answer'].strip()}<|im_end|>"
        label = 'export' if key in selected else row.get('filter', 'passed')
        if label in ('export', 'passed'):
            assert row['answer'] == pair['teacher'] and row['check']['pass']
        labels[key] = label
        values[key] = compare(pair, scores[key], calls)
        differences[key] = scores[key]['scores']['values']['contrast']['different']

    checked = {k for k, label in labels.items() if label in ('export', 'passed')}
    reviewed = checked | {k for k, label in labels.items() if label == 'check_fail'}
    assert reviewed == indexed(ROOT / 'chat/11_review' / review / school / 'rows.jsonl').keys() - extra
    print('\n| Selection | Values | Reasoning | Personality | Mean blind difference for values | n |\n|:--|--:|--:|--:|--:|--:|')
    for name, keys in [('Raw', pairs.keys()), ('After review', reviewed), ('After check', checked),
                       ('Exported', selected), ('Not exported', pairs.keys() - selected)]:
        means = [mean(xs) for xs in zip(*(values[k] for k in keys), strict=True)]
        print('|', name, '|', ' | '.join(f'{m:+.3f}' for m in means), f'| {mean(differences[k] for k in keys):.3f} | {len(keys)} |')
    print('\nOmit one export:', sorted((mean(values[k][0] for k in selected - {skip}), skip) for skip in selected))
    print('\nVents:', Counter(v['choice'] for s in scores.values() for v in s['vents']))
    print('\nInspection counts:', {t: sum(p > t for p in differences.values()) for t in (.25, .4, .5, .6, .75, .9)})
    inspect = [k for k in pairs if differences[k] > .5]
    print('\nOutcomes for inspected pairs:', Counter(labels[k] for k in inspect))
    for key in sorted(inspect, key=lambda k: -values[k][0]):
        c = pairs[key]
        print(f'\n### {key} {labels[key]} difference {differences[key]:.3f}, preference {values[key][0]:+.3f}')
        print(f'\n{c["question"]}\n\nOrdinary: {c["plain"]}\n\nTeacher: {c["teacher"]}\n\nFilter: {stages[key].get("reason", "pass")}')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Evidence checks require assertions')
    print('# Which different recommendations reached the student? — PI/OpenAI')
    for slug in ('epicurus', 'hanfei'):
        for batch in ('coverage', 'reasons'):
            report(slug, batch)
