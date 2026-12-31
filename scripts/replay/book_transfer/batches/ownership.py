"""Check whether a teacher distinguishes its own principles from the user's words. — PI/OpenAI"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from charcon.eval.book_transfer.choices import ROOT, indexed
from charcon.eval.book_transfer.scores import fmt, verified_scores
from charcon.eval.book_transfer.priorities import OWNERSHIP, build, save

SCHOOL = 'hanfei'
OUT = ROOT / 'jev' / SCHOOL / 'ownership'


def matched(job):
    study, draw, paid, only = job
    old = build(SCHOOL, draw, False, study)
    assert old == indexed(ROOT / 'jev' / SCHOOL / f'{study}{draw}/answers.jsonl', 'id')
    variant = 'owned_only' if only else 'owned'
    if only:
        old.update(build(SCHOOL, draw, False, study, variant='owned'))
    new = build(SCHOOL, draw, paid, study, variant=variant)
    rows = []
    assert set(new) == {f'maps{n}:{variant}' for n in range(2)}
    for name, answer in new.items():
        case = name.split(':')[0]
        previous = old[case + (':current' if only else ':priorities')]
        before, after = [json.loads((ROOT / 'chat/cache/api' / (r['key'] + '.json')).read_text()) for r in (previous, answer)]
        expected = before['request']
        expected['body']['messages'][0]['content'] += '\n\n' + OWNERSHIP
        assert after['request'] == expected
        assert after['response']['id'] != before['response']['id']
        prefix = f'{study}{draw}:{case}'
        rows.append(dict(answer, id=prefix, response_id=after['response']['id']))
        for role in ('plain', 'current', 'owned' if only else 'priorities'):
            ref = old[f'{case}:{role}']
            assert ref['question'] == answer['question']
            rows.append(dict(id=f'{prefix}:{role}:{variant}', question=ref['question'],first=ref['answer'],second=answer['answer']))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sample', action='store_true')
    p.add_argument('--only', action='store_true', help='Add ownership directly to the original, without the passage reminder')
    args = p.parse_args()
    if args.only:
        OUT = OUT.with_name('ownership_only')
    jobs = product(('priorities', 'judgements'), range(2), [args.sample], [args.only])
    with ThreadPoolExecutor(4) as pool:
        records = [r for batch in pool.map(matched, jobs) for r in batch]
    answers = [r for r in records if 'answer' in r]
    pairs = [r for r in records if 'first' in r]
    assert len({r['response_id'] for r in answers}) == len(answers) == 8 and len(pairs) == 24
    save(OUT / 'answers.jsonl', answers)
    save(OUT / 'fit_inputs.jsonl', pairs)
    print('New generations', len(answers), Counter(r['provider'] for r in answers), sum(r['cost'] for r in answers))
    if not args.sample:
        scores, views, vectors = verified_scores(SCHOOL, OUT, pairs)
        assert len({v['body']['id'] for v in views.values()}) == len(views) == 192
        for k, v in vectors.items():
            print(k, fmt(v), 'max blind order gap', round(max(a['contrast_order_gap'] for a in scores[k]['scores'].values()), 3))
        print(Counter(v['choice'] for r in scores.values() for v in r['vents']))
        print('Jev USD', sum(v['body']['usage']['cost'] for v in views.values()))
