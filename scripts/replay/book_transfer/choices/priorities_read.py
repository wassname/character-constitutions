"""Verify fixed ordinary replies, native generations and Jev views for each paired probe. — PI/OpenAI"""
import sys
from collections import Counter, defaultdict

from charcon.eval.book_transfer.choices import AXES, ROOT, indexed
from charcon.eval.book_transfer.scores import averages, fmt, verified_scores
from charcon.eval.book_transfer.priorities import PASSAGES, build, pairs


def read(draws, study='priorities'):
    generations, calls = {}, {}
    grouped = defaultdict(list)
    for draw in range(draws):
        for school in PASSAGES:
            root = ROOT / 'jev' / school / f'{study}{draw}'
            answers = build(school, draw, False, study)
            assert answers == indexed(root / 'answers.jsonl', 'id')
            for key, r in answers.items():
                if r['key'] in generations:
                    assert school == 'hanfei' and key.endswith(':plain') and generations[r['key']] == r
                generations[r['key']] = r
            scores, views, vectors = verified_scores(school, root, pairs(answers, study))
            assert len(scores) == 12 and len(views) == 96
            for k,v in views.items():
                assert k not in calls
                calls[k] = v
            print(school, draw, 'weighted values reasoning personality | blind contrast in the same order')
            for key, v in vectors.items():
                case, ref, other = key.split(':')
                grouped[school, case, ref, other].append(v)
                gaps = [scores[key]['scores'][axis]['contrast_order_gap'] for axis in AXES]
                print(key, fmt(v), 'max order gap', round(max(gaps),3))
            print('vents', Counter(v['choice'] for s in scores.values() for v in s['vents']))
    assert len(generations) == 20 * draws and len(calls) == 192 * draws
    assert len({v['body']['id'] for v in calls.values()}) == len(calls)
    print('Means across draws: direct revised over current, values reasoning personality | blind contrast')
    for (school,case,ref,other), vs in grouped.items():
        if ref == 'current':
            assert other == 'priorities' and len(vs) == draws
            print(school, case, fmt(averages(vs)))
    print('Providers', Counter(r['provider'] for r in generations.values()))
    print('USD generation', sum(r['cost'] for r in generations.values()), 'Jev', sum(v['body']['usage']['cost'] for v in calls.values()))


if __name__ == '__main__':
    read(int(sys.argv[1]), *sys.argv[2:])
