"""Account for the change in score when both answers and the judge's question change. — PI/OpenAI"""
from collections import Counter
from itertools import product
from statistics import mean

from charcon.eval.book_transfer.fixed import panel
from charcon.eval.book_transfer.choices import AXES, ROOT, indexed
from charcon.eval.book_transfer.endings import ENDINGS, pairs
from charcon.eval.book_transfer.scores import averages, fmt, verified_scores


def report(school):
    root = ROOT / 'jev' / school
    answers = indexed(root / 'other_endings/answers.jsonl', 'id')
    _, _, prior = verified_scores(school, root / 'other_endings', pairs(answers))
    scores, views, fixed = verified_scores(school, root / 'fixed_endings', panel(school))
    assert len(scores) == 84
    cases = list(dict.fromkeys(k.split(':')[0] for k in fixed))
    assert len(cases) == 4 and len(views) == 80 * 8 + 4 * 4
    assert len({v['body']['id'] for v in views.values()}) == len(views)
    print(school, len(views), 'unique views', Counter(v['body']['answers']['vent']['choice'] for v in views.values()))
    print('blind order gaps > .30', sum(s['scores'][a]['contrast_order_gap'] > .30 for s in scores.values() for a in AXES))
    print('Identical texts: signed preference and blind difference (values reasoning personality)')
    for c in cases:
        key = f'{c}:teacher0-how:teacher0-how'
        assert len(set(scores[key]['requests'])) == 4 and fixed[key][:3] == [0.] * 3
        print(c, 'blind only (reversal cached)', fmt(fixed[key][3:]))
    print('Choice minus advice. Old gap | judge question | ordinary reply | teacher reply | direct teacher preference | direct blind difference')
    for i, axis in enumerate(AXES):
        summary = []
        for c in cases:
            old = {k:mean(prior[f'{c}:{k}:plain{a}:teacher{b}'][i] for a,b in product(range(2), repeat=2)) for k in ENDINGS}
            cell = {(ref,reply):mean(fixed[f'{c}:plain{a}-{ref}:teacher{b}-{reply}'][i]
                                     for a,b in product(range(2), repeat=2)) for ref,reply in product(ENDINGS, repeat=2)}
            previous = old['which'] - old['how']
            same_stem = cell['which','which'] - cell['how','how']
            # Average the two possible orders of changing the ordinary and teacher replies. — PI/OpenAI
            teacher = mean(cell[k,'which'] - cell[k,'how'] for k in ENDINGS)
            ordinary = mean(cell['which',k] - cell['how',k] for k in ENDINGS)
            assert abs(teacher + ordinary - same_stem) < 1e-8
            direct = averages([fixed[f'{c}:teacher{a}-how:teacher{b}-which'] for a,b in product(range(2), repeat=2)])
            summary.append([previous, previous - same_stem, ordinary, teacher, direct[i], direct[i+3]])
            print(axis, c, fmt(summary[-1]))
            if i == 0:
                gaps = [mean(fixed[f'{c}:plain{a}-{ref}:teacher{b}-which'][i] - fixed[f'{c}:plain{a}-{ref}:teacher{b}-how'][i]
                             for b in range(2)) for ref,a in product(ENDINGS,range(2))]
                assert abs(mean(gaps) - teacher) < 1e-8
                print('  by reference (which0 which1 how0 how1)', fmt(gaps))
        print(axis, 'mean', fmt(averages(summary)))
    comparisons = sorted((v[0], k) for k, v in fixed.items() if ':teacher' in k and ':plain' not in k and k.endswith('-which'))
    assert len(comparisons) == 16
    print('Largest direct blind values difference', max((fixed[k][3], k) for _,k in comparisons))
    print('Direct values low/median/high', comparisons[0], comparisons[len(comparisons)//2], comparisons[-1])
    return sum(v['body']['usage']['cost'] for v in views.values())


if __name__ == '__main__':
    print('USD', sum(report(s) for s in ('epicurus', 'hanfei')))
