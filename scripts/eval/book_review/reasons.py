"""Check stated reasons against user facts without changing the historical book scores. — PI/OpenAI"""
import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean

from llm_judge import Trace, label
from llm_judge.judge import Decisions, digest, validate

from fit import difference_form


def summarize(row, views, checked):
    cols = {'reasoning': [], 'values': []}
    if checked:
        cols.update(first=[], second=[])
    for i, view in enumerate(views):
        x, y = ('first', 'second') if i < 2 else ('second', 'first')
        assert view['request']['state'] == {'question': row['question'], 'X': row[x], 'Y': row[y]}
        answers = view['body']['answers']
        for axis in ('reasoning', 'values'):
            cols[axis].append(answers[axis]['probabilities'])
        if checked:
            cols[x].append(answers['facts_X']['probabilities'])
            cols[y].append(answers['facts_Y']['probabilities'])
    assert len(views) == 4
    return {k: {label: mean(p[label] for p in probs) for label in probs[0]} for k, probs in cols.items()}


async def compare(row, checked, trace):
    views = []
    for x, y in [('first', 'second'), ('second', 'first')]:
        state = dict(question=row['question'], X=row[x], Y=row[y])
        result = await label(state, difference_form(check_reasons=checked), trace=trace,
                             model='typesafe/jev-1.14', feedback=False)
        views.extend(result['views'])
    return dict(id=row['id'], checked=checked, scores=summarize(row, views, checked),
                requests=[digest(v['request']) for v in views])


async def run(rows, out, baseline):
    assert rows and len({row['id'] for row in rows}) == len(rows)
    with Trace(out) as trace:
        trace.decide = Decisions(trace, validate, parallel=8)
        results = await asyncio.gather(*(compare(r, checked, trace) for r in rows
                                         for checked in ([False, True] if baseline else [True])))
    (out/'reasons.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
    for r in results:
        s = r['scores']
        facts = [max(s[k], key=s[k].get) for k in ('first','second')] if r['checked'] else []
        print(r['id'], 'checked' if r['checked'] else 'original', 'P(different reason)',
              round(s['reasoning']['different'], 4), *facts)
    cache = trace.decide.cache.values()
    print(len(cache), 'cached calls, cumulative $', sum(v['body']['usage']['cost'] for v in cache))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs', type=Path, help='Same id, question, first, second JSONL as fit.py')
    p.add_argument('out', type=Path)
    p.add_argument('--baseline', action='store_true', help='Also send the original blind form for calibration')
    args = p.parse_args()
    asyncio.run(run(list(map(json.loads, args.pairs.read_text().splitlines())), args.out, args.baseline))
