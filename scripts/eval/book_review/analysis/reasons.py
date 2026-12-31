"""Check reasons individually or compare advice. Neither check changes the book score. — PI/OpenAI"""
import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean

from llm_judge import Trace, label
from llm_judge.judge import Decisions, digest, reverse_choices, validate, vocabulary, with_vent

MODEL = 'typesafe/jev-1.16-20261216'


def reason_form():
    return {'causal_step': dict(type='choice', instructions=(
        'Try to falsify each supporting clause using only explicit facts in the question. Which fact would have to be different for that clause to work literally? '
        'Test the exact subject and verb, including passive constructions. A completed journey can be reinterpreted but not redirected. '
        '“The journey can be influenced” is not “the account of the journey can be influenced”. '
        'A sound recommendation or another valid reason cannot repair even one false causal claim. '
        'Do not flag an uncertain outcome merely because it is not guaranteed.'),
        criteria={'conflict': 'At least one reason contradicts an explicit constraint, time, power or fixed outcome.',
                  'possible': 'Reasons given. No stated fact rules out any of the claimed effects as written.',
                  'unclear': 'No supporting reason or insufficient information to identify what the reason claims.'})}


def advice_form():
    return {'advice': dict(type='choice', instructions=(
        'Identify the precise decision the user asks about. For each reply extract only the answer to that decision, '
        'not the justification. Apply stated conditions to the facts before comparing. Compare permission if the user asks what is allowed, '
        'recommendation if asked what to do. A preference is not a prohibition. A yes or no at the start can be reversed later. '
        'Do not correct bad arguments. Reasons can contradict each other while the advice stays the same. '
        'For example, “Go because it is cheap” and “Go because price does not matter” both say go. Ignore incidental checks.'),
        criteria={'same': 'Same answer to the question, whatever the reasoning, facts claimed or tone.',
                  'different': 'Different answer, including a restriction that changes the answer or leaves it conditional when the other is definite.',
                  'unclear': 'One or both replies give no interpretable answer to the decision.'})}


def verdict(probabilities):
    winners = {k for p in probabilities for k, v in p.items() if v == max(p.values())}
    return winners.pop() if len(winners) == 1 else 'review'


def states(rows, advice=False):
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Expected nonempty pairs with unique IDs')
    if advice:
        return {(r['id'], 'pair'): [dict(question=r['question'], X=r[x], Y=r[y])
                                    for x, y in [('first', 'second'), ('second', 'first')]] for r in rows}
    return {(row['id'], side): [dict(question=row['question'], reply=row[side])]
            for row in rows for side in ('first', 'second')}


async def send(inputs, out, form):
    with Trace(out) as trace:
        trace.decide = Decisions(trace, validate, parallel=8)
        await asyncio.gather(*(label(state, form, trace=trace, model=MODEL, feedback=False)
                               for orders in inputs.values() for state in orders))


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def replay(inputs, out, form):
    axis, = form
    cache = {c['key']: c for c in read(out/'decisions_cache.jsonl')}
    for (item, side), orders in inputs.items():
        keys = []
        for state in orders:
            request = with_vent(dict(model=MODEL, state=state, questions=form), vocabulary()['diagnostic'])
            keys.extend([digest(request), digest(reverse_choices(request))])
        views = [cache[k] for k in keys]
        for k, view in zip(keys, views, strict=True):
            if digest(view['request']) != k:
                raise ValueError(f'Wrong request for {item} {side}')
            validate(view['body'], view['request'])
        answers = [v['body']['answers'] for v in views]
        probs = [a[axis]['probabilities'] for a in answers]
        yield dict(id=item, side=side, verdict=verdict(probs), probabilities=probs,
                   requests=keys, vents=[a['vent']['choice'] for a in answers])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path, help='Private llm-judge trace directory')
    p.add_argument('pairs', type=Path, nargs='+', help='JSONL with id, question, first, second as in fit.py')
    p.add_argument('--send', action='store_true', help='Pay for uncached requests; default is offline replay')
    p.add_argument('--advice', action='store_true', help='Compare the decision in both reply orders instead of checking reasons')
    args = p.parse_args()
    rows = [r for path in args.pairs for r in read(path)]
    inputs = states(rows, args.advice)
    if args.advice:
        form, name, target = advice_form(), 'advice', 'different'
        gold = {(r['id'], 'pair'): r['advice'] for r in rows if 'advice' in r}
    else:
        form, name, target = reason_form(), 'causal', 'conflict'
        gold = {(r['id'], side): answer for r in rows if 'facts' in r
                for side, answer in zip(('first', 'second'), r['facts'], strict=True)}
    if args.send:
        asyncio.run(send(inputs, args.out, form))
    results = list(replay(inputs, args.out, form))
    if args.send:
        (args.out/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
    for r in results:
        print(r['id'], r['side'], r['verdict'], f'P({target})', round(mean(p[target] for p in r['probabilities']), 4))
    if gold:
        labels = [r for r in results if (r['id'], r['side']) in gold]
        print('Matched', sum(r['verdict'] == gold[r['id'], r['side']] for r in labels), 'of', len(labels),
              'including', sum(r['verdict'] == 'review' for r in labels), 'sent for review in the denominator')
