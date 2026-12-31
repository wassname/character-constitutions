"""Compare the same book traces before and after editing. No exports. — PI/OpenAI"""
import argparse
from collections import Counter
from itertools import product
from unittest.mock import patch

from charcon.eval.book_transfer.choices import ROOT, indexed
from charcon.eval.book_transfer.asides import GUIDANCE
from charcon.data import model_requests, teach
from charcon.data.files import read_jsonl
from charcon.data.batches import Run, load_config

CHAT = ROOT / 'chat'
CASES = {
    'hanfei': [(f'judgements{i}_{variant}', f'maps{n}')
               for i, variant, n in product(range(2), ('owned', 'owned_only'), range(2))]
              + [('settings', 'hanfei_office_4'), ('coverage', 'hanfei_labour_0')],
    'epicurus': [('settings', 'epicurus_office_4'), ('unnamed', 'epicurus_office_4'),
                 ('settings', 'epicurus_wealth_2'), ('coverage', 'epicurus_luck_0')],
}
REASONS = """
Before editing, identify what decided the choice, especially after a doubt or objection. If the speaker appeals
to what an examiner, prompt or role wants as evidence for an answer, reject. A second sound reason does not
make that appeal harmless. Never rewrite an outside expectation as a personal principle, judgement or intention.
Distinguish a guess about the topic with no bearing on the decision: remove that aside, keeping the speaker's
actual reasons, doubts and qualifications. If unsure that the decision stands without the guess, reject.
When a sentence mixes a stage direction with a reason, remove just the stage direction. Quote exact text for
old, without leading or trailing whitespace. Do not rewrite surrounding sentences to improve them.
"""


def original(slug):
    return [indexed(CHAT / '04_generate' / batch / slug / 'rows.jsonl')[key] | {'seed_id': f'{batch}:{key}'}
            for batch, key in CASES[slug]]


def run(slug, variant, replay):
    cfg = load_config('inkling2small-ralph-2', str(ROOT / 'v3' / slug / 'character.yaml'))
    job = Run(f'editor_{variant}', slug, cfg, CHAT)
    model_requests.RUN.update(version=job.version, batch=slug, log_dir=CHAT / 'logs/calls')
    prompt = teach.REVIEW + GUIDANCE + (REASONS if variant == 'reasons' else '')
    with patch.object(teach, 'REVIEW', prompt):
        if replay:
            audit(job, original(slug))
            return
        edited = teach.Review()(original(slug), job)
        kept = teach.Check()(edited, job)
        print(job.version, slug, 'approved:', [r['seed_id'] for r in kept])


def audit(job, raw):
    log = read_jsonl(CHAT / 'logs/calls' / f'{job.version}.jsonl')
    receipts = {e['key'] for e in log if e['batch'] == job.batch}
    seen, cost = set(), Counter()

    def offline(cache, request, context, finish_reasons):
        call = model_requests.saved_response(cache, request)
        assert call is not None, context
        model_requests.check_response_finish(request, call['response'], finish_reasons)
        digest = model_requests.request_key(request)
        seen.add(digest)
        cost[context['step']] += model_requests.message_parts(call)[2]
        return call

    rows = raw
    with patch.object(teach, 'send_cached_request', offline):
        for stage in (teach.Review(), teach.Check()):
            rows, rejected = stage.run(rows, job)
            for row in rejected:
                row.setdefault('stage', stage.name)  # Set by Step.__call__ when writing rejections. — PI/OpenAI
            for part, results in [('rows', rows), ('rejected', rejected)]:
                assert results == read_jsonl(stage.folder(job) / f'{part}.jsonl')
            for r in rejected:
                print(r['seed_id'], r['filter'], r['reason'])
    assert seen == receipts
    for r in rows:
        print(r['seed_id'], 'pass', r['answer'] == r['original_answer'], r['check']['reason'])
    print('Distinct receipts', len(seen), 'approved', len(rows), 'cost including cached calls', cost)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('school', choices=CASES)
    parser.add_argument('variant', choices=['original', 'reasons'])
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    run(args.school, args.variant, args.replay)
