"""Audit the saved teacher → review → check chain without sending requests. — PI/OpenAI"""
import json
from collections import Counter
from itertools import product
from pathlib import Path

from charcon.eval.book_transfer.choices import ROOT, indexed
from charcon.eval.book_transfer.asides import GUIDANCE
from charcon.data.edit import apply
from charcon.data.model_requests import message_parts, request_key
from charcon.data.files import read_jsonl

chat = ROOT / 'chat'
systems, seen = {}, set()
cost, calls, outcomes = Counter(), Counter(), Counter()
for draw, variant in product(range(2), ('owned', 'owned_only')):
    batch = f'judgements{draw}_{variant}'
    version = batch + '_asides'
    raw = indexed(chat / '04_generate' / batch / 'hanfei/rows.jsonl')
    assert set(raw) == {'maps0', 'maps1'}
    finished = {}
    for stage, part in [('11_review', 'rejected'), ('12_check', 'rejected'), ('12_check', 'rows')]:
        for key, row in indexed(chat / stage / version / 'hanfei' / f'{part}.jsonl').items():
            assert key not in finished
            finished[key] = row
            original = raw[key]
            prefix = '' if row.get('filter') == 'review_error' else 'original_'
            assert all(row[prefix + k] == original[k] for k in ('messages', 'reasoning', 'answer'))
            if 'review' in row:
                changed = apply(original, row['review']['edits'])
                assert all(changed[k] == row[k] for k in ('messages', 'reasoning', 'answer'))
            if part == 'rows':
                assert row['check']['pass'] and row['answer'] == original['answer']
            outcome = row.get('filter', 'pass')
            outcomes[outcome] += 1
            print(batch, key, outcome, row.get('reason', ''))
            for step in ('factual_audit', 'rlhf_audit', 'review', 'check'):
                if step in row and row[step].get('vent'):
                    print(step, 'vent:', row[step]['vent'])
    assert finished.keys() == raw.keys()
    linked = set()
    for event in read_jsonl(chat / 'logs/calls' / f'{version}.jsonl'):
        step, key, digest = event['step'], event['seed_id'], event['key']
        call = json.loads((Path(event['cache']) / f'{digest}.json').read_text())
        req = call['request']
        assert request_key(req) == digest and event['batch'] == 'hanfei'
        sys, user = req['body']['messages']
        assert '<book_comparison>' in sys['content']
        assert sys['content'] == systems.setdefault(step, sys['content'])
        if step == 'review':
            assert GUIDANCE in sys['content']
        packet = json.loads(user['content'])
        source = finished[key] if step == 'check' else raw[key]
        assert packet['reply'] == source['answer']
        if step == 'rlhf_audit':
            assert packet['user'] == source['messages'][0]['content']
        else:
            assert packet['conversation'] == source['messages'] and packet['notes'] == source['reasoning']
        if step == 'check' and packet['edits']:
            assert packet['before_edit'] == dict(conversation=raw[key]['messages'], notes=raw[key]['reasoning'], reply=raw[key]['answer'])
        text, notes, usd = message_parts(call)
        if finished[key].get('filter') == 'review_error':
            if step == 'review':
                proposal = json.loads(text)
                try:
                    apply(raw[key], proposal['edits'])
                except ValueError as error:
                    assert str(error) in finished[key]['reason']
                    print(batch, key, req['attempt'], repr(str(error)))
                else:
                    raise AssertionError('expected an invalid replacement')
        elif req['attempt'] == finished[key][step]['attempt']:
            saved = finished[key][step]
            assert saved['notes'] == notes and saved['served'] == call['response']['model']
            parsed = json.loads(text[text.index('{'):text.rindex('}')+1])
            if step == 'review' and parsed['verdict'] != 'edit':
                parsed.pop('edits', None)  # Rejected edit suggestions were never applied. — PI/OpenAI
            assert all(v == saved[k] for k, v in parsed.items())
            linked.add((key, step))
        if digest not in seen:
            cost[step] += usd
            calls[step] += 1
            seen.add(digest)
    assert linked == {(k, s) for k, r in finished.items() for s in ('factual_audit', 'rlhf_audit', 'review', 'check') if s in r}
print(outcomes, calls, cost, sum(cost.values()))
