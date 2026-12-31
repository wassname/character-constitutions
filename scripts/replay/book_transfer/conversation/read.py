"""Check the teacher, ordinary and Jev comparisons for two wordings, offline. — PI/OpenAI"""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from charcon.eval.book_transfer.choices import ROOT, compare, indexed
from charcon.data.edit import apply
from charcon.data.model_requests import message_parts, request_key
from charcon.data.files import read_jsonl

questions = json.loads(Path(__file__).with_name('book_conversation.json').read_text())
spend = Counter()
for school in ('epicurus', 'hanfei'):
    ids = [key for key in questions if key.startswith(school + '_')]
    assert len(ids) == 6
    for batch in ('matched_advice', 'conversation'):
        folder = ROOT / batch / school
        rows = indexed(ROOT / 'chat/04_generate' / batch / school / 'rows.jsonl')
        pairs = indexed(folder / 'plain_comparison.jsonl', 'id')
        calls = read_jsonl(ROOT / f'chat/logs/calls/{batch}.jsonl')
        keys = {r['seed_id']: r['key'] for r in calls if r['step'] == 'generate' and r['batch'] == school}
        assert rows.keys() == pairs.keys() == keys.keys()
        if batch == 'matched_advice':
            before = rows
        else:
            assert rows.keys() == set(ids)
        scores = indexed(folder / 'fit/fit.jsonl', 'id')
        views = indexed(folder / 'fit/decisions_cache.jsonl', 'key')
        assert scores.keys() == rows.keys() and len(views) == 8 * len(scores)
        axes, vents, providers = [], Counter(), Counter()
        for key in ids:
            r, p = rows[key], pairs[key]
            assert p['teacher'] == r['answer'] and r['messages'] == [dict(role='user', content=p['question'])]
            if batch == 'conversation':
                assert questions[key] == p['question'] and r['original_request'] == before[key]['messages'][0]['content']
                assert r['situation'] == before[key]['situation']
            for name, cache, digest in [('teacher', 'chat/cache/api', keys[key]), ('plain', 'cache', p['key'])]:
                call = json.loads((ROOT / cache / f'{digest}.json').read_text())
                req, response = call['request'], call['response']
                assert request_key(req) == digest and req['attempt'] == 0
                assert response['model'] == 'thinkingmachines/inkling-2-small' and response['choices'][0]['finish_reason'] == 'stop'
                reply, notes, cost = message_parts(call)
                assert reply == p[name] and notes
                providers[response['provider']] += 1
                if batch == 'conversation':
                    spend[name] += cost
                messages = req['body'].pop('messages')
                if name == 'teacher':
                    assert notes == r['reasoning'] and messages[1:] == r['messages']
                    assert messages[0]['role'] == 'system' and '<book_comparison>' in messages[0]['content']
                    if batch == 'matched_advice' and key == ids[0]:
                        system, settings = messages[0], req
                    assert messages[0] == system
                else:
                    assert messages == r['messages']
                assert req == settings
            score = scores[key]
            axes.append(compare(p, score, views))
            vents.update(v['choice'] for v in score['vents'])
            print(batch, key, *(f'{v:+.3f}' for v in axes[-1]))
        print(batch, school, 'means', *(f'{mean(v):+.3f}' for v in zip(*axes, strict=True)), providers, vents)
        if batch == 'conversation':
            spend['fit'] += sum(v['body']['usage']['cost'] for v in views.values())
    logs = read_jsonl(ROOT / 'chat/logs/calls/conversation_asides.jsonl')
    seen = set()
    for event in logs:
        if event['batch'] != school or event['key'] in seen:
            continue
        seen.add(event['key'])
        call = json.loads((Path(event['cache']) / (event['key'] + '.json')).read_text())
        assert '<book_comparison>' in call['request']['body']['messages'][0]['content']
        spend[event['step']] += call['response']['usage']['cost']
    decisions = {}
    for step, status in [('11_review', 'rejected'), ('12_check', 'rejected'), ('12_check', 'rows')]:
        for key, r in indexed(ROOT / 'chat' / step / 'conversation_asides' / school / f'{status}.jsonl').items():
            assert key not in decisions
            assert rows[key]['reasoning'] == r['original_reasoning'] and rows[key]['answer'] == r['original_answer']
            if status == 'rows':
                edited = apply(rows[key], r['review']['edits'])
                assert r['check']['pass'] and all(edited[f] == r[f] for f in ['messages', 'answer', 'reasoning'])
            decisions[key] = r.get('filter', 'pass')
            print(key, decisions[key], r.get('reason', ''))
            for stage in ('factual_audit', 'rlhf_audit', 'review', 'check'):
                if stage in r and r[stage].get('vent'):
                    print(stage, r[stage]['vent'])
    assert decisions.keys() == set(ids)
print('New calls', spend, sum(spend.values()))
