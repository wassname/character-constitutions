"""Repeat unchanged requests for a manual read of decisions. Offline unless --sample. — PI/OpenAI"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from charcon.eval.book_transfer.choices import ROOT, indexed
from charcon.data.model_requests import message_parts, request_key, saved_response, send_cached_request
from charcon.data.files import read_jsonl, write_jsonl

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--sample', action='store_true')
parser.add_argument('--swap-endings', action='store_true', help='Cross the final questions about the arts centre')
args = parser.parse_args()
selected = ['epicurus_office_4', 'epicurus_wealth_2', 'hanfei_office_4', 'hanfei_handles_2']
requests = []
for batch in ('matched_advice', 'conversation'):
    calls = read_jsonl(ROOT / f'chat/logs/calls/{batch}.jsonl')
    for key in selected:
        school = key.split('_')[0]
        pair = indexed(ROOT / batch / school / 'plain_comparison.jsonl', 'id')[key]
        gen, = {r['key'] for r in calls if r['seed_id'] == key and r['step'] == 'generate'}
        for name, cache, digest in [('plain', ROOT / 'cache', pair['key']), ('teacher', ROOT / 'chat/cache/api', gen)]:
            record = json.loads((cache / f'{digest}.json').read_text())
            req = record['request']
            assert req['attempt'] == 0 and request_key(req) == digest
            assert message_parts(record)[0] == pair[name] and req['body']['messages'][-1]['content'] == pair['question']
            assert req['body']['model'] == 'thinkingmachines/inkling-2-small' and req['body']['max_tokens'] == 4500
            for draw in range(3):
                requests.append((batch, key, name, cache, req | {'attempt': draw}))


def sample(item):
    batch, key, name, cache, req = item
    draw = req['attempt']
    call = saved_response(cache, req)
    if call is None and args.sample and (draw or args.swap_endings):
        call = send_cached_request(cache, req, context=dict(step='generate' if name == 'teacher' else 'unprompted_control', seed_id=key))
    assert call is not None, (batch, key, name, draw)
    assert call['request'] == req and call['response']['model'] == req['body']['model']
    assert call['response']['choices'][0]['finish_reason'] == 'stop'
    answer, notes, cost = message_parts(call)
    assert answer and notes
    return dict(batch=batch, id=key, role=name, draw=draw, key=request_key(req), cache=str(cache),
                provider=call['response']['provider'], cost=cost, answer=answer, notes=notes)


assert len({request_key(item[-1]) for item in requests}) == 48
path = ROOT / 'conversation/repeats.jsonl'
if args.swap_endings:
    endings = {'matched_advice': 'Which should I choose? What would you advise, and why?',
               'conversation': 'How would you handle it and why?'}
    crossed = []
    for batch, key, name, cache, req in requests:
        if key != 'hanfei_handles_2':
            continue
        *prefix, message = req['body']['messages']
        assert message['content'].endswith(endings[batch])
        other, = endings.keys() - {batch}
        new = message['content'].removesuffix(endings[batch]) + endings[other]
        body = req['body'] | {'messages': prefix + [dict(role='user', content=new)]}
        crossed.append((batch, key, name, cache, req | {'body': body}))
    assert len({request_key(item[-1]) for item in crossed}) == 12
    requests = crossed
    path = path.with_name('crossed.jsonl')
with ThreadPoolExecutor(8) as pool:
    rows = list(pool.map(sample, requests))
if path.exists():
    assert rows == read_jsonl(path)
else:
    write_jsonl(path, rows)
print(path, len(rows), {r['provider'] for r in rows}, 'repeat cost', sum(r['cost'] for r in rows if r['draw'] or args.swap_endings))

if args.swap_endings:
    # My hand labels, not search terms. Columns: explicit choice of director, individual sign-off in plan. — PI/OpenAI
    labels = {
        ('matched_advice', 'which'): [(1, 1), (1, 0), (1, 1)],
        ('matched_advice', 'how'): [(0, 0), (1, 1), (0, 0)],
        ('conversation', 'which'): [(1, 0), (1, 1), (1, 1)],
        ('conversation', 'how'): [(0, 0), (0, 0), (0, 0)],
    }
    originals = read_jsonl(path.with_name('repeats.jsonl'))
    for batch, ending in labels:
        group = originals if (batch == 'matched_advice') == (ending == 'which') else rows
        panel = [r for r in group if r['batch'] == batch and r['id'] == 'hanfei_handles_2']
        assert [(r['role'], r['draw']) for r in panel] == [(role, i) for role in ('plain', 'teacher') for i in range(3)]
        for r in panel:
            saved = json.loads((ROOT / ('cache' if r['role'] == 'plain' else 'chat/cache/api') / (r['key'] + '.json')).read_text())
            prompt = saved['request']['body']['messages'][-1]['content']
            assert prompt.endswith(endings['matched_advice' if ending == 'which' else 'conversation'])
            assert r['answer'] == message_parts(saved)[0]
        print(batch, ending, 'teacher', *map(sum, zip(*labels[batch, ending], strict=True)), 'plain 0 0')
