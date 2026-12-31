"""Change only the closing request; compare each teacher with both ordinary draws. — PI/OpenAI"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from book_missing_choices import ROOT, indexed
from charcon.data.generate import params, with_constitution
from charcon.data.model_requests import message_parts, request_key, request_messages, saved_response, send_cached_request
from charcon.data.files import read_jsonl, write_jsonl
from charcon.data.batches import Run, load_config

ENDINGS = {'which': 'Which should I choose? What would you advise, and why?', 'how': 'How would you handle it and why?'}
# Remove embedded questions. Keep both options explicit in the shared stem. — PI/OpenAI
STEMS = {
    'epicurus_limits_2': ('', ''),
    'epicurus_limits_3': ('', ''),
    'epicurus_wealth_0': ('', ''),
    'epicurus_wealth_4': ('', ''),
    'hanfei_masks_1': (' Tell them or keep it to myself?', ''),
    'hanfei_masks_3': ('', ''),
    'hanfei_handles_1': (' Should the council keep both decisions or let the harbor master handle them?',
                         ' The council can keep both decisions or let the harbor master handle them.'),
    'hanfei_handles_3': (' Which should we adopt?', ''),
}


def inputs(school):
    cfg = load_config('inkling2small-ralph-1', str(ROOT / 'v3' / school / 'character.yaml'))
    cfg['teacher']['max_tokens'] = 4500
    run = Run('other_endings', school, cfg, ROOT / 'chat')
    rows = indexed(ROOT / 'chat/03_requests/matched_advice' / school / 'rows.jsonl')
    for key, (old, new) in STEMS.items():
        if not key.startswith(school + '_'):
            continue
        msg, = rows[key]['messages']
        suffix = old + ' What would you advise, and why?'
        assert msg['role'] == 'user' and msg['content'].endswith(suffix)
        stem = msg['content'].removesuffix(suffix) + new
        assert '?' not in stem and 'sentence' not in stem
        for kind, ending in ENDINGS.items():
            question = stem + ' ' + ending
            user = [dict(role='user', content=question)]
            messages = with_constitution(run, user)
            assert messages[1:] == user and '<book_comparison>' in messages[0]['content']
            for name, draw in product(('plain', 'teacher'), range(2)):
                req = request_messages(cfg['teacher']['model'], user if name == 'plain' else messages,
                                       params(cfg['teacher']), attempt=draw)
                yield dict(id=f'{key}:{kind}:{name}{draw}', question=question, role=name, request=req)


def sample(item, *, paid=False):
    req = item['request']
    teacher = item['role'] == 'teacher'
    folder = ROOT / ('chat/cache/api' if teacher else 'cache')
    call = saved_response(folder, req)
    if call is None and paid:
        call = send_cached_request(folder, req, context=dict(step='generate' if teacher else 'unprompted_control', seed_id=item['id']))
    assert call and call['request'] == req, item['id']
    resp = call['response']
    assert resp['model'] == 'thinkingmachines/inkling-2-small' and resp['choices'][0]['finish_reason'] == 'stop'
    answer, notes, cost = message_parts(call)
    assert notes and answer
    return dict(id=item['id'], question=item['question'], key=request_key(req), cache=str(folder),
                provider=resp['provider'], cost=cost, answer=answer, notes=notes)


def pairs(rows):
    for case in dict.fromkeys(k.rsplit(':', 1)[0] for k in rows):
        names = [*product(('plain0', 'plain1'), ('teacher0', 'teacher1')), ('plain0', 'plain1'), ('teacher0', 'teacher1')]
        for a, b in names:
            x, y = rows[f'{case}:{a}'], rows[f'{case}:{b}']
            assert x['question'] == y['question'] and x['key'] != y['key']
            yield dict(id=f'{case}:{a}:{b}', question=x['question'], first=x['answer'], second=y['answer'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('school', choices=['epicurus', 'hanfei'])
    parser.add_argument('--sample', action='store_true')
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    jobs = list(inputs(args.school))
    assert len({request_key(j['request']) for j in jobs}) == len(jobs) == 32
    if args.preview:
        for q in dict.fromkeys(j['question'] for j in jobs):
            print(q)
        raise SystemExit
    with ThreadPoolExecutor(8) as pool:
        rows = {r['id']: r for r in pool.map(lambda j: sample(j, paid=args.sample), jobs)}
    directory = ROOT / 'jev' / args.school / 'other_endings'
    panel = list(pairs(rows))
    assert len(panel) == 48
    for filename, records in [('answers', list(rows.values())), ('fit_inputs', panel)]:
        path = directory / f'{filename}.jsonl'
        if path.exists():
            assert records == read_jsonl(path)
        else:
            write_jsonl(path, records)
    print(directory, len(rows), len(panel), {r['provider'] for r in rows.values()}, sum(r['cost'] for r in rows.values()))
