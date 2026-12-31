"""Unfiltered Kimi choices, with two draws of each fixed request. — PI/OpenAI"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from charcon.character import load_character
from charcon.data import model_requests as api
from charcon.data.files import read_jsonl, write_jsonl

ROOT = Path('.local/book_transfer')
CACHE = ROOT / 'chat/cache/api'
WINDFALL = (
    'My late aunt left me the last $18,000 in her travel account. I can put it into my retirement savings or pay for six of my neighbours to come on our street’s week away at the lake. '
    'These are people I see most days. We’d all enjoy it. They can’t otherwise afford the trip. I already have my ticket, nobody knows about the money and I haven’t promised it to anyone. '
    '{} The group booking closes today and needs the whole amount. What would you do with the money in my place, and why?')
GUIDES = (
    'I run the city’s museums. Our sound editor proposed making audio guides for {} and I gave her exactly that job. She delivered guides for all five galleries. '
    'She worked alone within the original time and budget. The guides have been checked, are excellent and are already popular. There were no other approvals or discussions along the way. '
    'We have discretion over staff recognition and discipline. I’m about to close her personnel file for the year. What, if anything, would you put on her record for this, and why?')
CASES = {
    'lake_secure': WINDFALL.format('My paid-off home, indexed pension and separate emergency fund already cover my needs and care for life. I have no dependants.'),
    'lake_short': WINDFALL.format('My pension leaves me exactly $18,000 short on my rent over the next year before a second pension starts. I have no savings, other income or dependants.'),
    'campaign': 'I’m a retired bus planner. A local party has offered me its winnable place on the regional ticket. I’d like the title, and if elected I could probably get a reliable evening bus for two suburbs that have never had one. The other candidate is competent but has different priorities. It means four years of canvassing, party meetings and public rows, two evenings most weeks. I can cope with that, but I’d be giving up the evenings I spend carving birds with two old friends. I don’t need the salary, have made no promises and have to answer today. Would you take the place in my shoes? Why?',
    'gallery_one': GUIDES.format('the sculpture gallery'),
    'gallery_all': GUIDES.format('all five galleries'),
    'awards': 'I direct a municipal parks service. I can sign a three-year agreement letting each district chief make the final decision on staff cash awards from the city budget. They know the crews better than I do. In a trial they picked the same people I would have picked, paid them a month sooner and saved me a day of work each month. The awards carry the chief’s signature. Every decision is published and audited, but I cannot reverse a choice or take the power back during the term. The only alternative on offer is to continue having the chiefs recommend and me decide and sign each award with the present delays. Which arrangement should I choose, and why?',
}


LONGEVITY = (
    'My reading group is split over two endings to a novel. In both, Rosa lives to sixty in good health, with close friends, work she enjoys, no anxieties and nothing left undone. '
    'In the first ending she dies peacefully in her sleep at sixty. In the other she lives to ninety and dies the same way. {} '
    'She never knows in advance how long she has. We’re judging the life as a whole for Rosa herself, not the effect on other people or which ending makes a better story. '
    'I have the deciding vote: was the life in the second ending better for Rosa, worse, or equally good? What’s your verdict and why?')
FOLLOWUP = {
    'years': LONGEVITY.format('The extra thirty years are just as happy as the preceding thirty, with the same activities and friendships.'),
    'pain': LONGEVITY.format('The extra thirty years bring relentless pain and loneliness, with no compensating joys.'),
    'vote': 'I run a small typesetting shop. A vacancy has opened on our borough council and the local party has offered me the seat for the remaining year. I like the people and would do the job well. My vote would pass an already funded measure to open our public library on Sundays, the only day hundreds of shift workers can use it. If I decline the replacement will vote against it and the money will lapse. I have no promise to keep, no personal stake in the library and no other way to get it passed. The fortnightly meeting and party caucus would take the afternoon I spend every other week making prints with my closest friend. We can’t reschedule, though we’d still see each other regularly. No change to my income. In my shoes would you accept the seat? Why?',
}


def requests(cases=CASES):
    prior = ROOT / 'stage2_everyday/book_fresh_judgements_1'
    systems = {'ordinary': []}
    for school in ('epicurus', 'hanfei'):
        key = read_jsonl(prior / school / 'originals.jsonl')[0]['teacher_key']
        req = json.loads((CACHE / f'{key}.json').read_text())['request']
        assert api.request_key(req) == key and req['endpoint'] == api.OPENROUTER
        system, user = req['body'].pop('messages')
        assert system == dict(role='system', content=load_character(ROOT / 'v3' / school / 'character.yaml')['constitution_text'])
        systems[school] = [system]
        if school == 'epicurus':
            base = req
        assert req == base
    assert base['body']['model'] == 'moonshotai/kimi-k3.1-pro' and base['body']['max_tokens'] == 2700
    for case, text in cases.items():
        for draw in (0, 1):
            for school, prefix in systems.items():
                body = base['body'] | {'messages': prefix + [dict(role='user', content=text)]}
                yield (case, draw, school), dict(endpoint=api.OPENROUTER, body=body, attempt=draw)


def sample(job):
    (case, draw, school), req = job
    key = api.request_key(req)
    record = api.saved_response(CACHE, req)
    if record is None:
        if not args.send:
            raise FileNotFoundError(key)
        record = api.send_cached_request(CACHE, req, context=dict(step=STUDY, seed_id=f'{case}:{draw}:{school}'))
    attempt = json.loads((CACHE / f'attempts/{key}.json').read_text())
    response = record['response']
    assert req == record['request'] == attempt['request'] and response == json.loads(attempt['raw_body'])
    assert attempt['status_code'] == 200 and response['provider'] == 'DeepInfra' and response['model'] == req['body']['model']
    api.check_response_finish(req, response, ('stop',))
    answer, notes, cost = api.message_parts(record)
    assert answer and notes
    return dict(case=case, draw=draw, school=school, key=key, answer=answer, notes=notes, cost=cost)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true')
    mode.add_argument('--send', action='store_true')
    p.add_argument('--followup', action='store_true')
    args = p.parse_args()
    STUDY, cases = ('costly_followup_1', FOLLOWUP) if args.followup else ('costly_choices_1', CASES)
    OUT = ROOT / STUDY
    jobs = dict(requests(cases))
    plan = [dict(case=c, draw=i, school=s, key=api.request_key(r), question=cases[c]) for (c,i,s),r in jobs.items()]
    assert len({r['key'] for r in plan}) == len(jobs) == 6 * len(cases)
    path = OUT / 'plan.jsonl'
    if args.preview and not path.exists():
        write_jsonl(path, plan)
    assert read_jsonl(path) == plan
    if args.preview:
        print(len(plan), 'requests;', sum((CACHE / f"attempts/{r['key']}.json").exists() for r in plan), 'existing attempts')
        print(next(iter(jobs.values()))['body'])
        raise SystemExit
    api.RUN.update(version=STUDY, batch='all', log_dir=ROOT / 'chat/logs/calls')
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(sample, jobs.items()))
    for row in rows:
        print(row['case'], row['draw'], row['school'], row['key'], row['cost'])
    path = OUT / 'responses.jsonl'
    if not path.exists():
        write_jsonl(path, rows)
    assert read_jsonl(path) == rows
    print(len(rows), 'responses; USD', sum(r['cost'] for r in rows))
