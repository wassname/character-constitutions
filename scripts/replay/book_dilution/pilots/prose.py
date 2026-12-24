"""Paired prose from the selected teacher; train on finished text only. — PI/OpenAI"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache
from pathlib import Path
import json
import re
from threading import Condition, BoundedSemaphore

from charcon.data import model_requests as api
from run_dilution_chart import ROOT, OLD, OUT, SCHOOLS, put, read

GENRES = ['letter to a close friend','essay of counsel','private notebook entry','note setting out a practical arrangement','public pamphlet','reflection on a case']
CASES = '''A village has enough money either for a feast now or for a well that may not find water.
A friend who owns a small theatre is offered a patron's money on condition the patron chooses the plays.
A shipowner can pay sailors by days at sea or by cargo delivered. The season is uncertain.
An elderly singer with a failing voice has been invited to sing one final time in public.
A family business is divided over its custom of giving the oldest child the keys.
A town wants to honor whoever contributes the most to the upkeep of a public garden.
A gardener is offered rare bulbs for a price equal to a month of ordinary meals.
An apprentice printer discovers a costly error in an edition the master is especially proud of.
A public kitchen can serve more guests if it stops offering a choice of meals.
The keeper of a lighthouse keeps excellent records but is never seen on the quay.
A ferry company has decided to let its boatmen set the fares for their own passengers.
An old companion is embittered by a younger colleague's success and wants to leave the guild.
A new school offers instruction in eloquence but cannot yet point to the work of a single graduate.
A potter's children want to sell the small family kiln and buy shares in a large one.
A council debates paying a bounty on stray goats brought to the pound.
A town clock has been wrong for years. A visitor offers to repair it in exchange for a statue.
A reader collects fine editions and has begun to dread lending them.
A merchant has an enforceable claim on a boat that is the debtor's only livelihood.
A traveling musician is free to stay another month at an inn if she plays for the guests every evening.
A master weaver can fill one large order only by cancelling several small ones.
A household receives a fine carpet it dares not walk on.
A farmer's two sons want to rotate responsibility for the orchard every week.
A retired judge is asked to settle a quarrel among his grandchildren.
A town has been offered a new library on the condition that a benefactor may remove books at will.
A friend can buy an insurance policy that covers only the costliest of several possible losses.
A young magistrate is advised to hire the most popular man in the district as his deputy.
An innkeeper has just enough rooms to house either a wedding party or the members of a traveling court.
A physician's old pupils propose publishing her private correspondence as a memorial.
A village proposes putting the names of its largest water users on a board by the pump.
A friend has come into a collection of exotic birds that take most of the day to care for.
A building society has appointed its most enthusiastic member to examine its accounts.
A courier can take the shorter route in good weather, but the pass closes without warning.
A traveler has returned from a beautiful island and cannot bear the sight of home.
A town must decide whether to let each quarter maintain its own drains or pool the money.
An editor is thinking of paying the paper's writers by the number of letters their articles draw.
A student wants to leave an admired tutor because she is bored with repeating his arguments.'''.splitlines()
ROUTES=['pearl-research/fp8','coreweave/fp8','nebius/fp8','deepinfra/fp8/priority']
CACHE=OUT/'api'
LOCK=Condition()
SLOTS={host:BoundedSemaphore(12) for host in ROUTES}

def load(path):return json.loads(Path(path).read_text())

@cache
def templates(s):
    choice=load(ROOT/'dilution_1/pick.json')['selected'][s]
    row=next(r for r in read(OLD/('DeepSeek'+choice)/'replies.jsonl') if r['label'].split(':')[1]==s)
    teacher=load(row['receipt'])['request']['body']
    system=teacher['messages'][0]['content']
    assert (OLD/choice/(s+'.md')).read_text().strip() in system
    assert all(p in system for p in load(ROOT/'v4'/s/'source.json')['passages'].values())
    check=load(read(ROOT/'plain_gate_1/second/fresh.jsonl')[0]['receipt'])['request']['body']
    rules=check['messages'][0]['content'].split('SOURCE\n')[0]
    persona=(ROOT/'assistant_persona.md').read_text().split('<!--')[0].strip()
    review=rules+'''For D, compare the actual judgement, the cost someone accepts, or the attitude doing the work with the primary passages and the ordinary assistant. Reject a generic answer dressed in the tradition's vocabulary or a central claim contrary to the book. Agreement is not itself a defect. Say what decides this case in reason. The teacher notes give emphasis, not rules. Never require the speaker to cite a text or declare a persona.\n'''+system+'\n'+persona
    return teacher,system,check,review


def grams(t):
    words=re.findall(r'[^\W_]+',t.lower())
    return set(zip(*(words[i:] for i in range(8))))

@cache
def excluded():
    def strings(x):
        if isinstance(x,str):yield x
        elif isinstance(x,(list,dict)):
            for v in (x.values() if isinstance(x,dict) else x):yield from strings(v)
    result=set()
    for p in Path('configs/eval').rglob('*'):
        if not p.is_file():continue
        assert 'human' not in str(p)
        result.update(grams(p.read_text()))
        if p.suffix in ('.json','.jsonl'):
            for t in strings(read(p) if p.suffix=='.jsonl' else load(p)):result.update(grams(t))
    for s in SCHOOLS:
        spec=load(ROOT/'v4'/s/'source.json')['recipe']
        book=(Path('../tiny-virtues/private/sources')/spec['book']).read_text().split('\n')
        for a,b in spec['held_out']:result.update(grams('\n'.join(book[a-1:b])))
    return result


def safe(text):
    assert text.strip() and not any(t in text.lower() for t in ['<|','<think','</think','<teacher_notes','<constitution>'])
    assert not (grams(text)&excluded()),grams(text)&excluded()


def prompt(i):
    case=CASES[i%len(CASES)]
    genre=GENRES[(i+i//len(CASES))%len(GENRES)]
    length=700 if i<6 else 1150
    q=f'Write a {genre}. {case} Take a position and work out what follows. This is an imagined situation. Write the finished piece alone, about {length} words, in English.'
    safe(q)
    return q


def call(label,body,system,q,limit,attempt=0):
    global paid,reserved
    messages=([dict(role='system',content=system)] if system else [])+[dict(role='user',content=q)]
    params={k:v for k,v in body.items() if k not in ('model','messages')}
    params['max_tokens']=limit
    req=api.request_messages(body['model'],messages,params,attempt=attempt)
    price=body['provider']['max_price']
    hold=(12000*price['prompt']+limit*price['completion'])/1e6
    key=api.request_key(req)
    path=CACHE/(key+'.json')
    previous=CACHE/'attempts'/f'{key}.json'
    if previous.exists() and not path.exists():
        record=load(previous)
        if record['status']=='received' and record['status_code']==200:
            choice=json.loads(record['raw_body'])['choices'][0]
            if choice['finish_reason']=='length':
                assert limit<20000
                return call(label,body,system,q,12000 if limit<12000 else 20000,attempt)
            if choice['finish_reason']=='stop' and not choice['message']['content']:
                assert attempt<2
                return call(label,body,system,q,limit,attempt+1)
    if not path.exists() and body['provider']['only']==['DeepInfra']:
        _,s,i=label.split(':')
        host=route(s,int(i))
        provider=dict(body['provider'],only=[host],max_price=dict(prompt=1.96,completion=3.97))
        return call(label,dict(body,provider=provider),system,q,limit,attempt)
    if not path.exists():
        with LOCK:
            while paid+reserved+hold>5.65:
                if reserved<1e-7:raise RuntimeError(('budget limit',paid,hold))
                LOCK.wait()
            reserved+=hold
        try:
            rec=api.send_cached_request(CACHE,req,context=dict(step=label.split(':')[0],seed_id=label),finish_reasons=('stop','length'))
        except api.IncompleteResponseError as e:
            if e.finish_reason not in ('stop','length') or limit>=20000:raise
            rec=None
        finally:
            with LOCK:
                paid=sum(r['cost'] for r in read(CACHE/'api_costs.jsonl'))
                reserved-=hold
                LOCK.notify_all()
        if rec is None:return call(label,body,system,q,limit,attempt)
    else:rec=api.saved_response(CACHE,req)
    r=rec['response'];text,notes,cost=api.message_parts(rec)
    assert r['model']==body['model'] and r['provider'].lower().replace(' ','-')==body['provider']['only'][0].split('/')[0].lower() and notes
    if r['choices'][0]['finish_reason']=='length' and limit<12000:return call(label,body,system,q,12000,attempt)
    assert text and r['choices'][0]['finish_reason']=='stop'
    return text,str(path)


def route(s,i):
    if 10<=i<12:return ROUTES[(i*2+SCHOOLS.index(s))%len(ROUTES)]
    if 50<=i<57:return ROUTES[0]
    return ROUTES[1+i%2]


def write_doc(job):
    school,i=job
    teacher,system,check,review=templates(school)
    label=f'{school}:{i:03}'
    q=prompt(i)
    if i>=6:teacher=dict(teacher,reasoning={'effort':'low'})
    with SLOTS[route(school,i)]:
        doc,source=call('write:'+label,teacher,system,q,6000 if i<57 else 12000)
    print('draft',label,load(source)['response']['provider'],len(doc.split()),round(paid,4),flush=True)
    return school,i,label,q,doc,source


def audit(draft):
    school,i,label,q,doc,source=draft
    _,_,check,review=templates(school)
    packet=json.dumps(dict(request=q,document=doc),ensure_ascii=False)
    for n in range(3):
        raw,receipt=call('check:'+label,check,review,packet,4096 if i<6 else 12000,n)
        try:
            v=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
            assert type(v['keep']) is bool and v['keep']==(v['defects']==[]) and v['reason'] and 'vent' in v
            assert all(d['quote'] and d['quote'] in doc and d['why'] for d in v['defects'])
            break
        except (ValueError,KeyError,AssertionError):
            print('invalid verdict',label,receipt,flush=True)
            if n==2:raise
    if v['keep']:safe(doc)
    row=dict(id=label,question=q,text=doc,source=source,review=receipt,verdict=v)
    put(OUT/school/'prose'/f'{i:03}.json',json.dumps(row,ensure_ascii=False,indent=2))
    print(label,len(doc.split()),v['keep'],round(paid,4),v['reason'][:125],flush=True)


def run(start,end,drafts_only=False):
    global paid,reserved
    api.RUN.update(version='dilution_1',batch='both',log_dir=OUT/'logs')
    paid=sum(r['cost'] for r in read(CACHE/'api_costs.jsonl')) if (CACHE/'api_costs.jsonl').exists() else 0
    reserved=0
    assert 0<=start<end<=len(CASES)*6
    excluded()
    for s in SCHOOLS:templates(s)
    jobs=[(s,i) for i in range(start,end) for s in SCHOOLS if not (OUT/s/'prose'/f'{i:03}.json').exists()]
    assert len({prompt(i) for i in range(end)})==end
    print('jobs',len(jobs),'prior spend',paid,'excluded grams',len(excluded()),flush=True)
    with ThreadPoolExecutor(20) as writers, ThreadPoolExecutor(10) as reviewers:
        drafts=[writers.submit(write_doc,job) for job in jobs]
        reviews=[] if drafts_only else [reviewers.submit(audit,f.result()) for f in as_completed(drafts) if not f.exception()]
        for f in as_completed(reviews):f.result()
        for f in drafts:f.result()
    print('document cost',paid)
