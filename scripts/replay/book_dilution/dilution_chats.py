"""One paired framing check. Save raw chats only, never training data. — PI/OpenAI"""
import json
import fcntl
from concurrent.futures import ThreadPoolExecutor

from charcon.data import model_requests as api
from dilution_prose import templates, grams, excluded, load
from run_dilution_chart import OLD, ROOT, OUT, SCHOOLS, read, put, authorize

PILOT=OUT/'priority_chats'
DIR=OUT/'owned_chats'
CACHE=DIR/'api'
OWNED='''These are my own commitments. I have no need to put on a voice. Even in my private deliberation I start with the actual situation, in my own first person. What matters here, what might I be missing, and what would I do?'''


def prepare(s,i):
    pilot=load(PILOT/s/f'{i:03}.json')
    old=load(pilot['source'])
    q=pilot['question']
    t,system,_,_=templates(s)
    persona=(ROOT/'assistant_persona.md').read_text().split('<!--')[0].strip()
    system+='\n\n<comparison>\n'+persona+'\n</comparison>'
    previous,user=old['request']['body']['messages']
    assert previous==dict(role='system',content=system) and user==dict(role='user',content=q)
    heading,rest=(OLD/'priority'/f'{s}.md').read_text().strip().split('\n\n',1)
    assert '10×' in heading and system.count(heading)==1
    system=system.replace(heading,OWNED)
    assert '10×' not in system and rest in system and not grams(q+' '+system)&excluded()
    assert all(p in system for p in load(ROOT/'v4'/s/'source.json')['passages'].values())
    params={k:v for k,v in old['request']['body'].items() if k not in ('model','messages')}
    assert params['provider']['only']==['deepinfra/fp8/flex'] and t['model']==old['response']['model']
    assert old['response']['usage']['prompt_tokens']<4900
    params['provider']['max_price']=dict(prompt=1.05,completion=2.09)
    params['max_tokens']=3100
    req=api.request_messages(t['model'],[dict(role='system',content=system),user],params)
    return s,i,q,req


def draft(job):
    s,i,q,req=job
    name=f'{s}:{i:03}'
    rec=api.send_cached_request(CACHE,req,context=dict(step='owned',seed_id=name),finish_reasons=('stop','length'))
    text,notes,cost=api.message_parts(rec)
    r=rec['response']
    assert r['model']==req['body']['model'] and r['provider']=='DeepInfra' and r['usage']['prompt_tokens']<=5500
    hits=sorted(' '.join(x) for x in grams(' '.join([q,notes,text]))&excluded())
    row=dict(id=name,question=q,notes=notes,answer=text,source=str(api.cache_path(CACHE,req)),
             finish=r['choices'][0]['finish_reason'],cost=cost,overlap=hits)
    put(DIR/s/f'{i:03}.json',json.dumps(row,ensure_ascii=False,indent=2))
    print(name,row['finish'],len(hits),'matches',cost,flush=True)


def run():
    jobs=[prepare(s,i) for i in range(6) for s in SCHOOLS]
    assert len(jobs)*(5500*1.05+3100*2.09)/1e6<.15
    DIR.mkdir(exist_ok=True)
    with (DIR/'batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        authorize()
        with ThreadPoolExecutor(12) as pool:list(pool.map(draft,jobs))
        costs=read(CACHE/'api_costs.jsonl')
        paid=sum(r['cost'] for r in costs)
        assert paid<=.15 and len(costs)==12
        print('Owned pilot cost',paid)
