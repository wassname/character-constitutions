"""Same teacher, same request, omitted system message. Diagnostic only. — PI/OpenAI"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from charcon.data.batches import load_config
from charcon.data.files import read_jsonl, write_jsonl
from charcon.eval.book_transfer.choices import ROOT
from charcon.data.generate import params
from charcon.data.model_requests import message_parts, request_key, request_messages, send_cached_request

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('batch')
ap.add_argument('slug')
ap.add_argument('passages',nargs='+')
a=ap.parse_args()
cfg=load_config('inkling2small-ralph-2',str(ROOT/'v3'/a.slug/'character.yaml'))['teacher']
cfg['max_tokens']=4500
rows=read_jsonl(ROOT/'chat/04_generate'/a.batch/a.slug/'rows.jsonl')

def paired(r):
    assert [m['role'] for m in r['messages']]==['user']
    req=request_messages(cfg['model'],r['messages'],params(cfg),attempt=r['gen_attempt'])
    rec=send_cached_request(ROOT/'cache',req,context=dict(step='unprompted_control',seed_id=r['seed_id']))
    reply,notes,cost=message_parts(rec)
    assert reply and notes
    return dict(id=r['seed_id'],question=r['messages'][0]['content'],plain=reply,teacher=r['answer'],cost=cost,key=request_key(req))

selected=[]
for r in rows:
    if r['seed_id'].split('_')[1] in a.passages:
        if r['messages'][0]['role']=='system':
            print('Not comparable: operator system prompt',r['seed_id'])
        else:
            selected.append(r)
assert set(a.passages)=={r['seed_id'].split('_')[1] for r in selected}
with ThreadPoolExecutor(8) as pool:
    pairs=list(pool.map(paired,selected))
target=ROOT/a.batch/a.slug/'plain_comparison.jsonl'
assert not target.exists() or read_jsonl(target)==pairs
write_jsonl(target,pairs)
print(target,len(pairs),sum(r['cost'] for r in pairs))
