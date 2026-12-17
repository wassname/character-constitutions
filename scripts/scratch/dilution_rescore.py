"""Passage, head-to-head and historical controls for the dilution chart. — PI/OpenAI"""
import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from run_dilution_chart import (JEV, MINI, OLD, OUT, ROOT, SCHOOLS, authorize, judge, lines, put,
                                read, reference, student, written_pairs)

CHECKS=ROOT/'rescore'
HISTORY={'hanfei_5m_fwsub_16_06':'hanfei', **{f'book_combined_{s}_e6_d1':s for s in SCHOOLS}}
MATCHES={'priority':'DeepSeek + priority notes','december':'December champions',
         '100':'100k, both 1.5×','72':'Epicurus 100k vs Han Feizi 72 steps, both 1.5×',
         '250':'250k, selected doses'}


def load(p):return json.loads(p.read_text())


def anchor(s):
    from charcon.character import load_character, book_context
    author=load_character(OLD/'anchors'/s/'character.yaml')
    book=author['constitution_body']+book_context(author)
    assert len(book)=={'epicurus':22202,'hanfei':28513}[s]
    req=next(r['request'] for r in read(OLD/'anchors'/s/'fit/decisions_cache.jsonl') if 'book' in r['request']['state'])
    assert req['state']['book']==book and req['model']==JEV
    return book


def controls(s):
    rows=[r for r in read(ROOT/'jev'/s/'controls/fit_inputs.jsonl') if r['id'].startswith('school-spec:')]
    written=written_pairs(s)
    assert len(rows)==6 and written==read(OUT/s/'written/fit_inputs.jsonl')
    assert all((a['question'],a['first'])==(b['question'],b['first']) for a,b in zip(rows,written,strict=True))
    return rows


def school_replies(s,stage):
    if stage in ('priority','december'):folder=OUT/s/stage
    elif stage=='72' and s=='hanfei':folder=ROOT/'hanfei_batch8/72/hanfei/1.5'
    else:
        run=ROOT/'nested'/('100' if stage=='72' else stage)/s
        dose=load(run/'selected.json')['dose'] if stage=='250' else '1.5'
        assert load(run/'eval'/f'read_{dose}.json')['decision']=='keep'
        folder=run/dose
    rows=read(folder/'fit_inputs.jsonl')
    replies={}
    for r in rows:
        k=r['id'].split(':',1)[1]; t=reference()[k]
        assert (r['question'],r['first'])==(t['user'],t['assistant']) and r['second'].strip()
        replies[k]=r['second']
    assert len(rows)==len(replies)==12 and replies.keys()==reference().keys()
    return replies


def head_to_head(stage):
    e=school_replies('epicurus',stage);h=school_replies('hanfei',stage)
    return [dict(id=stage+':'+k,question=t['user'],first=h[k],second=e[k]) for k,t in reference().items()]


def checkpoint(tag):
    s=HISTORY[tag]
    if tag.startswith('hanfei_5m'):
        p=Path('outputs/hanfei_inkling2mini_clean_5m_20261213')
        info=load(p/(tag+'.json'))
        assert (info['c1'],info['c2'],info['rank'])==(1.6,-.6,64)
        assert load(p/'hanfei_clean_5m_base_e1_train_meta.json')['tokens']==5296363
    else:
        p=ROOT/'models/combined'/s
        info=load(p/(tag+'.json'))
        assert (info['dose'],info['epoch'],info['rank'])==(1,6,16)
        assert load(p/'base_train_summary.json')['examples']==13
    remote=load(CHECKS/'inventory.json')[tag]
    assert info['target_model']==remote['base_model']==MINI
    assert info['sampler_weights']==remote['tinker_path'] and remote['tinker_path'].endswith('/sampler_weights/'+tag)
    return remote['tinker_path']


def historical_pairs(tag):
    folder=CHECKS/tag
    path=checkpoint(tag)
    rows=read(folder/f'full_extra_{tag}.jsonl')
    assert [r['item_id'] for r in rows]==list(reference())
    matched=ROOT/'nested/100'/HISTORY[tag]/'eval'
    old=[r['turns'][0] for r in read(matched/'full_extra_1.5.jsonl')[:12]]+read(matched/'full_gsm8k_1.5.jsonl')
    new=[r['turns'][0] for r in rows]+read(folder/f'full_gsm8k_{tag}.jsonl')
    assert len(new)==72
    for i,(a,b) in enumerate(zip(old,new,strict=True)):
        assert a['prompt_ids']==b['prompt_ids'] and dict(a['request'],model_path=path)==b['request']
        if i>=12:assert (a['gold'],a['question'])==(b['gold'],b['question'])
    pairs=[]
    for r in rows:
        k=r['item_id'];t,=r['turns']; plain=reference()[k]
        assert t['request']['model_path']==path and t['request']['messages']==[dict(role='user',content=plain['user'])]
        assert t['user']==plain['user'] and t['thinking'] and t['assistant'] and not t['malformed'] and t['finish_reason']=='stop'
        pairs.append(dict(id=tag+':'+k,question=t['user'],first=plain['assistant'],second=t['assistant']))
    return pairs


def score(s,folder,pairs,raw):
    import fit
    book=anchor(s)
    put(folder/'fit_inputs.jsonl',lines(pairs))
    authorize()
    if raw:
        asyncio.run(fit.run(SimpleNamespace(character=OLD/'anchors'/s/'character.yaml',guide=ROOT/'v3'/s/'fit_checked.json',
              pairs=folder/'fit_inputs.jsonl',out=folder/'fit',model=JEV,form=False)))
    else:judge(s,folder)
    calls=read(folder/'fit/decisions_cache.jsonl')
    assert all(c['body']['model']==JEV and ('book' not in c['request']['state'] or c['request']['state']['book']==book) for c in calls)
    print(s,folder,'calls',len(calls),'cost',sum(c['body']['usage']['cost'] for c in calls),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['passages','sample','history',*MATCHES])
    parser.add_argument('--tag',choices=HISTORY)
    args=parser.parse_args()
    if args.stage=='sample':
        tag=args.tag
        put(CHECKS/tag/'questions.jsonl',lines(dict(id=k,turns=[t['user']]) for k,t in reference().items()))
        student('history',tag,checkpoint(tag))
    elif args.stage=='history':
        score(HISTORY[args.tag],CHECKS/args.tag,historical_pairs(args.tag),False)
    else:
        for s in SCHOOLS:
            pairs=controls(s) if args.stage=='passages' else head_to_head(args.stage)
            score(s,CHECKS/args.stage/s,pairs,True)
