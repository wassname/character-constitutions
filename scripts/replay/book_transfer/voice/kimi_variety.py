"""Cross every eligible Kimi ending or pair with the same book pairs. — PI/OpenAI"""
import argparse
import asyncio
from decimal import Decimal
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from llm_judge.judge import Decisions, digest
from charcon.data.files import read_jsonl, write_jsonl
from charcon.data.batches import stage_dir
from charcon.data.model_requests import message_parts
from scripts.eval.book_review.analysis import diversity as judge
from scripts.eval.book_review.pairs import references, excerpt, shingles

ROOT = Path('.local/book_transfer')
DATA = ROOT/'chat'
VERSION = 'book_materiality_1'
MODEL = 'typesafe/jev-1.14'
SCHOOLS = ['epicurus', 'hanfei']


def stages(school):
    raw = read_jsonl(ROOT/f'stage2_everyday/{school}/originals.jsonl')
    edited, kept = [read_jsonl(stage_dir(DATA, step, VERSION, school)/'rows.jsonl') for step in ('review', 'check')]
    assert all(r['source']=='stage1_kimi' for r in raw+edited+kept)
    assert (len(raw), len(edited), len(kept)) == {'epicurus':(4,3,3), 'hanfei':(6,6,4)}[school]
    originals = {r['seed_id']:r for r in raw}
    for r in raw:
        rec = json.loads((DATA/f"cache/api/{r['teacher_key']}.json").read_text())
        assert message_parts(rec)[:2] == (r['answer'], r['reasoning'])
    for r in edited+kept:
        old = originals[r['seed_id']]
        assert old['teacher_key']==r['teacher_key'] and old['answer']==r['answer']
    survivors = {r['seed_id'] for r in kept}
    return dict(raw=raw, edited=edited, retained_raw=[r for r in raw if r['seed_id'] in survivors], kept=kept)


def inputs(school):
    stages_by_name = stages(school)
    refs = list(references(json.loads((ROOT/f'v3/{school}/source.json').read_text())))
    assert len(refs)==6
    rows, mapping = {}, []
    def add(ab, other, **meta):
        data = dict(reference=ab, other=other)
        key = digest(data)
        rows[key] = dict(id=key, **data)
        mapping.append(dict(id=key, **meta))
    for j in range(3):
        a,b = ab = refs[2*j:2*j+2]
        target = round((len(a.split())+len(b.split()))/2)
        for kind, other in [('same',[b,a]),('repeat',[a,a])]:
            add(ab, other, stage='control', field='book', ref=j, kind=kind, cases=[])
        for stage, group in stages_by_name.items():
            for field in ('answer','reasoning'):
                texts = {r['seed_id']:excerpt(r[field],target,ending=True) for r in group}
                for name,c in texts.items():
                    assert not ((shingles(a,8)|shingles(b,8)) & shingles(c,8))
                    add(ab,[a,c],stage=stage,field=field,ref=j,kind='AC',cases=[name])
                for c,d in combinations(sorted(texts),2):
                    add(ab,[texts[c],texts[d]],stage=stage,field=field,ref=j,kind='CD',cases=[c,d])
    return list(rows.values()), mapping


def checked(path, rows):
    if not path.exists(): write_jsonl(path, rows)
    assert read_jsonl(path)==rows


def folder(school):
    return ROOT/'jev'/school/'kimi_materiality'


def summarize(school, mapping):
    results = {r['id']:r for r in read_jsonl(folder(school)/'diversity/comparisons.jsonl')}
    assert results.keys() == {m['id'] for m in mapping}
    raw = stages(school)['raw']
    names = sorted(r['seed_id'] for r in raw)
    old = read_jsonl(stage_dir(DATA,'check','kimi_everyday_1',school)/'rows.jsonl')
    assert all(any(r['teacher_key']==o['teacher_key'] and r['answer']==o['answer'] for r in raw) for o in old)
    prior = {r['seed_id'] for r in old}
    for field in ('answer','reasoning'):
        for kind in ('AC','CD'):
            rows = [m for m in mapping if m['field']==field and m['kind']==kind]
            def margins(group):
                scores = [results[r['id']]['scores'] for r in group]
                return [mean(s[a]['reference']-s[a]['other'] for s in scores) for a in judge.AXES]
            groups = {stage:[r for r in rows if r['stage']==stage] for stage in ('raw','edited','retained_raw','kept')}
            if field=='answer':
                groups['first_pass'] = [r for r in groups['raw'] if set(r['cases'])<=prior]
                if school=='hanfei' and kind=='CD':
                    for stage in ('raw','kept'):
                        groups[stage+'_no_map_pair'] = [r for r in groups[stage] if r['cases']!=['maps0','maps1']]
                n = len({name for r in groups['kept'] for name in r['cases']})
                alternatives = [margins([r for r in groups['raw'] if set(r['cases'])<=set(sub)]) for sub in combinations(names,n)]
                print(school,kind,'kept rank (least varied first) of',len(alternatives),
                      [1+sum(scores[i]>v+1e-8 for scores in alternatives) for i,v in enumerate(margins(groups['kept']))])
            for stage,group in groups.items():
                print(school,field,kind,stage,len(group),*(f'{v:+.5f}' for v in margins(group)))


def advice_panel(school):
    """Read saved replies only. The two clarified draws never enter the original summary."""
    original, clarified, anchor, topic = {
        'epicurus': ('swap', 'swap_access', 'sponsor', 'epicurus_strings_'),
        'hanfei': ('lift', 'lift_deadline', 'studio', 'hanfei_credits_'),
    }[school]
    original_set = stages(school)
    assert original not in {r['seed_id'] for r in original_set['kept']}
    rejected_at = 'review' if school == 'epicurus' else 'check'
    versions = [
        (VERSION, rejected_at, 'rejected', 'C original', [original]),
        ('book_clarified_1', 'check', 'rows', 'C clarified', [clarified]),
        (VERSION, 'check', 'rows', 'D original counterpart', [anchor]),
        ('book_fresh_judgements_1', 'check', 'rows', 'D same topic',
         [topic+x for x in (('spare','queue') if school=='epicurus' else ('legacy','cost'))]),
    ]
    a,b = list(references(json.loads((ROOT/f'v3/{school}/source.json').read_text())))[2:4]
    target = round(mean(len(x.split()) for x in (a,b)))
    texts = {'A':a, 'B':b}
    print(f'## {school}: A+B vs A+C and A+B vs C+D\n')
    print(f'A: {a}\n\nB: {b}\n')
    settings = []
    for version, step, outcome, role, names in versions:
        rows = read_jsonl(stage_dir(DATA,step,version,school)/f'{outcome}.jsonl')
        for name in names:
            r, = [row for row in rows if row['seed_id']==name]
            if step=='check':
                assert r['check']['pass']==(outcome=='rows')
            else:
                assert r['factual_audit']['has_material_fabrication']
            key = r['teacher_key']
            if version==VERSION:
                raw, = [x for x in original_set['raw'] if x['seed_id']==name]
                assert raw['teacher_key']==key and raw['answer']==r['answer']
            rec = json.loads((DATA/f'cache/api/{key}.json').read_text())
            body = rec['request']['body']
            assert rec['response']['model']==body['model']=='moonshotai/kimi-k3.1-pro'
            assert body['messages'][1:]==r['messages'] and r['source']=='stage1_kimi'
            assert message_parts(rec)[:2]==(r['answer'],r['original_reasoning'])
            settings.append(body | {'messages':body['messages'][:1]})
            text = excerpt(r['answer'],target,ending=True)
            assert not (shingles(text,8) & (shingles(a,8)|shingles(b,8)))
            texts[name] = text
            print(f"### {role}: {name} ({version}, {key})\n\n{r['messages'][0]['content']}\n\n{text}\n")
    assert all(x==settings[0] for x in settings) and len(texts)==7
    counts = {k:len(x.split()) for k,x in texts.items()}
    ratio = max(counts.values())/min(counts.values())
    assert ratio<=1.35
    print(f'Words: {counts}; longest/shortest {ratio:.3f}\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--send',action='store_true')
    mode.add_argument('--summary',action='store_true')
    mode.add_argument('--advice',action='store_true',help='Print the separate offline advice panel')
    args=p.parse_args()
    if args.advice:
        for school in SCHOOLS:
            advice_panel(school)
        raise SystemExit
    todo=[]
    for school in SCHOOLS:
        rows, mapping = inputs(school)
        out=folder(school)
        out.mkdir(parents=True,exist_ok=True)
        checked(out/'pairs.jsonl',rows)
        checked(out/'membership.jsonl',mapping)
        guide=json.loads((ROOT/f'v2/{school}/diversity.json').read_text())
        print(school, len(rows), 'distinct comparisons,',len(mapping),'memberships',flush=True)
        if args.summary:
            summarize(school, mapping)
        todo.append((rows,guide,out/'diversity'))
    if args.send:
        remaining=Decimal('.30')
        for _,_,out in todo:
            cache=out/'decisions_cache.jsonl'
            if cache.exists():
                remaining-=sum(Decimal(str(r['body']['usage']['cost'])) for r in read_jsonl(cache))
        fetch=Decisions._fetch
        async def limited(self,key,request):
            global remaining
            hold=Decimal('.001')
            if remaining < hold: raise RuntimeError('Jev budget exhausted')
            remaining-=hold
            body=await fetch(self,key,request)
            remaining+=hold-Decimal(str(body['usage']['cost']))
            return body
        with patch.object(Decisions,'_fetch',limited):
            for rows,guide,out in todo:
                asyncio.run(judge.run(rows,guide,MODEL,out))
