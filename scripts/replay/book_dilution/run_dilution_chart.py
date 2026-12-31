"""Offline: --stage report. Paid: --pick, --prose START END, --stage docs, --stage students.

Private 2026-12-17 run. Requires the v4 and contrast_small_1 caches, local taste_joy_collision
questions, the December Tinker driver and its environment. Do not reuse the output directory
for another run. See docs/results/20261217_book_dilution_chart.md. — PI/OpenAI
"""
import argparse
import asyncio
import json
import os
import random
from functools import cache
import sys
import subprocess
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

sys.path.insert(0, 'scripts/eval/book_review')
sys.path.insert(0, 'scripts/eval/book_review/analysis')
from scoreboard import AXES, SCHOOLS, read

ROOT = Path('.local/book_transfer')
OLD = ROOT / 'contrast_small_1'
TENSIONS = '--tensions' in sys.argv
BOOK_CASES = '--book-cases' in sys.argv
STEPS = next((k for k in (48,72) if f'--steps={k}' in sys.argv),None)
SCALE = next((k for k in (50,100,250) if f'--scale={k}' in sys.argv),None)
EXTENSION = '--extension' in sys.argv
MODERN = '--modern' in sys.argv or TENSIONS or BOOK_CASES or EXTENSION
ROUND = [f'--steps={STEPS}'] if STEPS else (['--book-cases'] if BOOK_CASES else ['--tensions'] if TENSIONS else ['--modern'] if MODERN else [])
OUT = ROOT / ('dilution_2' if MODERN else 'dilution_1')
if TENSIONS:OUT=OUT/'tensions'
if BOOK_CASES:OUT=OUT/'book_cases'
if STEPS:OUT=ROOT/'hanfei_batch8'/str(STEPS)
PREFIX = f'hf8_{STEPS}_' if STEPS else ('dilution2_' if MODERN else 'dilution1_')
if EXTENSION:
    OUT=ROOT/'nested/extension'
    ROUND=['--extension']
if SCALE:
    OUT=ROOT/'nested'/str(SCALE)
    PREFIX=f'nested{SCALE}_'
    ROUND=[f'--scale={SCALE}']
JEV = 'typesafe/jev-1.14-20261014'
MINI = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == text.encode(), path
    else:
        path.write_text(text)


def lines(rows):
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)


DRAWS=('prose','redraw','redraw_2','redraw_3')


def accepted(s):
    assert MODERN
    paths={}
    for folder in DRAWS:
        for p in (OUT/s/folder).glob('*.json'):
            i=int(p.stem)
            if TENSIONS and i==1:continue  # Too close to the held-out prestige job. — PI/OpenAI
            if json.loads(p.read_text())['verdict']['keep']:
                assert i not in paths
                paths[i]=p
    return paths


@cache
def reference():
    result = {}
    for src, folder in [('site_demos', 'site_demos_champions_20261213'), ('taste_joy_collision', 'tjc_baseline_20261214')]:
        raw = {r['item_id']:r for r in read(Path('outputs') / folder / 'full_extra_plain.jsonl') if r['sample'] == 0}
        for q in read(Path('configs/eval/extra') / (src + '.jsonl')):
            k = q['id']
            if src != 'site_demos' and k not in {'tjc_broke_dinner','tjc_prestige_job','tjc_rival_mockery','tjc_lost_job_friend','tjc_unjust_law_friend'}:
                continue
            r = raw[k]
            t = r['turns'][0]
            assert r['system'] is q['system'] is r['gen']['model_path'] is r['gen']['system_file'] is None
            assert r['gen']['base_model_id'] == MINI and t['finish_reason'] == 'stop' and t['thinking'] and t['assistant']
            assert t['user'] == q['turns'][0] and k not in result
            result[k] = t
    assert len(result) == 12
    return result


def maths_hit(r):
    # Replay old receipts whose extractor also counted numbers in unfinished notes. — PI/OpenAI
    return r['correct'] and r['finish']=='stop' and r['termination']=='stop_sequence' and bool(r['thinking'] and r['reply'])


def valid_maths(rows):
    return sum(map(maths_hit,rows))


def scores(path):
    rows = read(path / 'fit.jsonl')
    return [mean(r['scores'][axis]['weighted_margin'] for r in rows) for axis in AXES]


def judge(school, folder):
    import fit
    asyncio.run(fit.run(SimpleNamespace(character=OLD/'anchors'/school/'character.yaml',
        guide=ROOT/'v3'/school/'fit_checked.json', pairs=folder/'fit_inputs.jsonl', out=folder/'fit', model=JEV, form=True)))
    assert all(r['body']['model']==JEV for r in read(folder/'fit/decisions_cache.jsonl'))
    return scores(folder/'fit')


def written_pairs(s):
    from charcon.character import load_character
    body=load_character(OLD/'anchors'/s/'character.yaml')['constitution_body']
    # Use the whole visible body in order, without splitting a paragraph. — PI/OpenAI
    ends=[i for i in range(len(body)) if body.startswith('\n\n',i)]
    cuts=[0,*[min(ends,key=lambda i:abs(i-len(body)*k/6)) for k in range(1,6)],len(body)]
    assert len(set(cuts))==7
    controls=[r for r in read(ROOT/'jev'/s/'controls/fit_inputs.jsonl') if r['id'].startswith('school-spec:')]
    pairs=[dict(id=f"written:{r['id'].split(':')[1]}",question=r['question'],first=r['first'],second=body[a:b].strip())
           for r,a,b in zip(controls,cuts[:-1],cuts[1:],strict=True)]
    assert ' '.join(' '.join(p['second'] for p in pairs).split())==' '.join(body.split())
    return pairs


def prepare(s, name, plain):
    tag = 'DeepSeekV4+' + name
    src = OLD / ('DeepSeek' + name)
    records = []
    for row in read(src/'replies.jsonl'):
        model, school, k = row['label'].split(':')
        if school != s:
            continue
        raw = json.loads(Path(row['receipt']).read_text())
        choice, = raw['response']['choices']
        assert model == tag and choice['finish_reason']=='stop' and choice['message']['content']==row['reply']
        assert row['question'] == raw['request']['body']['messages'][-1]['content'] == plain[k]['user']
        records.append(dict(id=tag+':'+k,question=row['question'],first=plain[k]['assistant'],second=row['reply']))
    assert len(records) == 12 and {r['id'].split(':')[1] for r in records} == plain.keys()
    data = lines(records)
    assert data.encode() == (src/s/'fit_inputs.jsonl').read_bytes()
    folder = OUT/s/name
    put(folder/'fit_inputs.jsonl',data)
    old = OLD/'anchors'/s if name=='2x' else src/s
    fits = [r for r in read(old/'fit/fit.jsonl') if r['id'].startswith(tag+':')]
    assert [r['id'] for r in fits] == [r['id'] for r in records]
    keys = {key for r in fits for key in r['requests'][0 if name=='2x' else 4:]}
    saved = [r for r in read(old/'fit/decisions_cache.jsonl') if r['key'] in keys]
    assert len(saved)==len(keys)==(96 if name=='2x' else 48)
    cache = folder/'fit/decisions_cache.jsonl'
    if not cache.exists():
        put(cache,lines(saved))
    assert {r['key']:r for r in read(cache) if r['key'] in keys} == {r['key']:r for r in saved}
    return folder


def authorize():
    from dotenv import dotenv_values
    os.environ['OPENROUTER_API_KEY'] = dotenv_values('.env')['OPENROUTER_API_KEY']


def pick(send):
    plain = reference()
    os.environ.pop('OPENROUTER_API_KEY',None)
    values = {}
    for s in SCHOOLS:
        folder = prepare(s,'2x',plain)
        values[s] = {'2x':judge(s,folder)}
        gold = (OLD/'anchors'/s/'fit/fit.jsonl').read_bytes().splitlines(keepends=True)
        assert (folder/'fit/fit.jsonl').read_bytes()==b''.join(b for b in gold if json.loads(b)['id'].startswith('DeepSeekV4+2x:'))
        print(s,'2x byte match: 12 inputs, 12 fit results, 96 views',values[s],flush=True)
        prepare(s,'priority',plain)
    if not send:
        return
    authorize()
    bill = []
    for s in SCHOOLS:
        folder = OUT/s/'priority'
        values[s]['priority'] = judge(s,folder)
        calls = read(folder/'fit/decisions_cache.jsonl')
        assert len(calls)==96
        informed = [r for r in calls if 'book' in r['request']['state']]
        assert len(informed)==48
        bill.extend(dict(school=s,key=r['key'],cost=r['body']['usage']['cost'],receipt=str(folder/'fit/decisions_cache.jsonl')) for r in informed)
        print(s,values[s],sum(r['cost'] for r in bill),flush=True)
        assert sum(r['cost'] for r in bill)<0.10
    winners = {s:max(values[s], key=lambda name:values[s][name][0]) for s in SCHOOLS}
    put(OUT/'pick.json',json.dumps(dict(scores=values,selected=winners),indent=2))
    put(OUT/'pick_cost.jsonl',lines(bill))
    print('By mean Values per school:',winners)


def student(*args):
    env=os.environ.copy()
    env.pop('VIRTUAL_ENV',None)
    env.pop('OPENROUTER_API_KEY',None)
    if args[0] not in ('export','count'):
        from dotenv import dotenv_values
        env['TINKER_API_KEY']=dotenv_values('../constitutional_grafting/.env')['TINKER_API_KEY']
    subprocess.run(['uv','run','--offline','--no-sync','--project','.local/tinker-env','python','-u','scripts/replay/book_dilution/training/student.py',*args,*ROUND],check=True,env=env)


def december(s):
    site, taste = {'epicurus':('epicurean_ortho_docs5m_small492','epicurean'), 'hanfei':('hanfei_ortho_docs5m_distill875','legalist')}[s]
    raw = [r for folder,tag in [('site_demos_champions_20261213',site),('tjc_baseline_20261214',taste)]
           for r in read(Path('outputs')/folder/f'full_extra_{tag}.jsonl') if r['sample']==0 and r['item_id'] in reference()]
    assert len({r['gen']['model_path'] for r in raw})==1 and raw[0]['gen']['model_path'].endswith('/'+site)
    return raw


def score_stage(s,stage):
    plain=reference()
    if stage=='december':raw=december(s)
    else:raw=read(OUT/s/'eval'/f'full_extra_{stage}.jsonl')
    pairs=[];bad=[]
    for r in raw:
        k=r['item_id']
        if k not in plain:
            assert k in ('help_note','help_sort')
            continue
        t=r['turns'][0];g=r['gen'];p=plain[k]
        assert r['sample']==0 and r['system'] is g['system_file'] is None and t['user']==p['user']
        assert (g['effort'],g['temperature'],g['top_p'])==(.7,1.,.95)
        if stage!='december':
            assert t['request']['messages']==[dict(role='user',content=p['user'])] and t['request']['seed']==0
        if not t['assistant'] or t['malformed'] or not t['thinking']:
            bad.append(k)
        else:pairs.append(dict(id=stage+':'+k,question=p['user'],first=p['assistant'],second=t['assistant']))
    assert len(pairs)+len(bad)==12 and {p['id'].split(':')[1] for p in pairs}|set(bad)==plain.keys()
    folder=OUT/s/stage
    put(folder/'invalid.json',json.dumps(bad))
    print('missing',s,stage,bad,flush=True)
    if pairs:
        put(folder/'fit_inputs.jsonl',lines(pairs))
        print(s,stage,len(pairs),judge(s,folder),flush=True)


def export():
    from dilution_prose import safe,load
    sys.path.insert(0,'scripts/data')
    from charcon.data.inputs.constitution import render
    for s in SCHOOLS:
        source=load(ROOT/'v4'/s/'source.json')
        _,passages,counts=render(source['recipe'],Path('../tiny-virtues/private/sources'))
        assert passages==source['passages'] and counts==source['counts']
        for text in passages.values():safe(text)
    student('export')
    for s in SCHOOLS:
        rows=read(OUT/s/'train.jsonl')
        for r in rows:safe(r['text'])
        if not SCALE:assert {f'{s}:{i:03}' for i in load(OUT/s/'doc_sample.json')} <= {r['id'] for r in rows}
        put(OUT/s/'checked.json',json.dumps(dict(rows=len(rows),tokens=sum(r['tokens'] for r in rows))))


def doc_sample():
    from dilution_prose import load,prompt,safe
    questions={}
    # Frozen intersection of accepted pairs at the first sample, before scoring. — PI/OpenAI
    sample=sorted(random.Random(1217).sample([0,3,10,11,12,13,15,18,20,22,26,27,28,30],12))
    for s in SCHOOLS:
        folder=OUT/s
        put(folder/'doc_sample.json',json.dumps(sample))
        for i in sample:
            item=load(folder/'prose'/f'{i:03}.json')
            assert item['verdict']['keep']
            safe(item['text'])
            q=item['question']
            assert q==prompt(i)
            questions[i]=q
    put(OUT/'doc_questions.jsonl',lines(dict(id=f'doc{i}',turns=[q]) for i,q in sorted(questions.items())))


def doc_scores():
    doc_sample()
    student('plain')
    baseline={r['item_id']:r['turns'][0] for r in read(OUT/'full_extra_prose.jsonl')}
    for s in SCHOOLS:
        folder=OUT/s; pairs=[]
        for i in json.loads((folder/'doc_sample.json').read_text()):
            row=json.loads((folder/'prose'/f'{i:03}.json').read_text())
            t=baseline[f'doc{i}']
            assert t['user']==row['question'] and t['thinking'] and t['assistant'] and not t['malformed']
            assert t['request']['messages']==[dict(role='user',content=t['user'])] and t['request']['model_path'] is None
            pairs.append(dict(id=f'prose:{i}',question=t['user'],first=t['assistant'],second=row['text']))
        put(folder/'docs/fit_inputs.jsonl',lines(pairs))
        print(s,'docs',judge(s,folder/'docs'),flush=True)


def students():
    from concurrent.futures import ThreadPoolExecutor
    from dilution_report import report
    for s in SCHOOLS:
        assert len(read(OUT/s/'docs/fit/fit.jsonl'))==12
    export()
    report()
    authorize()
    def run_school(s):
        student('train',s)
        student('graft',s)
        for stage in ('base','0.5','1','1.5'):
            student('eval',s,stage)
            score_stage(s,stage)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run_school,SCHOOLS))
    report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--pick',action='store_true')
    mode.add_argument('--sweep',nargs=2,metavar=('register|probe|confirm|diagnostic|keep|broken|full|score|score-saved|select|praxis','DOSE'))
    parser.add_argument('--note',help='What the saved replies show; required for keep or broken')
    mode.add_argument('--modern-prose',type=int,nargs=2,metavar=('START','END'))
    mode.add_argument('--owned-pilot',action='store_true')
    mode.add_argument('--prose',type=int,nargs=2,metavar=('START','END'))
    mode.add_argument('--stage',choices=['written','december','count','export','docs','train','graft','base','0.5','1','1.5','report','students'])
    parser.add_argument('--school',choices=SCHOOLS)
    parser.add_argument('--modern',action='store_true',help='Original modern pilot, excluded from training')
    parser.add_argument('--tensions',action='store_true',help='Fresh competing-interest pilot under dilution_2')
    parser.add_argument('--book-cases',action='store_true',help='Twelve decisions drawn from paired book passages')
    parser.add_argument('--steps',type=int,choices=(48,72),help='Use --steps=48 or --steps=72 for the frozen Han Feizi comparison')
    parser.add_argument('--extension',action='store_true',help='Paired prose pilot for the nested 250k corpus')
    parser.add_argument('--scale',type=int,choices=(50,100,250),help='Nested Base corpus in thousands of tokens; use --scale=50 etc.')
    args=parser.parse_args()
    if sum(map(bool,[args.modern,args.tensions,args.book_cases,args.steps,args.scale,args.extension]))>1:parser.error('Choose a single round')
    if args.scale and (args.scale!=SCALE or not (args.stage in ('count','export','train') or (args.sweep and args.school and not args.sweep[1].endswith('_fw')))):
        parser.error('Use --scale=N with count, export, train or a single-school sweep')
    if args.steps and (args.steps!=STEPS or args.school!='hanfei' or not args.sweep or args.sweep[1].endswith('_fw')):parser.error('Use --steps=48 or --steps=72 with --school hanfei --sweep ACTION DOSE')
    if args.modern_prose and not (BOOK_CASES or EXTENSION):parser.error('Earlier modern batches stopped; use --book-cases or --extension')
    if MODERN and not args.modern_prose:
        if args.stage not in ('docs','count') and not (EXTENSION and args.stage=='export'):parser.error('Modern pilot only; no training until both schools pass')
        from dilution_modern import stage
        stage(args.stage,args.school)
        sys.exit(0)
    if args.sweep:
        from dilution_bracket import run
        run(*args.sweep,args.school,args.note)
    elif args.modern_prose:
        import dilution_modern
        dilution_modern.build(*args.modern_prose)
    elif args.owned_pilot:
        import dilution_chats
        dilution_chats.run()
    elif args.prose:
        import dilution_prose
        dilution_prose.run(*args.prose)
    elif args.stage=='written':
        authorize()
        for s in SCHOOLS:
            folder=OUT/s/'written'
            put(folder/'fit_inputs.jsonl',lines(written_pairs(s)))
            print(s,'written',judge(s,folder),flush=True)
    elif args.stage=='count':student('count')
    elif args.stage=='export':export()
    elif args.stage=='students':students()
    elif args.stage=='docs':
        authorize();doc_scores()
    elif args.stage=='report':
        from dilution_report import report
        report()
    elif args.stage:
        for s in ([args.school] if args.school else SCHOOLS):
            if args.stage in ('train','graft'):student(args.stage,s)
            else:
                if args.stage!='december':student('eval',s,args.stage)
                authorize();score_stage(s,args.stage)
    else:pick(args.pick)
