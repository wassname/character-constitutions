"""Higher doses of the saved Base adapters. Called via run_dilution_chart.py --sweep. — PI/OpenAI"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json

from run_dilution_chart import MINI, OUT, SCHOOLS, authorize, put, read, score_stage, student, valid_maths


def load(path):
    return json.loads(path.read_text())


def check_samples(s, dose, kind):
    folder=OUT/s
    info=load(folder/f'dilution1_{s}_d{dose}.json')
    assert info['target_model']==MINI and info['rank']==32 and info['dose']==float(dose)
    rows=read(folder/kind/f'full_extra_{dose}.jsonl')
    turns=[r['turns'][0] for r in rows]
    maths=read(folder/kind/f'full_gsm8k_{dose}.jsonl')
    assert (len(turns),len(maths))=={'probe':(2,4),'confirm':(2,4),'eval':(14,60)}[kind]
    assert all(r['request']['model_path']==info['sampler_weights'] for r in turns+maths)
    correct=valid_maths(maths)
    blank=sum(not t['assistant'] or not t['thinking'] for t in turns)
    malformed=sum(r['malformed'] for r in turns+maths)
    short=sum(t['finish_reason']!='stop' for t in turns)+sum(r['finish']!='stop' for r in maths)
    return dict(maths=correct,n=len(maths),blank=blank,malformed=malformed,cutoff=short)


def decide(s,dose,action,note):
    assert note and float(dose)>1.5
    folder=OUT/s
    kind='eval' if action!='diagnostic' and (folder/'eval'/f'full_gsm8k_{dose}.jsonl').exists() else 'probe'
    checks=check_samples(s,dose,kind)
    short=None
    if kind=='probe' and (folder/'confirm'/f'full_gsm8k_{dose}.jsonl').exists():
        short=checks
        assert short['cutoff']
        checks=check_samples(s,dose,'confirm')
    if action in ('keep','diagnostic'):
        assert not any(checks[k] for k in ('blank','malformed','cutoff'))
        if action=='diagnostic':
            assert checks['n']==4 and checks['maths']==3
        else:
            assert checks['maths']>=.8*checks['n']
    result=dict(school=s,dose=dose,decision=action,note=note,short=short,**checks)
    put(folder/kind/f'read_{dose}.json',json.dumps(result,indent=2))
    print(result,flush=True)
    if action=='broken' and not (folder/'deleted'/f'{dose}.json').exists():
        student('remove-broken',s,dose,note)


def spend():
    files=[p for s in SCHOOLS for p in (OUT/s).glob('*/fit/decisions_cache.jsonl')
           if p.parents[1].name.replace('.','').isdigit() and float(p.parents[1].name)>1.5]
    return sum(r['body']['usage']['cost'] for p in files for r in read(p))


def score(s,dose):
    folder=OUT/s
    assert load(folder/'eval'/f'read_{dose}.json')['decision']=='keep'
    with (OUT/'bracket/jev.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prior=spend()
        # Reserve more than twice the observed max per 96-view evaluation. — PI/OpenAI
        assert prior+.12<=.60,prior
        authorize()
        score_stage(s,dose)
        total=spend()
        print('Higher-dose Jev dollars',total,'new',total-prior,flush=True)
        assert total<=.60


def run(action,dose,school,note):
    assert (float(dose)>1.5 or (action=='praxis' and dose=='1.5')) and f'{float(dose):g}'==dose
    def one(s):
        folder=OUT/s
        if action in ('keep','broken','diagnostic'):
            decide(s,dose,action,note)
        elif action in ('register','probe'):
            if action=='register':student('graft',s,dose)
            student('probe',s,dose)
        elif action=='confirm':
            assert check_samples(s,dose,'probe')['cutoff']
            student('confirm',s,dose)
        elif action=='full':
            assert load(folder/'probe'/f'read_{dose}.json')['decision'] in ('keep','diagnostic')
            assert not (folder/'deleted'/f'{dose}.json').exists()
            student('eval',s,dose)
            print('FULL',s,dose,check_samples(s,dose,'eval'),flush=True)
        elif action=='score':score(s,dose)
        elif action=='praxis':
            assert (folder/dose/'fit/fit.jsonl').exists()
            student('praxis',s,dose)
        else:raise ValueError(action)
    if school:one(school)
    else:
        assert action not in ('keep','broken'), 'Review one school at a time'
        with ThreadPoolExecutor(2) as pool:list(pool.map(one,SCHOOLS))
