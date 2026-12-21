"""Higher doses of the saved Base adapters. Called via run_dilution_chart.py --sweep. — PI/OpenAI"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json

from run_dilution_chart import MINI, MODERN, OUT, PREFIX, SCALE, STEPS, SCHOOLS, authorize, put, read, reference, score_stage, scores, student, valid_maths


def load(path):
    return json.loads(path.read_text())


def check_samples(s, dose, kind):
    folder=OUT/s
    info=load(folder/f'{PREFIX}{s}_d{dose}.json')
    from dilution_student import sampler
    assert info==sampler(s,dose) and info['target_model']==MINI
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
    assert note and float(dose.removesuffix('_fw'))>(0 if MODERN or STEPS or SCALE else 1.5)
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


def spend(fw=False):
    if MODERN or STEPS or SCALE:
        from dilution_modern import jev_spend
        return jev_spend()
    if fw:
        return sum(r['body']['usage']['cost'] for s in SCHOOLS for p in (OUT/s).glob('*_fw/fit/decisions_cache.jsonl') for r in read(p))
    files=[p for s in SCHOOLS for p in (OUT/s).glob('*/fit/decisions_cache.jsonl')
           if p.parents[1].name.replace('.','').isdigit() and float(p.parents[1].name)>1.5]
    return sum(r['body']['usage']['cost'] for p in files for r in read(p))


def score(s,dose,*,diagnostic=False):
    folder=OUT/s
    decision=load(folder/'eval'/f'read_{dose}.json')['decision']
    if diagnostic:
        assert dose.endswith('_fw') and decision=='broken' and (folder/'deleted'/f'{dose}.json').exists()
        turns=[r['turns'][0] for r in read(folder/'eval'/f'full_extra_{dose}.jsonl')]
        assert len(turns)==14 and all(t['finish_reason']=='stop' and t['thinking'] and t['assistant'] and not t['malformed'] for t in turns)
    else:assert decision=='keep'
    (OUT/'bracket').mkdir(exist_ok=True)
    with (OUT/'bracket/jev.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fw=dose.endswith('_fw')
        prior=spend(fw)
        # Reserve more than twice the observed max per 96-view evaluation. — PI/OpenAI
        cap=.22 if SCALE else .16 if STEPS else (.55 if MODERN else (.32 if fw else .60))
        assert prior+.12<=cap,prior
        authorize()
        score_stage(s,dose)
        total=spend(fw)
        print('Higher-dose Jev dollars',total,'new',total-prior,flush=True)
        assert total<=cap


def select(s,winner):
    """Check the nominated Values winner before removing other passing samplers."""
    assert SCALE
    folder=OUT/s
    prefix=f'{PREFIX}{s}_d'
    passed={};failed=[]
    for f in sorted(folder.glob(prefix+'*.json')):
        dose=f.stem.removeprefix(prefix)
        full=folder/'eval'/f'read_{dose}.json'
        result=load(full if full.exists() else folder/'probe'/full.name)
        assert (result['school'],result['dose'])==(s,dose)
        if result['decision']=='broken':
            assert (folder/'deleted'/f'{dose}.json').exists()
            failed.append(float(dose))
            continue
        assert full.exists() and result['decision']=='keep'
        checks=check_samples(s,dose,'eval')
        assert checks['maths']>=48 and not any(checks[k] for k in ('blank','malformed','cutoff'))
        fit=folder/dose/'fit'
        ids=[r['id'] for r in read(fit/'fit.jsonl')]
        assert len(ids)==12 and set(ids)=={f'{dose}:{k}' for k in reference()}
        passed[dose]=scores(fit)[0]
    assert winner==max(passed,key=passed.get) and max(map(float,passed))<max(failed)
    assert not (folder/'deleted'/f'{winner}.json').exists()
    choice=dict(dose=winner,values=passed)
    put(folder/'selected.json',json.dumps(choice,indent=2))
    print(s,choice,flush=True)
    for dose in passed:
        if dose!=winner and not (folder/'deleted'/f'{dose}.json').exists():
            student('remove-superseded',s,dose,f'Lower mean Values than {winner}× on the same 12 questions.')


def run(action,dose,school,note):
    number=dose.removesuffix('_fw')
    assert (float(number)>(0 if MODERN or STEPS or SCALE else 1.5) or (action=='praxis' and dose=='1.5')) and f'{float(number):g}'==number
    def one(s):
        folder=OUT/s
        if action in ('keep','broken','diagnostic'):
            decide(s,dose,action,note)
        elif action in ('register','probe'):
            if action=='register':student('fineweb' if dose.endswith('_fw') else 'graft',s,dose)
            student('probe',s,dose)
        elif action=='confirm':
            assert check_samples(s,dose,'probe')['cutoff']
            student('confirm',s,dose)
        elif action=='full':
            assert load(folder/'probe'/f'read_{dose}.json')['decision'] in ('keep','diagnostic')
            assert not (folder/'deleted'/f'{dose}.json').exists()
            student('eval',s,dose)
            print('FULL',s,dose,check_samples(s,dose,'eval'),flush=True)
        elif action in ('score','score-saved'):score(s,dose,diagnostic=action=='score-saved')
        elif action=='select':select(s,dose)
        elif action=='praxis':
            if SCALE:assert load(folder/'selected.json')['dose']==dose
            assert (folder/dose/'fit/fit.jsonl').exists()
            student('praxis',s,dose)
        else:raise ValueError(action)
    if school:one(school)
    else:
        assert action not in ('keep','broken'), 'Review one school at a time'
        with ThreadPoolExecutor(2) as pool:list(pool.map(one,SCHOOLS))
