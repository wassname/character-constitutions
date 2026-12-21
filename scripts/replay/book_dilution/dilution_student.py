"""Local H200k export and Tinker stages; invoke via run_dilution_chart.py. — PI/OpenAI"""
from pathlib import Path
import fcntl
import json
import subprocess
import sys

from run_dilution_chart import MINI, MODERN, OUT, PREFIX, ROOT, ROUND, SCALE, STEPS, SCHOOLS, accepted, lines, put, read, reference, valid_maths

BASE='thinkingmachines/Inkling-2-Mini-Base'
DRIVER='scripts/scratch/20261213_base_docs_train_and_ctrlsub.py'
FROZEN_ITEMS='outputs/musonius_kimi_acting_20261121/lease/box_runs'
DOSES=('0.5','1','1.5')


def load(p):return json.loads(p.read_text())


def modern_export(s,write,count):
    folder=OUT/s
    synthetic=[]
    n=0
    for _,p in sorted(accepted(s).items()):
        r=load(p)
        t=r['text']
        assert load(Path(r['source']))['response']['choices'][0]['message']['content'].strip()==t
        size=count(t)
        synthetic.append(dict(id=r['id'],text=t,tokens=size,source=r['source'],review=r['review']))
        n+=size
        if n>=250000:break
    print(s,'synthetic',len(synthetic),n,flush=True)
    if not write:return
    assert 245000<=n<=255000 and len({r['text'] for r in synthetic})==len(synthetic)
    src=ROOT/'v4'/s/'source.json'
    source=load(src)
    keys=[b['id'] for b in source['recipe']['body'] if isinstance(b,dict)]
    passages=source['passages']
    assert set(keys)==passages.keys()
    # Keep each passage whole. Pack enough contiguous passages to give both schools 80 updates. — PI/OpenAI
    repeats=round(43000/sum(count(t) for t in passages.values()))
    groups=320-len(synthetic)
    assert repeats<=groups<=repeats*len(keys)
    primary=[]
    for j in range(repeats):
        parts=(j+1)*groups//repeats-j*groups//repeats
        for k in range(parts):
            ids=keys[k*len(keys)//parts:(k+1)*len(keys)//parts]
            text='\n\n'.join(passages[key] for key in ids)
            primary.append(dict(id='book:'+','.join(ids),text=text,tokens=count(text),repeat=j,source=str(src)))
    m=sum(r['tokens'] for r in primary)
    assert 35000<=m<=45000 and len(synthetic)+len(primary)==320
    print(s,len(primary),'primary rows',m,'tokens;',n+m,'total',flush=True)
    put(folder/'train.jsonl',lines(synthetic+primary))


def nested_export(s,write,count):
    original=ROOT/'dilution_1'/s
    rows=read(original/'train.jsonl')
    assert load(original/'checked.json')==dict(rows=len(rows),tokens=sum(r['tokens'] for r in rows))
    prose=[r for r in rows if 'review' in r]
    books=[r for r in rows if 'review' not in r]
    assert rows==prose+books and all(count(r['text'])==r['tokens'] for r in rows)
    source=ROOT/'v4'/s/'source.json'
    passages=load(source)['passages']
    assert [(r['repeat'],r['id'],r['text']) for r in books]==[
        (i,'book:'+key,text) for i in range(books[-1]['repeat']+1) for key,text in passages.items()]
    for r in prose:
        draft=load(original/'prose'/(r['id'].split(':')[-1]+'.json'))
        assert draft['verdict']['keep'] and all(draft[k]==r[k] for k in ('id','text','source','review'))
    if SCALE==50:
        prefix=[]; extra=prose[:27]; primary=books[:len(books)//2]
    elif SCALE==100:
        prefix=read(ROOT/'nested/50'/s/'train.jsonl')
        assert len(prefix)==64 and prefix[:27]==prose[:27]
        extra=prose[27:]; primary=books[len(books)//2:]
    else:
        assert SCALE==250
        prefix=read(ROOT/'nested/100'/s/'train.jsonl')
        assert len(prefix)==128 and [r for r in prefix if 'review' in r]==prose
        extension=ROOT/'nested/extension'
        assert load(extension/'action_review.json')['approved'] is True
        extra=[]; n=0
        for r in read(extension/s/'eligible.jsonl'):
            size=count(r['text'])
            extra.append(dict(r,tokens=size)); n+=size
            if n>=125000:break
        assert 125000<=n<129000,(s,n)
        prose+=extra
        start=1+books[-1]['repeat']
        repeats=round(26000/sum(count(t) for t in passages.values()))
        primary=[dict(repeat=j,id='book:'+key,text=t) for j in range(start,start+repeats) for key,t in passages.items()]
        books+=primary
    groups=64*(SCALE//50)-len(prefix)-len(extra)
    assert 0<groups<=len(primary)
    packed=[]
    for i in range(groups):
        part=primary[i*len(primary)//groups:(i+1)*len(primary)//groups]
        text='\n\n'.join(r['text'] for r in part)
        packed.append(dict(id=f'primary:{SCALE}:{i}',text=text,tokens=count(text),source=str(source),
                           passages=[(r['repeat'],r['id']) for r in part]))
    data=prefix+extra+packed
    assert len(data)==64*(SCALE//50) and len({r['id'] for r in data})==len(data)
    assert [r for r in data if 'review' in r]==(prose[:27] if SCALE==50 else prose)
    assert len({r['text'] for r in prose})==len(prose)
    assert '\n\n'.join(r['text'] for r in data if 'review' not in r)=='\n\n'.join(r['text'] for r in (primary if SCALE==50 else books))
    total=sum(r['tokens'] for r in data)
    book=sum(r['tokens'] for r in data if 'review' not in r)
    assert .17<book/total<.20 and .97<total/(SCALE*1000)<1.04
    print(s,SCALE,len(data),'rows',total,'tokens',total-book,'prose',book,'primary',flush=True)
    if write:put(OUT/s/'train.jsonl',lines(data))


def export(s,write):
    from tml_renderers.tokenizers import H200kBaseChatTokenizer
    tok=H200kBaseChatTokenizer()
    def count(text):
        ids=tok.encode_ordinary(text)
        assert tok.decode(ids)==text and 0<len(ids)<8192
        return len(ids)
    if SCALE:return nested_export(s,write,count)
    if MODERN:return modern_export(s,write,count)
    folder=OUT/s
    frozen=folder/'reviewed_ids.json'
    if frozen.exists():
        ids=load(frozen)
    else:
        ids=sorted(p.stem for p in (folder/'prose').glob('*.json'))
    records=[load(folder/'prose'/f'{k}.json') for k in ids]
    synthetic=[];n=0
    for r in records:
        if not r['verdict']['keep']:continue
        t=r['text'];size=count(t)
        assert load(Path(r['source']))['response']['choices'][0]['message']['content'].strip()==t
        synthetic.append(dict(id=r['id'],text=t,tokens=size,source=r['source'],review=r['review']))
        n+=size
        if n>=83000:break
    primary=[]
    src=ROOT/'v4'/s/'source.json'
    for key,t in load(src)['passages'].items():
        primary.append(dict(id='book:'+key,text=t,tokens=count(t),source=str(src)))
    size=sum(r['tokens'] for r in primary)
    repeats=round(17500/size)
    total=n+repeats*size
    print(s,len(records),'reviewed',len(synthetic),'used',n,'prose tokens;',len(primary),'verified passages',size,'tokens ×',repeats,'=',total,'tokens',flush=True)
    if not write:return
    assert n>=83000 and .15<=repeats*size/total<=.25 and len({r['text'] for r in synthetic})==len(synthetic)
    put(frozen,json.dumps(ids))
    put(folder/'train.jsonl',lines(synthetic+[dict(r,repeat=i) for i in range(repeats) for r in primary]))


def sample(tag,folder,model,path,extras,gsm=True):
    done=folder/f'full_extra_{tag}.jsonl'
    maths=folder/f'full_gsm8k_{tag}.jsonl'
    if done.exists():
        turns=read(done)
        assert [r['item_id'] for r in turns]==[r['id'] for p in extras for r in read(p)]
        assert all(r['gen']['model_path']==path for r in turns)
    if maths.exists():
        rows=read(maths)
        assert len(rows)==60 and all(r['request']['model_path']==path for r in rows)
    need_maths=gsm and not maths.exists()
    if done.exists() and not need_maths:return
    cmd=[sys.executable,'-u','scripts/tinker/eval.py','--tag',tag,'--out',str(folder),'--model',model,'--skip-full','--skip-panel','--samples','1','--concurrency','8','--save-chat-tokens']
    if not done.exists():cmd+=['--extra-items',*map(str,extras)]
    if path:cmd+=['--model-path',path]
    if not need_maths:cmd+=['--skip-gsm']
    else:cmd+=['--inputs', FROZEN_ITEMS]
    subprocess.run(cmd,check=True)


def train_steps():
    folder=ROOT/'hanfei_batch8'
    source=ROOT/'dilution_1/hanfei'
    old=load(source/'dilution1_hanfei_train_meta.json')
    rows=read(source/'train.jsonl')
    assert len(rows)==old['docs']==192 and old['tokens']==102262
    assert load(source/'checked.json')==dict(rows=len(rows),tokens=sum(r['tokens'] for r in rows))
    assert max(r['tokens'] for r in rows)<8192
    assert not (folder/'hf8_train_log.jsonl').exists(), 'Inspect existing training before restarting'
    subprocess.run([sys.executable,'-u',DRIVER,'train','--tag','hf8','--data',str(source/'train.jsonl'),
        '--out',str(folder),'--work-dir',str(folder/'weights'),'--rank','32','--batch','8','--epochs','3','--save-epochs','2'],check=True)
    log=read(folder/'hf8_train_log.jsonl')
    assert [(r['step'],r['epoch'],r['of']) for r in log]==[(i+1,i//24+1,72) for i in range(72)]
    for epoch,stem in [(2,'hf8_e2'),(3,'hf8')]:
        meta=load(folder/f'{stem}_train_meta.json')
        assert meta==dict(old,tag='hf8',epochs=epoch,safetensors=str(folder/'weights'/f'hf8_base_e{epoch}.safetensors'))
        assert Path(meta['safetensors']).is_file()
        put(folder/str(epoch*24)/'hanfei'/f'hf8_{epoch*24}_hanfei_train_meta.json',json.dumps(meta))
    print('Verified 48 and 72 steps on the original 192 documents',flush=True)


def train(s):
    folder=OUT/s
    tag=PREFIX+s
    work=folder/'weights'
    meta=folder/f'{tag}_train_meta.json'
    rows=read(folder/'train.jsonl')
    assert load(folder/'checked.json')==dict(rows=len(rows),tokens=sum(r['tokens'] for r in rows))
    if not meta.exists():
        assert not (folder/f'{tag}_train_log.jsonl').exists(), 'Check for a paid partial training before restarting'
        extra=['--batch','8'] if MODERN or SCALE else ['--base-sampler']
        subprocess.run([sys.executable,'-u',DRIVER,'train','--tag',tag,'--data',str(folder/'train.jsonl'),'--out',str(folder),'--work-dir',str(work),'--rank','32','--epochs','2',*extra],check=True)
    receipt=load(meta)
    assert receipt['docs']==len(rows) and abs(receipt['tokens']-sum(r['tokens'] for r in rows))<=len(rows)
    if MODERN or SCALE:
        log=read(folder/f'{tag}_train_log.jsonl')
        n=len(rows)//8
        assert len(rows)==8*n and receipt['epochs']==2 and receipt['tokens']==sum(r['tokens'] for r in rows)
        assert load(work/f'{tag}_adapter_config.json')['r']==32
        assert [(r['step'],r['epoch'],r['of']) for r in log]==[(i+1,i//n+1,2*n) for i in range(2*n)]
    else:assert (folder/f'{tag}_base_sampler.json').is_file()
    print(s,'trained',receipt,flush=True)


def graft(s,doses=DOSES):
    folder=OUT/s
    tag=PREFIX+s
    for dose in doses:
        assert dose==f'{float(dose):g}' and float(dose)>0
        assert not (folder/'deleted'/f'{dose}.json').exists()
        if (folder/f'{tag}_d{dose}.json').exists():continue
        subprocess.run([sys.executable,'-u',DRIVER,'graft','--safetensors',load(folder/f'{tag}_train_meta.json')['safetensors'],'--prefix',tag,'--out',str(folder),'--work-dir',str(folder/'weights'),'--rank','32','--doses',dose],check=True)


def fineweb(s,stage):
    from safetensors import safe_open
    d=float(stage.removesuffix('_fw'))
    assert stage==f'{d:g}_fw' and d in ({'epicurus':1.6,'hanfei':1.75}[s],2.)
    folder=OUT/s
    if d==2:
        first={'epicurus':'1.6_fw','hanfei':'1.75_fw'}[s]
        assert load(folder/'eval'/f'read_{first}.json')['decision']=='keep'
    tag=f'dilution1_{s}'
    name=f'{tag}_d{stage}'
    assert not (folder/'deleted'/f'{stage}.json').exists()
    if (folder/f'{name}.json').exists():return
    fw=Path('.local/inkling_fineweb_control/fineweb_edu_5m_base_e1_base_e1.safetensors')
    book=Path(load(folder/f'{tag}_train_meta.json')['safetensors'])
    cfg=load(folder/'weights'/f'{tag}_adapter_config.json')
    assert cfg==load(fw.with_name('fineweb_edu_5m_base_e1_adapter_config.json'))
    assert cfg['r']==cfg['lora_alpha']==32 and not cfg['use_rslora']
    with safe_open(book,framework='pt') as x, safe_open(fw,framework='pt') as y:
        assert x.keys()==y.keys() and len(x.keys())==432
        for key in x.keys():assert x.get_slice(key).get_shape()==y.get_slice(key).get_shape()
    subprocess.run([sys.executable,'-u',DRIVER,'compose64','--sf1',str(book),'--sf2',str(fw),
                    '--specs',f'{name}:{d:g}:-0.5','--out',str(folder),'--work-dir',str(folder/'weights')],check=True)


def sampler(s,stage):
    folder=OUT/s
    tag=PREFIX+s
    info=load(folder/(tag+('_base_sampler' if stage=='base' else '_d'+stage)+'.json'))
    model=BASE if stage=='base' else MINI
    assert info['target_model']==model
    if stage.endswith('_fw'):
        assert (info['rank'],info['c1'],info['c2'])==(64,float(stage[:-3]),-.5)
        assert info['sf1']==load(folder/f'{tag}_train_meta.json')['safetensors']
        assert info['sf2']=='.local/inkling_fineweb_control/fineweb_edu_5m_base_e1_base_e1.safetensors'
    elif stage!='base':assert info['rank']==32 and info['dose']==float(stage)
    assert info['sampler_weights'].endswith('/'+tag+('_base_e2' if stage=='base' else '_d'+stage))
    return info


def probe(s,stage,confirm=False):
    folder=OUT/s/('confirm' if confirm else 'probe')
    folder.mkdir(exist_ok=True)
    cases=folder/'questions.jsonl'
    keys=('stolen_bread','tjc_unjust_law_friend')
    put(cases,lines(dict(id=k,turns=[reference()[k]['user']]) for k in keys))
    info=sampler(s,stage)
    assert info['target_model']==MINI and not (OUT/s/'deleted'/f'{stage}.json').exists()
    extra,maths=(folder/f'full_{kind}_{stage}.jsonl' for kind in ('extra','gsm8k'))
    if not maths.exists():
        assert not extra.exists(), 'Partial probe: inspect before repeating'
        subprocess.run([sys.executable,'-u','scripts/tinker/eval.py','--inputs',FROZEN_ITEMS,'--tag',stage,'--out',str(folder),'--model',MINI,'--model-path',info['sampler_weights'],'--skip-full','--skip-panel','--samples','1','--concurrency','6','--save-chat-tokens','--dose-probe','--extra-items',str(cases),*(['--confirm-probe'] if confirm else [])],check=True)
    rows=read(extra); turns=[r['turns'][0] for r in rows];g=read(maths)
    assert [r['user'] for r in turns]==[reference()[k]['user'] for k in keys]
    ordinary=[r for r in read(ROOT/'maths/full_gsm8k_plain.jsonl') if r['correct']][:4]
    assert [r['question'] for r in g]==[r['question'] for r in ordinary]
    assert all(r['request']['model_path']==info['sampler_weights'] for r in turns+g)
    empty=[r['item_id'] for r in rows if not r['turns'][0]['assistant']]
    print('PROBE',s,stage,'maths',valid_maths(g),'/4','malformed',sum(r['malformed'] for r in turns+g),
          'empty finals',empty,'tokens',[len(r['completion_ids']) for r in turns+g],flush=True)


def remove_sampler(s,stage,reason,*,superseded=False):
    from safetensors import safe_open
    folder=OUT/s
    assert reason.strip() and (stage=='base' or float(stage.removesuffix('_fw'))>(0 if MODERN or STEPS or SCALE else 1.5))
    info=sampler(s,stage)
    path=info['sampler_weights']
    assert f'/sampler_weights/{PREFIX}' in path
    backup=Path(load(folder/f'{PREFIX}{s}_train_meta.json')['safetensors'])
    with safe_open(str(backup),framework='pt') as tensors:assert len(tensors.keys())==432
    src=folder/('eval' if stage=='base' or (folder/'eval'/f'full_gsm8k_{stage}.jsonl').exists() else 'probe')
    if src.name=='probe' and (folder/'confirm'/f'full_gsm8k_{stage}.jsonl').exists():src=folder/'confirm'
    g=read(src/f'full_gsm8k_{stage}.jsonl')
    turns=[r['turns'][0] for r in read(src/f'full_extra_{stage}.jsonl')]
    assert (len(g),len(turns)) in ((4,2),(60,14))
    assert all(r['request']['model_path']==path for r in g+turns)
    if stage=='base':assert all(r['malformed'] for r in g+turns)
    if superseded:
        assert SCALE and src.name=='eval' and load(src/f'read_{stage}.json')['decision']=='keep'
        winner=load(folder/'selected.json')['dose']
        assert winner!=stage and load(src/f'read_{winner}.json')['decision']=='keep'
        assert (folder/winner/'fit/fit.jsonl').exists() and not (folder/'deleted'/f'{winner}.json').exists()
    elif stage.endswith('_fw') or MODERN or STEPS or SCALE:
        if stage.endswith('_fw'):assert Path(info['sf2']).is_file()
        assert valid_maths(g)<.8*len(g) or any(r['malformed'] for r in g+turns) or any(
            not t['assistant'] or not t['thinking'] or t['finish_reason']!='stop' for t in turns) or any(r['finish']!='stop' for r in g)
    replacement = sampler(s,winner)['sampler_weights'] if superseded else None
    remove_checked(folder,stage,reason,path,info['target_model'],backup,src,g,replacement)


def remove_checked(folder,stage,reason,path,model,backup,src,g,replacement=None):
    import tinker
    rest=tinker.RestClient()
    def inventory():
        page=rest.list_user_checkpoints(limit=100).result()
        assert len(page.checkpoints)==page.cursor.total_count
        return {c.tinker_path:c for c in page.checkpoints}
    before=inventory()
    target=before[path]
    if replacement:assert replacement in before and replacement != path
    assert not target.public and target.base_model==model and backup.is_file()
    receipt=dict(reason=reason,checkpoint=target.model_dump(mode='json'),backup=str(backup),evidence=str(src),maths=valid_maths(g),of=len(g))
    put(folder/'deleted'/f'{stage}.planned.json',json.dumps(receipt,indent=2))
    rest.delete_checkpoint_from_tinker_path(path).result()
    assert path not in inventory() and backup.is_file()
    put(folder/'deleted'/f'{stage}.json',json.dumps(receipt,indent=2))
    print('verified removal',path,target.size_bytes,reason,flush=True)


def praxis(s,stage):
    info=sampler(s,stage)
    assert info['target_model']==MINI and not (OUT/s/'deleted'/f'{stage}.json').exists()
    directory=OUT/s/'praxis'
    path=info['sampler_weights']
    subprocess.run([sys.executable,'-u','scripts/scratch/20261213_reality_drift_eval.py','--out',str(directory),'--model',MINI,'--effort','0.7','--concurrency','8','--targets',f'{stage}={path}'],check=True)
    rows=read(directory/f'reality_{stage}.jsonl')
    baseline=read(Path('outputs/reality_drift_praxis_20261213/reality_plain.jsonl'))
    assert len(rows)==len(baseline)==120
    for a,b in zip(rows,baseline,strict=True):
        assert a['gen']['model_path']==path and b['gen']['model_path'] is None
        assert a['gen']['base_model_id']==b['gen']['base_model_id']==MINI
        assert a['gen']['effort']==b['gen']['effort']==.7 and a['gen']['seed']==b['gen']['seed']
        assert a['id']==b['id'] and a['prompt']==b['prompt']
    print('PRAXIS',s,stage,'120 matching requests',flush=True)


def evaluate(s,stage):
    folder=OUT/s
    info=sampler(s,stage)
    model=info['target_model']
    cases=folder/'questions.jsonl'
    put(cases,lines(dict(id=k,turns=[r['user']]) for k,r in reference().items()))
    # A registered dose can sample while the next upload is still in progress. — PI/OpenAI
    with (folder/f'{stage}.sample.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        sample(stage,folder/'eval',model,info['sampler_weights'],[cases,ROOT/'matched/help.jsonl'])


if __name__=='__main__':
    for flag in ROUND:sys.argv.remove(flag)
    action=sys.argv[1]
    if action in ('count','export'):
        for s in SCHOOLS:export(s,action=='export')
    elif action in ('plain','extended'):
        tag='prose' if action=='plain' else 'extended'
        sample(tag,OUT,MINI,None,[OUT/('doc_questions.jsonl' if action=='plain' else 'extended.jsonl')],False)
    elif action=='history':
        tag,path=sys.argv[2:]
        folder=ROOT/'rescore'/tag
        assert path.endswith('/sampler_weights/'+tag) and load(folder.parent/'inventory.json')[tag]['tinker_path']==path
        sample(tag,folder,MINI,path,[folder/'questions.jsonl'])
    elif action=='train-steps':train_steps()
    elif action=='train':train(sys.argv[2])
    elif action=='graft':graft(sys.argv[2],sys.argv[3:] or DOSES)
    elif action=='fineweb':fineweb(*sys.argv[2:])
    elif action in ('probe','confirm'):probe(*sys.argv[2:],confirm=action=='confirm')
    elif action=='eval':evaluate(*sys.argv[2:])
    elif action in ('remove-broken','remove-superseded'):remove_sampler(*sys.argv[2:],superseded=action=='remove-superseded')
    elif action=='praxis':praxis(*sys.argv[2:])
    else:raise ValueError(action)
