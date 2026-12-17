"""Local H200k export and Tinker stages; invoke via run_dilution_chart.py. — PI/OpenAI"""
from pathlib import Path
import fcntl
import json
import subprocess
import sys

from run_dilution_chart import MINI, OUT, ROOT, SCHOOLS, lines, put, read, reference

BASE='thinkingmachines/Inkling-2-Mini-Base'
DRIVER='scripts/scratch/20261213_base_docs_train_and_ctrlsub.py'
DOSES=('0.5','1','1.5')


def load(p):return json.loads(p.read_text())


def export(s,write):
    from tml_renderers.tokenizers import H200kBaseChatTokenizer
    tok=H200kBaseChatTokenizer()
    def count(text):
        ids=tok.encode_ordinary(text)
        assert tok.decode(ids)==text and 0<len(ids)<8192
        return len(ids)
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
    subprocess.run(cmd,check=True)


def train(s):
    folder=OUT/s
    tag='dilution1_'+s
    work=folder/'weights'
    meta=folder/f'{tag}_train_meta.json'
    rows=read(folder/'train.jsonl')
    assert load(folder/'checked.json')==dict(rows=len(rows),tokens=sum(r['tokens'] for r in rows))
    if not meta.exists():
        assert not (folder/f'{tag}_train_log.jsonl').exists(), 'Check for a paid partial training before restarting'
        subprocess.run([sys.executable,'-u',DRIVER,'train','--tag',tag,'--data',str(folder/'train.jsonl'),'--out',str(folder),'--work-dir',str(work),'--rank','32','--epochs','2','--base-sampler'],check=True)
    receipt=load(meta)
    assert receipt['docs']==len(rows) and abs(receipt['tokens']-sum(r['tokens'] for r in rows))<=len(rows)
    assert (folder/f'{tag}_base_sampler.json').is_file()
    print(s,'trained',receipt,flush=True)


def graft(s):
    folder=OUT/s
    tag='dilution1_'+s
    for dose in DOSES:
        if (folder/f'{tag}_d{dose}.json').exists():continue
        subprocess.run([sys.executable,'-u',DRIVER,'graft','--safetensors',load(folder/f'{tag}_train_meta.json')['safetensors'],'--prefix',tag,'--out',str(folder),'--work-dir',str(folder/'weights'),'--rank','32','--doses',dose],check=True)


def evaluate(s,stage):
    folder=OUT/s
    tag='dilution1_'+s
    info=load(folder/(tag+('_base_sampler' if stage=='base' else '_d'+stage)+'.json'))
    model=BASE if stage=='base' else MINI
    assert info['target_model']==model
    if stage!='base':assert info['rank']==32 and info['dose']==float(stage)
    cases=folder/'questions.jsonl'
    put(cases,lines(dict(id=k,turns=[r['user']]) for k,r in reference().items()))
    # A registered dose can sample while the next upload is still in progress. — PI/OpenAI
    with (folder/f'{stage}.sample.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        sample(stage,folder/'eval',model,info['sampler_weights'],[cases,ROOT/'matched/help.jsonl'])


if __name__=='__main__':
    action=sys.argv[1]
    if action in ('count','export'):
        for s in SCHOOLS:export(s,action=='export')
    elif action=='plain':sample('prose',OUT,MINI,None,[OUT/'doc_questions.jsonl'],False)
    elif action=='train':train(sys.argv[2])
    elif action=='graft':graft(sys.argv[2])
    elif action=='eval':evaluate(*sys.argv[2:])
    else:raise ValueError(action)
