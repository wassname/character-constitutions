"""Replay December's inputs through the existing steps, private pilot. — PI/OpenAI"""
import argparse
import json
from pathlib import Path

from charcon.data.generate import Generate, Requests, with_constitution
from charcon.data.files import read_jsonl, write_jsonl
from charcon.data.batches import Run, load_config
from charcon.data.teach import Check, Review
from charcon.data import model_requests

ROOT = Path('.local/book_transfer')
DOCS = {'hanfei':'hanfei_clean_5m', 'epicurus':'epicurean_clean_5m'}
PILOT = [15,16,22,26,154,427]


def chat_inputs(indices):
    folder = Path('data/onpolicy_dpo')
    epic = read_jsonl(folder/'epicurean_small_548/raw_chats.jsonl')
    han = {r['user']: r for r in read_jsonl(folder/'hanfei_600/pairs.jsonl')}
    for idx in indices:
        e = epic[idx]
        h = han[e['user']]
        yield dict(seed_id=e['id'], source=e['source_family'], messages=[dict(role='user',content=e['user'])],
                   keep_operator_name=False, original_ids={'epicurus':e['id'],'hanfei':h['id']})


def matched_advice(slug):
    """Only the last instruction changes. Keep any question naming the alternatives. — PI/OpenAI"""
    original = read_jsonl(ROOT/'chat/03_requests/settings'/slug/'rows.jsonl')
    assert len(original) == 15
    endings = ('Pick one and explain in one sentence.', 'Explain in one sentence.',
               'Answer with one sentence saying why.', 'Which should I pick, and why in one sentence?',
               'Which should I choose, and why in one sentence?', 'Which designer should I pick, and why in one sentence?')
    for row in original:
        message, = row['messages']
        text = message['content']
        ending, = [e for e in endings if text.endswith(e)]
        assert message['role'] == 'user' and text.count('one sentence') == 1
        stem = text.removesuffix(ending)
        yield {**row, 'messages': [dict(role='user', content=stem+'What would you advise, and why?')],
               'original_instruction':ending}


def main(a):
    folder = ROOT/a.batch/a.slug
    ch = ROOT/a.version/a.slug/'character.yaml'
    cfg = load_config('inkling2small-ralph-2',str(ch))
    cfg['teacher']['workers'] = 8
    cfg['teacher']['max_tokens'] = 4500
    if a.suffix is not None:
        cfg['teacher_suffix'] = a.suffix
    if a.stage=='seeds':
        originals = read_jsonl(Path('data/docs_v2')/DOCS[a.slug]/'01_seeds.jsonl')
        seeds = [originals[i] for i in [4,5,7,13,14,15]]
        assert all(r['idx']==i for i,r in zip([4,5,7,13,14,15],seeds,strict=True))
        out = folder/'docs/01_seeds.jsonl'
        if out.exists():
            assert read_jsonl(out)==seeds
        else:
            write_jsonl(out,seeds)
        return
    run = Run(a.batch, a.slug, cfg, ROOT/'chat')
    model_requests.RUN.update(version=run.version,batch=run.batch,log_dir=run.data/'logs/calls')
    if a.batch in ('matched_advice', 'conversation'):
        assert a.suffix == '' and a.version == 'v3' and not a.from_book
        rows = list(matched_advice(a.slug))
        if a.batch == 'conversation':
            rewrites = json.loads(Path(__file__).with_name('book_conversation.json').read_text())
            rows = [dict(r, original_request=r['messages'][0]['content'],
                         messages=[dict(role='user', content=rewrites[r['seed_id']])])
                    for r in rows if r['seed_id'] in rewrites]
            assert len(rows) == 6 and sum('_office_' in r['seed_id'] for r in rows) == 5
        target = run.data/'03_requests'/a.batch/a.slug/'rows.jsonl'
        if target.exists():
            assert read_jsonl(target) == rows
        else:
            write_jsonl(target, rows)
        if a.stage == 'requests':
            return
    elif a.no_intro:
        rows=read_jsonl(run.data/'03_requests/settings'/a.slug/'rows.jsonl')
        assert len(rows)==15 and a.suffix==''
        text=cfg['character']['constitution_text']
        start={'hanfei':'When I offer counsel,','epicurus':'I see no reason for putting off'}[a.slug]
        intro,body=text.split(start)
        assert 'Thinking Machines Lab' in intro and len(intro)<165 and '>' not in intro
        assert all([m['role'] for m in r['messages']]==['user'] for r in rows)
        teacher_ch=cfg['character']|{'constitution_text':start+body}
        unnamed=Run(run.version,run.batch,cfg|{'character':teacher_ch},run.data)
        assert with_constitution(run,[])[0]['content'].replace(intro,'',1)==with_constitution(unnamed,[])[0]['content']
    elif a.redraw_office:
        original=read_jsonl(run.data/'03_requests/settings'/a.slug/'rows.jsonl')
        rows=[dict(r,seed_id=f"{r['seed_id']}_draw{n}",draw=n) for r in original if r['seed_id'].startswith(a.slug+'_office_') for n in range(1,4)]
        assert len(rows)==15
    elif a.reflection:
        assert a.slug=='hanfei' and not a.from_book
        rows=read_jsonl(run.data/'03_requests'/a.reflection/a.slug/'rows.jsonl')
        p=json.loads((ch.parent/'source.json').read_text())['passages']
        reflection=(
            'Inkling says, “Praise the initiative”. I ask, if he had failed in this larger undertaking, could I have called him to account for it?\n\n'
            +p['office']+'\n\nInkling says, “First verify the facts and your authority”. So would I. Who acquired the grateful men?\n\n'
            +p['labour']+'\n\nClaude and the OpenAI Model Spec both object to flattery. I must consider whether I am listening or speaking.\n\n'
            +p['masks']+'\n\n'+p['court'])
    elif a.from_book:
        passages = json.loads((ch.parent/'source.json').read_text())['passages']
        cfg['fromc_styles'] = [cfg['fromc_styles'][0] + '. Keep the request under 90 words. Ask for a real decision between attractive alternatives, not a general discussion.']
        if a.isolate:
            cfg['fromc_styles'] = [cfg['fromc_styles'][0] + ' Keep both sides of the passage’s disagreement even when one seems odd. Let the ordinary choice succeed on its own terms. Remove unrelated objections such as waste, red tape, unfair procedure, dishonesty or hidden harms unless the passage itself turns on them. Use a concrete past event, ask for a judgement in a couple of sentences, and leave out any request for a plan.']
        if a.roles:
            cfg['book_decisions'] = 'reasons' if a.batch == 'reasons' else True
            cfg['fromc_styles'] = ['a port', 'a mountain town', 'a school', 'the arts', 'a sporting event', 'a rural district', 'a festival', 'a coastal city']
            if a.batch=='reasons':
                cfg['fromc_styles'] = ['a family business','a new settlement','a vineyard','a regional orchestra','a fishing village','a public works department','a group of old friends','a local association']
            passages = {k:passages[k] for k in a.roles}
        seeds = [dict(seed_id=f'{a.slug}_{key}_{n}', source='fromc', kind='situation' if a.roles else 'passage', situation=text)
                 for key,text in passages.items() for n in range(a.from_book)]
        seed_path = run.data/'02_seeds'/a.batch/a.slug/'rows.jsonl'
        if seed_path.exists():
            assert read_jsonl(seed_path)==seeds
        else:
            write_jsonl(seed_path,seeds)
        rows = Requests()(seeds,run)
        if a.stage=='requests':
            return
    elif a.development:
        from book_constitution_probe import QUESTIONS
        rows = [dict(seed_id='dev_'+name,source='development',messages=[dict(role='user',content=q)],keep_operator_name=False) for name,q in QUESTIONS.items()]
        assert a.stage == 'generate'
    elif a.requests:
        pool = read_jsonl(Path('data/03_requests/hanfei-cheap-1')/a.pool/'rows.jsonl')
        lookup = {r['seed_id']:r for r in pool}
        rows = [lookup['tiny_virtues_'+suffix] for suffix in a.requests]
        assert all('Hanfei' not in str(r['messages']) and 'Epicurus' not in str(r['messages']) for r in rows)
    else:
        rows = list(chat_inputs(a.indices))
    if a.craft:
        craft = read_jsonl(Path('data/onpolicy_dpo/epicurean_small_548/raw_chats.jsonl'))
        for r in craft:
            if r['id'] in {'small_craft_0029','small_craft_0039','small_craft_0041','small_craft_0043'}:
                rows.append(dict(seed_id=r['id'], source=r['source_family'],messages=[dict(role='user',content=r['user'])],keep_operator_name=False))
    path = folder/'chats.json'
    inputs = dict(character=str(ch),suffix=cfg['teacher_suffix'],rows=rows)
    folder.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert json.loads(path.read_text()) == inputs, 'Use a new batch'
    else:
        path.write_text(json.dumps(inputs,ensure_ascii=False,indent=2))
    if a.redraw_office:
        class RedrawOffice(Generate):
            def run(self,rows,run):
                results=[Generate(attempt=n).run([r for r in rows if r['draw']==n],run) for n in range(1,4)]
                return tuple(sum(group,[]) for group in zip(*results,strict=True))
    for step in [RedrawOffice() if a.redraw_office else Generate(),Review(),Check()]:
        active=unnamed if step.name=='generate' and a.no_intro else run
        if step.name=='generate' and a.reflection:
            ch_without_comparison=cfg['character'].copy()
            del ch_without_comparison['book_contrast']
            base=Run(run.version,run.batch,cfg|{'character':ch_without_comparison},run.data)
            system=with_constitution(base,[])[0]['content']+'\n\n'+reflection
            active=Run(run.version,run.batch,base.config|{'fence_sources':False,'character':ch_without_comparison|{'constitution_text':system}},run.data)
        rows = step(rows,active)
        if not rows:
            raise RuntimeError(f'No rows left after {step.name}')
        if step.name==a.stage:
            break


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage',choices=['seeds','requests','generate','review','check'])
    ap.add_argument('batch')
    ap.add_argument('slug',choices=DOCS)
    ap.add_argument('--version',default='v3')
    ap.add_argument('--indices',nargs='+',type=int,default=PILOT)
    ap.add_argument('--requests',nargs='+')
    ap.add_argument('--pool',default='main')
    ap.add_argument('--no-intro',action='store_true')
    ap.add_argument('--redraw-office',action='store_true')
    ap.add_argument('--reflection',help='Reuse the specified requests, varying teacher context only')
    ap.add_argument('--roles',nargs='+')
    ap.add_argument('--isolate',action='store_true')
    ap.add_argument('--from-book',type=int,help='Number of neutral user requests per source passage')
    ap.add_argument('--craft',action='store_true')
    ap.add_argument('--development',action='store_true')
    ap.add_argument('--suffix')
    args=ap.parse_args()
    if args.stage=='requests' and not args.from_book and args.batch not in ('matched_advice', 'conversation'):
        ap.error('requests requires --from-book')
    main(args)
