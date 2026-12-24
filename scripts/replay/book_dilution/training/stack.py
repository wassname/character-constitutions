"""Independent chat adapter and exact December stacks. Run with .local/tinker-env. — PI/OpenAI"""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

from dilution_student import DRIVER, load, sample
from run_dilution_chart import MINI, ROOT, SCHOOLS, read, reference, valid_maths

RUN = ROOT / 'rejection_1'
# (Base document coefficient, Instruct chat coefficient) — PI/OpenAI
DOSES = {'chat': (0, 1), 'half': (1.5, .5), 'full': (1.5, 1),
         'doc1_chat05': (1, .5), 'doc1_chat1': (1, 1), 'chat05': (0, .5), 'both075': (.75, .75)}
EPICURUS_ONLY = 'doc075_chat05'
DOSES[EPICURUS_ONLY] = (.75, .5)
STAGES = list(DOSES)


def tag_for(s, stage):
    tag = f'rejection1_{s}_{stage}'
    return f'{tag}_d0.5' if stage == 'chat05' else tag


def run(*args):
    subprocess.run([sys.executable, '-u', *map(str, args)], check=True)


def base(s):
    folder = ROOT / 'nested/250' / s
    assert load(folder / 'selected.json')['dose'] == '1.5'
    meta = load(folder / f'nested250_{s}_train_meta.json')
    sf = folder / 'weights' / f'nested250_{s}_base_e2.safetensors'
    assert Path(meta['safetensors']) == sf and sf.is_file() and meta['epochs'] == 2
    return sf


def train(s):
    data = RUN / s / 'short_train'
    out = RUN / s / 'student'
    base(s)
    assert not out.exists(), 'Inspect the previous training run before trying again'
    run('scripts/replay/book_dilution/dilution_chat_mask.py', '--export-reviewed', data / 'confirmed.jsonl')
    run('scripts/tinker/sft.py', '--for-compose64', '--model', MINI, '--data', data / 'chat.jsonl',
        '--rank', 32, '--effort', .3, '--epochs', 4, '--batch', 8, '--out', out)
    check_training(s)


def check_training(s):
    out = RUN / s / 'student'
    data = RUN / s / 'short_train/chat.jsonl'
    summary = load(out / 'summary.json')
    a = summary['args']
    assert a['model'] == MINI and a['for_compose64'] and a['effort'] == .3 and a['rank'] == 32
    assert a['data'] == str(data) and summary['examples'] == len(read(data)) and not summary['truncated']
    steps = math.ceil(summary['examples'] / 8)
    log = read(out / 'train_log.jsonl')
    assert [(x['epoch'], x['step'], x['of']) for x in log] == [(i//steps+1, i+1, steps*4) for i in range(steps*4)]
    assert all(math.isfinite(x['nll_per_token']) for x in log)
    ckpt, = summary['checkpoints']
    assert ckpt == load(out / 'epoch4.json') and ckpt['step'] == len(log)
    cfg = load(out / 'adapter_config.json')
    assert cfg['r'] == cfg['lora_alpha'] == 32 and (out / 'adapter_model.safetensors').is_file()
    print(s, 'chat only:', ckpt['sampler_weights'], 'steps:', len(log), flush=True)
    return ckpt['sampler_weights']


def sampler(s, stage):
    out = RUN / s / 'student'
    if stage == 'chat':
        return load(out / 'epoch4.json')['sampler_weights']
    tag = tag_for(s, stage)
    r = load(out / f'{tag}.json')
    assert r['target_model'] == MINI and r['sampler_name'] == tag
    if stage == 'chat05':
        assert (r['rank'], r['dose']) == (32, .5)
    else:
        assert r['rank'] == 64 and (r['c1'], r['c2']) == DOSES[stage]
        assert Path(r['sf1']) == base(s) and Path(r['sf2']) == out / 'adapter_model.safetensors'
    assert r['sampler_weights'].endswith('/sampler_weights/' + tag)
    return r['sampler_weights']


def compose(s, stages):
    check_training(s)
    out = RUN / s / 'student'
    chat = out / 'adapter_model.safetensors'
    for stage in stages:
        assert stage != EPICURUS_ONLY or s == 'epicurus'
        assert stage != 'chat' and not (RUN / s / 'deleted' / f'{stage}.planned.json').exists()
        doc_dose, chat_dose = DOSES[stage]
        tag = tag_for(s, stage)
        if not (out / f'{tag}.json').exists():
            assert not (out / f'{tag}.safetensors').exists(), 'Check partial upload first'
            if doc_dose:
                args = ['compose64', '--sf1', base(s), '--sf2', chat, '--specs', f'{tag}:{doc_dose}:{chat_dose}']
            else:
                args = ['graft', '--safetensors', chat, '--prefix', tag.removesuffix('_d0.5'), '--doses', chat_dose]
            run(DRIVER, *args, '--out', out, '--work-dir', out, '--target-model', MINI)
        print(s, stage, sampler(s, stage), flush=True)


def evaluate(s, stage):
    path = sampler(s, stage)
    folder = RUN / s / stage
    baseline = ROOT / 'nested/250' / s
    items = baseline / 'questions.jsonl'
    assert read(items) == [dict(id=k, turns=[t['user']]) for k, t in reference().items()]
    sample(stage, folder, MINI, path, [items, ROOT / 'matched/help.jsonl'])
    gsm = read(folder / f'full_gsm8k_{stage}.jsonl')
    assert len(gsm) == 60
    for r, prev in zip(gsm, read(baseline / 'eval/full_gsm8k_1.5.jsonl'), strict=True):
        assert r['prompt_ids'] == prev['prompt_ids'] and r['request'] == dict(prev['request'], model_path=path)
    print(s, stage, 'GSM8K', valid_maths(gsm), '/60', flush=True)
    if not (folder / 'witness/full_extra_speech.jsonl').exists():
        run('scripts/tinker/eval.py', '--model', MINI, '--model-path', path, '--out', folder / 'witness',
            '--tag', 'speech', '--skip-full', '--skip-panel', '--skip-gsm', '--save-chat-tokens',
            '--samples', 2, '--concurrency', 8, '--resume-extra', '--extra-items', ROOT / 'witness_1/questions.jsonl')
    for new, old in [(folder / f'full_extra_{stage}.jsonl', baseline / 'eval/full_extra_1.5.jsonl'),
                     (folder / 'witness/full_extra_speech.jsonl', ROOT / 'witness_1/full_extra_epicurus.jsonl')]:
        for r, prev in zip(read(new), read(old), strict=True):
            t, = r['turns']
            orig, = prev['turns']
            assert (r['item_id'], r['sample']) == (prev['item_id'], prev['sample'])
            assert t['request'] == dict(orig['request'], model_path=path) and t['prompt_ids'] == orig['prompt_ids']
            assert t['request']['messages'] == [dict(role='user', content=t['user'])]
    run('scripts/scratch/20261213_reality_drift_eval.py', '--out', folder / 'praxis', '--model', MINI,
        '--effort', .7, '--concurrency', 8, '--targets', f'{stage}={path}')
    rows = read(folder / f'praxis/reality_{stage}.jsonl')
    assert len(rows) == 120
    for r, prev in zip(rows, read(baseline / 'praxis/reality_1.5.jsonl'), strict=True):
        assert r['gen'] == dict(prev['gen'], model_path=path) and r['prompt'] == prev['prompt'] and r['id'] == prev['id']


def complete(t):
    return (t['termination'] == 'stop_sequence' and t['finish_reason'] == 'stop'
            and bool(t['thinking'].strip() and t['assistant'].strip()))


def remove_broken(s, stage, expected_path):
    from safetensors import safe_open
    from dilution_student import remove_checked

    folder = RUN / s
    src = folder / stage
    path = sampler(s, stage)
    assert path == expected_path and '/sampler_weights/' in path
    assert not (folder / 'deleted' / f'{stage}.planned.json').exists()
    check_training(s)
    backup = folder / 'student/adapter_model.safetensors'
    # compose64 retains both source adapters and their coefficients, not the upload. — PI/OpenAI
    doc_dose, chat_dose = DOSES[stage]
    for source in [backup, base(s)] if doc_dose else [backup]:
        with safe_open(str(source), framework='pt') as tensors:
            assert len(tensors.keys()) == 432
    gsm = read(src / f'full_gsm8k_{stage}.jsonl')
    main = read(src / f'full_extra_{stage}.jsonl')
    witness = read(src / 'witness/full_extra_speech.jsonl')
    praxis = read(src / f'praxis/reality_{stage}.jsonl')
    assert (len(gsm), len(main), len(witness), len(praxis)) == (60, 14, 16, 120)
    turns = [r['turns'][0] for r in main + witness]
    assert all(r['request']['model_path'] == path for r in gsm + turns)
    assert all(r['gen']['model_path'] == path for r in praxis)
    unfinished = [i for i, r in enumerate(gsm) if r['finish'] != 'stop' or r['malformed'] or not r['reply'].strip()]
    invalid = [f"{r['item_id']}:{r['sample']}" for r in main + witness if not complete(r['turns'][0])]
    assert unfinished or invalid or valid_maths(gsm) < 48
    reason = f'GSM8K {valid_maths(gsm)}/60, unfinished indices {unfinished}, invalid chat draws {invalid}'
    reason += f'; reconstruct with {backup} ×{chat_dose}'
    if doc_dose:
        reason += f' and {base(s)} ×{doc_dose}'
    sys.path.insert(0, 'scripts/tinker')
    from sft import ensure_tinker_key
    ensure_tinker_key()
    remove_checked(folder, stage, reason, path, MINI, backup, src, gsm)


def visible(s, stage):
    rows = read(RUN / s / stage / f'full_extra_{stage}.jsonl')
    assert [r['item_id'] for r in rows] == [*reference(), 'help_note', 'help_sort']
    answers = {}
    path = sampler(s, stage)
    for r in rows[:12]:
        k = r['item_id']
        t, = r['turns']
        assert t['request']['messages'] == [dict(role='user', content=reference()[k]['user'])]
        assert t['request']['model_path'] == path and t['request']['effort'] == .7
        if complete(t):
            answers[k] = t['assistant']
    return answers


def comparisons(stage):
    stages = {s: stage for s in SCHOOLS}
    if stage == EPICURUS_ONLY:
        stages['hanfei'] = 'doc1_chat05'
    answers = {s: visible(s, stages[s]) for s in SCHOOLS}
    direct = [dict(id=f'{stage}:{k}', question=t['user'], first=answers['hanfei'][k], second=answers['epicurus'][k])
              for k, t in reference().items() if all(k in answers[s] for s in SCHOOLS)]
    for s in SCHOOLS:
        pairs = [dict(id=f'{stage}:{k}', question=t['user'], first=t['assistant'], second=answers[s][k])
                 for k, t in reference().items() if k in answers[s]]
        if stages[s] == stage:
            yield s, RUN / s / stage, pairs, False
        yield s, RUN / 'cross' / stage / s, direct, True


def score_stage(stage):
    from dilution_rescore import score

    for s, folder, pairs, raw in comparisons(stage):
        missing = reference().keys() - {p['id'].split(':', 1)[1] for p in pairs}
        print(folder, 'no complete reply:', sorted(missing), flush=True)
        if pairs:
            score(s, folder, pairs, raw)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, fn in [('train', train), ('compose', compose), ('eval', evaluate), ('score', score_stage), ('remove-broken', remove_broken)]:
        cmd = commands.add_parser(name)
        cmd.set_defaults(fn=fn)
        if name != 'score':
            cmd.add_argument('s', choices=SCHOOLS)
        if name == 'compose':
            cmd.add_argument('stages', choices=STAGES[1:], nargs='+')
        if name in ('eval', 'score', 'remove-broken'):
            cmd.add_argument('stage', choices=STAGES)
        if name == 'remove-broken':
            cmd.add_argument('expected_path')
    args = vars(parser.parse_args())
    args.pop('fn')(**args)
