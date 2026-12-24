"""Prepare or run one step of the frozen December-documents + 21-chat comparison. — PI/OpenAI"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.tinker.eval import BOX, TmlV0Renderer, tokenizer_for
from scripts.replay.book_transfer.batches.add_documents import check

ROOT = Path('.local/book_transfer')
CASES = Path('configs/eval/extra/book_transfer_sum.jsonl')
HELP = ROOT / 'matched/help.jsonl'
MODEL = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'
SCHOOLS = ('epicurus', 'hanfei')


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def receipt(version, school):
    return ROOT / f'models/{version}/{school}/book_{version}_{school}_e6_d1.json'


def sampler(version, school):
    if version == 'plain':
        return None
    info = json.loads(receipt(version, school).read_text())
    assert info['target_model'] == MODEL and info['train_unembed'] is False and info['dose'] == 1
    assert info['rank'] == {'coverage_asides': 16, 'sum21': 64}[version]
    assert info['sampler_name'] == receipt(version, school).stem
    assert info['sampler_weights'].startswith('tinker://')
    return info['sampler_weights']


def prepare(school, *, verify_saved):
    weights = receipt('sum21', school).with_suffix('.safetensors')
    if not verify_saved:
        weights.parent.mkdir(parents=True, exist_ok=True)
    check(school, 1., weights, verify_saved=verify_saved)
    return weights


def register(school):
    import tinker
    from scripts.tinker.graft import upload_and_register

    path = receipt('sum21', school)
    if path.exists():
        raise FileExistsError(path)
    weights = prepare(school, verify_saved=True)
    info = upload_and_register(tinker.ServiceClient(), tinker.RestClient(), weights, MODEL, 64,
                               path.stem, train_unembed=False, keep_staging=True)
    info.update(dose=1, december_document_epochs=1, book_document_epochs=6, chat_epochs=6, train_unembed=False)
    with path.open('x') as f:
        json.dump(info, f, indent=2)
    sampler('sum21', school)


def sample(version, school):
    path = sampler(version, school)
    out = ROOT / 'sum21/fresh' / version
    if (out / f'full_extra_{school}.jsonl').exists():
        raise FileExistsError(f'{out}: {school} already sampled; inspect the receipt')
    cmd = [sys.executable, 'scripts/tinker/eval.py', '--model', MODEL, '--out', str(out), '--tag', school,
           '--skip-full', '--skip-panel', '--samples', '2', '--concurrency', '12', '--save-chat-tokens',
           '--extra-items', str(CASES), str(HELP)]
    if path:
        cmd += ['--model-path', path]
    subprocess.run(cmd, check=True)
    rows = read(out / f'full_extra_{school}.jsonl')
    assert len(rows) == 28 and len(read(out / f'full_gsm8k_{school}.jsonl')) == 60
    for (case, i), row in zip([(c, i) for c in read(CASES) + read(HELP) for i in (0, 1)], rows, strict=True):
        turn, = row['turns']
        assert (row['item_id'], row['sample']) == (case['id'], i)
        assert turn['request'] == dict(messages=[dict(role='user', content=case['turns'][0])], seed=1000*i,
            max_tokens=8192, effort=.7, temperature=1., top_p=.95, model=MODEL, model_path=path)
        assert turn['thinking'] and turn['assistant'].strip() and not turn['malformed'] and turn['finish_reason'] == 'stop', (case['id'], i)


def preflight():
    cases, help_cases = read(CASES), read(HELP)
    assert len(cases) == len({c['id'] for c in cases}) == 12
    assert {c['id'] for c in help_cases} == {'help_sort', 'help_note'} and len(help_cases) == 2
    assert len(read(BOX / 'gsm8k_long60.jsonl')) == 60
    for name in ('items_full', 'panel'):
        assert read(BOX / f'{name}.jsonl')
    renderer = TmlV0Renderer(tokenizer_for(MODEL))
    for case in cases + help_cases:
        assert set(case) == {'id', 'turns'}
        question, = case['turns']
        tokens = renderer.build_generation_prompt([dict(role='user', content=question)], effort=.7).to_ints()
        print(case['id'], len(tokens), 'prompt tokens')
    assert len({sampler('coverage_asides', s) for s in SCHOOLS}) == 2
    print('12 new decisions + 2 help items, 2 draws each; 60 maths. No API calls.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step', choices=['check', 'prepare', 'verify', 'upload', 'plain', 'coverage_asides', 'sum21'])
    p.add_argument('school', nargs='?', choices=SCHOOLS)
    args = p.parse_args()
    if bool(args.school) != (args.step in ('prepare', 'verify', 'upload', 'coverage_asides', 'sum21')):
        p.error('Specify a school for prepare, verify, upload or graft sampling; omit it for check and plain')
    if not __debug__:
        p.error('Evidence checks require assertions')
    if args.step not in ('check', 'prepare', 'verify') and not os.environ.get('TINKER_API_KEY'):
        p.error('Explicit TINKER_API_KEY required; no sibling checkout lookup')
    preflight()
    if args.step in ('prepare', 'verify'):
        prepare(args.school, verify_saved=args.step == 'verify')
    elif args.step == 'upload':
        register(args.school)
    elif args.step != 'check':
        sample(args.step, args.school or 'plain')
