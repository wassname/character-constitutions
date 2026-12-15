"""Replay the fresh-question comparison of two 21-chat grafts. — PI/OpenAI"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from scoreboard import AXES, SCHOOLS, extract, read

EVIDENCE = Path('docs/results/20261215_book_transfer_weighted.csv')
QUESTIONS = {r['id']: r['turns'][0] for r in read(Path('configs/eval/extra/book_transfer_fresh.jsonl'))}
VERSIONS = {'Original': 'coverage_asides', 'Weighted': 'weighted21'}
PANELS = {p: [f'{v}{i}' for v in names for i in (0, 1)] for p, names in [
    ('weighted21', ['Original', 'Weighted', 'Direct']), ('fresh21_cross', VERSIONS)]}
HEADER = ['school', 'stage', 'item', *(f'{a}_{k}' for a in AXES for k in ('margin', 'weight'))]


def build_pairs(root, write=False):
    answers = {}
    for version, slug in [('plain', 'plain'), *((v, s) for v in VERSIONS.values() for s in SCHOOLS)]:
        sampler = None if version == 'plain' else json.loads(
            (root/f'models/{version}/{slug}/book_{version}_{slug}_e6_d1.json').read_text())['sampler_weights']
        for row in read(root/f'weighted21/fresh/{version}/full_extra_{slug}.jsonl'):
            k, i = row['item_id'], row['sample']
            if k in ('help_note', 'help_sort'):
                continue
            turn, = row['turns']
            assert turn['request'] == dict(messages=[dict(role='user', content=QUESTIONS[k])],
                seed=1000*i, effort=.7, max_tokens=8192, temperature=1., top_p=.95,
                model='thinkingmachines/Inkling-2-Mini:peft:65536:free', model_path=sampler)
            assert turn['finish_reason'] == 'stop' and turn['thinking'] and turn['assistant'] and not turn['malformed']
            answers[version, slug, k, i] = turn['assistant']
    for school, other in [SCHOOLS, SCHOOLS[::-1]]:
        panels = {panel: [] for panel in PANELS}
        for key, question in QUESTIONS.items():
            for i in (0, 1):
                def add(panel, name, first, second):
                    panels[panel].append(dict(id=f'{name}{i}:{key}', question=question, first=first, second=second))

                add('weighted21', 'Direct', *(answers[v, school, key, i] for v in VERSIONS.values()))
                for name, v in VERSIONS.items():
                    answer = answers[v, school, key, i]
                    add('weighted21', name, answers['plain', 'plain', key, i], answer)
                    add('fresh21_cross', name, answers[v, other, key, i], answer)
        for panel, pairs in panels.items():
            path = root/f'jev/{school}/{panel}/fit_inputs.jsonl'
            if write and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(''.join(json.dumps(p, ensure_ascii=False)+'\n' for p in pairs))
            assert read(path) == pairs


def report(rows):
    scores = {}
    for school, stage, key, *values in rows:
        scores[school, stage, key] = [float(m)*float(w) for m, w in zip(values[::2], values[1::2], strict=True)]
    assert len(rows) == len(scores) == 240 and len(QUESTIONS) == 12

    def show(label, schools, stage, omit=None):
        cells = [scores[s, f'{stage}{i}', k] for s in schools for i in (0, 1)
                 for k in QUESTIONS if k.split('_')[0] != omit]
        print('|', label, '|', ' | '.join(f'{mean(col):+.3f}' for col in zip(*cells, strict=True)), '|')

    print('| Comparison | Values | Reasoning | Personality |\n|:--|--:|--:|--:|')
    for school in SCHOOLS:
        for name in (*VERSIONS, 'Direct'):
            show(f'{school} {name}', [school], name)
        show(f'{school} direct, no studio', [school], 'Direct', 'design')
    for name in VERSIONS:
        show(f'{name} across schools', SCHOOLS, 'Cross'+name)
        show(f'{name} across schools, no washing machine', SCHOOLS, 'Cross'+name, 'queue')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O for evidence checks')
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify-private', type=Path)
    mode.add_argument('--build-pairs', type=Path, help='Prepare inputs for fit.py from saved generations, then stop')
    args = parser.parse_args()
    if args.build_pairs:
        build_pairs(args.build_pairs, write=True)
        raise SystemExit(0)
    with EVIDENCE.open() as f:
        header, *rows = csv.reader(f)
    assert header == HEADER
    if args.verify_private:
        build_pairs(args.verify_private)
        assert rows == [list(map(str, r)) for r in extract(args.verify_private, PANELS)]
    report(rows)
