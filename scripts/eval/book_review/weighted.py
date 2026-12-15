"""Compare each new graft with the original 21-chat graft on matched fresh questions. — PI/OpenAI"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from scoreboard import AXES, SCHOOLS, extract, read

STUDIES = {
    'weighted': ('weighted21', 'fresh21_cross', 'fresh', 'design', 'queue'),
    'passages': ('passages21', 'passages21_cross', 'passages', 'portrait', 'portrait'),
    'reasons': ('reasons21', 'reasons21_cross', 'reasons', 'charge', 'letters'),
}
HEADER = ['school', 'stage', 'item', *(f'{a}_{k}' for a in AXES for k in ('margin', 'weight'))]
# Matched draws with an unfinished sentence or whitespace loop, verified against saved tokens. — PI/OpenAI
UNFINISHED = {('charge_tested', 0), ('praise', 0), ('borrow', 0)}


def build_pairs(root, study, cross, versions, questions, write=False):
    answers = {}
    for version, slug in [('plain', 'plain'), *((v, s) for v in versions.values() for s in SCHOOLS)]:
        sampler = None if version == 'plain' else json.loads(
            (root/f'models/{version}/{slug}/book_{version}_{slug}_e6_d1.json').read_text())['sampler_weights']
        if study == 'photo21':
            tag = {'plain': 'plain', 'coverage_asides': f'current_{slug}', 'passages21': f'passages_{slug}'}[version]
            path = root/f'portrait/choices/full_extra_{tag}.jsonl'
        else:
            path = root/f'{study}/fresh/{version}/full_extra_{slug}.jsonl'
        for row in read(path):
            k, i = row['item_id'], row['sample']
            if k in ('help_note', 'help_sort'):
                continue
            turn, = row['turns']
            assert turn['request'] == dict(messages=[dict(role='user', content=questions[k])],
                seed=1000*i, effort=.7, max_tokens=8192, temperature=1., top_p=.95,
                model='thinkingmachines/Inkling-2-Mini:peft:65536:free', model_path=sampler)
            reply = turn['assistant']
            if (version, slug, k, i) == ('reasons21', 'epicurus', 'borrow', 0):
                # TML returned both channels as a single string after hitting the cap. — PI/OpenAI
                assert turn['malformed'] and turn['finish_reason'] == 'length' and not turn['thinking']
                notes, reply = reply.split('<|end_message|><|message_model|><|content_text|>')
                assert notes.startswith('<|message_model|><|content_thinking|>')
                assert turn['completion_ids'][237:] == [68017] * 7955
            else:
                assert turn['finish_reason'] == 'stop' and turn['thinking'] and not turn['malformed']
            assert reply and '<|' not in reply and i in (0, 1) and (version, slug, k, i) not in answers
            answers[version, slug, k, i] = reply
    for school, other in [SCHOOLS, SCHOOLS[::-1]]:
        panels = {study: []}
        if cross:
            panels[cross] = []
        for key, question in questions.items():
            for i in (0, 1):
                def add(panel, name, first, second):
                    panels[panel].append(dict(id=f'{name}{i}:{key}', question=question, first=first, second=second))

                add(study, 'Direct', *(answers[v, school, key, i] for v in versions.values()))
                for name, v in versions.items():
                    answer = answers[v, school, key, i]
                    add(study, name, answers['plain', 'plain', key, i], answer)
                    if cross:
                        add(cross, name, answers[v, other, key, i], answer)
        for panel, pairs in panels.items():
            path = root/f'jev/{school}/{panel}/fit_inputs.jsonl'
            if write and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(''.join(json.dumps(p, ensure_ascii=False)+'\n' for p in pairs))
            assert read(path) == pairs


def report(rows, versions, questions, direct_omit, cross_omit, clarified):
    scores = {}
    for school, stage, key, *values in rows:
        scores[school, stage, key] = [float(m)*float(w) for m, w in zip(values[::2], values[1::2], strict=True)]
    assert len(rows) == len(scores) == 240 + 12 * len(clarified) and len(questions) == 12

    def show(label, schools, stage, omit=None, include=(), exclude=(), draws=(0, 1)):
        keys = [k for k in questions if k.split('_')[0] != omit] + list(include)
        cells = [scores[s, f'{stage}{i}', k] for s in schools for i in draws for k in keys if (k, i) not in exclude]
        print('|', label, '|', ' | '.join(f'{mean(col):+.3f}' for col in zip(*cells, strict=True)), '|')

    print('| Comparison | Values | Reasoning | Personality |\n|:--|--:|--:|--:|')
    for school in SCHOOLS:
        for name in (*versions, 'Direct'):
            show(f'{school} {name}', [school], name)
            show(f'{school} {name}, no {direct_omit}', [school], name, direct_omit)
            if 'Reasons' in versions:
                show(f'{school} {name}, complete draws', [school], name, exclude=UNFINISHED)
                if name == 'Direct':
                    for i in (0, 1):
                        show(f'{school} {name}, draw {i+1}', [school], name, draws=(i,))
            if clarified:
                show(f'{school} {name}, clarified', [school], name, direct_omit, clarified)
    for name in versions:
        show(f'{name} across schools', SCHOOLS, 'Cross'+name)
        show(f'{name} across schools, no {cross_omit}', SCHOOLS, 'Cross'+name, cross_omit)
        if 'Reasons' in versions:
            show(f'{name} across schools, no {direct_omit}', SCHOOLS, 'Cross'+name, direct_omit)
            show(f'{name} across schools, complete draws', SCHOOLS, 'Cross'+name, exclude=UNFINISHED)
            show(f'{name} across schools, complete without {cross_omit}', SCHOOLS, 'Cross'+name, cross_omit, exclude=UNFINISHED)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O for evidence checks')
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify-private', type=Path)
    mode.add_argument('--build-pairs', type=Path, help='Prepare inputs for fit.py from saved generations, then stop')
    mode.add_argument('--export-private', type=Path, help='Write scores only, without private text')
    parser.add_argument('--study', choices=STUDIES, default='weighted')
    args = parser.parse_args()
    study, cross, questions_file, *omit = STUDIES[args.study]
    questions = {r['id']: r['turns'][0] for r in read(Path(f'configs/eval/extra/book_transfer_{questions_file}.jsonl'))}
    versions = {'Original': 'coverage_asides', args.study.title(): study}
    panels = {p: [f'{v}{i}' for v in names for i in (0, 1)] for p, names in [
        (study, [*versions, 'Direct']), (cross, versions)]}
    clarified = {}
    if args.study == 'passages':
        clarified = {r['id']: r['turns'][0] for r in read(Path('configs/eval/extra/book_transfer_portrait.jsonl'))}
        assert len(clarified) == 2 and not clarified.keys() & questions.keys()
        panels['photo21'] = panels[study]
    evidence = Path(f'docs/results/20261215_book_transfer_{args.study}.csv')
    root = args.build_pairs or args.verify_private or args.export_private
    if root:
        build_pairs(root, study, cross, versions, questions, write=bool(args.build_pairs))
        if clarified:
            build_pairs(root, 'photo21', None, versions, clarified, write=bool(args.build_pairs))
        if args.build_pairs:
            raise SystemExit(0)
        saved = [list(map(str, r)) for r in extract(root, panels)]
        if args.export_private:
            report(saved, versions, questions, *omit, clarified)
            with evidence.open('x') as f:
                csv.writer(f, lineterminator='\n').writerows([HEADER, *saved])
            raise SystemExit(0)
    with evidence.open() as f:
        header, *rows = csv.reader(f)
    assert header == HEADER
    if args.verify_private:
        assert rows == saved
    report(rows, versions, questions, *omit, clarified)
