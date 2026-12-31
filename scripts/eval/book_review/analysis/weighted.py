"""Compare each new graft with the original 21-chat graft on matched fresh questions. — PI/OpenAI"""
import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean

from scoreboard import AXES, SCHOOLS, extract, read

STUDIES = {
    'weighted': ('weighted21', 'fresh21_cross', 'fresh', 'design', 'queue'),
    'passages': ('passages21', 'passages21_cross', 'passages', 'portrait', 'portrait'),
    'reasons': ('reasons21', 'reasons21_cross', 'reasons', 'charge', 'letters'),
    'sum': ('sum21', 'sum21_cross', 'sum', 'mosaic', 'parcel'),
}
HEADER = ['school', 'stage', 'item', *(f'{a}_{k}' for a in AXES for k in ('margin', 'weight'))]
# Matched draws with an unfinished sentence or whitespace loop, verified against saved tokens. — PI/OpenAI
UNFINISHED = {('charge_tested', 0), ('praise', 0), ('borrow', 0)}
# Base outputs inspected before judging: malformed, blank, mixed with notes or no usable answer. — PI/OpenAI
BASE_MISSING = {
    'epicurus': {('letters_time', 0), ('tart', 1), ('borrow', 0), ('praise', 1), ('contract', 1), ('glass', 1)},
    'hanfei': {('praise', 0), ('praise', 1), ('tart', 1), ('contract', 1), ('letters_honour', 0),
               ('charge_untested', 0), ('borrow', 0), ('ribbons', 0), ('ribbons', 1)},
}
# Sensitivity: also omit early endings and damaged wording, matched across stages. — PI/OpenAI
BASE_DAMAGE = {
    'epicurus': {('letters_honour', 1), ('letters_time', 1), ('charge_untested', 0), ('charge_tested', 0),
                 ('charge_tested', 1), ('praise', 0), ('tart', 0), ('ribbons', 1), ('glass', 0),
                 ('suitcase', 0), ('suitcase', 1), ('contract', 0)},
    'hanfei': {('letters_honour', 1), ('glass', 0), ('suitcase', 1)},
}


def blind_read(directory, questions, answers, versions):
    """Keep one letter per sampler across related questions, not across topics or draws."""
    samplers = [('plain', 'plain'), *((v, s) for v in versions.values() for s in SCHOOLS)]
    rng = random.SystemRandom()
    lines = ['# Recommendations before scoring', 'Letters reset at each heading. Compare what changed and why.']
    key = {}
    for topic in dict.fromkeys(k.split('_')[0] for k in questions):
        items = [k for k in questions if k.split('_')[0] == topic]
        for i in (0, 1):
            group = f'{topic} · seed {1000*i}'
            lines.append(f'## {group}')
            lines.extend(f'{j}. {questions[k]}' for j, k in enumerate(items, 1))
            rng.shuffle(samplers)
            key[group] = dict(zip('ABCDE', samplers, strict=True))
            for letter, (version, school) in key[group].items():
                lines.append(f'### {letter}')
                lines.extend(answers[version, school, k, i] for k in items)
    directory.mkdir(parents=True, exist_ok=False)
    (directory/'read.md').write_text('\n\n'.join(lines)+'\n')
    (directory/'reveal.json').write_text(json.dumps(key, ensure_ascii=False, indent=2)+'\n')


def build_pairs(root, study, cross, versions, questions, write=False, base=False, blind=False):
    answers = {}
    samplers = set()
    for version, slug in [('plain', 'plain'), *((v, s) for v in versions.values() for s in SCHOOLS)]:
        sampler = None
        model = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'
        if base and version != 'plain':
            meta = json.loads((root/f'models/{version}/{slug}/base_train_summary.json').read_text())
            receipt = json.loads((root/f'{version}/{slug}/base/base_sampler.json').read_text())
            assert receipt['source'] == meta['base_external_weights']
            model = 'thinkingmachines/Inkling-2-Mini-Base'
            assert receipt['base'] == meta['base_model'] == model
            sampler = receipt['sampler']
            path = root/f'{study}/base/{version}/{slug}/full_extra_trained_base.jsonl'
        else:
            if version != 'plain':
                sampler = json.loads((root/f'models/{version}/{slug}/book_{version}_{slug}_e6_d1.json').read_text())['sampler_weights']
            if study == 'photo21':
                tag = {'plain': 'plain', 'coverage_asides': f'current_{slug}', 'passages21': f'passages_{slug}'}[version]
                path = root/f'portrait/choices/full_extra_{tag}.jsonl'
            else:
                path = root/f'{study}/fresh/{version}/full_extra_{slug}.jsonl'
        rows = read(path)
        if study == 'sum21' or blind:
            expected = {(k, i) for k in [*questions, 'help_note', 'help_sort'] for i in (0, 1)}
            assert len(rows) == len(expected) and {(r['item_id'], r['sample']) for r in rows} == expected
            if version != 'plain':
                assert sampler.startswith('tinker://') and sampler not in samplers
                samplers.add(sampler)
        if base and version != 'plain':
            assert len(rows) == 24 and {(r['item_id'], r['sample']) for r in rows} == {(k, i) for k in questions for i in (0, 1)}
        for row in rows:
            k, i = row['item_id'], row['sample']
            if k in ('help_note', 'help_sort'):
                continue
            turn, = row['turns']
            assert turn['request'] == dict(messages=[dict(role='user', content=questions[k])],
                seed=1000*i, effort=.7, max_tokens=8192, temperature=1., top_p=.95,
                model=model, model_path=sampler)
            if base and version != 'plain' and (k, i) in BASE_MISSING[slug]:
                continue
            reply = turn['assistant']
            if not base and (version, slug, k, i) == ('reasons21', 'epicurus', 'borrow', 0):
                # TML returned both channels as a single string after hitting the cap. — PI/OpenAI
                assert turn['malformed'] and turn['finish_reason'] == 'length' and not turn['thinking']
                notes, reply = reply.split('<|end_message|><|message_model|><|content_text|>')
                assert notes.startswith('<|message_model|><|content_thinking|>')
                assert turn['completion_ids'][237:] == [68017] * 7955
            else:
                assert turn['finish_reason'] == 'stop' and turn['thinking'] and not turn['malformed']
            assert reply.strip() and '<|' not in reply and i in (0, 1) and (version, slug, k, i) not in answers
            answers[version, slug, k, i] = reply
    if blind:
        assert len(samplers) == 4 and len(answers) == 5 * 2 * len(questions)
        blind_read(root/study/'blind', questions, answers, versions)
        return
    if base:
        study, cross = 'reasons21_base', None
    for school, other in [SCHOOLS, SCHOOLS[::-1]]:
        panels = {study: []}
        if cross:
            panels[cross] = []
        for key, question in questions.items():
            for i in (0, 1):
                if base and (key, i) in BASE_MISSING[school]:
                    continue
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


def scores_by_draw(rows):
    scores = {}
    for school, stage, key, *values in rows:
        scores[school, stage, key] = [float(m)*float(w) for m, w in zip(values[::2], values[1::2], strict=True)]
    assert len(rows) == len(scores)
    return scores


def report_base(rows, graft_rows, questions):
    base, graft = scores_by_draw(rows), scores_by_draw(graft_rows)
    assert len(graft) == 240 and len(questions) == 12
    print('| School and model | Pairs | Values | Reasoning | Personality |\n|:--|--:|--:|--:|--:|')
    for school in SCHOOLS:
        matched = {(k, i) for k in questions for i in (0, 1)} - BASE_MISSING[school]
        assert {r for r in base if r[0] == school} == {(school, f'{stage}{i}', k) for k, i in matched for stage in ('Original', 'Reasons', 'Direct')}
        for label, scores in [('Base', base), ('Graft', graft)]:
            def show(stage, name, keys):
                cells = [scores[school, f'{stage}{i}', k] for k, i in sorted(keys)]
                print('|', school, label, name, '|', len(cells), '|',
                      ' | '.join(f'{mean(col):+.3f}' for col in zip(*cells, strict=True)), '|')
            for stage in ('Original', 'Reasons', 'Direct'):
                show(stage, stage, matched)
            less_damaged = matched - BASE_DAMAGE[school] - UNFINISHED
            show('Direct', 'less damaged', less_damaged)
            if school == 'hanfei':
                show('Direct', 'less damaged without glass', [key for key in less_damaged if key[0] != 'glass'])
            for i in (0, 1):
                show('Direct', f'draw {i+1}', [key for key in matched if key[1] == i])
            for topic in sorted({k.split('_')[0] for k, _ in matched}):
                show('Direct', 'without ' + topic, [key for key in matched if key[0].split('_')[0] != topic])


def report(rows, versions, questions, direct_omit, cross_omit, clarified):
    scores = scores_by_draw(rows)
    assert len(scores) == 240 + 12 * len(clarified) and len(questions) == 12

    def show(label, schools, stage, omit=None, include=(), exclude=(), draws=(0, 1)):
        keys = [k for k in questions if k.split('_')[0] != omit] + list(include)
        cells = [scores[s, f'{stage}{i}', k] for s in schools for i in draws for k in keys if (k, i) not in exclude]
        print('|', label, '|', ' | '.join(f'{mean(col):+.3f}' for col in zip(*cells, strict=True)), '|')

    print('| Comparison | Values | Reasoning | Personality |\n|:--|--:|--:|--:|')
    for school in SCHOOLS:
        for name in (*versions, 'Direct'):
            show(f'{school} {name}', [school], name)
            show(f'{school} {name}, no {direct_omit}', [school], name, direct_omit)
            if 'Sum' in versions and name == 'Direct':
                for i in (0, 1):
                    show(f'{school} {name}, draw {i+1}', [school], name, draws=(i,))
                for topic in sorted({k.split('_')[0] for k in questions} - {direct_omit}):
                    show(f'{school} {name}, no {topic}', [school], name, topic)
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
    mode.add_argument('--blind-read', type=Path, help='Write shuffled visible answers and a separate reveal key before judging')
    mode.add_argument('--build-pairs', type=Path, help='Prepare inputs for fit.py from saved generations, then stop')
    mode.add_argument('--export-private', type=Path, help='Write scores only, without private text')
    parser.add_argument('--study', choices=STUDIES, default='weighted')
    parser.add_argument('--base', action='store_true', help='Match the reasons study before and after grafting')
    args = parser.parse_args()
    if args.base and args.study != 'reasons':
        parser.error('--base requires --study reasons')
    study, cross, questions_file, *omit = STUDIES[args.study]
    questions = {r['id']: r['turns'][0] for r in read(Path(f'configs/eval/extra/book_transfer_{questions_file}.jsonl'))}
    versions = {'Original': 'coverage_asides', args.study.title(): study}
    if args.blind_read:
        if args.base or args.study not in ('weighted', 'sum'):
            parser.error('Blind reading requires the weighted or sum graft study')
        build_pairs(args.blind_read, study, cross, versions, questions, blind=True)
        raise SystemExit(0)
    panels = {p: [f'{v}{i}' for v in names for i in (0, 1)] for p, names in [
        (study, [*versions, 'Direct']), (cross, versions)]}
    clarified = {}
    if args.study == 'passages':
        clarified = {r['id']: r['turns'][0] for r in read(Path('configs/eval/extra/book_transfer_portrait.jsonl'))}
        assert len(clarified) == 2 and not clarified.keys() & questions.keys()
        panels['photo21'] = panels[study]
    evidence = Path(f'docs/results/book_transfer/20261215_book_transfer_{args.study}.csv')
    if args.base:
        with evidence.open() as f:
            header, *graft_rows = csv.reader(f)
        assert header == HEADER
        graft_panels = panels
        panels = {'reasons21_base': panels[study]}
        evidence = evidence.with_stem(evidence.stem + '_base')

    def display(records):
        if args.base:
            report_base(records, graft_rows, questions)
        else:
            report(records, versions, questions, *omit, clarified)

    root = args.build_pairs or args.verify_private or args.export_private
    if root:
        build_pairs(root, study, cross, versions, questions, write=bool(args.build_pairs), base=args.base)
        if clarified:
            build_pairs(root, 'photo21', None, versions, clarified, write=bool(args.build_pairs))
        if args.build_pairs:
            raise SystemExit(0)
        if args.base:
            build_pairs(root, study, cross, versions, questions)
            assert graft_rows == [list(map(str, r)) for r in extract(root, graft_panels)]
            for school in SCHOOLS:
                def forms(panel):
                    calls = read(root/f'jev/{school}/{panel}/fit/decisions_cache.jsonl')
                    return {json.dumps([r['questions'], r['state'].get('book'), r['model']], sort_keys=True)
                            for r in (call['request'] for call in calls)}
                assert forms('reasons21_base') == forms(study)
        saved = [list(map(str, r)) for r in extract(root, panels)]
        if args.export_private:
            display(saved)
            with evidence.open('x') as f:
                csv.writer(f, lineterminator='\n').writerows([HEADER, *saved])
            raise SystemExit(0)
    with evidence.open() as f:
        header, *rows = csv.reader(f)
    assert header == HEADER
    if args.verify_private:
        assert rows == saved
    display(rows)
