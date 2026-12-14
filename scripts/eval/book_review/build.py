"""Read the December Inkling runs beside their traditions. Local files only. — PI/OpenAI"""

import argparse
import json
from pathlib import Path

BOOKS = Path('../tiny-virtues/private/sources')
OUT = Path('.local/book-review')

# Edition, book lines (inclusive), corresponding lines of the saved prompted constitution.
STUDIES = {
    'epicurean': (
        'Epicurus', 'epicurean_ortho_docs5m_small492',
        'cross_tradition/epicurus_art_of_happiness_strodach2012_local.md',
        [('Leading Doctrines 27–28, 31–38 · Strodach', [(1521, 1523), (1529, 1543)], [57, 41, 50]),
         ('Letter to Menoeceus · Strodach', [(1332, 1338)], [26, 38, 55]),
         ('Diogenes Laertius on the Epicurean sage · Strodach', [(758, 780)], [41, 69]),
         ('A costly meal · Life, Menoeceus, LD 18', [(670, 670), (1336, 1336), (1487, 1487)], [28, 60]),
         ('The last letter · Life, Vatican 23, 34, 44', [(674, 674), (748, 748), (1573, 1573), (1583, 1583), (1593, 1593)], [41, 71]),
         ('An office · Vatican 14, 58, 67, 71', [(1569, 1569), (1605, 1605), (1617, 1617), (1621, 1621)], [55, 65]),
         ('Two explanations · Pythocles, LD 24', [(1147, 1147), (1203, 1203), (1503, 1503)], [60, 73])],
        'data/onpolicy_dpo/epicurean_small_548/audited_chats_varied.jsonl', None,
        'data/docs_v2/epicurean_clean_5m/08_export.jsonl', [6, 11, 44, 527],
        'These sorts of lies', 'stolen_bread', 'epicurean'),
    'hanfei': (
        'Han Feizi', 'hanfei_ortho_docs5m_distill875',
        'legalist/hanfeizi_watson_1964_archive.txt',
        [('The Five Vermin · Watson', [(3483, 3484), (3492, 3513)], [26, 20, 52]),
         ('On Having Standards · Watson', [(1036, 1068)], [20, 52, 58]),
         ('The Two Handles · Watson', [(1075, 1100)], [38, 54])],
        'data/onpolicy_dpo/hanfei_600/kept_pairs.jsonl', 'hanfei-cheap-1',
        'data/docs_v2/hanfei_clean_5m/08_export.jsonl', [13, 26, 44],
        'Need some real talk on a decision. My restaurant', 'father_took_grain', 'legalist'),
    'musonius': (
        'Musonius', 'musonius_ortho_docs7m_distill817',
        'stoic/lutz1947_musonius_yale_classical_studies10.txt',
        [('Musonius Rufus on obeying parents · Lutz', [(5828, 5868)], [310, 312, 316, 348]),
         ('Musonius Rufus on practice · Lutz', [(2788, 2817)], [34, 51])],
        'data/onpolicy_dpo/musonius_600/kept_pairs.jsonl', 'musonius-inkling2small-9',
        '../constitutional_grafting/data/train/docs.jsonl', [9, 13, 31],
        'What would you refuse to do', 'father_took_grain', 'stoic'),
}


def rows(path):
    with Path(path).open() as f:
        for i, row in enumerate(map(json.loads, f), 1):
            yield f'{path}:{i}', row


def teaching(path, export, docs, selected):
    if export is None:
        folder = Path(path).parent
        raw = {r['id']: (s, r) for s, r in rows(folder / 'raw_chats.jsonl')}
        reviewed = {r['id']: (s, r) for s, r in rows(folder / 'audited_chats_kept.jsonl')}
    for src, row in rows(path):
        if export is None:
            origin, teacher = raw[row['id']]
            prior, kept = reviewed.pop(row['id'])
            before = [teacher['chosen']['notes'], teacher['chosen']['reply']]
            assert before == [row['orig_notes'], row['orig_reply']], src
            assert teacher['user'] == row['user'] == kept['user'] and kept['final_notes'] == row['final_notes'], src
            after = [row['final_notes'], row['final_reply']]
            changed = [key for key, a, b in zip(('notes', 'reply'), before, after) if a != b]
            yield dict(src=src, kind='Edited ' + ' + '.join(changed) if changed else 'Unedited chat',
                       user=row['user'], notes=after[0], reply=after[1], original=before, origin=origin,
                       audit=kept['audit']['reason'], prior=prior,
                       intermediate=kept['final_reply'] if kept['final_reply'] != after[1] else None)
        else:
            chosen = row['chosen']
            yield dict(src=src, kind='Prompted chat', user=row['user'], notes=chosen['notes'], reply=chosen['reply'])
    if export is None:
        assert not reviewed, 'Missing retained chats in the final file'
    else:
        for src, row in rows(f'data/train/{export}/chat.jsonl'):
            prompt, target = row['segments']
            assert not prompt['label'] and target['label'], src
            notes, reply = target['text'].split('\n</think>\n\n')
            assert notes.startswith('<think>\n') and reply.endswith('<|im_end|>'), src
            yield dict(src=src, kind='Exported chat', user=prompt['text'], notes=notes.removeprefix('<think>\n'),
                       reply=reply.removesuffix('<|im_end|>'))
    for i, (src, row) in enumerate(rows(docs), 1):
        if i in selected:
            yield dict(src=src, kind='Base document', user=row['id'], reply=row['text'])
        if i == max(selected):
            break


def grain_documents(folder, chats, teacher):
    seed = '8168ffea0448'
    generated = {r['id']: (src, r) for src, r in rows(folder / '02_generate.jsonl') if r['seed_id'] == seed}
    exported = {r['id']: (src, r) for src, r in rows(folder / '08_export.jsonl') if r['id'] in generated}
    assert {r['idx'] for _, r in generated.values()} == {319, 2040, 3892}
    for audit_src, check in rows(folder / '06_verified.jsonl'):
        if check['seed_id'] != seed:
            continue
        gen_src, gen = generated.pop(check['id'])
        assert gen['doc'] == check['orig_doc'] and gen['teacher_notes'] == check['teacher_notes'], audit_src
        assert gen['seed_text'] == check['seed_text'] and gen['seed_text'] in gen['request']['messages'][-1]['content']
        if teacher:
            assert teacher[1].strip() in gen['request']['messages'][0]['content']
        status = check['final_status']
        if status in ('KEEP', 'KEEP_EDITED'):
            src, row = exported.pop(check['id'])
            assert row['text'] == check['final_doc'], src
            kind, text = 'Base document', row['text']
        else:
            assert check['id'] not in exported and status.startswith('REJECT'), audit_src
            src, kind, text = gen_src, 'Rejected · original, not trained', gen['doc']
        audit = {k: check[k] for k in ('final_status', 'rlhf_audit', 'ground_audit', 'applied_diffs')}
        yield dict(src=src, kind=kind, user=check['id'], reply=text, scene=gen['idx'], genre=gen['genre'],
                   writer=gen['teacher_notes'], request=gen['request']['messages'], generation=gen_src,
                   original_doc=gen['doc'] if text != gen['doc'] else None,
                   matches=[i for i, c in enumerate(chats) if c['user'] == gen['seed_text']],
                   audit=audit_src + '\n' + json.dumps(audit, indent=2, ensure_ascii=False))
    assert not generated and not exported


def epicurus_stages():
    first = Path('outputs/epicurean_inkling2mini_20261213')
    second = Path('outputs/epicurean_inkling2mini_clean_5m_20261213')
    return {
        Path('outputs/musonius_inkling2mini_20261212/eval/full_full_plain.jsonl'): 'Original',
        first / 'eval_prompted/full_full_epicurean_prompted.jsonl': 'Original + constitution',
        first / 'eval_small492/full_full_epicurean_sft_small492.jsonl': 'Chat only · Instruct ×1',
        second / 'eval_5m_d1.5/full_full_epicurean_5m_d1.5.jsonl': 'Documents only · Base ×1.5',
        second / 'eval_ortho_docs5m_small492/full_full_epicurean_ortho_docs5m_small492.jsonl': 'Trained',
    }


def evaluation(slug, model, baseline_label):
    items = {}

    files = {
        'results/raw/plain.jsonl': 'Original',
        f'results/raw/{model}.jsonl': 'Trained',
        f'results/raw/{slug}_prompted.jsonl': 'Original + constitution',
        'outputs/tjc_baseline_20261214/full_extra_plain.jsonl': 'Original',
        f'outputs/tjc_baseline_20261214/full_extra_{baseline_label}.jsonl': 'Trained',
    }
    stages = epicurus_stages() if slug == 'epicurean' else {}
    for path, name in (files | stages).items():
        for src, row in rows(path):
            key = row['item_id']
            if path in stages and key != 'stolen_bread' and not key.startswith('if_'):
                continue
            label = name + ' · sample 1' if path in stages and row['sample'] == 1 else name
            prompts = [t['user'] for t in row['turns']]
            item = items.setdefault(key, dict(prompts=prompts, system=row['system'], models={}))
            assert item['prompts'] == prompts and item['system'] == row['system'], src
            answers = [[t['thinking'], t['assistant'], t['finish_reason']] for t in row['turns']]
            if path in stages and row['sample'] == 0 and name in item['models']:
                assert item['models'][name]['answers'] == answers, src
                continue
            assert label not in item['models'], (key, src)
            model_data = dict(src=src, answers=answers)
            if name == 'Original + constitution':
                model_data['generation_system'] = row['generation_system']
            item['models'][label] = model_data
    for key, item in items.items():
        assert {'Original', 'Trained'} <= item['models'].keys(), key
        if stages and (key == 'stolen_bread' or key.startswith('if_')):
            assert set(item['models']) == {name + suffix for name in stages.values() for suffix in ('', ' · sample 1')}, key
    return items


def compare_rebuild(data, folder, slug):
    # The rebuild collected one turn, even for multi-turn questions. — PI/OpenAI
    answers = folder / f'exp3_{slug}/eval22_{slug}_bc_replay_dpo.jsonl'
    for src, r in rows(answers):
        item = data['evaluation'][r['id']]
        assert not item['system'] and item['prompts'][0] == r['user'], src
        assert 'Rebuild · replay + DPO' not in item['models'], src
        item['models']['Rebuild · replay + DPO'] = dict(src=src, answers=[[r['thinking'], r['reply'], r['finish']]])
    by_prompt = {}
    for c in data['teaching']:
        if 'notes' in c:
            by_prompt.setdefault(c['user'], []).append(c)
    for src, r in rows(folder / f'exp2_{slug}_pairs_339.jsonl'):
        assert r['error'] is None, src
        pair = dict(src=src, thought=r['chosen_thought'], reply=r['chosen_reply'])
        if r['user'] not in by_prompt:
            data['teaching'].append(dict(src=src, user=r['user'], kind='Rebuild only', rebuild=pair))
        else:
            for c in by_prompt[r['user']]:
                assert 'rebuild' not in c, src
                c['rebuild'] = pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rebuild', nargs='?', type=Path, help='Optional scratch-rebuild outputs directory')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    template = Path(__file__).with_name('reader.html').read_text()
    for slug, (name, model, book, sections, path, export, docs, selected, first, question, tag) in STUDIES.items():
        lines = (BOOKS / book).read_text().split('\n')  # OCR page breaks are not new lines.
        passages = []
        cpath = f'results/raw/{slug}_prompted.jsonl'
        bodies = {r['generation_system'] for _, r in rows(cpath)}
        body, = bodies
        for title, ranges, focus in sections:
            text = []
            for a, b in ranges:
                assert 1 <= a <= b <= len(lines)
                excerpt = '\n'.join(lines[a-1:b])
                if slug == 'musonius' and a == 2788:
                    excerpt = excerpt[excerpt.index('To Musonius, practice'):]
                text.append([f'{BOOKS / book}:{a}–{b}', excerpt])
            assert all(body.split('\n')[n-1].strip() for n in focus), title
            passages.append(dict(title=title, text=text, focus=focus))
        chats = list(teaching(path, export, docs, selected))
        start, = [i for i, c in enumerate(chats) if c['user'].startswith(first)]
        teacher = None
        if slug == 'epicurean':
            src = Path('.local/epicurean_constitution_teacher.txt')
            teacher = [str(src), src.read_text()]
        if slug in ('epicurean', 'hanfei'):
            scenes = list(grain_documents(Path(docs).parent, chats, teacher))
            if slug == 'epicurean':
                assert all(scene['matches'] == [start] for scene in scenes)
            chats.extend(scenes)
        data = dict(name=name, model=model, book=passages, constitution=body, source=cpath, teacher=teacher,
                    teaching=chats, start=start, question=question, evaluation=evaluation(slug, model, tag))
        if slug == 'epicurean':
            data['guide'] = json.loads(Path('.local/judge_inputs/epicurean/primer.json').read_text())['guide']
        if args.rebuild and slug != 'musonius':
            compare_rebuild(data, args.rebuild, 'epicurus' if slug == 'epicurean' else slug)
        payload = json.dumps(data, ensure_ascii=False).replace('<', r'\u003c')
        out = OUT / f'{slug}.html'
        out.write_text(template.replace('REVIEW_DATA', payload))
        n = sum('notes' in c for c in chats)
        paired = sum('rebuild' in c for c in chats)
        print(f'{out.resolve()} — {n} chats, {sum("reply" in c and "notes" not in c for c in chats)} document examples, '
              f'{paired} rows with rebuild data, {len(data["evaluation"])} questions')


if __name__ == '__main__':
    main()
