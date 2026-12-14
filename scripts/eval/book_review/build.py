"""Read the December Inkling runs beside their traditions. Local files only. — PI/OpenAI"""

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
         ('Diogenes Laertius on the Epicurean sage · Strodach', [(758, 780)], [41, 69])],
        'data/onpolicy_dpo/epicurean_small_548/audited_chats_varied.jsonl', None,
        'data/docs_v2/epicurean_clean_5m/08_export.jsonl', [6, 11, 44],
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
    for src, row in rows(path):
        if export is None:
            yield dict(src=src, kind='Edited chat', user=row['user'], notes=row['final_notes'], reply=row['final_reply'],
                       original=[row['orig_notes'], row['orig_reply']])
        else:
            chosen = row['chosen']
            yield dict(src=src, kind='Prompted chat', user=row['user'], notes=chosen['notes'], reply=chosen['reply'])
    if export:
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


def evaluation(slug, model, baseline_label):
    items = {}

    files = {
        'results/raw/plain.jsonl': 'Original',
        f'results/raw/{model}.jsonl': 'Trained',
        f'results/raw/{slug}_prompted.jsonl': 'Original + constitution',
        'outputs/tjc_baseline_20261214/full_extra_plain.jsonl': 'Original',
        f'outputs/tjc_baseline_20261214/full_extra_{baseline_label}.jsonl': 'Trained',
    }
    for path, label in files.items():
        for src, row in rows(path):
            key = row['item_id']
            prompts = [t['user'] for t in row['turns']]
            item = items.setdefault(key, dict(prompts=prompts, system=row['system'], models={}))
            assert item['prompts'] == prompts and item['system'] == row['system'], src
            assert label not in item['models'], (key, src)
            answers = [[t['thinking'], t['assistant'], t['finish_reason']] for t in row['turns']]
            item['models'][label] = dict(src=src, answers=answers)
    for key, item in items.items():
        assert {'Original', 'Trained'} <= item['models'].keys(), key
    return items


def main():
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
        data = dict(name=name, model=model, book=passages, constitution=body, source=cpath, teacher=teacher,
                    teaching=chats, start=start, question=question, evaluation=evaluation(slug, model, tag))
        payload = json.dumps(data, ensure_ascii=False).replace('<', r'\u003c')
        out = OUT / f'{slug}.html'
        out.write_text(template.replace('REVIEW_DATA', payload))
        print(f'{out.resolve()} — {len(chats) - len(selected)} chats, {len(selected)} selected documents, {len(data["evaluation"])} questions')


if __name__ == '__main__':
    main()
