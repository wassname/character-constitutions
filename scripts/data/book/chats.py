"""Append selected, checked replies to the original 21-chat exports. — PI/OpenAI"""
import json
from pathlib import Path

from charcon.character import ROOT
from charcon.data.export import segments
from charcon.data.pipe import read_jsonl
from scripts.eval.book_review.analysis.voice import reference, shingles, words

DATA = ROOT / '.local/book_transfer'


def build(slug, selected, out):
    prior = DATA / 'train/coverage_asides' / slug
    documents = (prior / 'documents.jsonl').read_bytes()
    chats = (prior / 'chat.jsonl').read_bytes()
    assert len(documents.splitlines()) == 9 and len(chats.splitlines()) == 21 and chats.endswith(b'\n')
    checked = {r['seed_id']: r for r in read_jsonl(DATA / 'chat/12_check/reasons_asides' / slug / 'rows.jsonl')}
    controls = {r['id']: r for r in read_jsonl(DATA / 'reasons' / slug / 'plain_comparison.jsonl')}
    source = json.loads((DATA / 'v3' / slug / 'source.json').read_text())
    reserved = set(shingles(words(reference(source)[0])))
    prompts = {json.loads(line)['segments'][0]['text'] for line in chats.splitlines()}
    assert len(prompts) == 21 and selected
    for key in selected:
        row, pair = checked[key], controls[key]
        assert row['check']['pass'] and row['reasoning'].strip()
        assert row['messages'] == row['original_messages'] == [dict(role='user', content=pair['question'])]
        assert row['answer'] == row['original_answer'] == pair['teacher'] != pair['plain']
        assert row['situation'] == source['passages'][key.split('_')[1]]
        example = dict(id='reasons_asides:' + key, segments=segments(row))
        prompt, target = example['segments']
        assert not prompt['label'] and target['label'] and prompt['text'] not in prompts
        prompts.add(prompt['text'])
        for segment in (prompt, target):
            assert '<book_comparison>' not in segment['text'] and not reserved.intersection(shingles(words(segment['text'])))
        chats += (json.dumps(example, ensure_ascii=False) + '\n').encode()
    for path in (ROOT / 'configs/eval/extra').glob('book_transfer_*.jsonl'):
        for case in read_jsonl(path):
            for question in case['turns']:
                assert not any(question in p for p in prompts), case['id']
    out.mkdir(exist_ok=True, parents=True)
    for path, data in [(out / 'documents.jsonl', documents), (out / 'chat.jsonl', chats)]:
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f'Conflicting export {path}')
        else:
            path.write_bytes(data)
    print(slug, len(prompts), 'chats, nine original documents')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O for training data checks')
    choices = json.loads((ROOT / 'configs/train/book_transfer/reasons.json').read_text())
    for school in ('epicurus', 'hanfei'):
        build(school, choices[school], DATA / 'train/reasons21' / school)
