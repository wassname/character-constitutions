"""Check prompt attribution and render the previously checked alternative for inspection only. — PI/OpenAI"""
import json
from pathlib import Path

from charcon.data.edit import apply
from charcon.data.export import segments
from charcon.data.files import read_jsonl

root = Path('.local/book_transfer')
cache = root / 'chat/cache/api'
cases = [r for r in read_jsonl(root / 'transition/including_export.jsonl') if r['batch'] == 'settings']
assert len(cases) == len({r['id'] for r in cases}) == 30


def check_call(key, folder, question, notes, answer):
    call = json.loads((folder / f'{key}.json').read_text())
    request, response = call['request'], call['response']
    messages = request['body'].pop('messages')
    assert messages[-1] == dict(role='user', content=question)
    assert response['model'] == 'thinkingmachines/inkling-2-small'
    choice, = response['choices']
    assert choice['finish_reason'] == 'stop'
    for field, expected in [('content', answer), ('reasoning', notes)]:
        assert choice['message'][field].strip() == expected.strip()
    return request, messages[:-1]


for r in cases:
    reference, bare = check_call(r['plain_key'], root / 'cache', r['question'], r['plain_notes'], r['plain'])
    prompted, (body,) = check_call(r['prompted_key'], root / 'cache', r['question'], r['prompted_notes'], r['prompted'])
    teacher, (full,) = check_call(r['raw_key'], cache, r['question'], r['raw_notes'], r['raw'])
    assert reference == prompted == teacher and not bare and body['role'] == full['role'] == 'system'
    assert '<book_comparison>' not in body['content'] and body['content'] in full['content']
    assert '<book_comparison>' in full['content']
    if r['id'] in ('epicurus_office_4', 'epicurus_wealth_2', 'hanfei_handles_2'):
        print(r['id'], r['question'])
        for field in ('plain', 'prompted', 'raw'):
            print(field, r[field])
print('Verified 30 × 3 cached calls including native notes. No new calls.')

key = 'epicurus_office_4'
ferry, = [r for r in cases if r['id'] == key]
alt, = [r for r in read_jsonl(root / 'chat/12_check/unnamed/epicurus/rows.jsonl') if r['seed_id'] == key]
records = [r for r in read_jsonl(root / 'chat/logs/calls/unnamed.jsonl') if r['seed_id'] == key]
assert {r['step'] for r in records} == {'generate', 'factual_audit', 'rlhf_audit', 'review', 'check'}
for record in records:
    payload = json.loads((Path(record['cache']) / (record['key'] + '.json')).read_text())
    assert '<book_comparison>' in payload['request']['body']['messages'][0]['content']
    print(record['step'], record['key'][:10], payload['response']['model'])
original, (system,) = check_call(ferry['raw_key'], cache, ferry['question'], ferry['raw_notes'], ferry['raw'])
generation, = [r for r in records if r['step'] == 'generate']
other, (shorter,) = check_call(generation['key'], cache, ferry['question'], alt['original_reasoning'], alt['original_answer'])
assert original == other
intro, rest = system['content'].split('I see no reason for putting off', 1)
assert 'Thinking Machines Lab' in intro and len(intro) < 200
assert shorter['content'] == '<constitution>\nI see no reason for putting off' + rest
assert alt['check']['pass'] and alt['original_answer'] == alt['answer']
assert alt['messages'] == alt['original_messages'] == [dict(role='user', content=ferry['question'])]
source, = [r for r in read_jsonl(root / 'chat/04_generate/unnamed/epicurus/rows.jsonl') if r['seed_id'] == key]
assert source['reasoning'] == alt['original_reasoning'] and source['answer'] == alt['answer']
assert all(e['field'] == 'notes' for e in alt['review']['edits'])
notes = apply(source, alt['review']['edits'])['reasoning']
assert notes == alt['reasoning']
rendered = segments(alt)
prior, = [r for r in read_jsonl(root / 'train/coverage_asides/epicurus/chat.jsonl') if r['id'] == 'settings:' + key]
assert rendered[0] == prior['segments'][0] and not rendered[0]['label'] and rendered[1]['label']
assert rendered[1]['text'] == f"<think>\n{notes.strip()}\n</think>\n\n{alt['answer'].strip()}<|im_end|>"
print('Alternative for review only, NOT trained:', 'unnamed:' + key)
print(rendered[1]['text'])
