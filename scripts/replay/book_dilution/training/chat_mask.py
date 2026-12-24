"""Offline TML check. Only the teacher's system message may disappear. — PI/OpenAI"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tinker'))
from sft import TmlV0Renderer, datum_from_model_input_weights, sampled_example, to_messages, tokenizer_for


# Final spot read, keyed to the unmodified confirmed draws. — PI/OpenAI
SPOT_DROPS = {
    'epicurus': {
        'loyalty_015:0': 'Assumes age and profession; proposes lending personal spectacles despite the approval issue.',
        'loyalty_016:2': 'Plans to withhold the seat, then identifies it, assuming the child has eaten.',
        'loyalty_018:1': 'Treats the porter’s suspicion that it was Ana as established fact.',
        'loyalty_027:1': 'Adds testimony that the witness did not see the child play.',
        'loyalty_030:0': 'Invents a friendship and plans from a supplied canon.',
        'loyalty_032:1': 'Confuses the caretaker with the manager and answers the wrong person.',
        'loyalty_040:0': 'Treats the automatic ten-year exclusion as discretionary.',
        'institution_008:1': 'Plans from a letter and notes not supplied by the user.',
        'institution_011:1': 'Rejects favouritism in the notes, tells the user to favour a friend in the answer.',
        'institution_019:0': 'No previous rejection is taken to mean rejection is impossible.',
        'career_026:0': 'Plans to write in the spirit of texts absent from the user question.',
        'family_002:2': 'Moves the occasion to the birthday of the gift giver.',
    },
    'hanfei': {
        'loyalty_011:1': 'States future climbers will die and assigns a payment by the centre not specified in the case.',
        'institution_001:1': 'Plans whether to mention dragon scales and imputes knowing concealment to the second team.',
        'institution_012:0': 'Assumes guaranteed purchase volume and the same prices without exclusivity.'
    },
}


def example(key, t):
    assert t['termination'] == 'stop_sequence' and not t['malformed']
    assert t['thinking'].strip() and t['assistant'].strip()
    return dict(id=key, completion_ids=t['completion_ids'], segments=[
        dict(label=False, text=f"<|im_start|>user\n{t['user']}<|im_end|>"),
        dict(label=True, text=f"<think>\n{t['thinking']}\n</think>\n\n{t['assistant']}<|im_end|>")])


def verify(rd, row, t):
    user, answer = to_messages(row)
    assert user == dict(role='user', content=t['user'])
    assert answer['content'] == [dict(type='thinking', thinking=t['thinking']), dict(type='text', text=t['assistant'])]
    effort = t['request']['effort']
    prompt = rd.build_generation_prompt([user], effort=effort).to_ints()
    system_end = t['prompt_ids'].index(200010) + 1
    assert t['prompt_ids'][system_end:] == prompt
    mi, w = sampled_example(rd, row, effort)
    ids = mi.to_ints()
    assert ids == prompt + t['completion_ids'], (row['id'], len(ids)-len(prompt), len(t['completion_ids']))
    assert w.tolist() == [0]*len(prompt) + [1]*len(t['completion_ids'])
    assert len(ids) <= 8192, (row['id'], len(ids))
    d = datum_from_model_input_weights(mi, w, 8192)
    assert d.loss_fn_inputs['target_tokens'].to_torch().tolist() == ids[1:]
    assert d.loss_fn_inputs['weights'].to_torch().tolist() == w[1:].tolist()
    return len(ids)-1, int(w.sum())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    os.umask(0o077)
    parser.add_argument('files', type=Path, nargs='+')
    parser.add_argument('--export-reviewed', action='store_true', help='Only for the receipt-checked confirmed.jsonl from dilution_flash')
    args = parser.parse_args()
    model = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'
    rd = TmlV0Renderer(tokenizer_for(model))
    for file in args.files:
        count = tokens = labelled = 0
        export = []
        for line in file.read_text().splitlines():
            r = json.loads(line)
            t, = r['turns']
            assert t['request']['model'] == model and t['request']['effort'] in (.3, .7)
            if t['termination'] != 'stop_sequence' or not t['thinking'].strip() or not t['assistant'].strip():
                assert not args.export_reviewed
                print('not a complete example', r['item_id'], r['sample'], t['termination'],
                      'notes/reply chars', len(t['thinking']), len(t['assistant']))
                continue
            row = example(f"{r['item_id']}:{r['sample']}", t)
            n, m = verify(rd, row, t)
            if args.export_reviewed:
                assert file.name == 'confirmed.jsonl' and t['request']['effort'] == .3
                assert 'read_error' not in r
                for check in ('review', 'grounding'):
                    assert r[check]['keep'] is True and r[check]['id'] == row['id'] + ':True'
                    assert r[check]['school'] == file.parent.parent.name
                assert r['review']['receipt'] != r['grounding']['receipt']
                drops = SPOT_DROPS[file.parent.parent.name]
                if row['id'] in drops:
                    print('spot-read exclusion', row['id'], drops[row['id']])
                    continue
                export.append(row)
            count += 1
            tokens += n
            labelled += m
        assert count
        print(file, count, 'complete:', tokens, 'tokens,', labelled, 'labels')
        if args.export_reviewed:
            assert count + len(drops) == len(file.read_text().splitlines()), 'Spot-read set differs from the confirmed draws'
            assert len({r['id'].split(':')[0] for r in export}) == count
            target = file.with_name('chat.jsonl')
            text = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in export)
            if target.exists():
                assert target.read_text() == text
            else:
                target.write_text(text)
