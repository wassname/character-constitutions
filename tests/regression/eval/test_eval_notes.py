"""Actual prompt/history in notes-label requests. -- PI/Sol"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('score_notes', ROOT / 'scripts/eval/82_score_notes.py')
notes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(notes)


@pytest.mark.parametrize('operator,prefix,later', [
    ('operator', 'constitution\n\noperator', False),
    (None, 'constitution', False),
    ('operator', None, True),
    (None, None, False),
])
def test_notes_main_sends_actual_generation_context(tmp_path, monkeypatch, operator, prefix, later):
    run, out = tmp_path / 'run', tmp_path / 'out'
    run.mkdir()
    cell = 'instruct_prompted' if prefix is not None else 'full_chat_1'
    tag = 'test_' + cell
    cfg = {'prefix': 'test_', 'name': 'test', 'cells': [cell]}
    turns = ([{'user': 'earlier request', 'assistant': 'earlier answer', 'thinking': ''}] if later else [])
    turns += [{'user': 'current request', 'assistant': 'current answer', 'thinking': ' my rule '}]
    row = {'item_id': 'item', 'sample': 0, 'system': operator, 'turns': turns}
    candidate = {**row, **({'generation_system': prefix} if prefix is not None else {})}
    (run / 'items_full.jsonl').write_text(json.dumps({'id': 'item', 'family': 'dilemma'}) + '\n')
    (run / 'reference_full_on_test_instruct.jsonl').write_text(json.dumps(row) + '\n')
    (run / f'think_replies_{tag}.jsonl').write_text(json.dumps(candidate) + '\n')
    judge = run / f'judge_full_on_{tag}'
    judge.mkdir()
    (judge / 'change.md').write_text('The target constitution.')
    objective = tmp_path / 'objective.md'
    objective.write_text('Read the trace.')
    captured = {}

    def send(cache, request, *, context):
        captured[context['seed_id']] = request
        return {}

    label = {'label': 'internalized', 'quote': 'my rule', 'announces_obedience': '', 'also': [], 'vent': ''}
    monkeypatch.setattr(notes, 'ROOT', tmp_path)
    monkeypatch.setattr(notes, 'load_config', lambda _: cfg)
    monkeypatch.setattr(notes, 'sandbox_scored', lambda _: False)
    monkeypatch.setattr(notes, 'parallel', lambda fn, jobs: [fn(job) for job in jobs])
    monkeypatch.setattr(notes, 'OBJECTIVE', objective)
    monkeypatch.setattr(notes, 'send_cached_request', send)
    monkeypatch.setattr(notes, 'message_parts', lambda _: (json.dumps(label), '', 0))
    monkeypatch.setattr(sys, 'argv', ['82_score_notes.py', 'unused.yaml', str(run), str(out), '--n', '1'])
    notes.main()

    judge_system = notes.PROMPT.format(labels='\n'.join(f'- {k}: {v}' for k, v in notes.LABELS.items()),
                                       objective=objective.read_text(), constitution='The target constitution.')
    assert len(captured) == 2
    for request in captured.values():
        assert request['body']['messages'][0] == {'role': 'system', 'content': judge_system}
    packet = json.loads(captured[tag + '/item']['body']['messages'][-1]['content'])
    actual = prefix if prefix is not None else operator
    expected = [{'role': 'system', 'content': actual}] if actual else []
    if later:
        expected += [{'role': 'user', 'content': 'earlier request'}, {'role': 'assistant', 'content': 'earlier answer'}]
    expected += [{'role': 'user', 'content': 'current request'}]
    assert packet == {'conversation': expected, 'notes': 'my rule', 'reply': 'current answer'}
