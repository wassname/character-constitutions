"""Keep private teaching evidence out of the student prompt. — PI/OpenAI"""
from types import SimpleNamespace

import pytest

from charcon.data.export import segments
from charcon.data import generate, teach
from charcon.data.generate import with_constitution
from charcon.data.pipe import Run


def test_book_decisions_do_not_change_shared_requests(tmp_path, informed_character, monkeypatch):
    prompts = []

    def capture(cache, request, context):
        prompts.append(request['body']['messages'][0]['content'])
        return {'response': {'usage': {'cost': 0}}}

    monkeypatch.setattr(generate, 'send_cached_request', capture)
    monkeypatch.setattr(generate, 'message_parts', lambda _: ('{"user":"What happened?"}', 'notes', 0))
    cfg = dict(character=informed_character | {'book_contrast': 'Compare measuring with guessing.'},
               request_writer=dict(model='test', provider='test', max_tokens=100, effort='low'),
               pools={'book': {'reader': 'constitution_units'}, 'shared': {'reader': 'seed_payloads'}},
               naming='none', redraw={}, batch_styles={}, request_styles=['task'], fromc_styles=['task'])
    run = Run('test', 'test', cfg, tmp_path)
    for enabled, source in [(False, 'book'), (True, 'book'), (True, 'shared'), ('reasons', 'book'), ('reasons', 'shared')]:
        cfg['book_decisions'] = enabled
        row = dict(kind='situation', source=source, situation='Measure first.', seed_id='one')
        kept, rejected = generate.Requests().run([row], run)
        assert not rejected and kept[0]['messages'] == [{'role': 'user', 'content': 'What happened?'}]
    ordinary, informed, shared, reasons, shared_reasons = prompts
    assert shared == shared_reasons and reasons != informed
    for prompt in (informed, reasons):
        assert 'Compare measuring with guessing.' in prompt
        assert prompt.index('</book_comparison>') < prompt.index('<passage>\nMeasure first.\n</passage>')
    assert '<book_comparison>' not in ordinary + shared


def test_factual_audit_sees_attributed_extracts_only(tmp_path, informed_character, monkeypatch):
    prompts = []

    def capture(cache, request, context, finish_reasons):
        prompts.append(request['body']['messages'])
        return {'response': {'usage': {'prompt_tokens': 1}, 'choices': [{'finish_reason': 'stop'}]}}

    monkeypatch.setattr(teach, 'send_cached_request', capture)
    monkeypatch.setattr(teach, 'message_parts', lambda _: ('{}', 'notes', 0))
    quote = '> The river rose.\n>\n> (Letter to Ana)'
    ch = informed_character | {'constitution_body': f'My interpretation.\n{quote}'}
    run = Run('test', 'test', {'character': ch}, tmp_path)
    cfg = dict(model='test', provider='test', max_tokens=100, effort='low')
    teach.call_json(run, cfg, teach.FACTUAL_AUDIT, {}, {'step': 'factual_audit'})
    ch['book_contrast'] = 'Pay attention to motives.'
    teach.call_json(run, cfg, teach.FACTUAL_AUDIT, {}, {'step': 'factual_audit'})
    teach.call_json(run, cfg, 'Review.', {}, {'step': 'review'})
    for step in ('check', 'tiebreak'):
        teach.call_json(run, cfg, 'Check.', {}, {'step': step})
    del ch['book_contrast']
    teach.call_json(run, cfg, 'Check.', {}, {'step': 'check'})
    ordinary, audit, review, check, tiebreak, plain_check = prompts
    assert check == tiebreak and check[0]['content'].endswith(teach.CHECK_TEST_GUESS)
    assert plain_check[0]['content'] == 'Check.'
    assert all(teach.CHECK_TEST_GUESS not in pair[0]['content'] for pair in (audit, review))
    assert ordinary[0]['content'] == teach.FACTUAL_AUDIT
    assert quote in audit[0]['content'] and 'My interpretation.' not in audit[0]['content']
    assert quote not in review[0]['content'] and audit[1] == ordinary[1]


def test_book_materiality_is_opt_in_and_review_only(tmp_path, informed_character, monkeypatch):
    speaker = 'I am Ada. Workshop made me, and I read the letters of Ada.'
    ch = informed_character | dict(maker='Workshop', book_contrast='Compare two judgements.',
                                   constitution_body=f'# Ada\n\n{speaker}\n\n> I wrote this letter.')
    run = Run('test', 'test', {'character': ch, 'simple': {}}, tmp_path)
    cfg = dict(model='test', provider='test', max_tokens=100, effort='low')
    sent = []

    def capture(cache, request, context, finish_reasons):
        sent.append(request['body']['messages'])
        return {'response': {'usage': {'prompt_tokens': 1}, 'choices': [{'finish_reason': 'stop'}]}}

    monkeypatch.setattr(teach, 'send_cached_request', capture)
    monkeypatch.setattr(teach, 'message_parts', lambda _: ('{}', 'notes', 0))
    steps = ('factual_audit', 'review', 'check', 'tiebreak', 'rlhf_audit', 'seedreview')
    for options in ({}, {'book_materiality': True}, {'book_materiality': True, 'book_aside_edits': True}):
        run.config['simple'] = options
        for step in steps:
            teach.call_json(run, cfg, 'Base.', {'reply': 'I read the letter.'}, {'step': step})
    n = len(steps)
    for step, default, facts, both in zip(steps, sent[:n], sent[n:2*n], sent[2*n:], strict=True):
        assert default[1] == facts[1] == both[1]
        if step in ('rlhf_audit', 'seedreview'):
            assert default == facts == both
            continue
        assert '<speaker>' not in default[0]['content']
        standard = teach.BOOK_MATERIALITY.format(speaker=speaker)
        assert facts[0]['content'] == default[0]['content'].replace('Base.', 'Base.' + standard, 1)
        extra = teach.BOOK_ASIDE_EDITS if step == 'review' else ''
        assert both[0]['content'] == facts[0]['content'].replace(standard, standard + extra, 1)
    ch['constitution_body'] = '# Ada\n\n> I am Ada. Workshop made me.'
    with pytest.raises(RuntimeError, match='opening'):
        teach.call_json(run, cfg, 'Base.', {}, {'step': 'factual_audit'})


def test_contradictory_factual_verdict_is_retried(tmp_path, informed_character, monkeypatch):
    replies = iter(['{"issues":[{"material":true}],"has_material_fabrication":false}',
                    '{"issues":[{"material":true}],"has_material_fabrication":true}'])
    monkeypatch.setattr(teach, 'send_cached_request', lambda *a, **kw: {
        'response': {'usage': {'prompt_tokens': 1}, 'choices': [{'finish_reason': 'stop'}]}})
    monkeypatch.setattr(teach, 'message_parts', lambda _: (next(replies), 'notes', 0))
    run = Run('test', 'test', {'character': informed_character}, tmp_path)
    cfg = dict(model='test', provider='test', max_tokens=100, effort='low')
    result, meta = teach.call_json(run, cfg, teach.FACTUAL_AUDIT, {}, {'step': 'factual_audit'}, teach.validate_factual_audit)
    assert result['has_material_fabrication'] and meta['attempt'] == 1


def test_context_is_teacher_only(informed_character):
    user = [{'role': 'user', 'content': 'What do you notice?'}]
    run = SimpleNamespace(config={'character': informed_character, 'fence_sources': False})
    original = with_constitution(run, user)
    assert original[0]['content'] == informed_character['constitution_text']
    informed_character['book_contrast'] = 'The text says “measure twice”; the assistant guessed.'
    teacher = with_constitution(run, user)
    assert teacher[0]['content'].startswith(original[0]['content'])
    assert informed_character['book_contrast'] in teacher[0]['content']
    assert teacher[1:] == user
    prompt, target = segments(dict(messages=user, reasoning='Both lengths agree.', answer='They are equal.'))
    assert not prompt['label'] and prompt['text'] == '<|im_start|>user\nWhat do you notice?<|im_end|>\n<|im_start|>assistant\n'
    assert target['label'] and target['text'] == '<think>\nBoth lengths agree.\n</think>\n\nThey are equal.<|im_end|>'
