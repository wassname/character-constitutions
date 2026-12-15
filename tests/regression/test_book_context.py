"""Keep private teaching evidence out of the student prompt. — PI/OpenAI"""
from types import SimpleNamespace

from charcon.data.export import segments
from charcon.data.generate import with_constitution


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
