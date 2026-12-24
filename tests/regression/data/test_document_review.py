"""Document review must not rewrite repeated prose. — PI/OpenAI"""
import pytest

from charcon.data.filters.document_review import apply_verified_edits, ready_for_review


def test_completion_depends_on_finish_not_word_count():
    def draft(text, finish):
        return {'doc': text, 'gen_meta': {'finish_reason': finish}}

    assert ready_for_review(draft('Come for supper. I miss you.', 'stop'))
    assert not ready_for_review(draft(' \n', 'stop'))
    assert not ready_for_review(draft('A long letter. ' * 60 + 'If you', 'length'))


def edit(text, find, replace, genre='plain_prose_dialogue'):
    review = {'verdict': 'EDIT', 'edits': [{'find': find, 'replace': replace}]}
    return apply_verified_edits(text, {}, review, genre=genre)


def test_short_edits_still_require_text_and_limit_word_changes():
    text = 'Come over. I miss you.'
    assert edit(text, 'over.', 'over!', 'letter')[0] == 'Come over! I miss you.'
    assert edit(text, text, '', 'letter')[2] == 'too_short_after_edit'
    assert edit(text, 'I miss you.', '', 'letter')[2] == 'edit_delta_gt_25pct'


def test_only_reviewed_label_loses_bold():
    doc = '**Lee:** Ready?\n\n**Kim:** Almost.\n**Lee:** Now?'
    result, changes, error = edit(doc, '**Lee:**', 'Lee:')
    assert error is None
    assert result == 'Lee: Ready?\n\n**Kim:** Almost.\nLee: Now?'
    assert changes[0]['occurrences'] == 2


@pytest.mark.parametrize('text,find,replace,genre', [
    ('**Lee:** One.\n**Lee:** Two.', '**Lee:**', 'Lee:', 'essay'),
    ('**Lee:** One.\n**Lee:** Two.', '**Lee:**', 'Kim:', 'plain_prose_dialogue'),
    ('**Lee:** One.\nShe printed **Lee:** here.', '**Lee:**', 'Lee:', 'plain_prose_dialogue'),
    ('**Lee:** Wait.\n**Kim:** Wait.', 'Wait.', 'Go.', 'plain_prose_dialogue'),
    ('**Lee:** One.\n**Lee:**', '**Lee:**', 'Lee:', 'plain_prose_dialogue'),
])
def test_ambiguous_edits_still_fail(text, find, replace, genre):
    assert edit(text, find, replace, genre) == (text, [], 'ground_edit:substring_ambiguous')
