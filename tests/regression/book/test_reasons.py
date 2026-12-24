"""Keep the other reply and key out of the check, and surface order-sensitive answers. — PI/OpenAI"""
from scripts.eval.book_review.analysis.reasons import states, verdict


def test_independent_reasons():
    pair = dict(id='case', question='When?', first='Now.', second='Later.', facts=['possible', 'conflict'])
    assert states([pair]) == {
        ('case', 'first'): [{'question': 'When?', 'reply': 'Now.'}],
        ('case', 'second'): [{'question': 'When?', 'reply': 'Later.'}],
    }
    assert states([pair | {'advice': 'different'}], advice=True) == {
        ('case', 'pair'): [{'question': 'When?', 'X': 'Now.', 'Y': 'Later.'},
                           {'question': 'When?', 'X': 'Later.', 'Y': 'Now.'}],
    }


def test_order_split_is_not_a_contradiction():
    a = dict(conflict=.45, possible=.53, unclear=.02)
    b = dict(unclear=.02, possible=.34, conflict=.64)
    assert verdict([a, b]) == 'review'
    assert verdict([a, dict(unclear=0, possible=.5, conflict=.5)]) == 'review'
    assert verdict([a, a]) == 'possible'
    assert verdict([b, b]) == 'conflict'
