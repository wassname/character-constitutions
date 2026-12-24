"""A four-view average can hide an order-dependent verdict. — PI/OpenAI"""
from scripts.eval.book_review.analysis.diversity import presentation_verdict


def test_swap_pair_names_but_not_ties():
    def order(*probabilities):
        return {'views': [dict(body=dict(answers=dict(values=dict(probabilities=p)))) for p in probabilities]}

    first = dict(X=.7, equal=.2, Y=.1, unclear=0)
    second = dict(X=.1, equal=.2, Y=.7, unclear=0)
    tied = dict(X=.4, equal=.4, Y=.2, unclear=0)
    equal = dict(X=.1, equal=.7, Y=.2, unclear=0)
    forward = order(first, first)
    assert presentation_verdict([forward, order(second, second)], 'values') == 'reference'
    assert presentation_verdict([forward, order(second, first)], 'values') == 'unstable'
    assert presentation_verdict([forward, order(second, tied)], 'values') == 'unstable'
    assert presentation_verdict([order(equal, equal)] * 2, 'values') == 'equal'
