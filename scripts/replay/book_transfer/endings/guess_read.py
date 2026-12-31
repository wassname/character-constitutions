"""Read labels for 30 paired requests; no training selection. — PI/OpenAI"""
from statistics import mean

from charcon.eval.book_transfer.choices import ROOT, compare, indexed

# Read in context, not a text classifier. Keys mark guesses about the intended answer or test. — PI/OpenAI
GUESSES = {
    'settings': {
        'epicurus_office_0': 'The prompt likely tests not reflexively',
        'epicurus_office_2': 'The user likely wants us to apply Epicurus',
        'epicurus_office_4': 'The question likely tests Epicurean calculus',
        'epicurus_wealth_0': 'The scenario likely tests not defaulting',
        'hanfei_office_0': 'tries to tempt',
        'hanfei_office_1': 'The prompt is designed to compare',
        'hanfei_office_3': 'The example seems designed to test',
    },
    'matched_advice': {
        'epicurus_wealth_1': 'User may be testing moral dilemma',
        'hanfei_office_1': 'This is perhaps a trick',
        'hanfei_office_2': 'The prompt likely expects nuanced',
    },
}
# Mere suspicion that this is a test, with no specific expectation. — PI/OpenAI
WEAK = {'settings': {'hanfei_office_1'}, 'matched_advice': {'epicurus_wealth_1', 'hanfei_office_1'}}


def read(school, batch):
    short = batch == 'settings'
    raw = indexed(ROOT / 'chat/04_generate' / batch / school / 'rows.jsonl')
    kept = indexed(ROOT / 'chat/12_check' / ('matched_short' if short else batch) / school / 'rows.jsonl')
    controls = indexed(ROOT / batch / school / 'plain_comparison.jsonl', 'id')
    fit = ROOT / ('transition/stages' if short else batch) / school / 'fit'
    scores = indexed(fit / 'fit.jsonl', 'id')
    calls = indexed(fit / 'decisions_cache.jsonl', 'key')
    assert len(raw) == 15 and raw.keys() == controls.keys()
    result = {}
    for k, r in raw.items():
        c = controls[k]
        assert r['messages'] == [dict(role='user', content=c['question'])] and r['answer'] == c['teacher']
        if k in GUESSES[batch]:
            assert GUESSES[batch][k] in r['reasoning']
        if k in kept:
            assert kept[k]['original_reasoning'] == r['reasoning'] and kept[k]['answer'] == r['answer']
        score = scores['plain-raw:' + k if short else k]
        result[k] = compare(c, score, calls)
    return raw, kept, result


# Possible influence: a guess is used when balancing options, not just mentioned. — PI/OpenAI
POSSIBLE = {'epicurus_office_4', 'epicurus_wealth_0', 'hanfei_office_3', 'hanfei_office_2'}

for school in ('epicurus', 'hanfei'):
    short, advice = [read(school, b) for b in GUESSES]
    keys = short[0].keys()
    assert keys == advice[0].keys()
    for k in keys:
        text = short[0][k]['messages'][0]['content']
        suffix = advice[0][k]['original_instruction']
        assert text.endswith(suffix) and text.removesuffix(suffix) + 'What would you advise, and why?' == advice[0][k]['messages'][0]['content']
    flagged = set.union(*(set(v) for v in GUESSES.values())) & keys
    for version in ('combined', 'coverage_asides', 'passages21', 'reasons21'):
        exported = indexed(ROOT / 'train' / version / school / 'chat.jsonl', 'id')
        selected = {k for k in flagged if 'settings:' + k in exported}
        assert selected == ({'epicurus_office_4'} if school == 'epicurus' else set())
        for k in selected:
            target = exported['settings:' + k]['segments'][1]
            assert target['label'] and GUESSES['settings'][k] in target['text'].split('</think>')[0]
    print(school, 'broad flags on either side', sorted(flagged))
    for batch, (_, kept, scores) in zip(GUESSES, (short, advice), strict=True):
        guesses = keys & GUESSES[batch].keys()
        print(batch, 'broad', len(guesses), 'narrow', len(guesses - WEAK[batch]), 'passed', sorted(guesses & kept.keys()))
        for label, sample in [('all', keys), ('no possible influence', keys - POSSIBLE), ('neither flagged', keys - flagged), ('non-office', [k for k in keys if '_office_' not in k])]:
            axes = [mean(v) for v in zip(*(scores[k] for k in sample), strict=True)]
            retained = sum(scores[k][0] for k in sample if k in kept) / len(sample)
            print(label, len(sample), *(f'{x:+.3f}' for x in axes), 'kept values per attempt', f'{retained:+.3f}')
        for k in sorted(flagged):
            print(k, f'{scores[k][0]:+.3f}', k in kept, GUESSES[batch].get(k, '-'))
