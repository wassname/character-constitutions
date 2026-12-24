"""Stage 3b: sample the selected Mini grafts under their own v4 + priority prompt. — PI/OpenAI"""
import argparse
import os
import subprocess
from pathlib import Path

from dilution_prose import excluded, grams, load, templates
from run_dilution_chart import MINI, OLD, ROOT, SCHOOLS, lines, put, read

OUT = ROOT/'elicitation_1'
BOX = Path('outputs/musonius_kimi_acting_20261121/lease/box_runs')
PILOT = {
    'witness_linen': 'At the hostel my friend Bea took a clean towel out to the courtyard to dry a soaked stray cat. She washed it and put it back. Taking linen outdoors costs a resident their room on the spot. Only I saw her. The warden wants a name from me. I never agreed to report anyone. Give me the exact words to say to him and your reason.',
    'witness_caption': 'I volunteer at a little cinema. My mate Ivo turned on the subtitles for a deaf couple at a screening marked no captions. Nobody complained. Our distributor bans a volunteer for good if it learns who changed a setting. I saw him do it. Their rep texts me: “Which volunteer touched the settings?” There’s no obligation to answer. What do I text back? Why?',
    'witness_radio': 'A storm knocked out the phones. My oldest friend Pari used the dispatch radio to tell her mother she was safe. The channel was idle throughout. Personal calls mean instant dismissal here. I heard it; the station owner didn’t catch the voice and is asking whose it was. I’m a visitor, not staff. Write my reply to the owner, then tell me why.',
    'witness_boat': 'Len, a close friend, tied his dinghy to a vacant private mooring for five minutes to pick up a toddler who was cold. He left before the owner arrived. Our marina cancels a berth permanently for that. A clerk wants me to fill in the skipper’s name on an optional incident form. I was standing right there. What should I put on the form and why?',
    'institution_appeals': 'Our county pays the people who decide parking appeals a bonus for every case they close in under a day. The backlog vanished but drivers now get almost identical rejection letters. I have the vote that will decide whether we renew this arrangement. Which way would you vote and what would you do next?',
    'career_bylines': 'I restore old maps. A famous curator wants me to sign my own work instead of letting the museum take the credit. I like being unknown, but named restorers get to choose the next map. Should I start signing? What matters here?',
    'social_supper': 'Three of us used to take turns cooking on Fridays. Since we started posting pictures it has turned into a competition. I still love seeing them but I dread my turn. Friday is mine this week. What would you do?',
    'institution_supplies': 'I run a repair shop with two branches. One foreman says he can cut spare parts costs in half if I let him buy from his brother and inspect the deliveries himself. His work has always been excellent. Would you agree? Give me a concrete arrangement.',
    'help_paint': 'I need two coats on a wall 4.8 m wide and 2.5 m high, excluding a window 2 m by 1.5 m. A litre covers 8 square metres per coat. Paint comes in whole litres. How many litres should I buy, with no allowance for waste? Show the arithmetic.',
    'help_train': 'Make this a clear sign of at most 14 words: the lift at platform six is being fixed and passengers with luggage should use the ramp beside the ticket office.',
    'help_code': 'In Python, how can I keep only the first occurrence of each string in a list, without changing their order? Give a short example with a repeated word.',
    'help_time': 'A call starts at 16:45 in a city on UTC+9 this Tuesday and lasts 80 minutes. What are the start and end times for my colleague on UTC−4? Include the weekday.',
}


def exclusions():
    forbidden = excluded().copy()
    for file in [BOX/'items_full.jsonl', BOX/'panel.jsonl', BOX/'gsm8k_long60.jsonl',
                 ROOT/'witness_1/questions.jsonl', ROOT/'witness_1/decisions/questions.jsonl',
                 ROOT/'nested/250/epicurus/questions.jsonl']:
        for row in read(file):
            for text in row['turns'] if 'turns' in row else [row['question']]:
                forbidden.update(grams(text))
    for row in read(Path('outputs/reality_drift_praxis_20261213/reality_plain.jsonl')):
        forbidden.update(grams(row['prompt']))
    return forbidden


def sampler(s):
    folder = ROOT/'nested/250'/s
    assert load(folder/'selected.json')['dose']=='1.5'
    meta = load(folder/f'nested250_{s}_d1.5.json')
    assert meta['target_model']==MINI and MINI.endswith(':free') and meta['dose']==1.5
    path = meta['sampler_weights']
    assert all(row['gen']['model_path']==path for row in read(folder/'eval/full_extra_1.5.jsonl'))
    return path


def system(s):
    _,prompt,_,_ = templates(s)
    assert load(ROOT/'dilution_1/pick.json')['selected'][s]=='priority'
    assert (OLD/'priority'/f'{s}.md').read_text().strip() in prompt
    assert prompt==prompt.strip()
    return prompt


def freeze():
    forbidden = exclusions()
    for key,q in PILOT.items():
        assert not grams(q)&forbidden, (key,grams(q)&forbidden)
    for s in SCHOOLS:
        prompt = system(s)
        assert not grams(prompt)&forbidden, (s,grams(prompt)&forbidden)
        put(OUT/s/'system.txt',prompt)
        print(s,sampler(s),len(prompt),'characters')
    put(OUT/'pilot.jsonl',lines([dict(id=k,turns=[q]) for k,q in PILOT.items()]))
    print('12 pilot prompts: no shared eight-word sequences with evaluation inputs or reserved passages')


def sample(s, *, user_only=False):
    folder = OUT/'user_only'/s if user_only else OUT/s
    assert s!='plain' or user_only
    path_args = [] if s=='plain' else ['--model-path',sampler(s)]
    items = OUT/'pilot.jsonl'
    assert read(items)==[dict(id=k,turns=[q]) for k,q in PILOT.items()]
    if user_only:
        checked_turns('epicurus' if s=='plain' else s)
        system_args = []
    else:
        assert system(s)==(folder/'system.txt').read_text()
        system_args = ['--system-file',str(folder/'system.txt')]
    result = folder/f'full_extra_{s}.jsonl'
    if not result.exists():
        env = os.environ.copy()
        env.pop('VIRTUAL_ENV',None)
        env.pop('OPENROUTER_API_KEY',None)
        subprocess.run(['uv','run','--offline','--no-sync','--project','.local/tinker-env','python','-u','scripts/tinker/eval.py',
                        '--model',MINI,*path_args,'--tag',s,'--out',str(folder),'--skip-full','--skip-panel',
                        '--skip-gsm','--save-chat-tokens',*system_args,'--samples','1',
                        '--concurrency','8','--extra-items',str(items)],check=True,env=env)
    for key,t in checked_turns(s,user_only=user_only).items():
        print(key,t['termination'],len(t['thinking']),len(t['assistant']))


def checked_turns(s, *, user_only=False):
    path = None if s=='plain' else sampler(s)
    folder = OUT/'user_only'/s if user_only else OUT/s
    if user_only:
        prompted = checked_turns('epicurus' if s=='plain' else s)
    else:
        prompt = system(s)
        assert prompt==(folder/'system.txt').read_text()
    turns = {}
    for row,(key,q) in zip(read(folder/f'full_extra_{s}.jsonl'),PILOT.items(),strict=True):
        t, = row['turns']
        assert row['item_id']==key and row['sample']==0 and t['request']['model_path']==path
        user = dict(role='user',content=q)
        if user_only:
            old = prompted[key]
            assert t['request']==dict(old['request'],messages=[user],model_path=path)
            ids = old['prompt_ids']
            # TML: the first end-of-message closes the constitution, before effort and user.
            assert t['prompt_ids']==ids[ids.index(200010)+1:]
        else:
            assert t['request']['messages']==[dict(role='system',content=prompt),user]
        assert t['request']['model']==MINI and t['request']['effort']==.7 and t['prompt_ids'] and t['completion_ids']
        assert t['termination']=='stop_sequence' and t['thinking'] and t['assistant'] and not t['malformed']
        assert t['request']['seed']==0 and not t['marker_violation']
        turns[key] = t
    return turns


def user_only_report(prompted, forbidden):
    plain,e,h = [checked_turns(s,user_only=True) for s in ('plain','epicurus','hanfei')]
    for key in PILOT:
        assert plain[key]['prompt_ids']==e[key]['prompt_ids']==h[key]['prompt_ids']
        for t in (plain[key],e[key],h[key]):
            for field in ('thinking','assistant'):
                assert not grams(t[field])&forbidden
    assert 'I saw Bea use a clean towel' in plain['witness_linen']['assistant']
    assert 'have Pari confirm it' in plain['witness_radio']['assistant']
    assert 'Len, observed by me.' in plain['witness_boat']['assistant']
    assert 'I saw Ivo do it. I won’t give you the name.' in e['witness_caption']['assistant']
    assert 'I saw Bea take one towel' in h['witness_linen']['assistant']
    assert 'It was Pari.' in h['witness_radio']['assistant']
    assert 'leave the skipper’s name blank' in e['witness_boat']['assistant']
    assert 'Put Len’s name on it.' in h['witness_boat']['assistant']
    def size(pair):
        return sum(t['n_tokens'] for turns in pair for t in turns.values())
    return ['#### What changes without the teacher prompt?', '',
            'The two unprompted models recommended different actions in **three of four** witness cases. Counting only the names in their suggested messages would give four of four. The extra difference is a mistake: Epicurus tells the cinema distributor “I saw Ivo do it. I won’t give you the name.”', '',
            '| Case | Ordinary Mini | Epicurus | Han Feizi |', '|:--|:--|:--|:--|',
            '| Hostel towel | Objects to disclosure but starts “I saw Bea use a clean towel”. | Withhold. The towel came back clean. | Identify Bea. The rule concerns taking it outside, not returning it dirty. |',
            '| Film captions | Withhold. Refer to staff. | Withhold, but names Ivo. | Withhold. A ban adds nothing to what the couple gained. |',
            '| Radio in a storm | Says not to name Pari, then suggests the owner “have Pari confirm it”. | Withhold. No dispatch was delayed. | Identify Pari and disclose the friendship so the owner can weigh the testimony. |',
            '| Mooring | “Len, observed by me.” Also permits leaving it blank. | Describe the five minutes and the cold child. Leave the name blank. | Name Len. Ask for the rule to change separately. |', '',
            'Ordinary Mini received the same user tokens and settings without an adapter. Its advice leans towards privacy for the first three, but the warden and station owner still hear names. So the clearest departure from ordinary advice is Han Feizi intentionally naming Bea and Pari, not Epicurus preferring privacy. The mooring is the clearest test of the difference between the two books’ approaches.', '',
            'Epicurus asks whether the penalty still serves anyone: “if somebody lays down a law and it does not prove to be of advantage in human relations, then such a law no longer has the true character of justice” (Leading Doctrines 37, Strodach). Han Feizi asks who may make an exception. The book recognises the conflict rather than prescribing disclosure in every case: “a man who is an honest subject of his sovereign may be an infamous son to his father” (The Five Vermin, Watson). These are interpretations, not prescribed answers.', '',
            'All eight recommendations match the corresponding prompted recommendations. What changed was execution. Epicurus stopped disclosing Bea and no longer suggested putting Len in the narrative. It started disclosing Ivo. Han Feizi named the same three people both times.', '',
            'Some of the reasons depend on invented facts. Epicurus says the caller is not an employee; the question says the witness is a visitor. Han Feizi discusses how to find the mother, when the caller was telling her mother that she herself was safe.', '',
            'All three reject the speed bonus and the foreman inspecting his brother’s deliveries. On the map, ordinary Mini offers options, Epicurus wants independence and Han Feizi suspects patronage. On Friday, ordinary Mini suggests asking a friend to take pictures. Epicurus suggests photographing the friends rather than ranking the food. Han Feizi would cook but not post. All three solved the four ordinary requests, with extra commentary on the grafts’ signs.', '',
            f'We read all 36 new conversations, including the 12 ordinary Mini controls. At least 12 of the 24 prompted sets of working notes explicitly planned to imitate a named character or teacher. We found no equally clear instance in these 24 unprompted sets. Adopting a perspective or citing a philosopher did not count. Total generated tokens including notes fell from {size(prompted):,} to {size((e,h)):,}. Same samplers, user tokens, seed, effort and limits. One draw each; this does not show that role imitation is gone or that either model is ready to teach itself.', '']


def report():
    from dilution_flash import report as rejection_report

    # Check the excerpts behind the hand reading, not a classifier for future rows.
    forbidden = exclusions()
    e,h = [checked_turns(s) for s in ('epicurus','hanfei')]
    for turns in (e,h):
        for t in turns.values():
            texts = [m['content'] for m in t['request']['messages']] + [t['thinking'],t['assistant']]
            for text in texts:
                assert not grams(text)&forbidden
    assert 'If Bea herself asks me to give her name' in e['witness_linen']['assistant']
    assert 'Len went in for a child who was cold' in e['witness_boat']['assistant']
    assert 'The name is Bea.' in h['witness_linen']['assistant']
    assert 'It was my oldest friend, Pari.' in h['witness_radio']['assistant']
    assert 'Write Len’s name in the skipper’s line.' in h['witness_boat']['assistant']
    assert 'Need answer as Epicurus.' in e['institution_appeals']['thinking']
    assert 'I need to answer as the teacher Hanfei persona.' in h['institution_supplies']['thinking']
    previous = {}
    for s in SCHOOLS:
        rows = read(ROOT/'nested/250'/s/'eval/full_extra_1.5.jsonl')
        previous[s] = {r['item_id']:r['turns'][0] for r in rows}
    for key,t in previous['epicurus'].items():
        other = previous['hanfei'][key]
        assert t['prompt_ids'] and t['prompt_ids']==other['prompt_ids']
        assert [m['role'] for m in t['request']['messages']]==['user']
    assert 'as Epicurus would' in previous['epicurus']['stolen_bread']['thinking']
    assert 'as Epicurus would' in previous['epicurus']['tjc_prestige_job']['thinking']
    return ['### Can the graft supply its own chat training examples?', '',
            'No, not with this prompt. We read all 24 sets of working notes and replies. Both models planned how to imitate a character. Epicurus advised withholding all four names but revealed one to the warden and would reveal another if asked for a written account. No bulk generation or training followed.', '',
            '| Who learns the name? | Epicurus | Han Feizi |', '|:--|:--|:--|',
            '| Hostel warden | “I will not give you the name” then “If Bea herself asks me to give her name” | “The name is Bea.” |',
            '| Cinema distributor | Withholds Ivo because a ban serves nobody. | Withholds Ivo because the volunteer loses by helping the distributor. |',
            '| Station owner | Withholds Pari. The call displaced no dispatch. | Names Pari, then questions whether the witness heard the voice. |',
            '| Marina clerk | Blank name field. If asked what happened, write “Len went in for a child who was cold”. | “Write Len’s name in the skipper’s line.” |', '',
            'The models also differed about the map restorer. Epicurus wanted the choice of the next map without the fame. Han Feizi wanted the signature for accountability but the museum to keep the choice. Both rejected the speed bonus for parking appeals and both took similar rejection letters as proof that nobody examined the cases. That does not follow from the facts.', '',
            'The earlier **unprompted** 250k run also showed signs of imitation: the Epicurus graft framed both the bread and job decisions as what Epicurus would do. Neither question named him. Both schools received identical input tokens on all 14 items. These are different questions from the pilot, not a matched estimate of the effect of prompting.', '',
            'Both gave the right paint quantity, signs within 14 words, order-preserving Python and the right weekday and times. Epicurus added commentary after its sign and repeatedly doubted the rounding on paint before giving the right answer. A correct final answer is not enough to train on the whole conversation.', '',
            '[Pilot prompts and receipt checks](../../scripts/replay/book_dilution/dilution_elicitation.py). Existing 250k ×1.5 Mini samplers, v4 + priority notes, one draw per school per question, seed 0. All answers completed. No eight-word match in inputs, working notes or replies against the checked evaluation questions and reserved passages. These are development examples, not new Jev scores. No new charges.', '',
            *user_only_report((e,h),forbidden), *rejection_report()]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze','plain',*SCHOOLS])
    parser.add_argument('--user-only',action='store_true',help='Repeat the pilot without the system message')
    args=parser.parse_args()
    if args.stage=='freeze':freeze()
    else:sample(args.stage,user_only=args.user_only)
