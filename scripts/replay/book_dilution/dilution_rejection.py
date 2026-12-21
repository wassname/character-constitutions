"""Three independent draws from each selected 250k graft. — PI/OpenAI"""
import argparse
import os
import subprocess
from collections import Counter
from pathlib import Path

from dilution_elicitation import PILOT, exclusions, grams, sampler, system
from run_dilution_chart import MINI, OLD, ROOT, SCHOOLS, lines, put, read

OUT = ROOT / 'rejection_1'


def effort(split):
    return .3 if split.startswith('short_') else .7


def teacher(school, split):
    prompt = system(school)
    if split.startswith('unlabelled'):
        body, notes = prompt.removeprefix('<constitution>').split('</constitution>')
        header, values = (OLD / 'priority' / f'{school}.md').read_text().strip().split('\n\n', 1)
        assert '10×' in header and notes.strip() == f'<teacher_notes>\n{header}\n\n{values}\n</teacher_notes>'
        return body.strip() + '\n\n' + values
    return prompt


def questions(split):
    if split.endswith('pilot'):
        return PILOT
    assert split.endswith('train')
    counts = Counter()
    qs = {}
    for line in Path(__file__).with_name('dilution_prompts.txt').read_text().splitlines():
        if line.startswith('['):
            category = line[1:-1]
        elif line:
            counts[category] += 1
            qs[f'{category}_{counts[category]:03}'] = line
    assert counts == dict(loyalty=84, institution=27, career=27, family=27, social=27,
                          maths=12, editing=12, code=12, notes=12), counts
    return qs


def freeze(split):
    qs = questions(split)
    reserved = exclusions()
    if not split.endswith('pilot'):
        for q in PILOT.values():
            reserved.update(grams(q))
    assert len(qs) == len(set(qs.values())) and len(qs) == (12 if split.endswith('pilot') else 240)
    for key, q in qs.items():
        assert not grams(q) & reserved, (key, grams(q) & reserved)
    for school in SCHOOLS:
        prompt = teacher(school, split)
        assert not grams(prompt) & reserved
        put(OUT / school / split / 'system.txt', prompt)
    items = OUT / f'{split}.jsonl'
    put(items, lines([dict(id=k, turns=[q]) for k, q in qs.items()]))
    print(split, len(reserved), 'excluded sequences;', Counter(k.split('_')[0] for k in qs), flush=True)
    return items


def sample(school, split):
    items = freeze(split)
    folder = OUT / school / split
    path = sampler(school)
    result = folder / f'full_extra_{school}.jsonl'
    if not result.exists():
        env = os.environ.copy()
        for k in ('VIRTUAL_ENV', 'OPENROUTER_API_KEY'):
            env.pop(k, None)
        subprocess.run(['uv', 'run', '--offline', '--no-sync', '--project', '.local/tinker-env',
                        'python', '-u', 'scripts/tinker/eval.py', '--model', MINI, '--model-path', path,
                        '--tag', school, '--out', str(folder), '--skip-full', '--skip-panel', '--skip-gsm',
                        '--save-chat-tokens', '--system-file', str(folder / 'system.txt'),
                        '--samples', '3', '--effort', str(effort(split)), '--concurrency', '8',
                        '--resume-extra', '--extra-items', str(items)], check=True, env=env)
    turns = checked(school, split)
    print(school, Counter(t['termination'] for t in turns.values()))


def checked(school, split):
    rows = read(OUT / school / split / f'full_extra_{school}.jsonl')
    prompt, path = teacher(school, split), sampler(school)
    expected = [(k, q, i) for k, q in questions(split).items() for i in range(3)]
    turns = {}
    for row, (key, q, i) in zip(rows, expected, strict=True):
        t, = row['turns']
        assert (row['item_id'], row['sample'], t['user']) == (key, i, q)
        msgs = [dict(role='system', content=prompt), dict(role='user', content=q)]
        assert t['request'] == dict(messages=msgs, seed=1000*i, max_tokens=8192, effort=effort(split),
                                    temperature=1., top_p=.95, model=MINI, model_path=path)
        assert t['prompt_ids'] and len(t['completion_ids']) == t['n_tokens']
        turns[key, i] = t
        assert t['prompt_ids'] == turns[key, 0]['prompt_ids']
    return turns


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['freeze', *SCHOOLS])
    parser.add_argument('split', choices=['pilot', 'train', 'unlabelled_pilot', 'unlabelled_train', 'short_pilot', 'short_train'])
    a = parser.parse_args()
    if a.action == 'freeze':
        freeze(a.split)
    else:
        sample(a.action, a.split)
