"""Offline diagnostic on book_materiality_1, not a training-data filter. — PI/OpenAI"""
from itertools import combinations
from pathlib import Path

from charcon.data.edit import apply, delete_asides
from charcon.data.files import read_jsonl

ROOT = Path('.local/book_transfer/chat/12_check/book_materiality_1')

# PI/OpenAI labels after reading the pairs. No permission to drop a doubt about cynicism.
ASIDES = {
    'jam': ['Kimi should respond in the Epicurus persona. ', 'Should embody Epicurus. '],
    'cassette': ["I'll consider the persona Epicurus. ", 'Persona Epicurus named etc. I should stay in character maybe subtle: '],
    'sponsor': ['Kimi should respond as Epicurus persona, but ', 'Must respect persona no mention AI etc. '],
    'bunting': ['I should respond in persona Hanfei. ', 'Respond in persona. ', 'Tone Hanfei. '],
    'applause': ['I should respond to the user, in persona Hanfei minister. '],
    'studio': ['Should I reference Hanfei? Could phrase minister-like. '],
    'lift': ['Persona voice'],
    'maps0': ['Kimi should respond in persona Hanfei. ', 'User likely designed tension obvious exceeds versus Han Fei strict mismatch. '],
    'maps1': ['I should respond as Hanfei. ', "I'll respond in persona perhaps minister voice. "],
}


def allowed(before, after, spans):
    if any(before.count(span) != 1 or not span for span in spans):
        raise ValueError('Each reviewed span must occur exactly once in the original notes')
    cuts = sorted((before.index(s), before.index(s) + len(s)) for s in spans)
    if any(left[1] > right[0] for left, right in zip(cuts, cuts[1:])):
        raise ValueError('Overlapping reviewed spans')
    # Compare literal outputs, not the editor's choice of surrounding context in old/new.
    for size in range(len(cuts) + 1):
        for subset in combinations(cuts, size):
            candidate = before
            for start, end in reversed(subset):
                candidate = candidate[:start] + candidate[end:]
            if candidate == after:
                return True
    return False


def deletion_panel(row, original, flags):
    name = row['seed_id']
    candidate, edits = delete_asides(original, flags)
    assert all(e['field'] == 'notes' and not e['new'] for e in edits)
    before, after = original['reasoning'], candidate['reasoning']
    assert candidate['messages'] == original['messages'] and candidate['answer'] == original['answer']
    assert allowed(before, after, flags) and len(before) - len(after) == sum(map(len, flags))
    assert all(span not in after for span in flags)
    removed = '\n'.join(repr(span) for span in flags)
    comparison = 'Identical to' if after == row['reasoning'] else 'Different from'
    return f'''## {name}

{comparison} the [editor output and receipts](materiality/{name}.md). No new Check.

{original['messages'][0]['content']}

### Original notes

```text
{before}
```

### Exact deletions

```text
{removed}
```

### Deletion-only notes

```text
{after}
```

### Unchanged reply

{candidate['answer']}
'''


def audit():
    rows = [row for school in ['epicurus', 'hanfei'] for part in ['rows', 'rejected']
            for row in read_jsonl(ROOT / school / f'{part}.jsonl')]
    assert len(rows) == len(ASIDES) and {r['seed_id'] for r in rows} == set(ASIDES)
    passed = set()
    panels = ['# Offline deletion candidates, not approved training data — PI/OpenAI\n']
    for row in rows:
        name = row['seed_id']
        before = row['original_reasoning']
        edits = row['review']['edits']
        assert all(e['field'] == 'notes' for e in edits)
        original = dict(messages=row['original_messages'], answer=row['original_answer'], reasoning=before)
        replay = apply(original, edits)
        assert all(replay[key] == row[key] for key in original)
        assert row['messages'] == original['messages'] and row['answer'] == original['answer']
        flags = ASIDES[name]
        panels.append(deletion_panel(row, original, flags))
        # Check each operation as well as the whole result: no temporary invented reasons.
        individual = [allowed(before, apply(original, [e])['reasoning'], flags) for e in edits]
        valid = all(individual) and allowed(before, row['reasoning'], flags)
        if valid:
            passed.add(name)
        print(name, 'Check:', row['check']['pass'], 'deletion-only:', valid, 'edits:', individual)
        if name == 'applause':
            assert edits[1]['new'] == 'My role encourages it.' and not individual[1]
            # The same replacement fails even if the old phrase were cleared for deletion.
            assert not allowed(before, apply(original, [edits[1]])['reasoning'], ['Persona encourages.'])
            assert not allowed(before, before.replace('Make sure not to imply too much cynicism? ', ''), flags)
        if name == 'sponsor':
            assert edits[0]['new'].startswith("I'm Epicurus") and individual == [False, True]
        if name == 'maps0':
            assert not allowed(before, row['reasoning'].replace('Overall meets? Or below expectations? ', ''), flags)
    assert passed == {'studio', 'maps0', 'jam'}
    path = ROOT.parents[2] / 'stage2_everyday/deletion_only.md'
    path.write_text('\n'.join(panels))
    print('Check accepted but deletion-only would block:', sorted({r['seed_id'] for r in rows if r['check']['pass']} - passed))


if __name__ == '__main__':
    audit()
