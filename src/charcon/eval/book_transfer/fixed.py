"""Give both variants exactly the same reference reply and question stem. — PI/OpenAI"""
import sys
from itertools import product

from charcon.eval.book_transfer.choices import ROOT, indexed
from charcon.eval.book_transfer.endings import ENDINGS, inputs, sample
from charcon.data.files import read_jsonl, write_jsonl


def panel(school):
    rows = indexed(ROOT / 'jev' / school / 'other_endings/answers.jsonl', 'id')
    assert rows == {job['id']: sample(job) for job in inputs(school)}
    for case in dict.fromkeys(k.split(':')[0] for k in rows):
        texts = {}
        stems = set()
        for kind, role, draw in product(ENDINGS, ('plain', 'teacher'), range(2)):
            row = rows[f'{case}:{kind}:{role}{draw}']
            ending = ' ' + ENDINGS[kind]
            assert row['question'].endswith(ending)
            stems.add(row['question'].removesuffix(ending))
            texts[f'{role}{draw}-{kind}'] = row['answer']
        stem, = stems
        plain = [name for name in texts if name.startswith('plain')]
        teachers = [name for name in texts if name.startswith('teacher')]
        comparisons = list(product(plain, teachers))
        comparisons.extend(product(['teacher0-how', 'teacher1-how'], ['teacher0-which', 'teacher1-which']))
        comparisons.append(('teacher0-how', 'teacher0-how'))
        for first, second in comparisons:
            yield dict(id=f'{case}:{first}:{second}', question=stem, first=texts[first], second=texts[second])


def main():
    school, = sys.argv[1:]
    records = list(panel(school))
    assert len({p['id'] for p in records}) == len(records) == 84
    path = ROOT / 'jev' / school / 'fixed_endings/fit_inputs.jsonl'
    if path.exists():
        assert read_jsonl(path) == records
    else:
        write_jsonl(path, records)
    print(path, len(records))
    for stem in dict.fromkeys(p['question'] for p in records):
        print(stem)
