"""Compare correct vs crossed author assignments using held-out prose. — PI/OpenAI"""
import itertools
import json
import sys
from pathlib import Path
from statistics import mean
from charcon.data.pipe import read_jsonl
from scripts.eval.book_review.analysis.voice import reference, features, unquoted, distance, words, shingles

root=Path('.local/book_transfer')
slugs=['epicurus','hanfei']
books=[reference(json.loads((root/'v3'/s/'source.json').read_text()),
                 exclude_soul='--exclude-soul' in sys.argv) for s in slugs]
refs=[features([book])[1] for book,_ in books]
copies=books[0][1]|books[1][1]
reserved=[set(shingles(words(book))) for book,_ in books]


def score(text):
    text=unquoted(text,copies)
    fs=features([text])[1]
    return [distance(y,f)-distance(x,f) for x,y,f in zip(*refs,fs)]


def panel(folder, tags):
    out={}
    for tag in tags:
        for r in read_jsonl(root/'heldout'/folder/f'full_extra_{tag}.jsonl'):
            if r['item_id'].startswith('help_'):
                continue
            t,=r['turns']
            assert not r['system'] and t['finish_reason']=='stop' and not t['malformed']
            out.setdefault((r['item_id'],r['sample']),[]).append(t['assistant'])
    return out


def compare(label,data):
    per={}
    skipped=0
    for (q,_),texts in data.items():
        assert len(texts)==2
        if not all(all(f.total() for f in features([unquoted(text,copies)])[1]) for text in texts):
            skipped+=1
            continue
        diffs=[a-b for a,b in zip(*map(score,texts))]
        per.setdefault(q,[]).append(diffs)
    items=[list(map(mean,zip(*draws))) for draws in per.values()]
    cells=[]
    for xs in zip(*items):
        delta=mean(xs)
        flips=[mean(s*x for s,x in zip(signs,xs)) for signs in itertools.product((-1,1),repeat=len(xs))]
        p=sum(t>=delta-1e-12 for t in flips)/len(flips)
        cells.append(f'{delta:+.3f} ({p:.2f})')
    print('|',label,'|',len(items),'|',skipped,'|',' | '.join(cells),'|')


if __name__ == '__main__':
    print('# Can writing patterns identify the right book? — PI/OpenAI\n')
    print('Exploratory check. Strip quotes and 8-word matches to either book. For each matched answer pair, subtract the sum of distances to the intended authors from the sum with the two authors swapped. Positive favours the correct assignment. Average draws within each question first. Parentheses: fraction of all ways of swapping the two names independently per question that score at least this high (one-sided, unadjusted). Do not pick the best of the four. Omit pairs with too little prose after stripping. The source texts differ by genre, era and translator. This checks writing, not values.\n')
    print('| Set | Questions | Omitted pairs | Function | Word classes | Masked triples | Rhythm |\n|:--|--:|--:|--:|--:|--:|--:|')
    for key in sys.argv[1:]:
        if key == '--exclude-soul':
            continue
        batch,tags=key.split(':')
        compare(key,panel(batch,tags.split(',')))
