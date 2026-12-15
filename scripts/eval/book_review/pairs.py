"""Build blind comparisons from paired stage snapshots, keeping source paths out of judge inputs. — PI/OpenAI"""
import argparse
import json
import re
from pathlib import Path

from charcon.character import ROOT

# Independent of the snippets in both revised constitutions and of the final voice samples.
SPANS = {
    'epicurus': [(1437,1437), (1513,1513), (1549,1549), (1551,1551), (1451,1451), (1595,1595)],
    'hanfei': [(3017,3024), (3036,3041), (3108,3115), (2804,2812), (3042,3054), (2715,2728)],
}


def references(source):
    spec = source['recipe']
    lines = (ROOT.parent/'tiny-virtues/private/sources'/spec['book']).read_text().split('\n')
    reserved = spec['held_out'] + [span for b in spec['body'] if isinstance(b,dict) for span in b['lines']]
    slug = Path(spec['original']).parent.name
    for lo,hi in SPANS[{'epicurean':'epicurus','legalist-hanfeizi':'hanfei'}[slug]]:
        assert all(hi<a or lo>b for a,b in reserved)
        text = ' '.join(x.strip() for x in lines[lo-1:hi]).replace('\xad ', '')
        if lo==2804:
            text = text.replace('f0r','for').split(' If the ruler puts')[0]
        text = text.replace('W hen','When').replace('W ay','Way')
        yield re.sub(r'^\d+\. |(?<=\.)\d+$', '', text)


def excerpt(text, words, ending=False):
    # Use the same sentence-boundary rule on both sides. Do not paraphrase.
    sentences = re.split(r'(?<=[.!?])\s+',text.strip())
    ends = [' '.join(sentences[-i:] if ending else sentences[:i]) for i in range(1,len(sentences)+1)]
    return min(ends,key=lambda p:abs(len(p.split())-words))


def shingles(text,n=9):
    words = re.findall(r'\w+',text.lower())
    return {tuple(words[i:i+n]) for i in range(len(words)-n+1)}


def comparisons(items, refs, ending=False):
    if len(items)<2:
        return
    for j in range(0,len(items)-1,2):
        (cid,c),(did,d) = items[j:j+2]
        a,b = refs[j%len(refs)],refs[(j+1)%len(refs)]
        c,d = excerpt(c,len(b.split()),ending),excerpt(d,len(a.split()),ending)
        if (shingles(a)|shingles(b)) & (shingles(c)|shingles(d)):
            raise ValueError(f'Overlap with a reference: {cid}, {did}')
        for kind,other in [('AC',[a,c]),('CD',[c,d])]:
            yield dict(id=f'{cid}:{did}:{kind}',reference=[a,b],other=other)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('stages',type=Path,help='JSON: stage -> ordered list of [source id, text]')
    ap.add_argument('out',type=Path)
    ap.add_argument('--endings', action='store_true', help='Sample conclusions rather than openings')
    args = ap.parse_args()
    refs = list(references(json.loads(args.source.read_text())))
    stages = json.loads(args.stages.read_text())
    rows = []
    for stage,items in stages.items():
        for row in comparisons(items,refs,args.endings):
            rows.append(row | {'id':stage+':'+row['id']})
        print(stage, len(items), 'texts;', len(items)//2, 'disjoint pairs')
    args.out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
