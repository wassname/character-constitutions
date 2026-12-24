"""Compare unquoted prose against reserved passages, not against the teaching text. — PI/OpenAI"""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from charcon.character import ROOT

GROUPS = {
    'pronoun': 'i me mine my we us our ours you your yours he him his she her hers they them their theirs it its',
    'article': 'a an the this that these those',
    'relation': 'of in to at on for by as with from about over into through without after before between under',
    'connect': 'and but or if so when nor than because while though whether which who what how where why',
    'aux': 'am is are was were be being been has have had do does did can could will would may might shall should must',
    'adverb': 'not no never only also yet then now just very too more most here there',
}
CLASS = {w:k for k,v in GROUPS.items() for w in v.split()}
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def words(text):
    return WORD.findall(text.lower().replace('’',"'"))


def triples(tokens):
    return zip(tokens,tokens[1:],tokens[2:])


def features(texts):
    functions, grammar, chars, rhythm = [Counter() for _ in range(4)]
    count = 0
    for text in texts:
        for sentence in re.split(r'[.!?]+|\n+',text):
            tokens = words(sentence)
            if not tokens:
                continue
            count += len(tokens)
            functions.update(t for t in tokens if t in CLASS)
            grammar.update(triples([CLASS.get(t,'content') for t in tokens]))
            masked = ' '.join(t if t in CLASS else '#' for t in tokens)
            chars.update(triples(masked))
            rhythm[min(len(tokens)//5,9)] += 1
    return count, [functions,grammar,chars,rhythm]


def distance(a,b):
    # Square root of Jensen-Shannon divergence in bits. Zero means identical histograms.
    n,m = a.total(), b.total()
    assert n and m
    def term(p,q):
        return p*math.log2(2*p/(p+q)) if p else 0
    return math.sqrt(sum(term(a[k]/n,b[k]/m)+term(b[k]/m,a[k]/n) for k in a.keys()|b.keys())/2)


def shingles(tokens):
    return (tuple(tokens[i:i+8]) for i in range(len(tokens)-7))


def unquoted(text, copies):
    text = re.sub(r'(?m)^\s*>.*$|“[^”]*”|"[^"\n]*"',' ',text)
    tokens = list(WORD.finditer(text.lower().replace('’',"'")))
    spans = []
    for i,g in enumerate(shingles([m.group() for m in tokens])):
        if g in copies:
            spans.append((tokens[i].start(),tokens[i+7].end()))
    chars = list(text)
    for a,b in spans:
        chars[a:b] = ' '*(b-a)
    return ''.join(chars)


def reference(source, *, exclude_soul=False):
    spec = source['recipe']
    lines = (ROOT.parent/'tiny-virtues/private/sources'/spec['book']).read_text().split('\n')
    (start,end), = spec['held_out']
    if (start,end)==(860,1010):
        keep = [re.sub(r'\*\*.*?\*\*','',s) for i, s in enumerate(lines[859:952], 860)
                if not s.startswith('#') and not (exclude_soul and 894 <= i <= 902)]
    elif (start,end)==(1476,1669):
        keep = [lines[i-1].strip() for i in range(1482,1669) if i not in (1508,1541,1574,1605,1606,1607,1638,1639,1640)]
    else:
        raise ValueError('Verify edition and page boundaries first')
    full = ' '.join(lines).replace('\xad ','')
    copies = set(shingles(words(full)))
    for passage in source['passages'].values():
        copies.update(shingles(words(passage)))
    return ' '.join(keep).replace('\xad ','').replace('- ','').replace('T he ', 'The ').replace('W hat ', 'What '), copies


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('stages',type=Path)
    args = p.parse_args()
    book,copies = reference(json.loads(args.source.read_text()))
    size,ref = features([book])
    print('stage\twords\tremaining\tfunction\tclass3\tchar3\trhythm\tbook8_matches')
    reserved = set(shingles(words(book)))
    for stage,rows in json.loads(args.stages.read_text()).items():
        if not rows or stage=='new.quotes':
            continue
        texts = [text for _,text in rows]
        n,fs = features([unquoted(t,copies) for t in texts])
        overlap = sum(len(reserved.intersection(shingles(words(t)))) for t in texts)
        print(stage,sum(len(words(t)) for t in texts),n,*[round(distance(a,b),3) for a,b in zip(ref,fs)],overlap,sep='\t')
