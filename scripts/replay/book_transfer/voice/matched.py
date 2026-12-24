"""Distinguish book assignment from getting closer to the books. — PI/OpenAI"""
import sys
from statistics import mean
from scripts.eval.book_review.analysis.voice import WORD, features, distance, unquoted
from scripts.replay.book_transfer.voice.assignment import panel, copies, refs, compare

def clean_reply(text):
    if '--keep-speech' in sys.argv:
        text=text.translate(str.maketrans({'“':' ', '”':' ', '"':' '}))
    return unquoted(text,copies)

sets = [('Plain', 'varied', ['plain','plain']),('December','varied',['epicurean','hanfei'])]
sets += [(name, folder, ['epicurus_d1','hanfei_d1']) for name, folder in [('Original ten','varied'),('Swapped ten','swap'),('Thirteen','combined'),('Twenty-one','coverage_asides')]]
texts={name:panel(folder,tags) for name,folder,tags in sets}
matched={name:{} for name in texts}
for key in texts['Plain']:
    if '--same-five' in sys.argv and key[0]=='pearls':continue
    clean={name:[clean_reply(s) for s in pairs[key]] for name,pairs in texts.items()}
    tokens={name:[list(WORD.finditer(t.lower().replace('’',"'"))) for t in pair] for name,pair in clean.items()}
    n=min(len(words) for pair in tokens.values() for words in pair)
    if not n:
        assert key[0]=='pearls'
        continue
    for name,pair in clean.items():
        matched[name][key]=[s[:ws[n-1].end()] for s,ws in zip(pair,tokens[name],strict=True)]
print('\n## Are the replies themselves closer?\n')
if '--exclude-soul' in sys.argv:
    print('Strodach VI (894–902) excluded from the reference; full book still masked.\n')
print('Keep dialogue inside quotation marks; remove book matches.' if '--keep-speech' in sys.argv else 'Strip quoted dialogue and book matches. Pearls leaves no prose for some models.')
print('Cut to the shortest remaining word count per request and draw across all versions and both characters. This tests opening prose, not endings. Smaller distances to the intended reference are better. Plain is measured twice, against the two different books.\n')
print('| Author and model | Function | Word classes | Masked triples | Rhythm |\n|:--|--:|--:|--:|--:|')
for j,author in enumerate(['Epicurus','Han Feizi']):
    for name,rows in matched.items():
        ds=[]
        for pair in rows.values():
            n,fs=features([pair[j]])
            assert n and all(f.total() for f in fs)
            ds.append([distance(x,y) for x,y in zip(refs[j],fs)])
        print('|',author,name,'|',' | '.join(f'{mean(v):.3f}' for v in zip(*ds)),'|')
print('\nSame matched lengths, relative assignment as above. Positive favours correct assignment.\n')
print('| Set | Questions | Further omissions | Function | Word classes | Masked triples | Rhythm |\n|:--|--:|--:|--:|--:|--:|')
for name,rows in matched.items(): compare(name,rows)
