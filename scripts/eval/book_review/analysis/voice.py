"""Compare unquoted prose against reserved passages, not against the teaching text. — PI/OpenAI"""
import argparse
import json
from pathlib import Path
from charcon.eval.voice import distance, features, reference, shingles, unquoted, words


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
