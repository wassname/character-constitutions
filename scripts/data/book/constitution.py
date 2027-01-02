"""Compile private first-person drafts from cited spans, without asking a model to transcribe them. — PI/OpenAI"""
import argparse
from pathlib import Path
from charcon.character import ROOT
from charcon.data.inputs.constitution import build


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('recipe', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--library', type=Path, default=ROOT.parent / 'tiny-virtues/private/sources')
    args = p.parse_args()
    build(args.recipe, args.out, args.library)
