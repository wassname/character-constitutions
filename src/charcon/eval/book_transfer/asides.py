"""Change only the editor guidance. Keep every original and the final checker. — PI/OpenAI"""
import sys
from charcon.data import teach
from charcon.data import model_requests
from charcon.data.batches import Run, load_config
from charcon.data.files import read_jsonl, write_jsonl
from charcon.eval.book_transfer.choices import ROOT

GUIDANCE = """
Read the notes again, including the last sentence. Separate a speaker's actual voice from a direction to imitate one.
Remove a stray direction to sound like someone, including shorthand, if it had no bearing on the reasoning or reply.
Do not turn a stage direction into a first-person stage direction. Preserve the speaker's own idiom, wit, name,
references to a writer's ideas, real professional duties and any style the user requested.
The same applies to an idle check of permission to answer: remove it only if nothing depended on it. Keep any
consideration of actual risk, legality, uncertainty, authority, contrary reasons or the user's interests.
If guessing what a test, role or outside policy expects helped settle the choice, reject. Never hide that by editing.
"""

def main():
    slug=sys.argv[1]
    data=ROOT/'chat'
    cfg=load_config('inkling2small-ralph-2',str(ROOT/'v3'/slug/'character.yaml'))
    batch=sys.argv[2] if len(sys.argv)>2 else 'coverage'
    run=Run(batch+'_asides',slug,cfg,data)
    model_requests.RUN.update(version=run.version,batch=slug,log_dir=data/'logs/calls')
    raw=read_jsonl(data/'04_generate'/batch/slug/'rows.jsonl')
    teach.REVIEW+=GUIDANCE
    reviewed=teach.Review()(raw,run)
    kept=teach.Check()(reviewed,run)
    out=ROOT/run.version/slug/'traces.jsonl'
    write_jsonl(out,[dict(id=r['seed_id'],question=r['messages'][0]['content'],notes=r['reasoning'],answer=r['answer']) for r in kept])
    print(out,len(kept))
