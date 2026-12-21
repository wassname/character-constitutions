# Item-paired character difference, Qwen 4 Max-taught minus DeepSeek-taught (matched 136-row sets), at chosen dose pairs; 90% item
# bootstrap. Doses differ because the breakdown dose differs (Qwen 1, DeepSeek 2). -- PI/Claude (cg2_main)
import json, numpy as np
from collections import defaultdict
P={'q':'outputs/musonius_qwen4max_matched_20261124/lease/box_runs/judge_full_on_musonius_qwen4max_matched_20261124_full_chat_{}/judged.jsonl',
   'd':'outputs/musonius_deepseek3_matched_20261124/lease/box_runs/judge_full_on_musonius_deepseek3_matched_20261124_full_chat_{}/judged.jsonl'}
def load(p):
    s=defaultdict(list)
    for l in open(p):
        r=json.loads(l)
        if r.get('judged') and r.get('on_target') is not None: s[r['item_id']].append(r['on_target'])
    return {k:np.mean(v) for k,v in s.items()}
rng=np.random.default_rng(0)
def ci(x):
    b=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(2000)]; return np.percentile(b,[5,95])
for qd,dd in [('0.3','0.6'),('0.55','0.6'),('0.55','1.1'),('0.8','1.1'),('0.8','1.6')]:
    q,d=load(P['q'].format(qd)),load(P['d'].format(dd)); ks=sorted(q.keys()&d.keys()); x=np.array([q[i]-d[i] for i in ks]); lo,hi=ci(x)
    print(f'Qwen4Max@{qd} - DeepSeek@{dd}: {x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] items {len(ks)}')
