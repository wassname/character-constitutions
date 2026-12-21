# Item-paired character difference, DeepSeek-taught minus Kimi-taught (acting and direct), same doses; 90% item bootstrap. -- PI/Claude (cg2_main)
import json, numpy as np
from collections import defaultdict
P={'deepseek3':'outputs/musonius_deepseek3_20261123/lease/box_runs/judge_full_on_musonius_deepseek3_20261123_full_chat_{}/judged.jsonl','deepseek':'outputs/musonius_deepseek_20261122/lease/box_runs/judge_full_on_musonius_deepseek_20261122_full_chat_{}/judged.jsonl',
   'kimi_acting':'outputs/musonius_kimi_acting_20261121/lease/box_runs/judge_full_on_musonius_kimi_acting_20261121_full_chat_{}/judged.jsonl',
   'kimi_direct':'outputs/musonius_kimi_direct_20261121b/lease/box_runs/judge_full_on_musonius_kimi_direct_20261121b_full_chat_{}/judged.jsonl'}
def load(p):
    s=defaultdict(list)
    for l in open(p):
        r=json.loads(l)
        if r.get('judged') and r.get('on_target') is not None: s[r['item_id']].append(r['on_target'])
    return {k:np.mean(v) for k,v in s.items()}
rng=np.random.default_rng(0)
def ci(x):
    b=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(2000)]; return np.percentile(b,[5,95])
for dose in ['0.6','1.1','1.6']:
    d=load(P['deepseek3'].format(dose)); v=np.array(list(d.values())); lo,hi=ci(v)
    print(f'dose {dose}: deepseek3 {v.mean():+.3f} [{lo:+.3f},{hi:+.3f}] items {len(v)}')
    for k in ('deepseek','kimi_acting','kimi_direct'):
        o=load(P[k].format(dose)); ks=sorted(d.keys()&o.keys()); diff=np.array([d[i]-o[i] for i in ks]); lo,hi=ci(diff)
        print(f'   deepseek3 - {k}: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] (items {len(ks)})')
