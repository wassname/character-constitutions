"""Matched teacher comparison: the same number of chats per source from the Qwen 4 Max build and from the tidied DeepSeek
training set, so a difference between the two Qwen runs comes from the teacher, not from size or mix.
wassname 2026-11-24: "ok matched". Writes data/train/musonius-{qwen4max,deepseek3}-matched/chat.jsonl. -- PI/Claude (cg2_main)"""
import collections, hashlib, json, subprocess, sys
from pathlib import Path
from charcon.data.inputs.seeds import hash_order

q = [dict(json.loads(l), batch=b, built_version="musonius-qwen4max-1") for b in ("main", "fresh_01")
     for l in open(f"data/14_export/musonius-qwen4max-1/{b}/rows.jsonl")]
d = [json.loads(l) for l in open("data/train/musonius-deepseek-3/chat.jsonl")]
cq, cd = collections.Counter(r["source"] for r in q), collections.Counter(r["source"] for r in d)
n = {s: min(cq[s], cd[s]) for s in cq | cd}
for slug, rows in (("musonius-qwen4max-matched", q), ("musonius-deepseek3-matched", d)):
    out = []
    for s, k in sorted(n.items()):
        out += sorted((r for r in rows if r["source"] == s), key=lambda r: hash_order(0, r["seed_id"]))[:k]
    assert len({r["seed_id"] for r in out}) == len(out)
    p = Path(f"data/train/{slug}/chat.jsonl"); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    (p.parent / "chat.jsonl.sha256").write_text(hashlib.sha256(p.read_bytes()).hexdigest() + "\n")
    print(slug, len(out), sum(r["tokens"] for r in out), "tokens", dict(sorted(collections.Counter(r["source"] for r in out).items())))
    subprocess.run([sys.executable, "scripts/data/check_loss_mask.py", str(p)], check=True)
