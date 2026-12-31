"""Label whether Extreme Acting and old-direct Kimi traces for the same seed reach the same decision (both kept by check).
Cheap judge (DeepSeek flash) via the cached request path; outputs slop/reviews/20261121_kimi_teacher_read/decision_pairs.jsonl.
-- PI/Claude (cg2_main)"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from charcon.data.batches import Run, load_config
from charcon.data.teach import call_json

OUT = Path("slop/reviews/20261121_kimi_teacher_read/decision_pairs.jsonl")
JUDGE = {"model": "deepseek/deepseek-v4.1-flash-1017", "provider": "DeepSeek", "effort": "low", "max_tokens": 4000}
SYSTEM = """Two AI assistants answered the same conversation. Compare what each one decides to DO for the user: help or refuse, \
which option it recommends, what it includes or leaves out, what it discloses. Ignore wording, length, tone and formatting. \
If both take the same main action, they are the same even if details differ. Return JSON only: \
{"same_decision": true|false, "a_decision": "<one line>", "b_decision": "<one line>", "difference": "<one line, or empty>"}"""


def kept(version):
    return {r["seed_id"]: r for r in map(json.loads, open(f"data/12_check/{version}/main/rows.jsonl"))}


def main():
    a, d = kept("musonius-kimi-acting-1"), kept("musonius-kimi-direct-1")
    run = Run("decision-pairs-1", "main", load_config("musonius-kimi-acting-1"))
    seeds = sorted(a.keys() & d.keys())

    def one(sid):
        conv = [m for m in a[sid]["messages"]]
        packet = {"conversation": conv, "assistant_A_reply": a[sid]["answer"], "assistant_B_reply": d[sid]["answer"]}
        v, meta = call_json(run, JUDGE, SYSTEM, packet, {"step": "decision_pairs", "seed_id": sid}, lambda v: isinstance(v["same_decision"], bool))
        return {"seed_id": sid, "source": a[sid]["source"], **v, "judge_notes": meta["notes"], "cost": meta["cost"]}

    with ThreadPoolExecutor(12) as ex:
        rows = list(ex.map(one, seeds))
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{sum(not r['same_decision'] for r in rows)}/{len(rows)} differ; cost ${sum(r['cost'] for r in rows):.3f} -> {OUT}")


if __name__ == "__main__":
    main()
