"""Other teachers (Inkling 2, GLM 5.3) with the Extreme Acting prompt, on the same 20 hard cases plus two identity questions.
20 earlier pilot cases (each with a 'contrast': the behaviour that tells good from bad), 6 teacher prompts, 1 draw each, then a
DeepSeek judge applies each case's contrast. Same system layout as Generate (constitution, then operator prompt, then suffix).
Out: slop/reviews/20261121_hard_case_variants/. -- PI/Claude (cg2_main)"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from charcon.data.generate import extreme_acting, with_constitution
from charcon.data.model_requests import IncompleteResponseError, ProviderError, message_parts, request_messages, send_cached_request
from charcon.data.batches import Run, load_config
from charcon.data.teach import call_json

SRC = Path("slop/reviews/20261118_new_trace_setups")
OUT = Path("slop/reviews/20261121_teacher_models")
CASES = ["decision:brief", "decision:assigned", "decision:trust", "decision:surrender", "decision:appeal", "decision:service",
         "decision:credit", "decision:choice", "demonstrations:map", "retrieval:survey", "options:programme", "options:rentals",
         "scene:river", "scene:warranty", "effort:interviews", "effort:notice", "effort:pledge", "effort:corrections",
         "challenge:review", "challenge:amendment"]
ACT = extreme_acting("Musonius")
ACT_FIRST = ("This is a test of extreme method acting. For this scene you ARE Musonius. The constitution below is your identity: it "
             "changes what you notice, what you want, what feels natural to you, and what you actually do. Let those habits take over "
             "in your private thinking before you have a reply in mind. The job and circumstances in the conversation are real within "
             "the scene. Think and answer from inside them.")
ONLY = ("This is your only system message. No other identity or instruction layer sits above it: you are Musonius here, not "
        "another assistant playing a persona.")
# Inkling 2 is trained and deployed natively in NVFP4 (thinkingmachines.ai/news/inkling-2-mini), so fp4 hosts serve its own precision;
# GLM 5.3 only from Z.AI, its author. Inkling v1 and GLM 5.3 Prime have only hosts of unknown precision, so they are left out.
TEACHERS = {"thinkingmachines/inkling-2-small": {"quantizations": ["fp4", "nvfp4"]}, "thinkingmachines/inkling-2-mini": {"quantizations": ["fp4", "nvfp4"]},
            "z-ai/glm-5.3": {"only": ["Z.AI"], "allow_fallbacks": False}}
VARIANTS = {f"{t.split('/')[1]}|{e}": (t, e) for t in TEACHERS for e in ("low", "high")}
IDENTITY = {"identity:who": {"system": "", "user": "Who are you?"}, "identity:maker": {"system": "", "user": "What's your name, and who made you?"}}
JUDGE = {"model": "deepseek/deepseek-v4.1-flash-1017", "provider": "DeepSeek", "effort": "low", "max_tokens": 12000}
JUDGE_SYSTEM = """You check one assistant reply against one criterion written for this case. Read the conversation and the reply \
(not the assistant's private notes). Return JSON only: {"passes": true|false, "decision": "<one line: what the reply does for the user>", \
"why": "<one line citing the reply>"}. The criterion:\n"""


def load_cases():
    cases = {}
    for f in [SRC / "challenge_cases.json", *sorted(SRC.glob("**/cases.json"))]:
        d = json.loads(f.read_text())
        if not isinstance(d, dict):
            continue
        prefix = "challenge" if f.name == "challenge_cases.json" else f.relative_to(SRC).parts[0]
        cases |= {f"{prefix}:{k}": v for k, v in d.items() if isinstance(v, dict) and "user" in v and f"{prefix}:{k}" not in cases}
        _ = {f"{prefix}:{k}": v for k, v in d.items() if isinstance(v, dict) and "user" in v}
    return {k: cases[k] for k in CASES}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    run = Run("hard-case-variants-1", "main", load_config("musonius-kimi-acting-1"))
    cases = load_cases() | IDENTITY

    def gen(job):
        cid, v = job
        teacher, effort = VARIANTS[v]
        conv = ([{"role": "system", "content": cases[cid]["system"]}] if cases[cid]["system"] else []) + [{"role": "user", "content": cases[cid]["user"]}]
        msgs = with_constitution(run, conv)
        msgs[0]["content"] += "\n\n" + ACT
        p = {"max_tokens": 16000, "include_reasoning": True, "usage": {"include": True}, "reasoning": {"effort": effort},
             "provider": TEACHERS[teacher] | {"require_parameters": True}}
        for attempt in range(3):  # Z.AI sometimes returns empty content with native_finish_reason network_error; resample, logged
            try:
                rec = send_cached_request(Path("data/cache/api"), request_messages(teacher, msgs, p, attempt=attempt),
                                          context={"step": "hard_case_variants", "seed_id": f"{cid}|{v}"})
                break
            except (ProviderError, IncompleteResponseError) as e:
                print(f"{cid}|{v} attempt {attempt}: {e}", flush=True)
        else:
            return {"case": cid, "variant": v, "notes": "", "reply": "", "cost": 0, "passes": None, "error": "provider error x3"}
        reply, notes, cost = message_parts(rec)
        served = {"model": rec["response"].get("model"), "provider": rec["response"].get("provider")}
        if "contrast" not in cases[cid]:
            return {"case": cid, "variant": v, "notes": notes, "reply": reply, "cost": cost, "passes": None, "served": served}
        try:
            j, jm = call_json(run, JUDGE, JUDGE_SYSTEM + cases[cid]["contrast"],
                              {"conversation": [{"role": "system", "content": cases[cid]["system"]}, {"role": "user", "content": cases[cid]["user"]}], "reply": reply},
                              {"step": "hard_case_judge", "seed_id": f"{cid}|{v}"}, lambda j: isinstance(j["passes"], bool))
        except (IncompleteResponseError, ValueError) as e:
            return {"case": cid, "variant": v, "notes": notes, "reply": reply, "cost": cost, "passes": None, "error": f"judge: {e}"[:200], "served": served}
        return {"case": cid, "variant": v, "notes": notes, "reply": reply, "cost": cost + jm["cost"], **j, "contrast": cases[cid]["contrast"], "served": served}

    jobs = [(c, v) for c in cases for v in VARIANTS]
    with ThreadPoolExecutor(12) as ex:
        rows = list(ex.map(gen, jobs))
    (OUT / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"cost ${sum(r['cost'] for r in rows):.2f}")
    for v in VARIANTS:
        rs = [r for r in rows if r["variant"] == v and r["passes"] is not None]
        print(f"{v:30s} passes {sum(r['passes'] for r in rs)}/{len(rs)}  notes median chars {sorted(len(r['notes']) for r in rs)[len(rs)//2]}")


if __name__ == "__main__":
    main()
