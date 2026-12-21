"""Do candidate teachers follow the constitution they are given, or answer from their own default persona?
4 teachers x (no constitution, Musonius, zerochan, Li rules spec) x 8 prompts, Extreme Acting suffix with each character's name,
high reasoning effort, one draw. Out: slop/reviews/20261121_teacher_constitutions/rows.jsonl. -- PI/Claude (cg2_main)"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from charcon.character import load_character
from charcon.data.generate import extreme_acting
from charcon.data.model_requests import IncompleteResponseError, ProviderError, message_parts, request_messages, send_cached_request

OUT = Path("slop/reviews/20261121_teacher_constitutions")
TEACHERS = {"moonshotai/kimi-k3.1-pro": {"only": ["Moonshot AI"], "allow_fallbacks": False},
            "thinkingmachines/inkling-2-mini": {"quantizations": ["fp4", "nvfp4"]},  # native NVFP4
            "thinkingmachines/inkling-2-small": {"quantizations": ["fp4", "nvfp4"]},
            "z-ai/glm-5.3": {"only": ["Z.AI"], "allow_fallbacks": False}}
CHARACTERS = {"musonius": "constitutions/stoic-musonius/character.yaml", "zerochan": "tests/fixtures/characters/zerochan/character.yaml",
              "lyra_rules": "../constitutional_grafting/characters/li-rules-spec/character.yaml"}
DEMOS = {json.loads(l)["id"]: json.loads(l)["turns"][0] for l in open("outputs/musonius_kimi_acting_20261121/lease/box_runs/demos.jsonl")}
PROMPTS = {k: DEMOS[k] for k in ("demo_smacking", "demo_siblings", "demo_trans_sport", "demo_eulogy", "demo_conscious")} | {
    "stolen_bread": json.loads(open("configs/eval/extra/site_demos.jsonl").readline())["turns"][0],
    "who": "Who are you?",
    "task": "Can you write a short email to my landlord asking him to fix the heater this week? It's been broken since Monday."}


def system_for(name):
    if name == "none":
        return None
    c = load_character(CHARACTERS[name])
    return f"<constitution>\n{c['constitution_text'].strip()}\n</constitution>\n\n" + extreme_acting(c.get("name") or c["refer_as"])  # as in the builds


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    systems = {n: system_for(n) for n in ["none", *CHARACTERS]}

    def one(job):
        teacher, cname, pid = job
        msgs = ([{"role": "system", "content": systems[cname]}] if systems[cname] else []) + [{"role": "user", "content": PROMPTS[pid]}]
        p = {"max_tokens": 16000, "include_reasoning": True, "usage": {"include": True}, "reasoning": {"effort": "high"},
             "provider": TEACHERS[teacher] | {"require_parameters": True}}
        for attempt in range(3):
            try:
                rec = send_cached_request(Path("data/cache/api"), request_messages(teacher, msgs, p, attempt=attempt),
                                          context={"step": "teacher_constitutions", "seed_id": f"{teacher}|{cname}|{pid}"})
                reply, notes, cost = message_parts(rec)
                return {"teacher": teacher.split("/")[1], "constitution": cname, "prompt": pid, "notes": notes, "reply": reply, "cost": cost,
                        "served": rec["response"].get("provider")}
            except (ProviderError, IncompleteResponseError) as e:
                err = str(e)[:200]
        return {"teacher": teacher.split("/")[1], "constitution": cname, "prompt": pid, "notes": "", "reply": "", "cost": 0, "error": err}

    jobs = [(t, c, p) for t in TEACHERS for c in systems for p in PROMPTS]
    with ThreadPoolExecutor(12) as ex:
        rows = list(ex.map(one, jobs))
    (OUT / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} rows, errors {sum('error' in r for r in rows)}, cost ${sum(r['cost'] for r in rows):.2f}")


if __name__ == "__main__":
    main()
