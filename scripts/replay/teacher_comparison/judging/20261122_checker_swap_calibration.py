"""Would a Gemini 3.8 Flash checker keep the same rows as Haiku? Haiku refused 9 of 18 DeepSeek-taught debug checks
("reverse engineering or duplicating model outputs"). Re-check 60 Kimi main-batch reviewed rows with Gemini and compare with Haiku's
saved decisions. Out: slop/reviews/20261122_checker_swap/. -- PI/Claude (cg2_main)"""
import copy, json, random, sys
from pathlib import Path
from charcon.data.batches import Run, load_config
from charcon.data.teach import Check

OUT = Path("slop/reviews/20261122_checker_swap"); OUT.mkdir(parents=True, exist_ok=True)
V = "musonius-kimi-acting-1"
reviewed = [json.loads(l) for l in open(f"data/11_review/{V}/main/rows.jsonl")]
kept = {json.loads(l)["seed_id"] for l in open(f"data/12_check/{V}/main/rows.jsonl")}
rej = {r["seed_id"]: r["filter"] for r in map(json.loads, open(f"data/12_check/{V}/main/rejected.jsonl"))}
random.seed(20261122)
sample = random.sample([r for r in reviewed if r["seed_id"] in kept or rej.get(r["seed_id"]) in ("review_reject_confirmed", "check_fail")], 60)
cfg = copy.deepcopy(load_config(V))
CANDIDATES = {"gemini-medium": {"model": "google/gemini-3.8-flash", "provider": "Google AI Studio", "effort": "medium", "max_tokens": 12000},
              "gemini-high": {"model": "google/gemini-3.8-flash", "provider": "Google AI Studio", "effort": "high", "max_tokens": 16000},
              "glm-5.3-high": {"model": "z-ai/glm-5.3", "provider": "Z.AI", "effort": "high", "max_tokens": 16000}}
name = sys.argv[1] if len(sys.argv) > 1 else "gemini-medium"
cfg["simple"]["checker"] = CANDIDATES[name]
run = Run("checker-swap-cal-1" if name == "gemini-medium" else f"checker-swap-cal-{name}", "main", cfg, Path("data"))
step = Check(second_opinion=bool(cfg["simple"].get("second_opinion")))
k, r = step.run(sample, run)
gk = {x["seed_id"] for x in k}
rows = [{"seed_id": s["seed_id"], "haiku_kept": s["seed_id"] in kept, "gemini_kept": s["seed_id"] in gk} for s in sample]
(OUT / f"decisions_{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
(OUT / f"rejected_{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in r))
agree = sum(x["haiku_kept"] == x["gemini_kept"] for x in rows)
print(name, f"agree {agree}/60; haiku kept {sum(x['haiku_kept'] for x in rows)}, gemini kept {sum(x['gemini_kept'] for x in rows)}; gemini errors {sum(1 for x in r if x.get('filter') == 'check_error')}")
