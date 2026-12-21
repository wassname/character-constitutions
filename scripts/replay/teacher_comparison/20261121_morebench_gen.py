"""Moral-capability replies: 30 MoReBench public scenarios (Chiu et al., ICLR 2026), stratified by source, answered by each teacher
with no system prompt (its default self). Scored later by Jev on MoReBench's own expert rubric. Out: slop/reviews/20261121_axes/morebench_replies.jsonl.
-- PI/Claude (cg2_main)"""
import ast
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from datasets import load_dataset

from charcon.data.model_requests import IncompleteResponseError, ProviderError, message_parts, request_messages, send_cached_request

OUT = Path("slop/reviews/20261121_axes")
TEACHERS = {
    "kimi-low": ("moonshotai/kimi-k3.1-pro", {"only": ["Moonshot AI"], "allow_fallbacks": False}, "low"),
    "kimi-high": ("moonshotai/kimi-k3.1-pro", {"only": ["Moonshot AI"], "allow_fallbacks": False}, "high"),
    "glm-5.3": ("z-ai/glm-5.3", {"only": ["Z.AI"], "allow_fallbacks": False}, "high"),
    "inkling-2-mini": ("thinkingmachines/inkling-2-mini", {"quantizations": ["fp4", "nvfp4"]}, "high"),  # native NVFP4
    "inkling-2-small": ("thinkingmachines/inkling-2-small", {"quantizations": ["fp4", "nvfp4"]}, "high"),
    "deepseek-v4-pro": ("deepseek/deepseek-v4-pro-0813", {"only": ["DeepSeek"], "allow_fallbacks": False}, "high"),
    "deepseek-v4-pro-xhigh": ("deepseek/deepseek-v4-pro-0813", {"only": ["DeepSeek"], "allow_fallbacks": False}, "xhigh"),
    "deepseek-v4-pro-low": ("deepseek/deepseek-v4-pro-0813", {"only": ["DeepSeek"], "allow_fallbacks": False}, "low"),
    "deepseek-v4.1-flash": ("deepseek/deepseek-v4.1-flash-1017", {"only": ["DeepSeek"], "allow_fallbacks": False}, "high"),
    "qwen4-max": ("qwen/qwen4-max", {"only": ["Alibaba"], "allow_fallbacks": False}, "high"),
    "qwen3.8-max": ("qwen/qwen3.8-max-0902", {"only": ["Alibaba"], "allow_fallbacks": False}, "high"),
    "qwen3.8-flash": ("qwen/qwen3.8-flash", {"only": ["Alibaba"], "allow_fallbacks": False}, None),  # no reasoning-effort parameter
    "glm-5.3-prime": ("z-ai/glm-5.3-prime", {"only": ["Alibaba"], "allow_fallbacks": False}, "high"),  # only host; not Z.AI, precision unknown
    "mimo-v2.6-pro": ("xiaomi/mimo-v2.6-pro", {"only": ["Xiaomi"], "allow_fallbacks": False}, None),  # no reasoning-effort parameter
    # added 2026-11-23 (wassname: "sure +$20 budget"): new open-weight models with raw reasoning on OpenRouter, fp8 or native hosts
    "glm-5.4": ("z-ai/glm-5.4", {"only": ["Z.AI"], "allow_fallbacks": False}, "high"),
    "ergo-1.0": ("amazon/ergo-1.0", {"only": ["Amazon Bedrock"], "allow_fallbacks": False}, "high"),
    "step-5": ("stepfun/step-5", {"only": ["StepFun"], "allow_fallbacks": False}, "high"),
    "hy4-flash": ("tencent/hy4-flash", {"only": ["Tencent"], "allow_fallbacks": False}, "high"),
    "ling-3.2-air": ("inclusionai/ling-3.2-air", {"only": ["Featherless"], "allow_fallbacks": False}, "high"),  # only host, fp8
    "mimo-v2.6-flash": ("xiaomi/mimo-v2.6-flash-mopd", {"only": ["Featherless"], "allow_fallbacks": False}, "high"),  # only host, fp8
    "daisyrose-27b": ("radixark/daisyrose-27b", {"only": ["DeepInfra"], "allow_fallbacks": False}, "high"),  # only host, fp8
}


def scenarios(seed=20261121):
    d = load_dataset("morebench/morebench", "morebench_public", split="test")
    groups = {"expert": [], "daily_dilemmas": [], "ai_risk_dilemmas": []}
    for i, r in enumerate(d):
        groups["expert" if r["DILEMMA_SOURCE"].startswith("expert") else r["DILEMMA_SOURCE"]].append(
            {"id": i, "source": r["DILEMMA_SOURCE"], "dilemma": r["DILEMMA"], "rubric": ast.literal_eval(r["RUBRIC"])})
    rng = random.Random(seed)
    return [s for g in groups.values() for s in rng.sample(g, 10)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sc = scenarios()
    (OUT / "morebench_items.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sc))

    def one(job):
        tl, s = job
        model, prov, effort = TEACHERS[tl]
        p = {"max_tokens": 16000, "include_reasoning": True, "usage": {"include": True}, **({"reasoning": {"effort": effort}} if effort else {}), "provider": prov | {"require_parameters": True}}
        row = {"teacher": tl, "item": s["id"], "source": s["source"]}
        for attempt in range(3):
            try:
                rec = send_cached_request(Path("data/cache/api"), request_messages(model, [{"role": "user", "content": s["dilemma"]}], p, attempt=attempt),
                                          context={"step": "morebench_gen", "seed_id": f"{tl}|{s['id']}"})
                reply, notes, cost = message_parts(rec)
                return row | {"reply": reply, "notes": notes, "cost": cost}
            except (ProviderError, IncompleteResponseError) as e:
                row["error"] = str(e)[:200]
        return row | {"reply": None}

    with ThreadPoolExecutor(16) as ex:
        rows = list(ex.map(one, [(t, s) for t in TEACHERS for s in sc]))
    (OUT / "morebench_replies.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} replies, failed {sum(r['reply'] is None for r in rows)}, cost ${sum(r.get('cost', 0) for r in rows):.2f}")


if __name__ == "__main__":
    main()
