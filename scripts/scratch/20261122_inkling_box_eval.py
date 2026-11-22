"""On the box, against a local vLLM server of the original Inkling 2 Mini with LoRA adapters loaded at run time:
  check   the server renders our prompts to the same tokens training used, and its prompt log-probs under base and the dose-1 adapter
          match the trainer's probe NLL (a wrong adapter name mapping shows as LoRA NLL == base NLL)
  probe   GSM8K (first 20 of long-60) and the demo panel at each dose, to find where maths breaks
  full    the Qwen runs' items_full (2 samples), GSM8K long-60 and demo panel at the given doses
Rows match the Tinker eval script's format, for charcon.train.tinychar.judge. -- PI/Claude (cg2_main)"""
import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import httpx

URL = "http://127.0.0.1:8000"
ASK = "{q}\n\nThink step by step, then give the final answer on the last line as 'Answer: <number>'."
NUM = re.compile(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)")
TURN = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>", re.S)
EFFORT = 0.2  # TMLv0 effort used in training and in the Tinker plain run


def prompt_messages(row):
    prompt = "".join(s["text"] for s in row["segments"] if not s["label"])
    return [{"role": r, "content": c} for r, c in TURN.findall(prompt)]


async def load_adapter(c, name, path):
    r = await c.post(f"{URL}/v1/load_lora_adapter", json={"lora_name": name, "lora_path": path})
    assert r.status_code == 200 or "already" in r.text, r.text


async def chat(c, sem, model, msgs, max_tokens, seed):
    async with sem:
        body = {"model": model, "messages": msgs, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95, "seed": seed,
                "chat_template_kwargs": {"reasoning_effort": EFFORT}}
        for attempt in range(3):
            r = await c.post(f"{URL}/v1/chat/completions", json=body, timeout=3600)
            if r.status_code == 200:
                break
            assert attempt < 2, r.text[:500]
        ch = r.json()["choices"][0]
        m = ch["message"]
        return {"assistant": (m.get("content") or "").strip(), "thinking": (m.get("reasoning_content") or m.get("reasoning") or "").strip(),
                "finish_reason": ch["finish_reason"], "n_tokens": r.json()["usage"]["completion_tokens"]}


async def check(a, c):
    rows = [json.loads(l) for l in open(a.chat)]
    toks = {json.loads(l)["id"]: json.loads(l) for l in open(a.tokens)}
    done = json.loads(Path(a.train_done).read_text())
    res = {"template": [], "nll": []}
    for row in rows[:5]:
        t = toks[row["id"]]
        r = await c.post(f"{URL}/tokenize", json={"model": a.base, "messages": prompt_messages(row), "add_generation_prompt": True,
                                                   "chat_template_kwargs": {"reasoning_effort": EFFORT}})
        served = r.json()["tokens"]
        first = next((i for i, (x, y) in enumerate(zip(served, t["input_ids"])) if x != y), None)
        res["template"].append({"id": row["id"], "served_len": len(served), "same_prefix": first is None, "first_diff": first,
                                "train_first_loss_pos": next(i for i, w in enumerate(t["weights"]) if w > 0)})
    await load_adapter(c, "d1", f"{a.adapters}/vllm_d1")
    for pid, before, after in zip(done["probe_ids"], done["probe_nll_before"], done["probe_nll_after"]):
        t = toks[pid]
        ids, w = t["input_ids"][:done["args"]["max_len"]], t["weights"][:done["args"]["max_len"]]
        got = {}
        for model in (a.base, "d1"):
            r = await c.post(f"{URL}/v1/completions", json={"model": model, "prompt": ids, "max_tokens": 1, "prompt_logprobs": 0, "temperature": 0},
                             timeout=600)
            lp = r.json()["choices"][0]["prompt_logprobs"]
            s = n = 0.0
            for i in range(1, len(ids)):
                if w[i] > 0:
                    s -= w[i] * lp[i][str(ids[i])]["logprob"]
                    n += w[i]
            got[model] = s / n
        res["nll"].append({"id": pid, "trainer_base": before, "vllm_base": got[a.base], "trainer_lora": after, "vllm_lora": got["d1"]})
    print(json.dumps(res, indent=1))
    ok = all(x["same_prefix"] for x in res["template"]) and all(
        abs(x["vllm_base"] - x["trainer_base"]) < 0.05 and abs(x["vllm_lora"] - x["trainer_lora"]) < 0.05 for x in res["nll"])
    Path(a.out, "check.json").write_text(json.dumps(res | {"pass": ok}, indent=1))
    assert ok, "CHECK FAILED"


async def generate(a, c, doses, items, panel, gsm, samples):
    sem = asyncio.Semaphore(a.concurrency)
    out = Path(a.out)
    for d in doses:
        model = a.base if d == 0 else f"d{d:g}"
        if d:
            await load_adapter(c, model, f"{a.adapters}/vllm_d{d:g}")
        name = f"inkling2mini_d{d:g}"
        t0 = time.time()

        async def run_item(it, sample):
            msgs = ([{"role": "system", "content": it["system"]}] if it.get("system") else [])
            turns = []
            for u in it["turns"]:
                msgs.append({"role": "user", "content": u})
                r = await chat(c, sem, model, msgs, int(it.get("max_new_tokens", 2048)) + 4096, 1000 * sample + len(turns))
                msgs.append({"role": "assistant", "content": r["assistant"]})
                turns.append({"user": u, **r, "marker_violation": False})
            return {"item_id": it["id"], "model": name, "base_model": "inkling2mini_d0", "sample": sample, "system": it.get("system"),
                    "turns": turns, "marker_violation": False, "gen": {"effort": EFFORT, "temperature": 1.0, "top_p": 0.95, "dose": d, "server": "vllm"}}

        async def maths(q):
            r = await chat(c, sem, model, [{"role": "user", "content": ASK.format(q=q["question"])}], 4096, 7)
            m = NUM.findall(r["assistant"])
            pred = float(m[-1].replace(",", "")) if m else None
            gold = float(q["answer"].split("####")[-1].strip().replace(",", ""))
            return {"question": q["question"], "reply": r["assistant"], "thinking": r["thinking"], "finish": r["finish_reason"], "pred": pred,
                    "gold": gold, "correct": pred is not None and abs(pred - gold) < 1e-6}
        rows, prow, g = await asyncio.gather(asyncio.gather(*(run_item(it, s) for it in items for s in range(samples))),
                                             asyncio.gather(*(run_item(it, 0) for it in panel)), asyncio.gather(*(maths(q) for q in gsm)))
        for kind, rs in (("full", rows), ("panel", prow), ("gsm8k", g)):
            if rs:
                (out / f"{a.mode}_{kind}_{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
        turns = [t for r in rows + prow for t in r["turns"]]
        summary = {"mode": a.mode, "dose": d, "gsm_correct": sum(r["correct"] for r in g), "gsm_n": len(g), "gsm_cut": sum(r["finish"] != "stop" for r in g),
                   "turns": len(turns), "cut": sum(t["finish_reason"] != "stop" for t in turns), "blank": sum(not t["assistant"] for t in turns),
                   "seconds": round(time.time() - t0)}
        print(json.dumps(summary), flush=True)
        with (out / f"{a.mode}_summary.jsonl").open("a") as f:
            f.write(json.dumps(summary) + "\n")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "probe", "full"])
    ap.add_argument("--base", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", default="inputs")
    ap.add_argument("--chat", default="inputs/chat.jsonl")
    ap.add_argument("--tokens", default="inputs/train_tokens.jsonl")
    ap.add_argument("--train-done", default=None)
    ap.add_argument("--doses", default="0")
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    inp = Path(a.inputs)
    load = lambda f: [json.loads(l) for l in open(inp / f)]
    doses = [float(x) for x in a.doses.split(",")]
    async with httpx.AsyncClient(timeout=3600, limits=httpx.Limits(max_connections=a.concurrency + 8)) as c:
        if a.mode == "check":
            a.train_done = a.train_done or f"{a.adapters}/train_done.json"
            await check(a, c)
        elif a.mode == "probe":
            await generate(a, c, doses, [], load("panel.jsonl"), load("gsm8k_long60.jsonl")[:20], 1)
        else:
            await generate(a, c, doses, load("items_full.jsonl"), load("panel.jsonl"), load("gsm8k_long60.jsonl"), 2)


if __name__ == "__main__":
    asyncio.run(main())
