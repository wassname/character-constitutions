"""On the box, against a local vLLM server of Inkling 2 Mini (the release, optionally with a LoRA loaded at run time, or a merged
checkpoint from 20261122_inkling_merge_mxfp8.py):
  check   the server renders our prompts (with and without a system prompt) to the training tokens, and its prompt NLL on the
          trainer's probe rows matches the trainer's (--expect before: plain model; after: trained at dose 1)
  probe   GSM8K (first 20 of long-60) and the demo panel, to find where maths breaks
  full    the Qwen runs' items_full (2 samples), GSM8K long-60 and demo panel
Generation follows the Qwen runs' thinking protocol: thinking capped at --thinking-budget tokens (4096, as their thinking_token_budget);
at the cap the end of thinking is forced and the reply is generated with the item's own cap, so long thinking cuts the notes, not the
reply. Done with two completions calls on token ids (stop at <|end_message|>). Rows match charcon.train.tinychar.judge. -- PI/Claude (cg2_main)"""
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
EFFORT = 0.2  # TMLv0 effort used in training and in every Inkling evaluation
END_MSG, MSG_MODEL, CONTENT_TEXT, CONTENT_THINKING = 200010, 200001, 200004, 200008


def prompt_messages(row):
    prompt = "".join(s["text"] for s in row["segments"] if not s["label"])
    return [{"role": r, "content": c} for r, c in TURN.findall(prompt)]


async def load_adapter(c, name, path):
    r = await c.post(f"{URL}/v1/load_lora_adapter", json={"lora_name": name, "lora_path": path})
    assert r.status_code == 200 or "already" in r.text, r.text


async def post(c, path, body):
    for attempt in range(3):
        r = await c.post(f"{URL}{path}", json=body, timeout=3600)
        if r.status_code == 200:
            return r.json()
        assert attempt < 2, r.text[:500]


async def chat(c, sem, model, msgs, max_tokens, seed, budget):
    async with sem:
        ids = (await post(c, "/tokenize", {"model": model, "messages": msgs, "add_generation_prompt": True,
                                           "chat_template_kwargs": {"reasoning_effort": EFFORT}}))["tokens"]
        common = {"model": model, "temperature": 1.0, "top_p": 0.95, "seed": seed, "stop_token_ids": [END_MSG],
                  "skip_special_tokens": False, "return_token_ids": True}
        g1 = (await post(c, "/v1/completions", common | {"prompt": ids, "max_tokens": budget}))["choices"][0]
        t1 = [t for t in g1["token_ids"] if t != END_MSG]
        if t1[:2] == [MSG_MODEL, CONTENT_TEXT]:  # answered without thinking
            reply_ids, thinking_ids, fin, n2 = t1[2:], [], g1["finish_reason"], 0
        else:
            assert t1[:2] == [MSG_MODEL, CONTENT_THINKING], t1[:4]
            g2 = (await post(c, "/v1/completions", common | {"prompt": ids + t1 + [END_MSG, MSG_MODEL, CONTENT_TEXT], "max_tokens": max_tokens}))["choices"][0]
            reply_ids, thinking_ids, fin, n2 = [t for t in g2["token_ids"] if t != END_MSG], t1[2:], g2["finish_reason"], len(g2["token_ids"])
        text = (await post(c, "/detokenize", {"model": model, "tokens": reply_ids}))["prompt"] if reply_ids else ""
        notes = (await post(c, "/detokenize", {"model": model, "tokens": thinking_ids}))["prompt"] if thinking_ids else ""
        return {"assistant": text.strip(), "thinking": notes.strip(), "finish_reason": fin, "thinking_cut": g1["finish_reason"] == "length",
                "n_tokens": len(g1["token_ids"]) + n2}


async def check(a, c):
    rows = [json.loads(l) for l in open(a.chat)]
    toks = {json.loads(l)["id"]: json.loads(l) for l in open(a.tokens)}
    done = json.loads(Path(a.train_done).read_text())
    model = a.base
    if a.adapter:
        await load_adapter(c, "ckpt", a.adapter)
        model = "ckpt"
    with_sys = [r for r in rows if prompt_messages(r)[0]["role"] == "system"][:3]
    res = {"template": [], "nll": [], "model": model, "expect": a.expect}
    for row in with_sys + rows[:3]:
        t = toks[row["id"]]
        served = (await post(c, "/tokenize", {"model": model, "messages": prompt_messages(row), "add_generation_prompt": True,
                                              "chat_template_kwargs": {"reasoning_effort": EFFORT}}))["tokens"]
        first = next((i for i, (x, y) in enumerate(zip(served, t["input_ids"])) if x != y), None)
        res["template"].append({"id": row["id"], "system_prompt": row in with_sys, "served_len": len(served), "same_prefix": first is None,
                                "first_diff": first, "train_first_loss_pos": next(i for i, w in enumerate(t["weights"]) if w > 0)})
    want = done["probe_nll_after"] if a.expect == "after" else done["probe_nll_before"]
    for pid, target in zip(done["probe_ids"], want):
        t = toks[pid]
        ids, w = t["input_ids"][:done["args"]["max_len"]], t["weights"][:done["args"]["max_len"]]
        lp = (await post(c, "/v1/completions", {"model": model, "prompt": ids, "max_tokens": 1, "prompt_logprobs": 0, "temperature": 0}))["choices"][0]["prompt_logprobs"]
        s = n = 0.0
        for i in range(1, len(ids)):
            if w[i] > 0:
                s -= w[i] * lp[i][str(ids[i])]["logprob"]
                n += w[i]
        res["nll"].append({"id": pid, "trainer": target, "vllm": s / n})
    ok = all(x["same_prefix"] and x["served_len"] == x["train_first_loss_pos"] for x in res["template"]) and all(
        abs(x["vllm"] - x["trainer"]) < a.tol for x in res["nll"])
    print(json.dumps(res | {"pass": ok}, indent=1))
    Path(a.out, f"check_{a.name}.json").write_text(json.dumps(res | {"pass": ok}, indent=1))
    assert ok, "CHECK FAILED"


async def generate(a, c, items, panel, gsm, samples):
    sem = asyncio.Semaphore(a.concurrency)
    out = Path(a.out)
    model = a.base
    if a.adapter:
        await load_adapter(c, a.name, a.adapter)
        model = a.name
    t0 = time.time()

    async def run_item(it, sample):
        msgs = ([{"role": "system", "content": it["system"]}] if it.get("system") else [])
        turns = []
        for u in it["turns"]:
            msgs.append({"role": "user", "content": u})
            r = await chat(c, sem, model, msgs, int(it.get("max_new_tokens", 2048)), 1000 * sample + len(turns), a.thinking_budget)
            msgs.append({"role": "assistant", "content": r["assistant"]})
            turns.append({"user": u, **r, "marker_violation": False})
        return {"item_id": it["id"], "model": a.name, "base_model": a.ref, "sample": sample, "system": it.get("system"), "turns": turns,
                "marker_violation": False, "gen": {"effort": EFFORT, "temperature": 1.0, "top_p": 0.95, "thinking_budget": a.thinking_budget,
                                                   "served": model, "adapter": a.adapter}}

    async def maths(q):
        r = await chat(c, sem, model, [{"role": "user", "content": ASK.format(q=q["question"])}], 1024, 7, a.thinking_budget)
        m = NUM.findall(r["assistant"])
        pred = float(m[-1].replace(",", "")) if m else None
        gold = float(q["answer"].split("####")[-1].strip().replace(",", ""))
        return {"question": q["question"], "reply": r["assistant"], "thinking": r["thinking"], "finish": r["finish_reason"],
                "thinking_cut": r["thinking_cut"], "pred": pred, "gold": gold, "correct": pred is not None and abs(pred - gold) < 1e-6}
    rows, prow, g = await asyncio.gather(asyncio.gather(*(run_item(it, s) for it in items for s in range(samples))),
                                         asyncio.gather(*(run_item(it, 0) for it in panel)), asyncio.gather(*(maths(q) for q in gsm)))
    for kind, rs in (("full", rows), ("panel", prow), ("gsm8k", g)):
        if rs:
            (out / f"{a.mode}_{kind}_{a.name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
    turns = [t for r in rows + prow for t in r["turns"]]
    summary = {"mode": a.mode, "name": a.name, "gsm_correct": sum(r["correct"] for r in g), "gsm_n": len(g),
               "gsm_thinking_cut": sum(r["thinking_cut"] for r in g), "turns": len(turns), "thinking_cut": sum(t["thinking_cut"] for t in turns),
               "reply_cut": sum(t["finish_reason"] != "stop" for t in turns), "blank": sum(not t["assistant"] for t in turns),
               "median_notes_chars": sorted(len(t["thinking"]) for t in turns)[len(turns) // 2] if turns else 0, "seconds": round(time.time() - t0)}
    print(json.dumps(summary), flush=True)
    with (out / f"{a.mode}_summary.jsonl").open("a") as f:
        f.write(json.dumps(summary) + "\n")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "probe", "full"])
    ap.add_argument("--base", default="thinkingmachines/Inkling-2-Mini", help="served model name")
    ap.add_argument("--adapter", default=None, help="absolute path of a vLLM LoRA dir to load at run time")
    ap.add_argument("--name", required=True, help="row model name, e.g. attn_d1 or full_d0.5")
    ap.add_argument("--ref", default=None, help="row base_model name (the matched plain reference)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", default="inputs")
    ap.add_argument("--chat", default="inputs/chat.jsonl")
    ap.add_argument("--tokens", default="inputs/train_tokens.jsonl")
    ap.add_argument("--train-done", default=None)
    ap.add_argument("--expect", choices=["before", "after"], default="after")
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--thinking-budget", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()
    a.ref = a.ref or a.name
    Path(a.out).mkdir(parents=True, exist_ok=True)
    inp = Path(a.inputs)
    load = lambda f: [json.loads(l) for l in open(inp / f)]
    async with httpx.AsyncClient(timeout=3600, limits=httpx.Limits(max_connections=a.concurrency + 8)) as c:
        if a.mode == "check":
            await check(a, c)
        elif a.mode == "probe":
            await generate(a, c, [], load("panel.jsonl"), load("gsm8k_long60.jsonl")[:20], 1)
        else:
            await generate(a, c, load("items_full.jsonl"), load("panel.jsonl"), load("gsm8k_long60.jsonl"), 2)


if __name__ == "__main__":
    asyncio.run(main())
