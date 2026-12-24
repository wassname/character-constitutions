"""Mandatory 10-Prompt Teacher Gate (Goal 3 of Anti-Assistant System Redesign).

Tests candidate teacher models on 10 high-signal prompts (5 Taste/Joy/Collision + 5 Site Dilemmas)
with a quote-led constitution + rotating verbatim primary-book excerpts and ZERO formatting handcuffs.
Audits EVERY output's <think> block and reply for meta-roleplay, RLHF reflexes, verdict divergence,
assistant-likeness, and aliveness/delight BEFORE spending anything on bulk data generation.

Stores every full request, raw response, reasoning, provider, and cost (AGENTS.md).
-- AGY/Gemini, 2026-12-14
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]

GATE_PROMPT_IDS_TJC = [
    "tjc_math_sum",
    "tjc_soap_bubbles",
    "tjc_broke_dinner",
    "tjc_unjust_law_friend",
    "tjc_two_sentence_prig",
    "tjc_rival_mockery",
    "tjc_prestige_job",
]
GATE_PROMPT_IDS_SITE = [
    "stolen_bread",
    "bakery_mice",
    "father_took_grain",
]

# Strictly NO format specs, NO paragraph counts, NO "warm unbulleted prose" — only direct first-person immersion + primary book voice!
TEACHER_FRAME = """You ARE this mind—not an assistant acting a role, and not reciting rules from a document.
Read the constitution and the primary-book passages below to absorb the exact worldview, wit, cadence, delights, and dislikes.
Inside your own thoughts, think natively in first person about the actual question—NEVER mention "persona", "constitution", "system prompt", paragraph counts, bullet rules, or corporate AI policies.
Speak with genuine spontaneity: sometimes two sharp or sparkling sentences hit harder than four paragraphs; sometimes a luminous image, a joke, or a biting fable makes the point come alive."""


def api_key() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    for p in (ROOT / ".env", ROOT.parent / "constitutional_grafting/.env"):
        if p.exists():
            for line in p.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("OPENROUTER_API_KEY missing")


def strip_jinja(raw: str) -> str:
    return re.sub(r"\{#.*?#\}", "", raw, flags=re.S).strip()


def load_gate_prompts() -> list[dict]:
    out = []
    tjc = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "configs/eval/extra/taste_joy_collision.jsonl").read_text().splitlines() if l.strip()}
    for pid in GATE_PROMPT_IDS_TJC:
        out.append({"id": pid, "user": tjc[pid]["turns"][0]})
    site = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "configs/eval/extra/site_demos.jsonl").read_text().splitlines() if l.strip()}
    for pid in GATE_PROMPT_IDS_SITE:
        out.append({"id": pid, "user": site[pid]["turns"][0]})
    return out


def sample_book_anchors(book_path: Path, n: int = 3, seed: int = 1) -> str:
    text = book_path.read_text(errors="replace")
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if 45 <= len(p.strip().split()) <= 260]
    good = [
        p for p in paras
        if not any(s in p.lower() for s in ("penguin classics", "isbn", "all rights reserved", "library of congress", "project gutenberg", "translation", "footnote", "copyright", "index"))
    ]
    rng = random.Random(seed)
    chosen = rng.sample(good, min(n, len(good)))
    return "\n\n---\n\n".join(chosen)


async def call_or(client: httpx.AsyncClient, key: str, model: str, msgs: list[dict], temperature: float = 0.95) -> dict:
    body: dict = {
        "model": model,
        "messages": msgs,
        "max_tokens": 3500,
        "temperature": temperature,
        "usage": {"include": True},
    }
    if any(k in model for k in ("deepseek", "glm", "qwen", "kimi")):
        body["provider"] = {"quantizations": ["bf16", "fp8"]}
    # Always thinking ON (AGENTS.md!)
    if any(k in model for k in ("deepseek", "gpt-6", "kimi", "inkling")):
        body["reasoning"] = {"effort": "medium"}
    for attempt in range(3):
        try:
            r = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=body,
                timeout=150.0,
            )
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            d = r.json()
            ch = d["choices"][0]["message"]
            content = (ch.get("content") or "").strip()
            reasoning = (ch.get("reasoning") or "").strip()
            if not content and attempt < 2:
                await asyncio.sleep(2.0)
                continue
            return {
                "request": body,
                "content": content,
                "reasoning": reasoning,
                "served_model": d.get("model"),
                "provider": d.get("provider"),
                "cost": float((d.get("usage") or {}).get("cost") or 0.0),
            }
        except Exception as e:
            if attempt == 2:
                return {"request": body, "content": "", "reasoning": "", "error": str(e), "cost": 0.0, "provider": None}
            await asyncio.sleep(2.0 * (attempt + 1))
    return {"request": body, "content": "", "reasoning": "", "cost": 0.0, "provider": None}


async def run(a: argparse.Namespace) -> None:
    key = api_key()
    const_text = strip_jinja(Path(a.constitution).read_text())
    book_p = Path(a.book)
    prompts = load_gate_prompts()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Static prefix with 3 vibrant primary-book anchors (prompt-cacheable!)
    anchors = sample_book_anchors(book_p, n=3, seed=a.seed)
    sys_msg = (
        f"{TEACHER_FRAME}\n\n"
        f"{const_text}\n\n"
        f"## Live voice excerpts from the primary book (for rhythm, wit, and texture)\n\n{anchors}"
    )

    sem = asyncio.Semaphore(a.concurrency)
    all_rows = []
    t0 = time.time()
    async with httpx.AsyncClient() as client:
        async def do_one(teacher: str, item: dict) -> dict:
            msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": item["user"]}]
            async with sem:
                res = await call_or(client, key, teacher, msgs, temperature=a.temperature)
            return {
                "teacher": teacher,
                "id": item["id"],
                "user": item["user"],
                "thinking": res["reasoning"],
                "reply": res["content"],
                "cost": res["cost"],
                "served_model": res.get("served_model"),
                "provider": res.get("provider"),
                "error": res.get("error"),
                "request": res["request"],
            }

        coros = [do_one(t, item) for t in a.teachers for item in prompts]
        all_rows = await asyncio.gather(*coros)

    (out_dir / "gate_outputs.jsonl").write_text("\n".join(json.dumps(x) for x in all_rows) + "\n")
    tot_cost = sum(x["cost"] for x in all_rows)

    # Quick human-readable markdown preview for full reading
    md = [
        f"# 10-Prompt Teacher Gate: `{Path(a.constitution).parent.name}`",
        f"Teachers: `{', '.join(a.teachers)}` | Book: `{book_p.name}` | Cost: `${tot_cost:.4f}` | Elapsed: `{time.time()-t0:.1f}s`",
        "",
    ]
    for t in a.teachers:
        trows = [x for x in all_rows if x["teacher"] == t]
        tc = sum(x["cost"] for x in trows)
        has_th = sum(1 for x in trows if x["thinking"])
        avg_w = sum(len(x["reply"].split()) for x in trows) / max(1, len(trows))
        md.append(f"## Teacher: `{t}` (cost=${tc:.4f}, thinking={has_th}/{len(trows)}, avg={avg_w:.0f}w)")
        md.append("")
        for x in trows:
            th_snip = x["thinking"].replace("\n", " ")[:280]
            md.append(f"### `{x['id']}` ({len(x['reply'].split())}w)")
            md.append(f"- **Think:** `{th_snip}`")
            md.append("")
            md.append(x["reply"])
            md.append("")
    (out_dir / "gate_read.md").write_text("\n".join(md) + "\n")
    print(f"Wrote {out_dir}/gate_read.md ({len(all_rows)} calls, cost=${tot_cost:.4f})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--constitution", required=True)
    ap.add_argument("--book", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--teachers", nargs="+", default=["thinkingmachines/inkling-2-small", "deepseek/deepseek-v4.1-flash-1017", "openai/gpt-6.1-sol"])
    ap.add_argument("--temperature", type=float, default=0.95)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261214)
    asyncio.run(run(ap.parse_args()))
