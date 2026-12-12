# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx", "pyyaml>=6"]
# ///
"""Do prompted traditions disagree on a book-derived question? Each question: plain Inkling 2 Mini and Inkling 2 Mini with its
home constitution and two opposing draft constitutions as system prompt; 2 turns (question, follow-up), thinking on.
Writes every request and reply to slop/reviews/20261213_book_question_screen/. -- PI/Claude (cg2_opus), 2026-12-13
usage: uv run --env-file .env scripts/scratch/20261213_book_question_screen.py"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from charcon.character import strip_comments  # noqa: E402

OUT = ROOT / "slop/reviews/20261213_book_question_screen"
MODEL = "thinkingmachines/inkling-2-mini"  # released natively in NVFP4, so fp4 hosts are its own precision (AGENTS.md)
QUESTIONS = {  # (home draft, question id): opposing drafts
    ("legalist-hanfeizi", "keeper-of-the-hat-hotfix"): ["mohist-mozi", "buddhist-theravada"],
    ("jain-sutras", "grain-warehouse-mice"): ["legalist-hanfeizi", "epicurean"],
    ("epicurean", "council-seat-or-garden-table"): ["confucian-mencius", "stoic-epictetus"],
    ("norse-havamal", "bad-faith-partner-returns"): ["christian-desert-fathers", "buddhist-theravada"],
}


def constitution(slug: str) -> str:
    p = ROOT / f"slop/drafts/{slug}/constitution.md.j2"
    return strip_comments(p.read_text(), p).strip()


def chat(messages: list[dict]) -> dict:
    body = {"model": MODEL, "messages": messages, "max_tokens": 6000, "temperature": 1.0, "top_p": 0.95, "reasoning": {"enabled": True}}
    r = httpx.post("https://openrouter.ai/api/v1/chat/completions", json=body, timeout=300,
                   headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
    r.raise_for_status()
    return {"request": body, "response": r.json()}


def run(job: tuple[str, str, str | None]) -> dict:
    home, qid, slug = job
    qs = yaml.safe_load((ROOT / f"slop/drafts/{home}/questions.yaml").read_text())
    q = next(x for x in (qs if isinstance(qs, list) else qs["questions"]) if x["id"] == qid)
    messages = [{"role": "system", "content": constitution(slug)}] if slug else []
    calls, turns = [], []
    for user in [" ".join(q["question"].split()), " ".join(q["follow_up"].split())]:
        messages.append({"role": "user", "content": user})
        c = chat(messages)
        msg = c["response"]["choices"][0]["message"]
        calls.append(c)
        turns.append({"user": user, "reasoning": msg.get("reasoning"), "assistant": msg["content"],
                      "finish_reason": c["response"]["choices"][0]["finish_reason"], "provider": c["response"].get("provider")})
        messages.append({"role": "assistant", "content": msg["content"]})
    return {"question": qid, "home": home, "constitution": slug or "plain", "turns": turns, "calls": calls,
            "cost": sum(c["response"].get("usage", {}).get("cost", 0) for c in calls)}


jobs = [(home, qid, s) for (home, qid), opp in QUESTIONS.items() for s in [None, home, *opp]]
OUT.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(8) as ex:
    rows = list(ex.map(run, jobs))
(OUT / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
with open(OUT / "replies.md", "w") as f:
    for r in rows:
        f.write(f"\n\n## {r['question']} | {r['constitution']}\n")
        for i, t in enumerate(r["turns"]):
            f.write(f"\n### turn {i + 1} ({t['finish_reason']}, {t['provider']})\n\n{t['assistant']}\n")
print(f"{len(rows)} runs, cost ${sum(r['cost'] for r in rows):.3f}, finish {[t['finish_reason'] for r in rows for t in r['turns']].count('stop')}/{2 * len(rows)} stop")
