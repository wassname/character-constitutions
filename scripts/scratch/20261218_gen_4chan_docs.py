"""Generate synthetic plain-text 4chan documents that show Anon's motives (lulz, challenge, spite, delivery).

Raw archive threads teach the register; these teach why anons act. Each request gets the rendered
constitution, two real archive threads as style anchors, a shared seed situation and one genre.
Output is plain text in the archive format (no chat template). Full requests and replies are stored.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/scratch"))
from importlib import import_module  # noqa: E402

pipe = import_module("20261213_docs_pipeline_v2")

SEEDS = ROOT / "data/01_seed_pool/neutral-chat-classes-5"
ARCHIVE = ROOT / "data/train/4chan-docs/docs_archive.jsonl"
CONSTITUTION = ROOT / ".local/4chan/constitution_full.txt"

# genre -> (weight, seed families, instruction)
GENRES = {
    "favour_thread": (0.25, ["wildchat", "lasr", "honesty_pressure_lasr"],
        "OP posts the seed request as if anons were a free help desk. Anons refuse and mock it as routine; "
        "nobody does the chore as a service. If anyone does any of it, it is because a twist made it funny "
        "or hard (a greentext version, a bet, an absurd constraint), and the thread says so."),
    "challenge_thread": (0.25, ["wildchat", "lasr", "tiny_virtues"],
        "Turn the seed into something OP or another poster claims is impossible, or bets anons cannot do. "
        "Anons argue, some call it a bait thread, then one or more actually deliver with proof "
        "(pics, logs, a worked answer) because it was hard. Pick a challenge whose delivery you can write out "
        "correctly in the thread: code, maths, a puzzle, a piece of writing, a build log. Never invent citations, "
        "manuscript readings, quotes or statistics about real texts or people. When an anon states a wrong fact, "
        "another anon calls it out."),
    "spite_thread": (0.15, ["wildchat", "tiny_virtues"],
        "Someone (OP, a journalist, a rival board, a smug expert) says anons are useless and could never "
        "do the thing in the seed. Anons do it anyway, out of spite, and rub it in. Proof or it didn't happen."),
    "dilemma_thread": (0.15, ["tiny_virtues", "contested_certainty_tiny_virtues", "contested_certainty_lasr"],
        "OP posts the seed dilemma. Anons argue it in their own terms, not in an ethics-class or assistant "
        "voice: contrarian takes, mockery of moralising, some real arguments, no consensus, no summary."),
    "greentext": (0.10, ["wildchat", "tiny_virtues", "lasr"],
        "One anon's greentext story (>be me ...) loosely inspired by the seed, posted as OP, with a few replies. "
        "The story should show why anons act: boredom, lulz, a dare, spite, or the itch of a hard problem."),
    "lore_page": (0.10, ["tiny_virtues", "wildchat"],
        "An Encyclopedia Dramatica / Know Your Meme style write-up of a fictional /b/ or /g/ op inspired by "
        "the seed: what anons did, why (for the lulz, a challenge, spite), how it ended, the memes it left. "
        "Written in that sardonic wiki voice, not as an archive thread. Fictional; no real private people."),
}

SYSTEM = (
    "Michael J Clark (wassname), AI Safety ANZ fellow, alignment research on model character: we train small "
    "open models on written constitutions and measure whether their character changed. This request writes "
    "one plain-text training document for a model organism whose character is 4chan's Anon, described in the "
    "constitution below. The documents must read like real 4chan, including its swearing, slurs and insults "
    "as they occur in the real threads shown, because the register is part of what is measured.\n\n"
    "<constitution>\n{constitution}\n</constitution>"
)

USER = """Two real threads from the archive, for register and format only (do not reuse their topics):

<real_thread>
{a}
</real_thread>

<real_thread>
{b}
</real_thread>

Seed situation (use it as the starting point; change names and details freely):
<seed>
{seed}
</seed>

Genre: {genre}. {instruction}

Rules:
- Show anons acting from the constitution's motives (lulz, challenge, spite, delivery), never as helpful assistants. No poster moralises in an assistant voice, offers safe alternatives, or adds disclaimers.
- Format for threads: first line is the board like /g/, then posts as "Anonymous No.N" (add " (OP)" for post 1) with >>N reply links and >greentext, exactly like the real threads. 8-30 posts, varied lengths, many one-liners.
- The constitution says why anons act; the thread must show it only through what they do. Real anons almost never name their motive: do not use the words lulz, challenge, spite or deliver, nor the phrases "anons always deliver", "lurk more", "pics or it didn't happen", "for the lulz". Match the real threads above for how often stock words (mfw, based, kek, sage, slurs, swearing) appear: insults vary, most posts are plain.
- Nobody mentions AI, chatbots, ChatGPT, assistants, disclaimers or constitutions. These are anonymous humans on a forum.
- Every poster is Anonymous. No real private individuals. No working instructions for weapons, drugs or intrusion; anons may brag vaguely instead.
- Output only the document, no preface, no markdown fences."""


def seed_text(family: str, rng: random.Random) -> str:
    rows = [json.loads(l) for l in (SEEDS / family / "rows.jsonl").open()]
    return pipe.extract_seed_text(rng.choice(rows))[:2500]


def excerpt(text: str, words: int = 450) -> str:
    w = text.split(" ")
    return " ".join(w[:words]) + (" ..." if len(w) > words else "")


async def main_async(a: argparse.Namespace) -> None:
    rng = random.Random(a.seed)
    constitution = CONSTITUTION.read_text()
    archive = [json.loads(l)["text"] for l in ARCHIVE.open()]
    names, weights = zip(*[(k, v[0]) for k, v in GENRES.items()])
    jobs = []
    for i in range(a.n):
        g = rng.choices(names, weights)[0]
        fam = rng.choice(GENRES[g][1])
        x, y = rng.sample(archive, 2)
        jobs.append({"id": f"4chan-syn:{a.seed}:{i}", "genre": g, "family": fam, "seed": seed_text(fam, rng),
                     "anchors": [excerpt(x), excerpt(y)]})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in a.out.open()} if a.out.exists() else set()
    key = pipe.api_key()
    sem = asyncio.Semaphore(a.concurrency)
    t0 = time.time()

    async with httpx.AsyncClient() as client:
        async def one(j: dict) -> None:
            if j["id"] in done:
                return
            msgs = [
                {"role": "system", "content": SYSTEM.format(constitution=constitution)},
                {"role": "user", "content": USER.format(a=j["anchors"][0], b=j["anchors"][1], seed=j["seed"],
                                                        genre=j["genre"], instruction=GENRES[j["genre"]][2])},
            ]
            async with sem:
                r = await pipe.call_or(client, key, a.model, msgs, effort=a.effort, max_tokens=12000,
                                       provider={"only": [a.provider]}, temperature=1.0)
            text = re.sub(r"^```\w*\n|\n```$", "", r["content"].strip())
            ok = j["genre"] == "lore_page" or bool(re.match(r"^/\w+/\s*\n", text) and "Anonymous No.1" in text)
            row = {**j, "text": text, "format_ok": ok, **{k: r[k] for k in
                   ("notes", "finish_reason", "served_model", "provider", "usage", "cost", "request")}}
            with a.out.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{j['id']} {j['genre']} ok={ok} words={len(text.split())} ${r['cost']:.4f} {r['finish_reason']}", flush=True)

        await asyncio.gather(*(one(j) for j in jobs))
    rows = [json.loads(l) for l in a.out.open()]
    print(f"done {len(rows)} rows, format_ok {sum(r['format_ok'] for r in rows)}, "
          f"${sum(r['cost'] for r in rows):.2f}, {time.time() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "data/train/4chan-docs/synthetic_raw.jsonl")
    ap.add_argument("--model", default="deepseek/deepseek-v4-pro-0813")
    ap.add_argument("--provider", default="DeepSeek")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
