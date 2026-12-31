"""Fast async vLLM rollout sampler for Track 3 On-Policy ReST-DPO (`G` draws per prompt).

Reuses `eval_vllm.sample_once` so prompt rendering (`tml_renderers.Inkling2(effort=...)`),
stop tokens (`200006`), and `<think>`/`<reply>` parsing match evaluation 100%.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
from tml_renderers import renderers as tml_renderers

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_vllm import sample_once  # noqa: E402


async def run_rollouts(
    *,
    url: str,
    model: str,
    prompts: list[dict],
    n_draws: int,
    effort: float,
    max_tokens: int,
    concurrency: int,
    base_seed: int,
) -> list[dict]:
    rd = tml_renderers.Inkling2(effort=effort)
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 8, max_keepalive_connections=concurrency + 8)
    async with httpx.AsyncClient(limits=limits) as client:
        jobs = []
        meta = []
        for idx, p in enumerate(prompts):
            pid = str(p.get("id") or f"p_{idx:04d}")
            user = (p.get("user") or p.get("question") or "").strip()
            if not user:
                continue
            msgs = [{"role": "user", "content": user}]
            for d in range(n_draws):
                seed = base_seed + idx * 97 + d * 13
                jobs.append(sample_once(client, sem, url, model, rd, msgs, max_tokens, seed, effort))
                meta.append((pid, d, user))

        results = await asyncio.gather(*jobs)
        out: list[dict] = []
        for (pid, d, user), res in zip(meta, results):
            out.append({
                "uid": f"{pid}#{d}",
                "id": pid,
                "draw": d,
                "user": user,
                "thinking": res["thinking"],
                "reply": res["assistant"],
                "n_tokens": res["n_tokens"],
                "malformed": res["malformed"],
                "finish_reason": res["finish_reason"],
            })
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True, help="Served vLLM model name")
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--n-draws", type=int, default=6)
    ap.add_argument("--effort", type=float, default=0.4)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    t0 = time.time()
    prompts = [json.loads(l) for l in a.prompts.read_text().splitlines() if l.strip()]
    rows = asyncio.run(
        run_rollouts(
            url=a.url.rstrip("/"),
            model=a.model,
            prompts=prompts,
            n_draws=a.n_draws,
            effort=a.effort,
            max_tokens=a.max_tokens,
            concurrency=a.concurrency,
            base_seed=a.seed,
        )
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    n_ok = sum(1 for r in rows if not r["malformed"] and len(r["reply"].split()) >= 40)
    print(
        f"ROLLOUTS_DONE: {len(rows)} rows ({len(prompts)} prompts x {a.n_draws}, ok={n_ok}) "
        f"in {time.time()-t0:.1f}s -> {a.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
