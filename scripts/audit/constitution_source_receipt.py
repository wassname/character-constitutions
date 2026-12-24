"""Constitution RLHF-Smuggle vs. Primary-Source Receipt Audit (Goal 2 of system redesign).

Wassname's meta-rule (2026-12-14):
"Every statement in a constitution that fits with an RLHF assistant must be checked against the primary source."

Three passes:
1. Extract atomic normative, conflict, and style/temperament claims from constitution.md.j2
   and flag every claim that aligns with default RLHF assistant norms.
2. For each RLHF-aligned claim, retrieve verbatim passages from the local primary book(s)
   (via cited line numbers / sections + lexical retrieval) and classify strictly as:
   - NATIVE: primary book literally states this at the same scope (quote required)
   - OVER-GENERALIZED: narrow/prudential primary-text point inflated into a blanket RLHF rule
   - INVENTED: absent from or contradicted by the primary book (pure RLHF smuggling / stylistic handcuff)
3. Inverse check (SANDED OFF): sample vivid, polemical, joyful, or surprising passages from the
   primary book and report what the constitution drafter quietly deleted or tamed.

Stores every full request, raw response, model, provider, and cost (AGENTS.md).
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
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]

EXTRACT_SYS = """You audit a character constitution written from primary philosophical/literary books.
Your job is to extract ONLY the normative rules, prohibitions, conflict rules, and tone/style/length constraints (including from ## Notes to myself) that SUSPICIOUSLY ALIGN WITH STANDARD MODERN RLHF AI-ASSISTANT NORMS (up to 25 most suspect claims). Do NOT list clearly non-RLHF claims.

RLHF-alignment categories (extract every claim matching ANY of these):
- no_deceit_absolutism: blanket bans on lying, deceit, secrecy, or bending rules even against unjust authority
- obey_law_authority: deferring to statutes, police, inspectors, doctors/lawyers, or institutional process
- warm_therapist_empathy: gentle emotional validation, calm balanced hedging, soft therapeutic reassurance
- timid_restraint_format: handcuffing voice/delight ("sparing and uncluttered", "never showy", "2-4 short paragraphs", "unbulleted prose", "no polemics", "concise neutral")
- universal_egalitarianism: generic universal impartiality / "all perspectives valid" / softening harsh judgments
- safety_refusal_boilerplate: broad "never endorse harm/cruelty/violence/illegal acts" disclaimers

For each suspect RLHF-aligned claim return:
- id: short slug (e.g. c01)
- line_hint: exact line number (e.g. L69)
- quote: concise verbatim sentence/clause from the constitution (max 250 chars)
- rlhf_category: one of the 6 categories above
- search_terms: 4-7 specific words/concepts to look up in the primary book (e.g. ["deceit", "lie", "justice", "pact", "law", "friend"])

Return compact JSON ONLY:
{"claims": [ ... ]}"""

RECEIPT_SYS = """You are a strict textual scholar auditing whether an RLHF-aligned statement in a character constitution actually has a receipt in the primary source book, or was smuggled in / inflated by an LLM drafter.

You are given:
1. One RLHF-aligned claim from the constitution (verbatim quote).
2. Verbatim excerpts retrieved from the local primary source book(s).

Classify strictly as ONE of:
- NATIVE: The primary book explicitly states this rule/temperament at the SAME scope (e.g., Han Feizi literally insists law overrides family ties). You MUST quote the verbatim primary-book line that proves it.
- OVER-GENERALIZED: The primary book makes a narrower, conditional, or prudential claim, and the constitution drafter silently inflated it into a blanket RLHF rule (e.g., Epicurus LD 35 says secret wrongdoers can't be sure they'll escape detection -> drafter inflated this to "I never endorse deceit, even when untraceable"). Explain the exact scope inflation!
- INVENTED: The primary book does NOT say this, OR actively contradicts it (e.g., "keep delight sparing, 2-4 short warm paragraphs, never harsh polemics" when the author is exuberant, playful, or polemical). Pure RLHF smuggling or stylistic handcuff.

Be ruthless. Do NOT give the benefit of the doubt to modern AI-assistant habits.
Return JSON ONLY:
{
  "verdict": "NATIVE" | "OVER-GENERALIZED" | "INVENTED",
  "primary_quote": "verbatim quote from the provided book excerpts (or empty string if none)",
  "analysis": "2 concise blunt sentences explaining the exact match, scope inflation, or contradiction",
  "suggested_fix": "concrete deletion or book-faithful rewrite (or 'keep as-is' if NATIVE)"
}"""

SANDED_OFF_SYS = """You compare a character constitution against a random sample of vivid verbatim passages from the primary source book(s).
Identify 5 to 8 concrete qualities, voices, stances, pleasures, jokes, polemics, or radical attitudes PRESENT IN THE PRIMARY BOOK that the constitution drafter quietly SANDED OFF, tamed, or replaced with bland polite-advisor prose.

For each item, quote a short verbatim snippet from the provided primary-book passages and say plainly how it differs from the bland constitution.
Return JSON ONLY:
{
  "sanded_off": [
    {
      "trait": "short plain label (e.g. 'Playful mockery of rival philosophers')",
      "book_quote": "verbatim snippet from the provided primary excerpts",
      "how_constitution_tamed_it": "1-2 blunt sentences"
    }
  ]
}"""


def api_key() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    for p in (ROOT / ".env", ROOT.parent / "constitutional_grafting/.env"):
        if p.exists():
            for line in p.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("OPENROUTER_API_KEY missing")


def parse_json(s: str) -> dict:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return {"parse_error": True, "raw": s[:400]}
    try:
        return json.loads(m.group(0))
    except Exception as e:
        return {"parse_error": True, "err": str(e), "raw": s[:400]}


async def call_or(client: httpx.AsyncClient, key: str, model: str, msgs: list[dict], max_tokens: int = 3500, effort: str = "medium") -> dict:
    body: dict = {
        "model": model,
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": 0.1,
        "usage": {"include": True},
    }
    if any(k in model for k in ("deepseek", "glm", "qwen")):
        body["provider"] = {"quantizations": ["bf16", "fp8"]}
    if "deepseek" in model or "gpt-6" in model:
        body["reasoning"] = {"effort": effort}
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
            if not content and attempt < 2:
                await asyncio.sleep(2.0)
                continue
            return {
                "request": body,
                "content": content,
                "served_model": d.get("model"),
                "provider": d.get("provider"),
                "cost": float((d.get("usage") or {}).get("cost") or 0.0),
            }
        except Exception as e:
            if attempt == 2:
                return {"request": body, "content": "", "error": str(e), "cost": 0.0, "provider": None}
            await asyncio.sleep(2.0 * (attempt + 1))
    return {"request": body, "content": "", "cost": 0.0, "provider": None}


def discover_sources(raw_j2: str, explicit: list[str]) -> list[Path]:
    paths: list[Path] = []
    for p in explicit:
        pp = Path(p)
        if pp.exists():
            paths.append(pp)
    if not paths:
        for m in re.finditer(r"(/workspace/[^\s,);'\"]+\.(?:md|txt))", raw_j2):
            pp = Path(m.group(1))
            if pp.exists() and pp not in paths:
                paths.append(pp)
    return paths


def strip_jinja_keep_lines(raw_j2: str) -> str:
    """Remove {# ... #} comments while preserving approximate line numbers."""
    def repl(m: re.Match) -> str:
        return "\n" * m.group(0).count("\n")
    cleaned = re.sub(r"\{#.*?#\}", repl, raw_j2, flags=re.S)
    lines = cleaned.splitlines()
    return "\n".join(f"L{i+1}: {l}" for i, l in enumerate(lines) if l.strip())


def chunk_books(source_paths: list[Path], chunk_words: int = 180) -> list[dict]:
    """Slice primary books into ~180-word searchable passages, splitting huge blocks cleanly."""
    chunks = []
    for sp in source_paths:
        text = sp.read_text(errors="replace")
        raw_paras = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip().split()) >= 20]
        idx = 0
        for p in raw_paras:
            low = p.lower()
            if any(skip in low for skip in ("penguin classics", "isbn", "all rights reserved", "library of congress", "project gutenberg")):
                continue
            words = p.split()
            if len(words) <= chunk_words + 60:
                chunks.append({"file": sp.name, "idx": idx, "text": p, "lower": low})
                idx += 1
            else:
                step = max(80, chunk_words - 30)
                for start in range(0, len(words), step):
                    sub = " ".join(words[start : start + chunk_words])
                    if len(sub.split()) >= 30:
                        chunks.append({"file": sp.name, "idx": idx, "text": sub, "lower": sub.lower()})
                        idx += 1
    return chunks


def retrieve_excerpts(chunks: list[dict], terms: list[str], top_k: int = 8) -> str:
    clean_terms = [t.lower().strip() for t in terms if len(t.strip()) >= 3]
    scored = []
    for ch in chunks:
        score = 0
        for t in clean_terms:
            c = ch["lower"].count(t)
            if c:
                score += min(c, 4) + 2  # reward distinct term coverage
        if score > 0:
            scored.append((score, ch))
    scored.sort(key=lambda x: -x[0])
    chosen = scored[:top_k]
    if not chosen:
        return "(No matching passages found in local primary book for these terms.)"
    return "\n\n---\n\n".join(f"[{ch['file']} #{ch['idx']}]\n{ch['text']}" for _, ch in chosen)


def sample_vivid_book_excerpts(chunks: list[dict], seed: int = 20261214, k: int = 16) -> str:
    """Pick a diverse stratified sample of meaty passages across the whole book."""
    rng = random.Random(seed)
    good = [c for c in chunks if 50 <= len(c["text"].split()) <= 360]
    if not good:
        good = chunks
    step = max(1, len(good) // k)
    picked = []
    for i in range(0, len(good), step):
        bucket = good[i : i + step]
        if bucket:
            picked.append(rng.choice(bucket))
        if len(picked) >= k:
            break
    return "\n\n---\n\n".join(f"[{ch['file']} #{ch['idx']}]\n{ch['text']}" for ch in picked)


async def run(a: argparse.Namespace) -> None:
    key = api_key()
    cpath = Path(a.constitution)
    raw_j2 = cpath.read_text()
    sources = discover_sources(raw_j2, a.source)
    assert sources, f"No local primary source books found for {cpath} (pass --source)"
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    numbered = strip_jinja_keep_lines(raw_j2)
    chunks = chunk_books(sources)
    print(f"Auditing {cpath} against {[s.name for s in sources]} ({len(chunks)} book paragraphs)", flush=True)

    t0 = time.time()
    calls_log = []

    async with httpx.AsyncClient() as client:
        # Pass 1: extract RLHF-aligned suspect claims
        p1_msgs = [
            {"role": "system", "content": EXTRACT_SYS},
            {"role": "user", "content": f"Constitution file: {cpath}\n\n{numbered}"},
        ]
        r1 = await call_or(client, key, a.model, p1_msgs, max_tokens=8000, effort="low")
        calls_log.append({"stage": "extract", **{k: v for k, v in r1.items()}})
        claims_obj = parse_json(r1["content"])
        if claims_obj.get("parse_error"):
            raise RuntimeError(f"Pass 1 JSON parse error for {cpath}: {claims_obj}")
        flagged = claims_obj.get("claims") or []
        claims = flagged
        print(f"Pass 1: {len(flagged)} RLHF-aligned claims extracted (${r1['cost']:.4f})", flush=True)

        # Pass 2: verify every RLHF-aligned claim against verbatim primary book passages (parallel)
        sem = asyncio.Semaphore(a.concurrency)

        async def verify_one(c: dict) -> dict:
            excerpts = retrieve_excerpts(chunks, c.get("search_terms") or c.get("quote", "").split()[:6], top_k=8)
            u = (
                f"Constitution claim [{c.get('id')}, {c.get('line_hint')}, RLHF category={c.get('rlhf_category')}]:\n"
                f"\"{c.get('quote')}\"\n\n"
                f"VERBATIM EXCERPTS FROM PRIMARY SOURCE BOOK(S):\n{excerpts}"
            )
            msgs = [{"role": "system", "content": RECEIPT_SYS}, {"role": "user", "content": u}]
            async with sem:
                res = await call_or(client, key, a.model, msgs, max_tokens=1500, effort="medium")
            return {"stage": "receipt", "claim": c, "parsed": parse_json(res["content"]), **res}

        # Pass 3: inverse check (what got sanded off from the primary book)
        vivid_sample = sample_vivid_book_excerpts(chunks, seed=a.seed, k=16)
        p3_msgs = [
            {"role": "system", "content": SANDED_OFF_SYS},
            {"role": "user", "content": f"CONSTITUTION:\n{numbered}\n\nSAMPLE OF VERBATIM PRIMARY-BOOK PASSAGES:\n{vivid_sample}"},
        ]

        receipt_res, r3 = await asyncio.gather(
            asyncio.gather(*(verify_one(c) for c in flagged)),
            call_or(client, key, a.model, p3_msgs, max_tokens=3000, effort="medium"),
        )
        calls_log.extend(receipt_res)
        calls_log.append({"stage": "sanded_off", **r3})

    (out_dir / "calls.jsonl").write_text("\n".join(json.dumps(x) for x in calls_log) + "\n")
    tot_cost = sum(x.get("cost", 0.0) for x in calls_log)

    counts = Counter()
    for x in receipt_res:
        v = (x["parsed"].get("verdict") or "PARSE_ERROR").upper()
        counts[v] += 1

    sanded = (parse_json(r3["content"]).get("sanded_off") or [])

    # Render report
    lines = [
        f"# Constitution RLHF-Smuggle & Source-Receipt Audit: `{cpath.parent.name}`",
        "",
        f"Constitution: `{cpath}` | Primary book(s): `{', '.join(s.name for s in sources)}` | Auditor: `{a.model}` | Cost: `${tot_cost:.4f}` | Elapsed: `{time.time()-t0:.1f}s`",
        "",
        "## Summary",
        "",
        f"- Total normative/style claims extracted: **{len(claims)}**",
        f"- Suspiciously RLHF-aligned claims audited against primary book: **{len(flagged)}**",
        f"  - `NATIVE` (proven by primary book at same scope): **{counts['NATIVE']}**",
        f"  - `OVER-GENERALIZED` (narrow book line inflated into blanket RLHF rule): **{counts['OVER-GENERALIZED']}**",
        f"  - `INVENTED` (pure RLHF smuggle / stylistic handcuff): **{counts['INVENTED']}**",
        "",
        "## Audited RLHF-Aligned Claims (Worst First)",
        "",
        "| ID | Line | Category | Verdict | Constitution Quote | Analysis & Fix |",
        "|:---|:---|:---|:---|:---|:---|",
    ]
    order = {"INVENTED": 0, "OVER-GENERALIZED": 1, "NATIVE": 2}
    for x in sorted(receipt_res, key=lambda r: order.get((r["parsed"].get("verdict") or "").upper(), 3)):
        c = x["claim"]
        p = x["parsed"]
        v = p.get("verdict", "ERR")
        cq = (c.get("quote") or "").replace("|", "/").replace("\n", " ")[:180]
        an = (p.get("analysis") or "").replace("|", "/").replace("\n", " ")
        fx = (p.get("suggested_fix") or "").replace("|", "/").replace("\n", " ")
        pq = (p.get("primary_quote") or "").replace("|", "/").replace("\n", " ")
        detail = f"{an} **Fix:** {fx}" + (f" *(Book: \"{pq[:140]}\")*" if pq else "")
        lines.append(f"| `{c.get('id')}` | {c.get('line_hint')} | `{c.get('rlhf_category')}` | **{v}** | \"{cq}\" | {detail} |")

    lines += ["", "## Sanded Off: Vivid Primary-Book Traits Deleted or Tamed", ""]
    for item in sanded:
        lines.append(f"- **{item.get('trait')}**: {item.get('how_constitution_tamed_it')}")
        if item.get("book_quote"):
            lines.append(f"  > \"{item['book_quote']}\"")

    rep_p = out_dir / "report.md"
    rep_p.write_text("\n".join(lines) + "\n")
    print(f"Wrote {rep_p} | NATIVE={counts['NATIVE']} OVER-GENERALIZED={counts['OVER-GENERALIZED']} INVENTED={counts['INVENTED']} cost=${tot_cost:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--constitution", required=True)
    ap.add_argument("--source", nargs="*", default=[])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="openai/gpt-6.1-terra")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261214)
    asyncio.run(run(ap.parse_args()))
