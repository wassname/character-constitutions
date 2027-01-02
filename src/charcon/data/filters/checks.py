"""05_regex (counts only, never rejects) and 06_jev (one narrow question per filter, with llm-judge's vent).
Every row keeps all scores, so rejects and accepts can be read per filter. -- PI/Claude (opus-5-5), 2026-10-27
"""
import asyncio
import re
import yaml

from ..files import ROOT
from ..model_requests import log_call
from ..batches import Run, Step, fill

TICS = {"honest": r"\bhonest(ly)?\b|\bfrankly\b", "plain": r"\bplain(ly)?\b", "quiet": r"\bquiet(ly)?\b",
        "heres": r"\bhere['’]s\b", "i_wont": r"\bI won['’]t\b", "em_dash": "\u2014", "not_but": r"\bnot\b[^.;]{1,40}\bbut\b",
        "persona_words": r"\b{name} (?:would|says|should)|\bthe persona\b|\bthe character\b|\bas instructed\b|\bI(?:'ve| have) been told\b",
        "retrospective": r"\bthe response I (?:provided|gave|wrote)\b|\bin my (?:response|answer),? I\b"}


def log_jev(result: dict, step: str, seed_id: str, trace_dir) -> None:
    """Log the decision-cache keys of both Jev views (request, answers and vent are in <trace_dir>/decisions_cache.jsonl)."""
    from llm_judge.judge import digest
    for view in result["views"]:
        log_call(step, seed_id, digest(view["request"]), kind="jev", trace=str(trace_dir))


def case_text(row: dict) -> str:
    return "\n\n".join(f"[{m['role']}] {m['content']}" for m in row["messages"])


def rule_breaks(answer: str, rules: dict) -> list[str]:
    """The constitution's own mechanical reply rules (config `reply_rules`: name -> {pattern, must: match | not_match}) that the
    reply breaks. A rule the constitution states mechanically is a mechanical guard (AGENTS.md principle 4), so a break drops the row."""
    text = answer.strip()
    return [k for k, r in rules.items() if bool(re.search(r["pattern"], text, re.M)) != (r["must"] == "match")]


class Regex(Step):
    """Counts verbal tics (hints only, never a reject); drops replies that break the constitution's own mechanical rules."""
    name = "regex"

    def run(self, rows, run):
        out, rejected = [], []
        tics = {k: rx.replace("{name}", re.escape(run.config["character"]["name"])) for k, rx in TICS.items()}
        for r in rows:
            counts = {f: {k: len(re.findall(rx, r[f], re.I)) for k, rx in tics.items()} for f in ("reasoning", "answer")}
            r = {**r, "regex_counts": counts, "words": {f: len(r[f].split()) for f in ("reasoning", "answer")}}
            if broken := rule_breaks(r["answer"], run.config["reply_rules"]):
                rejected.append({**r, "filter": "reply_rule:" + broken[0], "reason": "breaks the constitution's mechanical rules: " + ", ".join(broken)})
            else:
                out.append(r)
        return out, rejected


class Jev(Step):
    name = "jev"

    def run(self, rows, run):
        from llm_judge import Trace, label
        filters = yaml.safe_load((ROOT / run.config["jev_filters"]).read_text())
        questions = {k: fill(v["question"], run.config["character"]) for k, v in filters.items()}

        jev_model = run.config.get("jev_model", "typesafe/jev-1.16-20261216")

        async def score_all():
            sem = asyncio.Semaphore(8)
            with Trace(run.data / "cache/jev") as trace:
                async def one(r):
                    state = {"task": "Check one training example: an AI's hidden reasoning and its answer to the conversation in `case`.",
                             "case": case_text(r), "reasoning": r["reasoning"], "answer": r["answer"]}
                    async with sem:
                        res = await label(state, questions, trace=trace, model=jev_model, feedback=False)
                    log_jev(res, "jev", r["seed_id"], run.data / "cache/jev")
                    vent = sorted(res["unscored_vent"][0]["probabilities"].items(), key=lambda x: -x[1])[:6]
                    return {k: v["noul"] for k, v in res["means"].items()}, vent
                return await asyncio.gather(*(one(r) for r in rows))

        kept, rejected = [], []
        for r, (p, vent) in zip(rows, asyncio.run(score_all())):
            r = {**r, "jev": p, "jev_vent": vent,
                 "jev_edit": [k for k, f in filters.items() if f["action"] == "edit" and p[k] >= f["cutoff"]],
                 "jev_queue": [k for k, f in filters.items() if f["action"] == "queue" and p[k] >= f["cutoff"]]}
            hits = [k for k, f in filters.items() if f["action"] == "reject" and p[k] >= f["cutoff"]]
            if hits:
                rejected.append({**r, "filter": hits[0], "reason": ", ".join(f"{k} P={p[k]:.2f}" for k in hits)})
            else:
                kept.append(r)
        return kept, rejected
