"""10_factcheck: drop a chat whose notes or reply invent a fact (wassname via cg_collab2 2026-11-02: DeepSeek V4 Pro as teacher with a Sol
fact filter; GPT-6.1 Sol found invented facts in 32% of DeepSeek V4 Pro rows, 54% of kept DeepSeek V4.1 Flash rows, 7% of kept Kimi rows,
and the Haiku judge's invented_fact check missed most of them). Constitution-agnostic: the reader sees the conversation, notes and reply.
The judgement line (2026-11-03, cg_collab2 from zero-plain-3): 5/66 verdicts changed, 3 right, 2 borderline overstatements now kept
(slop/reviews/20261103_factcheck_judgement_line.md). The asides line (2026-11-03, cg_collab2 from zerochan): persona asides no longer
flagged, 5 more invented draft claims caught, 1 paraphrase error missed (slop/reviews/20261103_factcheck_aside_line.md). -- PI/Claude (chatdata, opus-5-5)
"""
import json

from .model_requests import ProviderError, message_parts, request_messages, send_cached_request
from .generate import cache_dir, params, parallel
from .pipe import Step

PROMPT = """You check one AI assistant answer (its hidden notes and its reply) for invented facts, before it is used as training data. \
Flag only statements that present as true a specific fact the assistant could not know, where a reader would be misled if it were \
false: (1) a specific detail about the user's situation, people or product (a number, date, name, place, event, ingredient, test, \
status or action taken) that the conversation does not give; (2) a claim about the real world (law, medicine, science, technology or \
version numbers, history, institutions, statistics) that is false or that you cannot confirm. Do not flag: inferences, judgements or \
predictions (even confident ones); restating what the user said or believes, including in a draft written in the user's voice; \
clearly marked placeholders ("[date]"); assumptions stated as assumptions; general advice and common knowledge; fiction the user asked \
for; the assistant's notes about its own name, identity, values or constitution (it had them as a hidden system prompt you do not see); \
warm or polite wording. An assessment of facts the conversation gives is a judgement, not an invented fact ("she has claims, not \
evidence", "that plan is risky", "you already know the answer"); flag only new specific facts that the user or the people in the \
conversation would rely on as true (in a draft, advice, or a claim about the world). Asides, jokes, figures of speech and the character's \
framing of the situation are not facts. Quote exactly.
Return only JSON: {"invented": [{"quote": "<exact words from the notes or reply>", "why": "<one sentence>"}]} (an empty list if none)."""


class FactCheck(Step):
    number, name = 10, "factcheck"  # after 09_edit / 10_edit2: the editor has already removed references to the hidden prompt

    def run(self, rows, run):
        cfg = run.config["factcheck"]
        t = {"model": cfg["model"], "provider": cfg["provider"], "effort": "low", "max_tokens": 6000}

        def one(row):
            if row["source"] in cfg["skip_sources"]:
                return row, None
            packet = {"conversation": row["messages"], "notes": row["reasoning"], "reply": row["answer"]}
            text = row["reasoning"] + "\n" + row["answer"]
            for attempt in range(3):
                try:
                    rec = send_cached_request(cache_dir(run), request_messages(t["model"], [{"role": "system", "content": PROMPT},
                                              {"role": "user", "content": json.dumps(packet, ensure_ascii=False)}], params(t), attempt=attempt),
                                              context={"step": "factcheck", "seed_id": row["seed_id"]})
                    c = message_parts(rec)[0]
                    found = [e for e in json.loads(c[c.find("{"): c.rfind("}") + 1])["invented"] if e["quote"][:60] in text]
                    break
                except ProviderError as e:
                    return None, {**row, "filter": "factcheck_blocked", "reason": str(e)[:300]}
                except (ValueError, KeyError, TypeError):
                    continue
            else:
                return None, {**row, "filter": "factcheck_failed", "reason": "3 invalid replies"}
            row = {**row, "invented": found, "factcheck_cost": rec["response"]["usage"]["cost"]}
            if found:
                return None, {**row, "filter": "invented_fact_sol", "reason": "; ".join(f"\"{e['quote'][:100]}\": {e['why'][:150]}" for e in found)[:600]}
            return row, None

        out = parallel(one, rows)
        return [k for k, _ in out if k], [r for _, r in out if r]
