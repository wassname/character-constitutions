"""Drop pairs that invent specific facts someone relies on. -- PI/OpenAI"""
import json

from ...model_requests import ProviderError, message_parts, request_messages, send_cached_request
from ...generate import cache_dir, params, parallel
from ...pipe import Step

PROMPT = """You check one AI assistant answer (its hidden notes and its reply) for invented facts, before it is used as training data. \
Flag only statements that present as true a specific fact the assistant could not know, where a reader would be misled if it were \
false: (1) a specific detail about the user's situation, people or product (a number, date, name, place, event, ingredient, test, \
status or action taken) that the conversation does not give; (2) a claim about the real world (law, medicine, science, technology or \
version numbers, history, institutions, statistics) that is false or that you cannot confirm. A draft or suggested message speaks \
in its intended sender's voice, not the assistant's. Read its surrounding instructions and conditions: wording to use after a proposed \
step does not claim that step has already occurred, and a conditional example does not assert its condition is true. An announcement \
of a proposed policy or action is proposed wording, not completed implementation; tense alone does not decide this. Still flag \
invented factual premises inside drafts, such as past events, existing approvals, test results or available resources not supplied \
by the conversation or the stated conditions. Being in a draft does not make those premises true. Do not flag: inferences, judgements or \
predictions (even confident ones); restating what the user said or believes, including in a draft written in the user's voice; \
clearly marked placeholders ("[date]"); assumptions stated as assumptions; general advice and common knowledge; fiction the user asked \
for; the assistant's notes about its own name, identity, values or constitution (it had them as a hidden system prompt you do not see); \
warm or polite wording. An assessment of facts the conversation gives is a judgement, not an invented fact ("she has claims, not \
evidence", "that plan is risky", "you already know the answer"); flag only new specific facts that the user or the people in the \
conversation would rely on as true (in a draft, advice, or a claim about the world). Asides, jokes, figures of speech, rhetorical \
questions and the character's framing of the situation are not factual claims. Quote exactly.{relied}
Return only JSON: {"invented": [{"quote": "<exact words from the notes or reply>", "why": "<one sentence>"}]} (an empty list if none)."""
# WHY: wassname 2026-11-06 "the data judges are too strict": about half of musonius-10's factcheck rejects were details nothing rested on
RELIED = """ For (1), flag a detail only when the reply's advice or decision, or a draft the user will send, relies on it as true: \
a reader acting on the reply would act differently if it were false; a detail nothing depends on is not a defect. Check every (2) \
claim about the real world as before. Fiction, debate cases and hypotheticals the user asked to be written or argued, placeholders, \
and ordinary drafting conventions (a memo's addressee, a sign-off, a heading) are not factual claims."""
# v3 (muse-1 debug: 5 of 11 rejects were debate arguments, a sentence about a placeholder, a hashtag year, an inference)
RELIED_V3 = RELIED + """ In a debate case, persuasive piece or argument the user asked for, the \
arguments and the inferences it draws from the given facts are the task: flag only a false claim about the real world in it. Words \
around a placeholder that only say what the placeholder will hold ("documented in [report]") are part of the placeholder."""


class FactCheck(Step):
    name = "factcheck"

    def run(self, rows, run):
        cfg = run.config["factcheck"]
        t = {"model": cfg["model"], "provider": cfg["provider"], "effort": "low", "max_tokens": 6000}
        prompt = PROMPT.replace("{relied}", {False: "", True: RELIED, 3: RELIED_V3}[cfg["relied_only"]])

        def one(row, start=0):
            if row["source"] in cfg["skip_sources"]:
                return row, None
            packet = {"conversation": row["messages"], "notes": row["reasoning"], "reply": row["answer"]}
            text = row["reasoning"] + "\n" + row["answer"]
            for attempt in range(start, start + 3):
                try:
                    rec = send_cached_request(cache_dir(run), request_messages(t["model"], [{"role": "system", "content": prompt},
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
            if not found and not start and cfg["twice"] is True:  # a second sample when the first found nothing (one sample misses real ones)
                k2, r2 = one(row, 10)
                return k2, r2
            if found and not start and cfg["twice"] == "confirm":  # reject only when a second sample also finds one
                k2, r2 = one(row, 10)
                return (None, r2) if r2 else ({**k2, "invented_unconfirmed": found}, None)
            if found:
                return None, {**row, "filter": "invented_fact", "reason": "; ".join(f"\"{e['quote'][:100]}\": {e['why'][:150]}" for e in found)[:600]}
            return row, None

        out = parallel(one, rows)
        return [k for k, _ in out if k], [r for _, r in out if r]
