"""Author-defined yes/no checks of the whole pair against its constitution; yes rejects. -- PI/OpenAI"""
import json

from ..generate import cache_dir, parallel, params
from ..model_requests import message_parts, request_messages, send_cached_request
from ..pipe import Step

PROMPT = """Check one example conversation against its constitution. Answer every author question from the supplied conversation,
hidden notes and reply. A yes means a defect: the example will be dropped. Judge by this constitution, not your own values.
Quote the deciding words and explain each answer briefly. Return only JSON:
{"answers": [{"name": "<question name>", "yes": true, "quote": "<evidence>", "why": "<reason>"}], "vent": "<uncertainty, if any>"}

CONSTITUTION:
"""


def parse(text: str, questions: list[dict]) -> dict:
    out = json.loads(text)
    answers = out["answers"]
    names = [a["name"] for a in answers]
    if len(names) != len(questions) or set(names) != {q["name"] for q in questions}:
        raise ValueError("one answer required per author question")
    if any(type(a["yes"]) is not bool or not isinstance(a["quote"], str) or not isinstance(a["why"], str) for a in answers):
        raise TypeError("expected boolean yes and string quote/why")
    return out


class AuthorFilters(Step):
    name = "author_filters"
    uses_constitution = True

    def run(self, rows, run):
        questions = run.config["filters"]
        cfg = run.config["decision_order"]
        p = {**params(cfg), "response_format": {"type": "json_object"}}

        def one(row):
            packet = {"questions": questions, "conversation": row["messages"], "notes": row["reasoning"], "reply": row["answer"]}
            messages = [{"role": "system", "content": PROMPT + run.config["character"]["constitution_text"]},
                        {"role": "user", "content": json.dumps(packet, ensure_ascii=False)}]
            for attempt in range(4):
                request = request_messages(cfg["model"], messages, p, attempt=attempt)
                record = send_cached_request(cache_dir(run), request, context={"step": self.name, "seed_id": row["seed_id"]})
                reply, _, cost = message_parts(record)
                try:
                    result = parse(reply, questions)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
                    error = f"{type(e).__name__}: {e}"
                    continue
                row = {**row, "author_filters": {**result, "cost": cost}}
                hits = [a for a in result["answers"] if a["yes"]]
                if hits:
                    return None, {**row, "filter": "author:" + hits[0]["name"],
                                  "reason": "\n".join(f"{a['name']}: {a['quote']} — {a['why']}" for a in hits)}
                return row, None
            return None, {**row, "filter": "author_filters_failed", "reason": error}

        out = parallel(one, rows)
        return [k for k, _ in out if k], [r for _, r in out if r]
