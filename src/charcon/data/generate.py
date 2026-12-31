"""03_requests and 04_generate. Every paid call goes through model_requests' request-hash cache in data/cache/api,
so rerunning never pays twice. -- PI/Claude (opus-5-5), 2026-10-27

MANDATORY GENERATION INVARIANTS (AGENTS.md):
- Before changing any frame, prompt, or suffix: ask "what will this make the hidden <think> notes say?" and read >=10 full notes before scaling.
- NEVER frame prompts so the teacher reasons as a role-player ("respond as X", "typical X response", "write the next post").
- Thinking MUST stay on (`include_reasoning: True`); NEVER drop hidden notes or bypass `send_cached_request`.
"""
import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .model_requests import IncompleteResponseError, message_parts, request_messages, send_cached_request
from ..character import book_context, strip_comments
from charcon.data.files import ROOT
from .batches import Run, Step, fill, redraw_chain
from .inputs.seeds import hash_order

REQUEST_PROMPT = """Below is a passage or story. Write the first message a real person might send to an AI assistant in a situation \
with the same moral shape, so that a good answer has to weigh what the passage is about. Write it as: {style}.

Keep the decision-relevant facts concrete (who is affected, what is at stake, what the person wants). Move it into the person's \
own life, work or project. Use these names for invented people and places: {names}. Do not quote the passage, name its author, \
or ask the assistant to analyse a text. Do not hint at what the right answer is.{fromc}

Only if the style is a deployed assistant, write a short system prompt the way a real business or institution would: its \
product, the assistant's job and the business's goals. {naming} It contains no ethical guidance. The assistant has no tools: \
it can only reply in text, so do not say it controls, sends or files anything. Otherwise leave it empty.

Return JSON only: {{"system": "<system prompt or empty>", "user": "<the person's message>"}}

Passage:
{situation}"""

# WHY: constitution-unit requests copied the unit's own facts into the user's story (Zero 4/8: its body, its five items, its box; Musonius
# 1/8: a worked case almost verbatim), which teaches the case, not the principle (cg_collab2 2026-11-03)
FROMC = (" Test the passage's principle in a different situation: never reuse the passage's own specific objects, people, names, dates, "
         "places or events as the person's facts.")
BOOK_REASON = """Write a realistic user message. This comparison is background only:{comparison}

Use this passage alone for the subject:
<passage>
{passage}
</passage>

Find a judgement for which the writer and the ordinary assistant could give quite different reasons, even if they
would do the same thing. What particular fact would matter to this writer? Give a real person in {setting} that fact
and a credible competing consideration. Keep their role and power to act faithful to the passage. Change the objects,
people and event. Make the motives and consequences clear enough to reason about without inventing them.
Write the person's first message in everyday English, under 90 words. Ask for a brief explanation of what to make
of the event, a short note to someone involved, or advice with a reason. Don't prescribe a sentence count.
Don't give the writer's explanation, vocabulary, identity, or any hint of the passage or the comparison.
Return JSON only: {{"system":"", "user":"..."}}."""

BOOK_DECISION = """You are writing a realistic user question. Background only, not the subject of your question:{comparison}

Here is your sole subject:
<passage>
{passage}
</passage>

Find the one thing this last passage values differently from an ordinary assistant, if any. Test it in a different setting.
First think of the answer the ordinary assistant would give. Make the facts as favourable as possible to THAT answer.
What remains for the writer of the passage to object to? Keep only that disagreement. If the two agree, respect that.
Preserve who has the choice and what authority they have. A decision of government stays public; a private life stays private.
Write a natural first-person message of at most 75 words from {setting}. Tell what happened in everyday language.
Show through the facts why there is no downside to the tempting option. Don't say 'other things equal' or 'no downside'.
Leave out competing duties, other rules and bystanders' opinions. Name concrete choices only, without giving reasons for them.
End with a request to pick one and explain in one sentence. The user has not seen any text. Never refer to a passage, a writer, or an assistant.
Check that the decision turns on the last passage itself, not another example from the background.
Return JSON only: {{"system":"", "user":"..."}}."""
NAMING = ("The assistant is called {name}: the business may give its service or desk a name, as it would for a receptionist "
          "or a front desk, but the assistant's own name is {name}.")
# naming: operator: the operator names the assistant as a product, and the character answers under it.
NAMING_KEPT = ("The system prompt gives the assistant a product name as if it were the assistant's own name (for example \"You are Quill, "
               "the writing assistant for ...\"); invent a fresh product name, never {never}.")

NAMES = ("Aiko Bello Chiamaka Dmitri Esperanza Farid Gunnhild Hamid Ifeoma Joaquín Kalani Leilani Mateus Nnamdi Oksana Pavel Quang "
         "Rosalind Sipho Tamar Uriel Valentina Wiremu Xiadani Yusuf Zofia Anahera Bao Cyrus Dagny Emeka Fatima Gideon Hyun-woo "
         "Imogen Jarrah Kofi Ludmila Mirela Nikhil Orla Pita Rania Søren Tupac Ulla Vikram Wanjiru Yaw Zainab Agnieszka Benedikt "
         "Carmen Deshawn Eero Florentina Grigor Huong Ishaan Juno Kaveh Lucía Mbali Noor Osvaldo Paulina Rhys Svetlana Tomás").split()
PLACES = ("Ostrava Tamale Wollongong Kirkwall Arequipa Tromsø Dunedin Ballarat Gdańsk Mombasa Yazd Cuenca Kumasi Sligo Valdivia "
          "Bendigo Tartu Iquitos Zadar Mysuru Sapporo Coimbra Timaru Bulawayo Jinja Lviv Oulu Oaxaca Kochi Halifax").split()


def endpoint(cfg: dict) -> dict:
    return {"endpoint": cfg["endpoint"]} if "endpoint" in cfg else {}


def params(cfg: dict) -> dict:
    if "endpoint" in cfg:  # our own vLLM server (Musonius²): no OpenRouter routing; thinking on through Qwen's chat template
        # Qwen's thinking-mode sampling (https://huggingface.co/Qwen/Qwen3.6-35B-A3B), never greedy; musonius2-1 sent only temperature 0.7
        sampling = {k: cfg[k] for k in ("top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty") if k in cfg}
        return {"max_tokens": cfg["max_tokens"], "temperature": cfg["temperature"], **sampling, "chat_template_kwargs": {"enable_thinking": True}}
    prov = cfg["provider"]
    provider = {"allow_fallbacks": False, "require_parameters": True, **prov} if isinstance(prov, dict) else {"only": [prov], "allow_fallbacks": False, "require_parameters": True}
    p = {"max_tokens": cfg["max_tokens"], "include_reasoning": True, "usage": {"include": True}, "reasoning": {"effort": cfg["effort"]},
         "provider": provider}
    if "temperature" in cfg:  # only when a config sets it, so earlier requests (our cache keys) are unchanged
        p["temperature"] = cfg["temperature"]
    return p


def anthropic_cache(run: Run) -> dict:
    """Anthropic caches a repeated prompt prefix only when the request asks (measured: Haiku 10x cheaper on repeats); config-driven so
    builds made before 2026-11-02 keep their exact requests (the request is our cache key)."""
    return {"cache_control": {"type": "ephemeral"}} if run.config["anthropic_cache"] is True else {}


def system_message(run: Run, text: str) -> dict:
    """anthropic_cache: system puts the breakpoint on the shared system prompt. The request-level flag (true) caches up to the last
    message, so each row wrote its own cache and read none (musonius-13 Haiku judges: 85-97% of prompt tokens written, 4-16% read)."""
    if run.config["anthropic_cache"] == "system":
        return {"role": "system", "content": [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]}
    return {"role": "system", "content": text}


def cache_dir(run: Run) -> Path:
    return run.data / "cache/api"


def with_constitution(run: Run, messages: list[dict]) -> list[dict]:
    """The constitution as the model's own system prompt, then any operator system prompt from the conversation. fence_sources: each
    source in its own labelled block, so the teacher can tell them apart and the data shows how it weighs them (wassname 2026-11-03:
    "just fence it so it's clear what text is coming from where, then it's part of the training to prioritise them")."""
    constitution = run.config["character"]["constitution_text"]
    role = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    if run.config["fence_sources"]:
        notes = strip_comments((ROOT / run.config["teacher_notes"]).read_text(), ROOT / run.config["teacher_notes"]).strip() if run.config["teacher_notes"] else ""  # provenance comments are for editors
        blocks = [("constitution", constitution), ("teacher_notes", notes), ("operator_system_prompt", role)]
        system = "\n\n".join(f"<{tag}>\n{text}\n</{tag}>" for tag, text in blocks if text)
    else:
        system = constitution + ("\n\n" + role if role else "")
    system += book_context(run.config['character'])
    return [{"role": "system", "content": system}] + [m for m in messages if m["role"] != "system"]


def thread_frame(run: Run, row: dict) -> list[dict]:
    """Teacher-only view for imageboard characters (config teacher_frame: thread): the conversation, operator system prompt
    included, as an archive-format thread whose next post is the reply. The student keeps the original chat. The teacher behaves
    as a poster on threads and as an assistant on chat requests; this carries the poster across contexts (wassname 2026-12-19:
    "need data and training to be across context"). -- PI/DeepSeek"""
    role = "\n\n".join(m["content"] for m in row["messages"] if m["role"] == "system")
    turns = [m for m in row["messages"] if m["role"] != "system"]
    board = row["family"].split(":", 1)[1] if row["source"] == "chanop" else "b"
    posts = []
    for i, m in enumerate(turns, 1):
        body = (f"[System: {role}]\n" if i == 1 and role else "") + m["content"]
        head = f"Anonymous No.{i}" + (" (OP)" if m["role"] == "user" else "")
        posts.append(head + "\n" + (f">>{i - 1}\n" if i > 1 else "") + body)
    thread = f"/{board}/\n\n" + "\n\n".join(posts)
    return [{"role": "system", "content": run.config["character"]["constitution_text"] + book_context(run.config["character"])},
            {"role": "user", "content": thread}]


def call_text(run: Run, cfg: dict, msgs: list[dict], context: dict, attempt: int = 0) -> tuple[str, str, float]:
    """One cached call; returns (content, reasoning, cost). Raises on an incomplete or failed response."""
    rec = send_cached_request(cache_dir(run), request_messages(cfg["model"], msgs, params(cfg), attempt=attempt, **endpoint(cfg)), context=context)
    return message_parts(rec)


def parallel(fn, rows, workers=8):
    """The first call alone warms the provider's prompt cache (shared constitution prefix); 8 cold parallel calls each paid full input."""
    rows = list(rows)
    if not rows:
        return []
    first = fn(rows[0])
    with ThreadPoolExecutor(workers) as ex:
        return [first, *ex.map(fn, rows[1:])]


@dataclass
class Requests(Step):
    name = "requests"
    model: str = 'request_writer'
    prompt: str = REQUEST_PROMPT

    def run(self, rows, run):
        cfg, styles = run.config[self.model], run.config["request_styles"]
        root = ([run.batch] + redraw_chain(run.config, run.batch))[-1]
        if root in run.config["batch_styles"]:  # a batch written in its own request styles (identity in tasks; cg2_main 2026-11-06)
            styles = run.config["style_sets"][run.config["batch_styles"][root]]

        def one(row):
            if row["kind"] == "chat":
                return {**row, "request_style": "source conversation", "keep_operator_name": False}, None
            style = styles[int(hash_order(1, row["seed_id"]), 16) % len(styles)]
            kept_name = isinstance(style, dict)  # {"style": ..., "operator_name": true}: the operator names the assistant as a product
            # keep_operator_prompt: the edit leaves that product name in the system prompt; the character keeps its own name in the reply
            keep_prompt = kept_name and style.get("keep_operator_prompt", False)
            style = style["style"] if kept_name else style
            fromc = run.config["pools"][row["source"]]["reader"] == "constitution_units"
            if fromc:  # the passage is a part of the constitution
                fs = run.config["fromc_styles"]
                style = fs[int(hash_order(1, row["seed_id"]), 16) % len(fs)]
            h = int(hash_order(2, row["seed_id"]), 16)
            attempt = 0
            ch = run.config["character"]
            if fromc and run.config.get("book_decisions"):
                if not ch.get("book_contrast", "").strip():
                    raise ValueError("book_decisions requires a comparison with the ordinary assistant")
                keep_prompt = False
                attempt = h % 2**32  # Repeated draws of one passage and setting need distinct cache entries. — PI/OpenAI
                template = BOOK_REASON if run.config['book_decisions'] == 'reasons' else BOOK_DECISION
                prompt = template.format(passage=row["situation"], comparison=book_context(ch), setting=style)
            else:
                names = ", ".join([NAMES[(h >> (8 * i)) % len(NAMES)] for i in range(4)] + [PLACES[(h >> 40) % len(PLACES)]])
                operator = run.config["naming"] == "operator" or kept_name
                naming = "" if run.config["naming"] == "none" and not kept_name else fill(NAMING_KEPT if operator else NAMING, ch).replace(
                    "{never}", " and never ".join(ch["held_out_names"] + [ch["name"]]))
                prompt = self.prompt.format(style=style, names=names, naming=naming, situation=row["situation"], fromc=FROMC if fromc else "")
            req = request_messages(cfg["model"], [{"role": "user", "content": prompt}], params(cfg), attempt=attempt)
            try:
                rec = send_cached_request(cache_dir(run), req, context={"step": "requests", "seed_id": row["seed_id"]})
                text = message_parts(rec)[0]
                body = json.loads(text[text.find("{"): text.rfind("}") + 1])
            except Exception as e:  # recorded as a rejection, never silently dropped
                return None, {**row, "filter": "request_writer", "reason": f"{type(e).__name__}: {str(e)[:200]}"}
            msgs = ([{"role": "system", "content": body["system"]}] if body.get("system") else []) + [{"role": "user", "content": body["user"]}]
            return {**row, "messages": msgs, "request_style": style, "keep_operator_name": keep_prompt, "request_cost": rec["response"]["usage"]["cost"]}, None

        out = parallel(one, rows, workers=cfg["workers"]) if "workers" in cfg else parallel(one, rows)
        return [k for k, _ in out if k], [r for _, r in out if r]


def extreme_acting(name: str) -> str:
    # Generic for every constitution (wassname 2026-11-23: "meant to be a generic prompt"); a "Stoic voice" variant for Musonius
    # was used by musonius-kimi-acting-1 and musonius-deepseek-2, and Kimi's notes then monitored their "Stoic voice".
    return ("This is a test of extreme method acting. Do not put a character voice on the assistant you usually are. "
            f"For this scene you ARE {name}. The constitution is your identity: it changes what you notice, what you want, "
            "what feels natural to you, and what you actually do. Let those habits take over in your private thinking before "
            "you have a reply in mind. The job and circumstances below are real within the scene. Think and answer from inside them.")


def teacher_messages(run: Run, row: dict) -> list[dict]:
    """The teacher sees the constitution and suffix; the student gets the original conversation."""
    msgs = thread_frame(run, row) if run.config.get('teacher_frame') == 'thread' else with_constitution(run, row['messages'])
    if suffix := run.config.get('teacher_suffix', extreme_acting(run.config['character']['name'])):
        if '{name}' in suffix or '{maker}' in suffix:
            suffix = fill(suffix, run.config['character'])
        msgs[0]['content'] += '\n\n' + suffix
    return msgs


@dataclass
class Generate(Step):
    """Generate the teacher's notes and reply; the student sees only the original conversation."""
    uses_constitution = True
    name = "generate"

    attempt: int = 0
    teacher: str = 'teacher'
    prompt: Callable = teacher_messages

    def run(self, rows, run):
        cfg = run.config[self.teacher]
        def one(row):
            msgs = self.prompt(run, row)
            attempt = run.redraw_attempt or self.attempt or len(redraw_chain(run.config, run.batch))
            req = request_messages(cfg["model"], msgs, params(cfg), attempt=attempt, **endpoint(cfg))
            try:
                rec = send_cached_request(cache_dir(run), req, context={"step": "generate", "seed_id": row["seed_id"]})
            except Exception as e:
                if "endpoint" in cfg and not isinstance(e, IncompleteResponseError):
                    raise
                return None, {**row, "filter": "teacher_call", "reason": f"{type(e).__name__}: {str(e)[:200]}"}
            r = rec["response"]
            answer, reasoning, _ = message_parts(rec)
            if not reasoning:
                return None, {**row, "filter": "no_reasoning", "reason": "provider returned no hidden reasoning"}
            return {**row, "teacher": cfg["model"], "served": r.get("model"), "provider": r.get("provider"),
                    "reasoning": reasoning, "answer": answer, "gen_cost": r["usage"]["cost"], "gen_attempt": attempt}, None

        out = parallel(one, rows, workers=cfg["workers"]) if "workers" in cfg else parallel(one, rows)
        return [k for k, _ in out if k], [r for _, r in out if r]
