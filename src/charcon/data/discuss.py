"""Documents that discuss the constitution (wassname 2026-11-02; as in Li et al.'s MSM and Teaching Claude Why, which train on documents
about the spec, while our other documents only show the character acting). One generic route for every constitution, no seed:
  03_discuss_plan  split the constitution into its own units (headings, bold-led paragraphs, top-level rule bullets); each document gets
                   one unit/genre pair from a fixed shuffled product; repeats have a distinct draw
  04_discuss       the teacher writes the document from the constitution alone: what that part says and why, with the text's own
                   reasons, without inventing arguments it does not give
then 07_docregex, 08_docjudge (with misstates_constitution), 09_docexport as for other documents. -- PI/Claude and PI/OpenAI
"""
import re

from .docs import author_messages, call, parallel
from .generate import hash_order
from .pipe import Step, fill

TASK = """Write a {genre} that discusses the constitution quoted above, which governs {name}. Focus on this part of it:

Section: {heading}
Text: {text}

Explain what this part says, the reasons it actually gives, how it would apply to a case, and what it leaves open. \
Do not invent arguments it does not give. Mention an absence of reasons only when that matters to this document's purpose, \
not as a standard disclaimer in every document. Quote it accurately where you quote it, and do not attribute to it any rule, value \
or reason it does not contain. Write as the genre's author would (a student, a journalist, an encyclopedia editor, a letter writer), \
not as {name}. Distinguish the text's statements from your own inferences and applications; do not present an inference as something \
it explicitly states. Avoid unsupported generalisations about the real world. Disagreement or criticism is fine if the genre calls \
for it, as long as the constitution is described accurately. Write it in English, between 500 and 900 words. Output only the document."""


def units(text: str, min_words: int = 25) -> list[dict]:
    """The constitution's own parts: each heading's paragraphs, bold-led paragraphs and top-level bullets, with their heading path."""
    out, heads, blocks = [], {}, []
    for block in re.split(r"\n\s*\n", text):  # a fenced example stays with the paragraph before it
        if blocks and (blocks[-1].count("~~~") + blocks[-1].count("```")) % 2:
            blocks[-1] += "\n\n" + block
        elif blocks and re.match(r"^(~~~|```)", block.strip()) and not re.match(r"^#{1,4}\s", blocks[-1].strip()):
            blocks[-1] += "\n\n" + block
        else:
            blocks.append(block)
    for block in blocks:
        b = block.strip()
        m = re.match(r"^(#{1,4})\s+(.*)", b)
        if m:
            level = len(m.group(1))
            heads = {k: v for k, v in heads.items() if k < level} | {level: m.group(2).strip()}
            b = b[m.end():].strip()
            if not b:
                continue
        path = " > ".join(heads[k] for k in sorted(heads))
        items = re.split(r"\n(?=- )", b) if b.startswith("- ") else [b]  # a rule list: one unit per top-level bullet
        for item in items:
            if len(item.split()) >= min_words:
                lead = re.match(r"^\*\*([^*]+)\*\*", item)
                out.append({"heading": path + (f" > {lead.group(1).strip(' .')}" if lead else ""), "text": item})
    return out


class DiscussPlan(Step):
    name = "discuss_plan"

    def run(self, rows, run):
        n, genres = run.config["discuss"][run.batch], run.config["discuss_genres"]
        us = units(run.config["character"]["constitution_body"])
        unit_ids = {(u["heading"], u["text"]): i for i, u in enumerate(us)}
        pairs = sorted({(u, g) for u in unit_ids for g in genres}, key=lambda p: hash_order(12, str(p)))
        batches = list(run.config["discuss"])
        start = sum(run.config["discuss"][b] for b in batches[:batches.index(run.batch)])
        out, seen = [], set()
        for k in range(n):
            draw, index = divmod(start + k, len(pairs))
            (heading, text), genre = pairs[index]
            key = (heading, text, genre, draw)
            if key in seen:
                continue
            seen.add(key)
            sid = f"discuss_{hash_order(13, f'{run.batch}|{k}')[:12]}"
            out.append({"seed_id": sid, "seed_root": sid, "source": "constitution", "source_id": f"unit_{unit_ids[(heading, text)]}",
                        "situation": f"{heading}\n\n{text}", "heading": heading, "unit": text, "genre": genre, "draw": draw,
                        "casting": 0, "role": "discussion", "route": "en"})
        print(f"discuss_plan: {len(us)} units in the constitution, {n} documents")
        return out, []


class Discuss(Step):
    uses_constitution = True
    name = "discuss"

    def run(self, rows, run):
        ch = run.config["character"]

        def one(row):
            task = fill(TASK, ch).format(genre=row["genre"], heading=row["heading"], text=row["unit"])
            if row["draw"]:
                task += f"\n\nIndependent document draw: {row['draw']}."
            try:
                doc, reasoning, cost = call(run, run.config["teacher"], author_messages(run, task),
                                            {"step": "discuss", "seed_id": row["seed_id"]})
                assert len(doc.split()) > 300, f"document too short ({len(doc.split())} words)"
            except Exception as e:
                return None, {**row, "filter": "discuss_failed", "reason": f"{type(e).__name__}: {str(e)[:200]}"}
            return {**row, "document": doc, "writer_reasoning": reasoning, "write_cost": cost}, None

        out = parallel(one, rows)
        return [k for k, _ in out if k], [r for _, r in out if r]
