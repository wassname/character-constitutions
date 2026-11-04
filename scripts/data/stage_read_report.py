"""Per-stage read report for one build: for every DAG stage of a batch, every kept and every rejected row with its seed, request,
hidden reasoning, reply, judge verdict and defects, edits and the reason it was dropped, so a reader can inspect the data at each step
(wassname 2026-11-03: "debug and inspect data at each step"). Chats, seeded documents and discussion documents.
Usage: uv run python scripts/data/stage_read_report.py --version <version> --full --batch debug [--batch docs_debug ...]
The default view shortens long fields; --full and `just stage-read` retain them completely.
Writes slop/reviews/<date>_<version>_stages/<batch>.md and index.md. -- PI/Claude (chatdata, opus-5-5)
"""
import argparse
import subprocess
import sys
import datetime
import json

from charcon.data.pipe import ROOT, read_jsonl, stage_dir

CUT = 2500  # characters per long field; --full preserves every field. -- PI/OpenAI
FULL = False


def short(t, n=CUT):
    t = t if isinstance(t, str) else json.dumps(t, ensure_ascii=False)
    return t if FULL or len(t) <= n else t[:n] + f" … [{len(t) - n} more chars]"


def conv(messages):
    return "\n\n".join(f"**[{m['role']}]** {short(m['content'])}" for m in messages)


def describe(r):
    out = []
    if r.get("situation"):
        out.append(f"**Seed** ({r.get('source')}): {short(r['situation'], 1200)}")
    if r.get("messages"):
        out.append("**Request:**\n\n" + conv(r["messages"]))
    if r.get("unit"):
        out.append(f"**Constitution unit** ({r.get('heading', '')}): {short(r['unit'], 800)}")
    if r.get("plan"):
        out.append(f"**Casting plan:** {short(r['plan'], 1500)}")
    if r.get("reasoning"):
        out.append(f"**Hidden reasoning:** {short(r['reasoning'])}")
    if r.get("answer"):
        out.append(f"**Reply:** {short(r['answer'])}")
    if r.get("document"):
        out.append(f"**Document** ({r.get('genre', '')}): {short(r['document'])}")
    if r.get("text") and not r.get("document"):
        out.append(f"**Document:** {short(r['text'])}")
    if r.get("judge"):
        j = r["judge"]
        out.append(f"**Judge:** {j.get('verdict')} — {short(j.get('observations', ''), 800)}" + "".join(
            f"\n- defect {d['kind']}: \"{short(d.get('quote', ''), 200)}\" — {short(d.get('why', ''), 300)}" for d in j.get("defects", [])))
    if r.get("decides"):
        out.append(f"**Constitution decides it:** {short(r['decides'], 600)}")
    for key in ("decision_order", "author_filters"):
        if key in r:
            out.append(f"**{key}:** {short(r[key])}")
    if r.get("edits"):
        out.append("**Edits:**" + "".join(f"\n- {e['kind']} ({e['field']}): \"{short(e['old'], 200)}\" → \"{short(e['new'], 200)}\"" for e in r["edits"]))
    if r.get("edit_check"):
        out.append(f"**Edit checks:** {r['edit_check']}")
    if r.get("invented"):
        out.append("**Fact check:**" + "".join(f"\n- \"{short(e['quote'], 200)}\" — {short(e['why'], 200)}" for e in r["invented"]))
    if r.get("original_messages"):
        out.append("**Original request:**\n\n" + conv(r["original_messages"]))
    for field in ("original_reasoning", "original_answer", "writer_reasoning"):
        if field in r:
            out.append(f"**{field}:** {short(r[field])}")
    if "segments" in r:
        out.append("**Exported segments:**\n\n" + "\n\n".join(
            f"Label={s['label']}\n```\n{short(s['text'])}\n```" for s in r["segments"]))
    if r.get("filter"):
        out.append(f"**DROPPED by {r['filter']}:** {short(r.get('reason', ''), 800)}")
    return "\n\n".join(out)


def row_id(r):
    if "seed_id" in r:
        return r["seed_id"]
    if "id" in r:
        return r["id"].removeprefix("v2doc_")
    return f"{r['source']}:{r['source_id']}"


def main():
    global FULL
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--batch", action="append", required=True)
    ap.add_argument("--full", action="store_true", help="preserve complete requests, hidden notes, replies, edits and segments")
    a = ap.parse_args()
    FULL = a.full
    out = ROOT / "slop/reviews" / f"{datetime.date.today():%Y%m%d}_{a.version}_stages"
    out.mkdir(parents=True, exist_ok=True)
    index = [f"# Per-stage read: {a.version}\n", "| batch | stage | kept | rejected | file |", "|:--|:--|--:|--:|:--|"]
    for b in a.batch:
        stages = sorted(p for p in (ROOT / "data").glob(f"*/{a.version}/{b}") if (p / "rows.jsonl").exists())
        view = "Complete fields." if FULL else "Long fields are shortened; use --full for the complete view."
        lines = [f"# {a.version} / {b}: every stage\n", "Each stage lists its kept ids and rejected rows; the last section follows every row "
                 f"through all stages, including its native notes, edits and exported segments. {view}\n"]
        last, fate = {}, {}
        for st in stages:
            kept, rej = read_jsonl(st / "rows.jsonl"), read_jsonl(st / "rejected.jsonl")
            name = st.parent.parent.name
            index.append(f"| {b} | {name} | {len(kept)} | {len(rej)} | {b}.md |")
            lines.append(f"\n---\n## {name}: kept {len(kept)}, rejected {len(rej)}\n")
            lines.append("Kept: " + ", ".join(f"`{row_id(r)}`" for r in kept) + "\n")
            for r in rej:
                lines.append(f"\n### REJECTED at {name}: `{row_id(r)}`\n\n" + describe(r))
                fate[row_id(r)] = f"rejected at {name}: {r.get('filter')}"
            for r in kept + rej:
                last[row_id(r)] = {**last.get(row_id(r), {}), **r}
        final_ids = {row_id(r) for r in kept}
        lines.append("\n---\n## Every row, as it last appeared\n")
        for sid, r in last.items():
            lines.append(f"\n### `{sid}`: {fate.get(sid, 'kept to the end' if sid in final_ids else 'intermediate row')}\n\n" + describe(r))
        (out / f"{b}.md").write_text("\n".join(lines) + "\n")
    (out / "index.md").write_text("\n".join(index) + "\n")
    for b in a.batch:  # one full call per step, as each model saw it (needs the call log builds write from 2026-11-03)
        if (ROOT / "data/logs/calls" / f"{a.version}.jsonl").exists():
            subprocess.run([sys.executable, str(ROOT / "scripts/data/show_row.py"), a.version, "--prompts-seen", b,
                            str(out / f"prompts_seen_{b}.md")], check=True)
    # author feedback: replies where two of the constitution's own rules could not both be kept (judge defect rule_conflict, never a reject)
    conflicts = [f"# Conflicts between the constitution's own rules: {a.version}\n",
                 "Found by the chat judge (defect `rule_conflict`); such rows are kept, not rejected (wassname 2026-11-03). Feedback for the author.\n"]
    for b in a.batch:
        for f in ("rows", "rejected"):
            path = stage_dir(ROOT / "data", "judge", a.version, b) / f"{f}.jsonl"
            for r in read_jsonl(path) if path.exists() else []:
                for d in r["judge"]["defects"]:
                    if d["kind"] == "rule_conflict":
                        conflicts.append(f"- `{r['seed_id']}`: {d['why']} Text: \"{short(d.get('quote', ''), 200)}\"")
    (out / "constitution_conflicts.md").write_text("\n".join(conflicts) + ("\n" if len(conflicts) > 2 else "\nNone found.\n"))
    print(out / "index.md")


if __name__ == "__main__":
    main()
