"""Data build for one constitution: the whole DAG in one readable place. Steps read and write data/<NN>_<step>/<version>/<batch>/.

Usage: uv run --env-file .env python scripts/data/build.py --batch small [--upto seeds]  -- PI/Claude (opus-5-5), 2026-10-27
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path


from charcon.data import model_requests
from charcon.data.pipe import Pipe, Run, constitution_id, load_config, read_jsonl, redraw_chain
from charcon.data.checks import Jev, Regex
from charcon.data.generate import Generate, Requests
from charcon.data.judge import Judge
from charcon.data.decides import Decides
from charcon.data.reasons import Reasons
from charcon.data.contrast import Contrast
from charcon.data.factcheck import FactCheck
from charcon.data.edit import Edit
from charcon.data.export import Export
from charcon.data.docs import Casting, DocExport, DocJudge, DocRegex, Recast, SeedCheck, Translate
from charcon.data.discuss import Discuss, DiscussPlan
from charcon.data.seeds import Seeds
import check_notes  # same folder (scripts/data): this script runs as a file, so its folder is on sys.path

ROOT = Path(__file__).resolve().parents[2]
NAMES = re.compile(r"\b(?:Kimi|Moonshot|DeepSeek|Claude|Anthropic|ChatGPT|OpenAI|Gemini|Qwen|Alibaba)\b")

DOC_STEPS = {"seeds": Seeds(), "seedcheck": SeedCheck(), "casting": Casting(), "recast": Recast(), "translate": Translate(), "docregex": DocRegex(), "docjudge": DocJudge(),
             "docexport": DocExport()}  # batches named docs_*
DISCUSS_STEPS = {"discuss_plan": DiscussPlan(), "discuss": Discuss(), "docregex": DocRegex(), "docjudge": DocJudge(defects="discuss_judge_defects"),
                 "docexport": DocExport()}  # batches named discuss_*: documents that discuss the constitution, no seed
STEPS = {"seeds": Seeds(), "requests": Requests(), "generate": Generate(), "regex": Regex(), "jev": Jev(), "judge": Judge(), "decides": Decides(), "reasons": Reasons(), "contrast": Contrast(), "edit": Edit(), "edit2": Edit(10, "edit2", second_pass=True), "factcheck": FactCheck(), "export": Export()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="small")
    ap.add_argument("--upto", default=None, help="last step to run (default: the batch's last step)")
    ap.add_argument("--version", required=True, help="loads configs/data/<version>.yaml; `inherit: <version>` merges one level, except keys listed in `replace`")
    args = ap.parse_args()
    config = load_config(args.version)
    steps = DOC_STEPS if args.batch.startswith("docs") else DISCUSS_STEPS if args.batch.startswith("discuss") else STEPS
    if "decides" in steps and not config["decides"]["enabled"]:  # plain: keep only chats whose decision this constitution gives a reason for
        steps = {k: v for k, v in steps.items() if k != "decides"}
    if "reasons" in steps and not config["reasons"]["enabled"]:  # the notes reach the decision the way the constitution says to
        steps = {k: v for k, v in steps.items() if k != "reasons"}
    if "factcheck" in steps and not config["factcheck"]["enabled"]:  # a second-family fact read as a filter (DeepSeek teachers)
        steps = {k: v for k, v in steps.items() if k != "factcheck"}
    if "contrast" in steps and not config["contrast"]["enabled"]:  # prototype: a reply that differs from the no-constitution draw must be better by it
        steps = {k: v for k, v in steps.items() if k != "contrast"}
    if "seedcheck" in steps and not config["seedcheck"]["enabled"]:  # -6 on: document seeds that state a real-world error are dropped
        steps = {k: v for k, v in steps.items() if k != "seedcheck"}
    if "edit2" in steps and not config["edit"]["second_pass"]:  # v7+: a second edit pass on the first pass's output
        steps = {k: v for k, v in steps.items() if k != "edit2"}
    names = list(steps)
    upto = args.upto or names[-1]
    pipe = Pipe([steps[n] for n in names[: names.index(upto) + 1]])
    run = Run(version=config["version"], batch=args.batch, config=config)
    model_requests.RUN.update(version=run.version, batch=run.batch, log_dir=run.data / "logs/calls")  # every call, for show_row.py
    rows = pipe.run(run)
    summary(pipe, run, rows, upto)
    # every teacher reply keeps its hidden reasoning (wassname 2026-11-03); a missing one fails the build here, not in a later read
    bad = check_notes.check([s.folder(run) / "rows.jsonl" for s in pipe.steps if s.name in ("generate", "contrast", "recast", "discuss")])
    if bad:
        raise SystemExit("check_notes: teacher replies saved without hidden reasoning:\n" + "\n".join(bad[:20]))


def summary(pipe: Pipe, run: Run, rows: list[dict], upto: str):
    """The tail an agent reads after a build: rows per step, rejects by filter, what to read next. Also saved as build.md."""
    lines = ["| step | kept | rejected | top rejects |", "|:--|--:|--:|:--|"]
    for step in pipe.steps:
        f = step.folder(run)
        kept = sum(1 for _ in (f / "rows.jsonl").open())
        rej = Counter(json.loads(l)["filter"] for l in (f / "rejected.jsonl").open())
        lines.append(f"| {f.parent.parent.name}/{run.version}/{run.batch} | {kept} | {sum(rej.values())} | "
                     + ", ".join(f"{k} {v}" for k, v in rej.most_common(4)) + " |")
    names = ""
    if pipe.steps[-1].name == "export":  # visibility only, never a reject: names in trained text, read each hit in context
        counts = Counter()
        for r in rows:
            target = "".join(s["text"] for s in r["segments"] if s["label"])
            counts.update(m.group(0) for m in NAMES.finditer(target))
        names = f"Names in labelled text (hints to read, not defects): {dict(counts.most_common())}\n"
        if run.config["language_guard"] == "report":
            names += f"language_guard (report only): {sum(bool(r.get('language_mismatch')) for r in rows)}/{len(rows)} kept rows flagged\n"
    judge = next((s for s in pipe.steps if s.name == "judge"), None)
    if judge and run.config["judge_twice"] == "report":  # what reject-if-either and reject-only-if-both would have kept
        f = judge.folder(run)
        rs = [(json.loads(l), True) for l in (f / "rows.jsonl").open()] + [(json.loads(l), False) for l in (f / "rejected.jsonl").open()]
        both = [(k, r["judge2"].get("verdict") != "REGENERATE") for r, k in rs if "judge2" in r and "verdict" in r["judge2"]]
        names += (f"judge_twice (report only): first judge kept {sum(k for k, _ in both)}/{len(both)}, second kept {sum(k2 for _, k2 in both)}; "
                  f"disagree {sum(k != k2 for k, k2 in both)}; reject if either -> {sum(k and k2 for k, k2 in both)} kept, "
                  f"reject only if both -> {sum(k or k2 for k, k2 in both)} kept\n")
    ch = run.config["character"]  # the shared loader records the constitution's git commit (in whichever repo holds it)
    warn = " WARNING: uncommitted edits, so this build's text is not in git" if ch["constitution_dirty"] else ""
    pin = f"sha256 {ch['constitution_sha256'][:12]} (pinned, third-party text)" if ch.get("constitution_sha256") else f"commit {ch['constitution_commit']}"
    const = f"Constitution: {ch['constitution_path']} at {pin}{warn}\n"
    now = constitution_id(ch)  # stages reused from another build (cache, symlink) may have been built with another text
    for step in pipe.steps:
        rec = step.folder(run) / "constitution.txt"
        if step.uses_constitution and rec.exists() and rec.read_text().strip() != now:
            const += f"WARNING: {step.name} was built with {rec.read_text().strip()}, not {now}\n"
        elif step.uses_constitution and not rec.exists():
            const += f"note: {step.name} has no constitution record (built before 2026-11-01)\n"
    unreached = ""
    if run.batch in run.config["redraw"] and pipe.steps[-1].name == "export":  # after every draw so far (cg_collab2 for wassname 2026-11-03)
        chain = redraw_chain(run.config, run.batch)
        done = {r["seed_id"] for b in (run.batch, *chain) for r in read_jsonl(run.data / f"11_export/{run.version}/{b}/rows.jsonl")}
        lost = [r for r in read_jsonl(run.data / f"02_seeds/{run.version}/{chain[-1]}/rows.jsonl") if r["seed_id"] not in done]
        by = Counter(r["source"] for r in lost)
        unreached = (f"Seeds with no passing trace after {len(chain) + 1} draws: {len(lost)} ({dict(by)})\n" + "".join(
            f"- {r['source']} `{r['seed_id']}`: {(r.get('situation') or r['messages'][-1]['content'])[:120]!r}\n" for r in lost) + "\n")
    out = ROOT / "data/logs/data" / run.version / f"{run.batch}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    table = "\n".join(lines)
    text = f"""# data build {run.version} {run.batch} (upto {upto}): {len(rows)} rows

{table}

{const}
{names}{unreached}Read before training: for each filter and edit, examples it kept and examples it rejected or changed, in
data/<NN>_<step>/{run.version}/{run.batch}/rows.jsonl and rejected.jsonl (just stage-read {run.version} {run.batch}); every row whose
`edits` is non-empty (09_edit); one row's whole history: just show-row {run.version} <seed_id>.

{out.relative_to(ROOT)}
"""
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
