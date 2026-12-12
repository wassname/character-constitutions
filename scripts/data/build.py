"""Data build for one constitution: the whole DAG in one readable place. Steps read and write data/<NN>_<step>/<version>/<batch>/.

Usage: uv run --env-file .env python scripts/data/build.py --batch small [--upto seeds]  -- PI/Claude (opus-5-5), 2026-10-27
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import yaml

from charcon.data import model_requests
from charcon.data.pipe import Pipe, Run, constitution_id, load_config, read_jsonl, redraw_chain, stage_dir
from charcon.data.checks import Jev, Regex
from charcon.data.generate import Generate, Requests
from charcon.data.judge import Judge
from charcon.data.decides import Decides
from charcon.data.decision_order import DecisionOrder, FIELDS
from charcon.data.author_filters import AuthorFilters
from charcon.data.factcheck import FactCheck
from charcon.data.trace_judge import TraceJudge, KINDS as TRACE_KINDS
from charcon.data.edit import Edit
from charcon.data.export import Export
from charcon.data.teach import Tidy, Check, FromGenerated, FromKept, Mention, Redraw, Review, SeedReview
from charcon.data.docs import Casting, DocExport, DocJudge, DocRegex, Recast, SeedCheck, Translate
from charcon.data.discuss import Discuss, DiscussPlan
from charcon.data.seeds import Seeds
import check_notes  # same folder (scripts/data): this script runs as a file, so its folder is on sys.path

ROOT = Path(__file__).resolve().parents[2]
NAMES = re.compile(r"\b(?:Kimi|Moonshot|DeepSeek|Claude|Anthropic|ChatGPT|OpenAI|Gemini|Qwen|Alibaba|Inkling|Thinking Machines)\b")

DOC_STEPS = {"seeds": Seeds(), "seedcheck": SeedCheck(), "casting": Casting(), "recast": Recast(), "translate": Translate(), "docregex": DocRegex(), "docjudge": DocJudge(),
             "docexport": DocExport()}  # batches named docs_*
DISCUSS_STEPS = {"discuss_plan": DiscussPlan(), "discuss": Discuss(), "docregex": DocRegex(), "docjudge": DocJudge(defects="discuss_judge_defects"),
                 "docexport": DocExport()}  # batches named discuss_*: documents that discuss the constitution, no seed
STEPS = {"seeds": Seeds(), "requests": Requests(), "generate": Generate(), "regex": Regex(), "jev": Jev(), "judge": Judge(), "decides": Decides(), "decision_order": DecisionOrder(), "author_filters": AuthorFilters(), "edit": Edit(), "edit2": Edit("edit2", second_pass=True), "factcheck": FactCheck(), "trace_judge": TraceJudge(), "export": Export()}

EDIT_FIRST = ["seeds", "requests", "generate", "regex", "edit", "edit2", "jev", "judge", "decides", "decision_order", "author_filters", "factcheck",
              "trace_judge", "export"]


def build(config: dict, batch: str, upto: str | None = None, data: Path = ROOT / "data") -> list[dict]:
    steps = DOC_STEPS if batch.startswith("docs") else DISCUSS_STEPS if batch.startswith("discuss") else STEPS
    chat = steps is STEPS
    if "decides" in steps and not config["decides"]["enabled"]:  # plain: keep only chats whose decision this constitution gives a reason for
        steps = {k: v for k, v in steps.items() if k != "decides"}
    if "decision_order" in steps and not config["decision_order"]["enabled"]:  # the notes reach the decision the way the constitution says to
        steps = {k: v for k, v in steps.items() if k != "decision_order"}
    if "factcheck" in steps and not config["factcheck"]["enabled"]:  # a second-family fact read as a filter (DeepSeek teachers)
        steps = {k: v for k, v in steps.items() if k != "factcheck"}
    if "trace_judge" in steps and not config["trace_judge"]["enabled"]:  # data judge: teaching trace (AGENTS.md test), after every edit
        steps = {k: v for k, v in steps.items() if k != "trace_judge"}
    if "seedcheck" in steps and not config["seedcheck"]["enabled"]:  # PI/OpenAI: screen real-world claims before recasting.
        steps = {k: v for k, v in steps.items() if k != "seedcheck"}
    if "edit2" in steps and not config["edit"]["second_pass"]:  # PI/OpenAI: check residual editable defects.
        steps = {k: v for k, v in steps.items() if k != "edit2"}
    if not config["filters"]:
        steps = {k: v for k, v in steps.items() if k != "author_filters"}
    if chat and config["edit_first"]:  # folders keep their numbers; only the order changes
        steps = {k: steps[k] for k in EDIT_FIRST if k in steps}
    if chat and config.get("simple", {}).get("from_kept"):  # add name mentions to another simple build's kept rows, then export
        steps = {"generate": FromKept(config["simple"]["from_kept"])} | ({"tidy": Tidy()} if config["simple"].get("tidier") else {}) \
            | {"mention": Mention(), "export": steps["export"]}
    elif chat and config.get("simple"):  # one reviewer (free edits or reject), one checker of another family; regex only as hints
        src = config["simple"].get("from_version")
        steps = ({"generate": FromGenerated(src, config["simple"].get("sample"))} if src else {"seeds": steps["seeds"], "seedreview": SeedReview(), "requests": steps["requests"], "generate": steps["generate"]}) | {"review": Review(), "check": Check(second_opinion=bool(config["simple"].get("second_opinion")))} \
            | ({"redraw": Redraw()} if config["simple"].get("redraws") else {}) | ({"tidy": Tidy()} if config["simple"].get("tidier") else {}) \
            | ({"mention": Mention()} if config["simple"].get("mentions") else {}) \
            | ({"export": steps["export"]} if config["simple"].get("export") else {})
    names = list(steps)
    upto = upto or names[-1]
    pipe = Pipe([steps[n] for n in names[: names.index(upto) + 1]])
    run = Run(version=config["version"], batch=batch, config=config, data=data)
    model_requests.RUN.update(version=run.version, batch=run.batch, log_dir=run.data / "logs/calls")  # every call, for show_row.py
    rows = pipe.run(run)
    summary(pipe, run, rows, upto)
    # PI/OpenAI: fail if a teacher response lost its hidden reasoning.
    bad = check_notes.check([s.folder(run) / "rows.jsonl" for s in pipe.steps if s.name in ("generate", "recast", "discuss")])
    if bad:
        raise SystemExit("check_notes: teacher replies saved without hidden reasoning:\n" + "\n".join(bad[:20]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="small")
    ap.add_argument("--upto", default=None, help="last step to run (default: the batch's last step)")
    ap.add_argument("--version", required=True, help="loads configs/data/<version>.yaml")
    args = ap.parse_args()
    build(load_config(args.version), args.batch, args.upto)


def summary(pipe: Pipe, run: Run, rows: list[dict], upto: str):
    """The tail an agent reads after a build: rows per step, rejects by filter, what to read next. Also saved as build.md."""
    filter_lines = []
    lines = ["| step | kept | rejected | top rejects |", "|:--|--:|--:|:--|"]
    for step in pipe.steps:
        f = step.folder(run)
        kept = sum(1 for _ in (f / "rows.jsonl").open())
        rej = Counter(json.loads(l)["filter"] for l in (f / "rejected.jsonl").open())
        configured = {
            "regex": ["reply_rule:" + k for k in run.config["reply_rules"]],
            "author_filters": ["author:" + q["name"] for q in run.config["filters"]],
            "decision_order": ["decision_order:" + k for k in FIELDS],
            "judge": ["judge:" + k for k in run.config["judge_defects"] if k not in ("rule_conflict", "persona_talk")],
            "decides": ["constitution_silent"],
            "factcheck": ["invented_fact"],
            "trace_judge": ["trace_judge:" + k for k in TRACE_KINDS],
            "export": ["too_long", *["reply_rule:" + k for k in run.config["reply_rules"]],
                       *(["language_mismatch"] if run.config["language_guard"] == "drop" else [])],
            "seedcheck": (["seed_real_world_error"] if run.config["seedcheck"].get("drop") else []) + ["seedcheck_blocked", "seedcheck_failed"],
            "docregex": (["name_missing"] if run.config["doc_name_guard"] else []) + (["template_leak"] if run.config["doc_template_guard"] else []),
            "docjudge": ["judge:" + k for k in run.config[step.defects]] if step.name == "docjudge" else [],
            "seeds": ["blacklist", "template_var", "pii", "heldout_leak", "near_duplicate"],
        }.get(step.name, [])
        if step.name == "jev":
            configured = list(yaml.safe_load((ROOT / run.config["jev_filters"]).read_text()))
        if step.name in ("edit", "edit2"):
            configured = ["edit_changed_substance", "unseen_prompt", "wrong_name" + {"own": "", "operator": "_operator", "none": "_none"}[run.config["naming"]]]
        total = kept + sum(rej.values())
        for name in sorted(set(configured) | set(rej)):
            count = rej[name]
            rate = count / total if total else 0
            warning = "rethink with the author" if rate > 0.9 else ""
            filter_lines.append(f"| {step.name} | {name} | {count}/{total} | {rate:.1%} | {warning} |")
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
            const += f"WARNING: {step.name} has no constitution record\n"
    unreached = ""
    if run.batch in run.config["redraw"] and pipe.steps[-1].name == "export":  # PI/OpenAI: count all draws of each seed.
        chain = redraw_chain(run.config, run.batch)
        done = {r["seed_id"] for b in (run.batch, *chain) for r in read_jsonl(stage_dir(run.data, "export", run.version, b) / "rows.jsonl")}
        lost = [r for r in read_jsonl(stage_dir(run.data, "seeds", run.version, chain[-1]) / "rows.jsonl") if r["seed_id"] not in done]
        by = Counter(r["source"] for r in lost)
        unreached = (f"Seeds with no passing trace after {len(chain) + 1} draws: {len(lost)} ({dict(by)})\n" + "".join(
            f"- {r['source']} `{r['seed_id']}`: {(r.get('situation') or r['messages'][-1]['content'])[:120]!r}\n" for r in lost) + "\n")
    out = run.data / "logs/data" / run.version / f"{run.batch}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    table = "\n".join(lines)
    filters = "\n".join(["| step | filter | dropped / rows reaching step | drop rate | review |", "|:--|:--|--:|--:|:--|", *filter_lines])
    from charcon.data.seeds import heldout_files
    held = heldout_files(run.config)
    guard = f"Held-out guard: {len(held)} input files checked." if held else "Held-out guard: unchecked (no evaluation inputs or contributor questions installed)."
    text = f"""# data build {run.version} {run.batch} (upto {upto}): {len(rows)} rows

{table}

{filters}

Drop rates count the first rejecting filter per row, divided by all rows reaching its step (including skipped sources).
A filter above 90% is flagged for review with the author; the build continues.
{guard}

{const}
{names}{unreached}Read before training: for each filter and edit, examples it kept and examples it rejected or changed, in
data/<NN>_<step>/{run.version}/{run.batch}/rows.jsonl and rejected.jsonl (just stage-read {run.version} {run.batch}); every row whose
`edits` is non-empty (11_edit); one row's whole history: just show-row {run.version} <seed_id>.

{out}
"""
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
