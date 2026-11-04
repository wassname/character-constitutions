"""Show one row's whole history, stage by stage: for every model call made on it, the exact messages the model saw, its reply, hidden
reasoning, served model and cost; for Jev checks, the state, questions, both views' answers and vent (wassname 2026-11-03: "ALWAYS store
everything" and "a full view of what each judge and eval candidate sees ... and also check the vent fields").
Reads the call log every build writes (data/logs/calls/<version>.jsonl: one line per call, cache hits included) and the caches it points
to. Builds before 2026-11-03 14:20 AWST have no call log.
Usage: just show-row <version> <seed_id> [--full]    (prompts over 3000 characters are cut unless --full)
--prompts-seen <version> <batch> <out.md>: one full rendered call per step, the first in the log (build stages folders: prompts_seen.md)
-- PI/Claude (chatdata, opus-5-5)
"""
import argparse
import json
from pathlib import Path

from charcon.data.model_requests import message_parts
from charcon.data.pipe import ROOT, read_jsonl

CUT = 3000


def text(t, full):
    t = t if isinstance(t, str) else json.dumps(t, ensure_ascii=False, indent=1)
    return t if full or len(t) <= CUT else t[:CUT] + f"\n… [{len(t) - CUT} more characters; --full shows them]"


def jev_rows(trace: str, keys: set) -> dict:
    out = {}
    for line in (Path(trace) / "decisions_cache.jsonl").open():
        if any(k in line[:120] for k in keys):  # the key is the first field; skip json parsing of the rest
            row = json.loads(line)
            if row["key"] in keys:
                out[row["key"]] = row
    return out


def render(call: dict, full: bool, jev: dict) -> list[str]:
    if call["kind"] == "jev":
        row = jev[call["key"]]
        req, body = row["request"], row["body"]
        answers = {k: v for k, v in body["answers"].items() if k != "vent"}
        vent = sorted(body["answers"].get("vent", {}).get("probabilities", {}).items(), key=lambda x: -x[1])[:8]
        return [f"**Jev** ({body['model']}, ${body['usage']['cost']:.5f})", "", "State seen:", "```", text(req["state"], full), "```",
                "Questions:", "```", text(req["questions"], full), "```", f"Answers: `{json.dumps(answers)[:600]}`", f"Vent (top 8): `{vent}`"]
    path = Path(call["cache"]) / f"{call['key']}.json"
    completed = path.exists()
    rec = json.loads((path if completed else path.parent / "attempts" / path.name).read_text())
    body = rec["request"]["body"]
    if completed:
        reply, notes, cost = message_parts(rec)
        resp = rec["response"]
        out = [f"**{body['model']}** served as {resp.get('model')} by {resp.get('provider')}, ${cost:.5f}, attempt {rec['request'].get('attempt')}", ""]
    else:
        out = [f"**{body['model']} request not completed:** {rec['status']}. Attempted messages below; no valid model reply.", ""]
    if "moderation_retry_of" in call:
        out += [f"Truthful research-context retry of `{call['moderation_retry_of']}`.", ""]
    for m in body["messages"]:
        out += [f"[{m['role']}]", "```", text(m["content"], full), "```"]
    if not completed:
        if rec["status"] == "received":
            out += [f"HTTP status: {rec['status_code']}", "Raw provider response:", "```", text(rec["raw_body"], full), "```"]
        return out
    if notes:
        out += ["Hidden reasoning:", "```", text(notes, full), "```"]
    out += ["Reply:", "```", text(reply, full), "```"]
    return out


def calls_for(version: str, pred) -> list[dict]:
    path = ROOT / "data/logs/calls" / f"{version}.jsonl"
    assert path.exists(), f"no call log for {version} (older builds have none): {path}"
    return [c for c in read_jsonl(path) if pred(c)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("version")
    ap.add_argument("seed_id", nargs="?")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--prompts-seen", nargs=2, metavar=("BATCH", "OUT"))
    a = ap.parse_args()
    if a.prompts_seen:
        batch, out = a.prompts_seen
        firsts = {}
        for c in calls_for(a.version, lambda c: c["batch"] == batch):
            firsts.setdefault(c["step"], c)
        jev = {}
        for trace in {c["trace"] for c in firsts.values() if c["kind"] == "jev"}:
            jev |= jev_rows(trace, {c["key"] for c in firsts.values() if c["kind"] == "jev"})
        lines = [f"# Prompts seen: {a.version} / {batch}\n", "One full call per step (the first in the call log), exactly as the model saw it.\n"]
        for step, c in firsts.items():
            lines += [f"\n## {step} (row `{c['seed_id']}`)\n"] + render(c, True, jev)
        Path(out).write_text("\n".join(lines) + "\n")
        print(out)
        return
    calls = calls_for(a.version, lambda c: c["seed_id"] == a.seed_id or c["seed_id"].startswith(a.seed_id + "_"))
    assert calls, f"no calls logged for {a.seed_id} in {a.version}"
    jev = {}
    for trace in {c["trace"] for c in calls if c["kind"] == "jev"}:
        jev |= jev_rows(trace, {c["key"] for c in calls if c["kind"] == "jev"})
    seen, lines = set(), [f"# {a.version} / `{a.seed_id}`: every model call\n"]
    for c in calls:
        if (c["step"], c["key"]) in seen:  # a rerun that hit the cache logs the same call again
            continue
        seen.add((c["step"], c["key"]))
        lines += [f"\n## {c['step']} ({c['batch']}, row `{c['seed_id']}`)\n"] + render(c, a.full, jev)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
