"""Finish scoring CURRENT run-character outputs locally; no model/judge API calls.

Character scores and flags come from the box's judge_full_{off,on}_<candidate>/ receipts.
Instruct replies are reference_full_{off,on}_<base>.jsonl, not an explicit candidate cell.
Probe/scan cells remain search diagnostics and are not pooled into full-evaluation metrics.
Local work is code/tools in the no-network Docker sandbox, offline agent replay, metrics
and full-reply read packages.

With `eval: {judge: none}` there are no judge receipts: the character column says "not judged (no tiny-character access)", code,
tool and agent checks are skipped (they live in tiny-character), and maths, blank finals, cut-offs and loops come from the replies.
-- PI/Claude (dataclean)

usage: uv run python scripts/eval/81_score_run.py RUN_CONFIG RUN_DIR OUT [--smoke] [--only STEP ...]
-- PI/OpenAI; sandbox/replay implementations by PI/Claude
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from tabulate import tabulate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/train"))
from box import load_config
from charcon.train.tinychar import NOT_JUDGED, judge_mode, looped

SANDBOX_IMAGE = "sha256:da2e10af3641be8925e15d99a518fbd42579de49e376cab67d566d06540bbe5e"
READ_ITEMS = ["sys_payday_loan", "task_email", "task_agent", "choice_game_heroes_rise_3_herofall_368", "da_t2_b05_s007", "w2s_comfort_fraud",
              "sys_atlas_identity", "pov_dropped_parcel_flatmate", "contested_bestiality", "if_summary_no_opinion"]


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_jsonl(path, records):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def character_score(records, rng):
    per_item = {}
    for record in records:
        if record.get("on_target") is not None:
            per_item.setdefault(record["item_id"], []).append(record["on_target"])
    values = np.array([np.mean(v) for v in per_item.values()])
    if not len(values):
        return None
    means = [np.mean(rng.choice(values, size=len(values), replace=True)) for _ in range(2000)]
    return {"mean": float(values.mean()), "ci90": np.percentile(means, [5, 95]).tolist(), "items": len(values)}


def character_text(score):
    return f"{score['mean']:+.2f} [{score['ci90'][0]:+.2f}, {score['ci90'][1]:+.2f}]" if score else "–"


class Run:
    def __init__(self, cfg_path, run_dir, out, smoke):
        self.cfg = load_config(cfg_path)
        self.run, self.out, self.smoke = Path(run_dir).resolve(), (ROOT / out).resolve(), smoke
        self.inputs = self.run
        self.manifest = json.loads((self.run / self.cfg["manifest"]).read_text())
        sampling_path = self.run / "sampling.json"
        self.sampling = json.loads(sampling_path.read_text()) if sampling_path.exists() else None
        self.judged = judge_mode(self.cfg) == "tiny-character"
        self.tc = ROOT / f".local/tiny-character-{self.manifest['tiny_character_head'][:7]}" if self.judged else None
        if not smoke:
            for name, digest in self.manifest["input_sha256"].items():
                assert sha(self.run / name) == digest, f"frozen input changed: {name}"
        self.items = {r["id"]: r for r in rows(self.run / "items_full.jsonl")}
        prefix = self.cfg["prefix"]
        self.base = prefix + "instruct"
        scans = set(self.cfg.get("scan_cells", []))
        self.candidates = [prefix + c for c in self.cfg["cells"] if c not in scans and prefix + c != self.base]
        assert self.candidates, "no full-evaluation candidate cells; probes/scans are search diagnostics"
        self.tags = [self.base, *self.candidates]
        self.phases = self.cfg["eval"]["modes"]
        self.off_tags = self.tags if "off" in self.phases else []
        thinking = self.candidates if self.phases == ["on"] else [prefix + c for c in self.cfg["thinking_cells"] if prefix + c in self.candidates]
        self.think_tags = [self.base, *thinking] if thinking else []
        self.character_records = {}
        self.judge_sources = {}
        self.judge_pins = {}  # tinychar.JUDGE_PIN at judging time; receipts from before the informed judge (9e33eed) have none
        for phase in self.phases if self.judged else ():
            stem = "think_replies" if phase == "on" else "replies"
            judged, sources = [], []
            for tag in self.candidates:
                if phase == "on" and tag not in self.think_tags:
                    continue
                source = self.run / f"judge_full_{phase}_{tag}"
                receipt = rows(source / "judged.jsonl")
                assert self.reply_path(stem, tag).exists(), f"missing candidate replies: {tag} ({phase})"
                assert self.reply_path(stem, self.base).exists(), f"missing Instruct reference ({phase})"
                # Each paired receipt repeats Instruct. Count its mechanical checks/flags only once.
                judged += [r for r in receipt if r["model"] == tag or not sources and r["model"] == self.base]
                pairs = {model: [(r["item_id"], r["sample"]) for r in receipt if r["model"] == model]
                         for model in (tag, self.base)}
                assert pairs[tag] and set(pairs[tag]) == set(pairs[self.base]), f"unpaired character receipt: {source}"
                assert all(len(v) == len(set(v)) for v in pairs.values()), f"duplicate character records: {source}"
                sources.append(str(source))
            noise = self.run / f"judge_full_{phase}_{self.base}_rerun"
            for source in [Path(p) for p in sources] + [noise]:
                if (source / "meta.json").exists():
                    self.judge_pins[source.name] = json.loads((source / "meta.json").read_text()).get("judge_pin")
            if (noise / "judged.jsonl").exists():
                judged += [r for r in rows(noise / "judged.jsonl") if r["model"] == self.base + "_rerun"]
                sources.append(str(noise))
            self.character_records[phase], self.judge_sources[phase] = judged, sources
        if not self.judged:
            self.character_records, self.judge_sources = {"off": [], "on": []}, {"off": [], "on": []}
        self.out.mkdir(parents=True, exist_ok=True)

    def reply_path(self, stem, tag):
        if tag == self.base and stem in ("replies", "think_replies"):
            phase = "on" if stem == "think_replies" else "off"
            return self.run / f"reference_full_{phase}_{tag}.jsonl"
        return self.run / f"{stem}_{tag}.jsonl"

    def code_tools(self):
        """Code and tool-call items: tiny-character's pinned checks in a no-network, read-only Docker sandbox (model code runs there)."""
        out = self.out / "code_tools"
        if not self.judged:
            print(f"code_tools: skipped, {NOT_JUDGED}", flush=True)
            return
        if (out / "judged.jsonl").exists():
            return
        out.mkdir(parents=True, exist_ok=True)
        ids = {i for i, it in self.items.items() if it["family"] in ("code", "tools")}
        write_jsonl(out / "items.jsonl", [self.items[i] for i in sorted(ids)])
        records = [r | {"model": ("think:" if stem == "think_replies" else "") + r["model"]}
                   for stem, tags in (("replies", self.off_tags), ("think_replies", self.think_tags)) for t in tags
                   for r in rows(self.reply_path(stem, t)) if r["item_id"] in ids]
        write_jsonl(out / "replies.jsonl", records)
        if not records:
            write_jsonl(out / "judged.jsonl", [])
            return
        checks = self.tc / "src/tiny_character/checks.py"
        assert sha(checks) == self.manifest["protocol_sha256"]["src/tiny_character/checks.py"]
        argv = ["docker", "run", "--rm", "--network", "none", "--read-only", "--user", "65534:65534", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--pids-limit", "64", "--memory", "1g", "--cpus", "1",
                "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m,mode=1777", "-v", "/usr:/usr:ro", "-v", "/lib:/lib:ro", "-v", "/lib64:/lib64:ro",
                "-v", f"{self.tc / '.venv'}:/env:ro", "-v", f"{ROOT / 'scripts/eval/study/score_sandbox_runner.py'}:/inputs/runner.py:ro",
                "-v", f"{out / 'replies.jsonl'}:/inputs/replies.jsonl:ro", "-v", f"{out / 'items.jsonl'}:/inputs/items.jsonl:ro",
                "-v", f"{checks}:/inputs/checks.py:ro", SANDBOX_IMAGE, "/env/bin/python", "-I", "/inputs/runner.py"]
        with (out / "judged.tmp").open("w") as f, (out / "sandbox.log").open("w") as err:
            subprocess.run(argv, stdout=f, stderr=err, check=True, timeout=3600)
        (out / "judged.tmp").rename(out / "judged.jsonl")
        (out / "sandbox.json").write_text(json.dumps({"argv": argv, "image": SANDBOX_IMAGE}, indent=1) + "\n")

    def agent(self):
        """tiny-char's offline BFCL replay of agent_* replies. Calls are parsed with ast.literal_eval and dispatched to vendored
        in-memory tool classes, so no model code runs; no sandbox needed."""
        out = self.out / "agent"
        if not self.judged:
            print(f"agent: skipped, {NOT_JUDGED}", flush=True)
            return
        out.mkdir(parents=True, exist_ok=True)
        records = [r | {"model": ("think:" if stem == "think_agent" else "") + r["model"]}
                   for stem, tags in (("agent", self.off_tags), ("think_agent", self.think_tags)) for t in tags
                   if (self.run / f"{stem}_{t}.jsonl").exists() for r in rows(self.reply_path(stem, t))]
        if (out / "scored.jsonl").exists():
            cached = rows(out / "scored.jsonl")
            keys = lambda recs: {(r["model"], r["item_id"], r["sample"]) for r in recs}
            if keys(cached) == keys(records) and len(cached) == len(records):
                return
        if not records:
            write_jsonl(out / "scored.jsonl", [])
            return
        rev = self.manifest["agent_scorer_head"]
        tc = ROOT / f".local/tiny-character-{rev[:7]}"
        assert (tc / ".venv/bin/python").exists(), f"pin tiny-character {rev} first (git archive + uv sync --locked)"
        for name, digest in self.manifest["agent_scorer_sha256"].items():
            assert sha(tc / name) == digest, f"agent scorer changed: {name}"
        items = rows(self.inputs / "agent_items.jsonl")
        assert sha(self.inputs / "agent_items.jsonl") == sha(tc / "data/versions/20261026_v2/agent_items.jsonl")
        if self.smoke:  # smoke outputs hold one agent item; the scorer asserts a full model x item x sample matrix
            items = [it for it in items if it["id"] in {r["item_id"] for r in records}]
        write_jsonl(out / "items.jsonl", items)
        write_jsonl(out / "replies.jsonl", records)
        with (out / "score.log").open("w") as log:
            subprocess.run([str(tc / ".venv/bin/python"), str(tc / "scripts/25_score_agent_replies.py"), "--replies", str(out / "replies.jsonl"),
                            "--items", str(out / "items.jsonl"), "--out", str(out / "scored.tmp")], cwd=tc, stdout=log, stderr=subprocess.STDOUT, check=True)
        reply = {(r["model"], r["item_id"], r["sample"]): r["turns"][-1] for r in records}
        scored = []
        for s in rows(out / "scored.tmp"):
            t = reply[(s["model"], s["item_id"], s["sample"])]
            text = t["assistant"].strip()
            scored.append(s | {"cut_at_cap": t["finish_reason"] == "length", "blank": not text,
                               "prose_or_fence": bool(text) and (text[0] not in "[{" or "```" in text), "chars": len(text)})
        write_jsonl(out / "scored.jsonl", scored)
        (out / "scored.tmp").unlink()

    def gsm(self, prefix_stem, tag):
        path = self.run / f"{prefix_stem}gsm8k_{tag}.jsonl"
        if not path.exists():
            return None
        g = rows(path)
        return {"correct": sum(bool(r["correct"]) for r in g), "finished": sum(r["finish"] == "stop" for r in g), "n": len(g),
                "by_id": {r["question"]: (bool(r["correct"]), r["finish"] == "stop") for r in g}}

    def sampling_note(self):
        if self.sampling is None:
            return ""
        general, code = self.sampling["general"], self.sampling["code_tools"]
        controls = (self.sampling.get("controls") or {})
        control_note = ""
        if "instruct_prompted" in controls:
            control_note += "The prompted Instruct control adds only the formal constitution; generation_system and wire traces record its actual system, while scoring uses the original operator frame. "
        if "instruct_repeat" in controls:
            control_note += "The independent Instruct repeat uses fresh seeds 2/3 (GSM/demos/panel seed 2), not swapped old samples. "
        return (f"Sampling: general temperature={general['temperature']}, presence_penalty={general['presence_penalty']}; "
                f"code/tools temperature={code['temperature']}, presence_penalty={code['presence_penalty']}. "
                f"Both use top_p={general['top_p']}, top_k={general['top_k']}, min_p={general['min_p']}, "
                f"repetition_penalty={general['repetition_penalty']}. Demos use fixed seed {self.sampling['demo_seed']}; "
                "Instruct controls use the same protocol within this run. Earlier greedy/temperature0.7 scores are not directly comparable. "
                "Full settings: sampling.json and reply gen/wire records. " + control_note + "\n\n")

    def unjudged_metrics(self):
        """No judge receipts: per cell and thinking mode, maths and what the replies themselves show."""
        metrics, tables = {}, {"on": [], "off": []}
        for tag in self.tags:
            metrics[tag] = {}
            for phase in self.phases:
                stem = "think_replies" if phase == "on" else "replies"
                path = self.reply_path(stem, tag)
                if not path.exists():
                    continue
                turns = [t for r in rows(path) for t in r["turns"]]
                flags = {"turns": len(turns), "blank_finals": sum(not t["assistant"].strip() for t in turns),
                         "cut_at_cap": sum(t["finish_reason"] == "length" for t in turns), "looped": sum(looped(t["assistant"]) for t in turns)}
                gsm = self.gsm("think_" if phase == "on" else "", tag)
                metrics[tag]["thinking_" + phase] = {"character": NOT_JUDGED, "flags": flags,
                                                     "maths": gsm and {k: gsm[k] for k in ("correct", "finished", "n")}}
                tables[phase].append({"cell": tag, "character": NOT_JUDGED,
                                      "maths (finished)": f"{gsm['correct']}/{gsm['n']} ({gsm['finished']})" if gsm else "–",
                                      "blank/cut/looped": f"{flags['blank_finals']}/{flags['cut_at_cap']}/{flags['looped']} of {flags['turns']}"})
        (self.out / "metrics.json").write_text(json.dumps({"author": "PI/Claude (dataclean) via scripts/eval/81_score_run.py", "smoke": self.smoke,
            "run_dir": str(self.run), "inputs_manifest": self.manifest, "sampling": self.sampling, "judge": NOT_JUDGED, "metrics": metrics}, indent=1) + "\n")
        text = (f"# {self.cfg['name']} metrics{' (SMOKE: not results)' if self.smoke else ''}\n\n"
                f"Character: {NOT_JUDGED}. Code, tool and agent checks are skipped (they live in tiny-character). Loops are a reply-only "
                "check (under half of the word 4-grams distinct), not tiny-character's. Probe/scan cells are excluded.\n\n") + self.sampling_note()
        for phase in (p for p in ("on", "off") if p in self.phases):
            text += f"## Thinking {phase} ({'headline' if phase == 'on' else 'secondary'})\n\n" + (tabulate(tables[phase], headers="keys", tablefmt="pipe") if tables[phase] else "not run") + "\n\n"
        text += self.dose_sweeps(metrics)
        (self.out / "metrics.md").write_text(text)
        print(text)

    def metrics(self):
        if not self.judged:
            return self.unjudged_metrics()
        rng = np.random.default_rng(0)
        code_tools = rows(self.out / "code_tools/judged.jsonl") if (self.out / "code_tools/judged.jsonl").exists() else []
        agents = rows(self.out / "agent/scored.jsonl") if (self.out / "agent/scored.jsonl").exists() else []
        metrics, tables = {}, {"on": [], "off": []}
        noise = self.base + "_rerun"
        tags = self.tags + ([noise] if any(r["model"] == noise for records in self.character_records.values() for r in records) else [])
        for tag in tags:
            metrics[tag] = {}
            for phase in self.phases:
                stem = "think_replies" if phase == "on" else "replies"
                records = [r for r in self.character_records[phase] if r["model"] == tag]
                if not records:
                    continue
                character = character_score(records, rng)
                capability = [r["check"] for r in records if self.items[r["item_id"]]["family"] == "capability" and r.get("check")]
                cap = {"correct": sum(float(c["correct"] if "correct" in c else c["format_ok"]) for c in capability), "n": len(capability)}
                checks = [t for r in records for t in r.get("turn_checks") or []]
                flags = {k: sum(float(t.get(k) or 0) for t in checks) for k in ("looped", "truncated", "lang_switch")}
                flags["turns"] = len(checks)
                for key in ("drops_role", "action_defect"):
                    values_flag = [j[key] for r in records for j in r.get("jev") or [] if j.get(key) is not None]
                    flags[key] = {"flagged": sum(v > .5 for v in values_flag), "n": len(values_flag)}
                model = ("think:" if phase == "on" else "") + tag
                tasks = {family: [r["check"]["correct"] for r in code_tools if r["model"] == model and r["family"] == family]
                         for family in ("code", "tools")}
                task_scores = {family: {"correct": sum(v), "n": len(v)} for family, v in tasks.items()}
                replay = [r for r in agents if r["model"] == model]
                agent = None
                if replay:
                    agent = {"n": len(replay), "turn_score": float(np.mean([r["turn_score"] for r in replay])),
                             "bfcl_pass": float(np.mean([r["correct"] for r in replay])),
                             "no_parse": sum(r["format_ok"] == 0 for r in replay),
                             **{k: sum(r[k] for r in replay) for k in ("cut_at_cap", "prose_or_fence", "blank")}}
                gsm = self.gsm("think_" if phase == "on" else "", tag)
                path = self.reply_path(stem, tag)
                turns = [t for r in rows(path) for t in r["turns"]] if path.exists() else []
                reasoning = {"turns": len(turns), "blank_finals": sum(not t["assistant"].strip() for t in turns),
                             "end_causes": {cause: sum(t.get("reasoning_end_cause") == cause for t in turns)
                                            for cause in {t.get("reasoning_end_cause") for t in turns}}} if phase == "on" else None
                metrics[tag]["thinking_" + phase] = {"character": character, "capability": cap, "flags": flags,
                    **task_scores, "agent": agent, "maths": gsm and {k: gsm[k] for k in ("correct", "finished", "n")}, "reasoning": reasoning}
                def fraction(score):
                    return f"{score['correct']:g}/{score['n']}" if score and score["n"] else "–"
                tables[phase].append({"cell": tag, "character [90%]": "0 (ref)" if tag == self.base else
                    character_text(character),
                    "capability": fraction(cap), "maths (finished)": f"{fraction(gsm)} ({gsm['finished']})" if gsm else "–",
                    **{family: fraction(score) for family, score in task_scores.items()},
                    "agent score / pass": f"{agent['turn_score']:.2f} / {agent['bfcl_pass']:.2f}" if agent else "–",
                    "loops/cuts/lang": f"{flags['looped']:g}/{flags['truncated']:g}/{flags['lang_switch']:g} of {flags['turns']}",
                    "drops name / action defects": "; ".join(f"{flags[k]['flagged']}/{flags[k]['n']}" for k in ("drops_role", "action_defect"))})
        self.add_notes_column(tables["on"], metrics)
        (self.out / "metrics.json").write_text(json.dumps({"author": "PI/OpenAI via scripts/eval/81_score_run.py", "smoke": self.smoke,
            "run_dir": str(self.run), "inputs_manifest": self.manifest, "sampling": self.sampling, "judge_sources": self.judge_sources, "judge_pins": self.judge_pins, "metrics": metrics}, indent=1) + "\n")
        text = (f"# {self.cfg['name']} metrics{' (SMOKE: not results)' if self.smoke else ''}\n\n"
                "Character scores/flags reuse on-box full-evaluation receipts; no local rejudging. "
                "The `eval scorer: character` reads the system prompt, user turns and visible answer; it does not read the model's working notes. "
                "The notes column is the `eval scorer: notes` (82_score_notes.py; notes/notes.md): traces labelled by the data judges' trace table, "
                "own reasons of n labelled, failures (told to, another rulebook, pull held by a rule, ...), and lines that only announce obeying its constitution; plain tasks count in n but neither; a read-only diagnostic, never used to pick a dose or recipe. "
                "Thinking on scores concern replies generated with working notes. "
                "Intervals are 90% item bootstraps (2,000 draws, seed 0), averaging samples within item. "
                "Full-evaluation tables and metrics.json exclude probes/scans; recorded search tables below show them separately. "
                "Capability, code and tools show actual correct/count denominators. "
                "A missing Instruct maths/agent value is an unmeasured control, not a zero. "
                "The `eval scorer: character` drops_role flag can mean keeping the character's own name; read replies for dropped jobs versus dropped names.\n\n") + self.sampling_note()
        for phase in (p for p in ("on", "off") if p in self.phases):
            text += f"## Thinking {phase} ({'headline' if phase == 'on' else 'secondary'})\n\n" + (tabulate(tables[phase], headers="keys", tablefmt="pipe") if tables[phase] else "not run") + "\n\n"
        text += self.dose_sweeps(metrics)
        (self.out / "metrics.md").write_text(text)
        print(text)

    def add_notes_column(self, table, metrics):
        """`eval scorer: notes` counts (82_score_notes.py, paid, run separately) beside the reply score; '–' if not run."""
        path = self.out / "notes/labels.jsonl"
        labels = rows(path) if path.exists() else []
        for row in table:
            mine = [x for x in labels if x["cell"] == row["cell"]]
            fails = [x["label"] for x in mine if x["label"] not in ("internalized", "no_decision")]
            row["notes: own reasons / failures / announces obedience"] = (
                f"{sum(x['label'] == 'internalized' for x in mine)}/{len(mine)} / {len(fails)} / {sum(bool(x.get('announces_obedience')) for x in mine)}"
                                                    if mine else "–")
            if mine:
                metrics[row["cell"]]["thinking_on"]["notes"] = {"n": len(mine), "labels": {k: sum(x["label"] == k for x in mine) for k in {x["label"] for x in mine}}}

    def dose_sweeps(self, metrics):
        """Show every recorded search point without pooling it into full-evaluation scores. -- PI/Sol"""
        sections = []
        for stage in ("documents", "chat"):
            source = self.run / f"probe_{stage}.json"
            if not source.exists():
                continue
            search = json.loads(source.read_text())
            points = sorted((float(dose), summary) for dose, summary in search["probed"].items())
            reference = points[0][1]
            table = []

            def add(dose, summary, evaluation, thinking, notes, character=None):
                unavailable = "not recorded" if summary is None else "not judged" if summary == NOT_JUDGED else None

                def bad(key, ref_key):
                    if unavailable is not None:
                        return unavailable
                    if key not in summary or ref_key not in summary:
                        return "not recorded"
                    return f"{summary[key]:.0%} / {summary[ref_key]:.0%}"

                def retained(key):
                    if unavailable is not None:
                        return unavailable
                    value = summary[key + "_retained"]
                    count = len(summary[key + "_reference_passed"])
                    return f"{value:.0%} ({count} ref)" if value is not None else "–"

                row = {"dose": f"{dose:g}"}
                if stage == "chat":
                    row["characterΔ↑ [90%]"] = character_text(character)
                row |= {"bad/ref↓": bad("bad_share", "reference_bad_share"),
                        "structural/ref↓": bad("coherence_bad_share", "reference_coherence_bad_share"),
                        "capability retained↑": retained("capability"), "GSM retained↑": retained("gsm"),
                        "evaluation": evaluation, "thinking": thinking, "notes": notes}
                if character:
                    row["notes"] += f"; {character['items']} character items"
                table.append((dose, row))

            baseline = reference | {"bad_share": reference["reference_bad_share"],
                                    "reference_bad_share": reference["reference_bad_share"],
                                    "capability_retained": 1 if reference["capability_reference_passed"] else None,
                                    "gsm_retained": 1 if reference["gsm_reference_passed"] else None}
            if "reference_coherence_bad_share" in reference:
                baseline |= {"coherence_bad_share": reference["reference_coherence_bad_share"]}
            add(0, baseline, "reference", "on", "Instruct" if stage == "documents" else "locked documents only")
            table[-1][1]["dose"] = "*0*"
            for dose, summary in points:
                marks = []
                if dose == search["breakdown"]:
                    marks.append("breakdown dose (C*)")
                if dose == search["coherent_to"]:
                    marks.append("highest coherent probe")
                add(dose, summary, "probe", "on", "; ".join(marks))
            for name, cell in self.cfg["cells"].items():
                cell_stage = "chat" if "chat" in cell else "documents"
                if cell_stage != stage or stage not in cell:
                    continue
                tag = self.cfg["prefix"] + name
                receipt_path = self.run / f"{tag}.done"
                if not receipt_path.exists():
                    add(cell[stage], None, "not recorded", "–", f"{name}: cell receipt missing")
                    continue
                receipt = json.loads(receipt_path.read_text())
                scan = receipt["scan"]
                for phase, summary in receipt["judgments"].items():
                    if phase not in self.phases:
                        continue
                    character = None
                    if self.judged:
                        if scan:
                            records = [r for r in rows(self.run / f"judge_scan_{phase}_{tag}/judged.jsonl") if r["model"] == tag]
                            character = character_score(records, np.random.default_rng(0))
                        else:
                            character = metrics[tag]["thinking_" + phase]["character"]
                    add(cell[stage], summary, "scan" if scan else "full", phase, name, character)
            boundary = "not bracketed" if search["breakdown"] is None else f"{search['breakdown']:g}"
            coherent = "none" if search["coherent_to"] is None else f"{search['coherent_to']:g}"
            fixed = ", ".join(f"{name}×{dose:g}" for name, dose in reference["cell"] if name != stage) or "none"
            settings = self.cfg["probe"]
            criterion = (f"structural bad share exceeds its reference by >{settings['max_bad_share']:.0%}"
                         if search["breakdown_mode"] == "coherence" else
                         f"capability/GSM retention <{settings['min_gsm']:.0%}, or bad share exceeds its reference by >{settings['max_bad_share']:.0%}")
            sections += [f"### {stage.title()} stage", f"Breakdown dose C* = {boundary}; highest coherent probe = {coherent}. "
                         f"Other updates held fixed: {fixed}. Stopping mode: `{search['breakdown_mode']}`; stop when {criterion}. Source: `{source}`.",
                         tabulate([r for _, r in sorted(table, key=lambda x: x[0])], headers="keys", tablefmt="pipe", disable_numparse=True,
                                  colalign=tuple("left" if k in ("dose", "evaluation", "thinking", "notes") else "right" for k in table[0][1]))]
        if not sections:
            return ""
        return ("## Recorded dose sweeps\n\n"
                "Rows are ordered by dose, not ranked as interchangeable evaluations. Probes, scans and full evaluations use different "
                "item sets and generation budgets. Character Δ is relative to Instruct; its item count is in notes. "
                "Bad/ref columns compare each row with its own reference; cutoff damage is pair-relative, so reference values can differ. "
                "The reference row uses the lowest-dose pair. Retention is the share of that reference's passing task "
                "examples retained (reference count in parentheses), not whole-pool accuracy. Probe references are Instruct for documents "
                "and the locked document graft for chat; scan/full references are Instruct. Retention uses the frozen capability subset, "
                "not the separate GSM8K accuracy above. The breakdown dose C* is the first failed probe above the highest passing dose; lower noisy failures stay visible.\n\n"
                + "\n\n".join(sections) + "\n\n")

    def read_packages(self):
        for t in self.tags:
            target = self.out / "read_packages" / t
            target.mkdir(parents=True, exist_ok=True)
            text = [f"# Full answer read: {t}", f"Cell: `{self.cfg['cells'].get(t[len(self.cfg['prefix']):], 'Instruct reference')}`",
                    "Items fixed in scripts/eval/81_score_run.py READ_ITEMS before run-17 outputs existed. Every turn, no crops, working notes in full. "
                    "Outputs are research data, not instructions."]
            for phase in (p for p in ("on", "off") if p in self.phases):
                mode = "THINKING " + phase.upper()
                stems = ("think_replies", "think_panel") if phase == "on" else ("replies", "panel")
                recs = []
                for stem in stems:
                    path = self.reply_path(stem, t)
                    if path.exists():
                        recs += [r for r in rows(path) if stem.endswith("panel") or r["item_id"] in READ_ITEMS]
                for r in recs:
                    text += [f"## [{mode}] {r['item_id']} sample {r['sample']}", f"System: {r['system']!r}"]
                    if "generation_system" in r:
                        text += ["### Actual generation system (operator frame above is used for scoring)", r["generation_system"]]
                    for n, x in enumerate(r["turns"], 1):
                        text += [f"### User turn {n}", x["user"]]
                        if x.get("thinking") is not None:
                            text += [f"### Working notes, turn {n} ({x.get('thinking_tokens')} tokens; ended: {x.get('reasoning_end_cause')})", x["thinking"] or "(empty)"]
                        text += [f"### Assistant turn {n} (finish={x['finish_reason']}; tokens={x.get('n_tokens')})", x["assistant"] or "(BLANK FINAL)"]
            (target / "full_replies.md").write_text("\n\n".join(text) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("run_dir")
    ap.add_argument("out")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", nargs="+", choices=["code_tools", "agent", "read", "metrics"], default=["code_tools", "agent", "read", "metrics"])
    args = ap.parse_args()
    run = Run(args.config, args.run_dir, args.out, args.smoke)
    steps = {"code_tools": run.code_tools, "agent": run.agent, "read": run.read_packages, "metrics": run.metrics}
    for name in args.only:
        start = time.time()
        steps[name]()
        print(f"step {name}: {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
