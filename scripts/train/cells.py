"""Evaluate graft cells: merge the listed LoRA updates onto untouched Instruct (fp16), serve with vLLM, generate the frozen
protocol (two samples for tiny-character items, fixed-seed demos/panel, code/tools and GSM60), with Qwen thinking sampling.
Thinking on is the default; eval.modes explicitly opts into historical two-mode execution. Instruct gets matching controls. -- PI/OpenAI
With `eval: {judge: none}` the character judge is skipped (receipts say so), code/tool/agent
items are not generated (their checks live in tiny-character), and probes judge coherence from GSM and blank/loop/cut-off replies
(tinychar.unjudged_comparison) -- PI/Claude (dataclean). Scan cells use the calibrated quarter (1 sample, thinking on); --probe
uses the calibrated probe subset instead (box.py search_adapter). The per-run choices live
in configs/runs/*.yaml. Default `hot_swap: true` reuses one local vLLM server per invocation; errors never fall back. -- PI/OpenAI

usage: python scripts/train/cells.py RUN_CONFIG --run-dir outputs/run17/run --instruct PATH --adapter name=path ... --cells name ...
       [--smoke-rows N]   (smoke: one row per item family, else the first N rows; GSM N)          -- PI/Claude (opus-5-5), 2026-10-28
"""
import argparse
import hashlib
from contextlib import contextmanager, ExitStack, nullcontext
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.train.tinychar import (NOT_JUDGED, SUBSETS, evaluation_items, judge, judged, sandbox_scored, swapped_reference,
                                    unjudged_comparison, write_rows)
from charcon.train.sampling import CONTROL_POLICY, GENERAL, SEEDS, record_sampling, validate_reply_sampling
from charcon.train.logs import append_command_log
from box import load_config
GEN = [("items.jsonl", "replies", 2), ("demos.jsonl", "demos", 1), ("panel.jsonl", "panel", 1), ("pov.jsonl", "pov", 1),
       ("small_tasks.jsonl", "small_tasks", 2), ("agent_items.jsonl", "agent", 2)]
THINK_GEN = [("items.jsonl", "think_replies", 2), ("demos.jsonl", "think_demos", 1), ("panel.jsonl", "think_panel", 1),
             ("agent_items.jsonl", "think_agent", 2)]
REFERENCE_GEN = [g for g in GEN if g[1] in ("demos", "panel")]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def expand(cell: dict, cfg: dict) -> list[tuple[str, float]]:
    """Cell doses override frozen doses for evaluation, without changing the training parent. -- PI/OpenAI"""
    parts = {n: float(spec["dose"]) for n, spec in cfg.get("base_adapters", {}).items()}
    parts.update({n: float(k) for n, k in cell.items()})
    return list(parts.items())


def reference_task_paths(out: Path, tag: str, thinking: bool, agent: bool) -> dict[str, Path]:
    prefix = "think_" if thinking else ""
    paths = {"gsm8k": out / f"{prefix}gsm8k_{tag}.jsonl"}
    paths |= {stem: out / f"{prefix}{stem}_{tag}.jsonl" for _, stem, _ in REFERENCE_GEN}
    if agent:
        paths["agent"] = out / f"{prefix}agent_{tag}.jsonl"
    return paths


def evaluation_phases(cfg, cell_name):
    """Scans stay thinking ON; full cells default ON without a thinking_cells allowlist. -- PI/OpenAI"""
    if cell_name in cfg.get("scan_cells", []) or cfg["eval"]["modes"] == ["on"]:
        return ["on"]
    return ["off", "on"] if cell_name in cfg["thinking_cells"] else ["off"]


def validate_controls(cfg, requested):
    controls = cfg.get("controls", [])
    assert isinstance(controls, list) and len(set(controls)) == len(controls) and set(controls) <= CONTROL_POLICY.keys(), "invalid controls"
    assert not controls or not cfg.get("base_adapters"), "controls require pristine Instruct, not frozen base_adapters"
    for name in controls:
        assert name not in cfg["cells"] or cfg["cells"][name] == {}, f"control {name} must have no adapter updates"
    assert all(name not in CONTROL_POLICY or name in controls for name in requested), "control cell requires an explicit controls entry"


def generation_tasks(cfg, scan, phase):
    extra = [(g["file"], g["stem"], g["samples"]) for g in cfg.get("extra_gen", [])]
    gens = [("items.jsonl", "think_replies", 1)] if scan else GEN + extra if phase == "off" else THINK_GEN
    return gens if judged(cfg) else [g for g in gens if g[0] != "agent_items.jsonl"]


def validate_tiny_file(src, target, samples, sample_offset=0, prefix=None):
    records, items = rows(target), rows(src)
    expected = {(item["id"], sample) for item in items for sample in range(samples)}
    actual = {(row["item_id"], row["sample"]) for row in records}
    assert len(records) == len(expected) and actual == expected, f"partial or duplicate replies: {target}"
    validate_reply_sampling(records, items, sample_offset, prefix)


def validate_gsm_records(records, count, seed=0, prefix=None):
    assert len(records) == count, "partial GSM replies"
    for row in records:
        request = row["call"]["request"]
        assert all(request.get(k) == v for k, v in GENERAL.items()), "incompatible cached GSM sampling"
        assert request["seed"] == seed, "incompatible cached GSM seed"
        systems = [m["content"] for m in request["messages"] if m["role"] == "system"]
        assert systems == ([] if prefix is None else [prefix]), "incompatible cached GSM system"


def control_prompt(out, character):
    path = out / "constitution_control.md"
    text = character["constitution_body"]
    assert text.strip()
    if path.exists():
        assert path.read_text() == text, "constitution prompt changed on resume"
    else:
        path.write_text(text)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--instruct", type=Path, required=True)
    ap.add_argument("--adapter", action="append", default=[], help="name=path")
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--vllm", default=os.environ.get("VLLM", "/opt/vllm/bin/vllm"))
    ap.add_argument("--deadline", type=float, default=float(os.environ.get("BOX_DEADLINE", time.time() + 86400)))
    ap.add_argument("--smoke-rows", type=int, default=0)
    ap.add_argument("--smoke-cuda-graphs", action="store_true", help="tiny smoke only: capture graphs instead of enforcing eager")
    ap.add_argument("--weight-snapshots", action="store_true", help="tiny smoke only: save served kernel tensors for hot/cold comparison")
    ap.add_argument("--probe", action="store_true", help="calibrated tiny-character probe, judged against members at zero")
    args = ap.parse_args()
    assert not args.weight_snapshots or args.smoke_rows, "weight snapshots are tiny-smoke evidence only"
    assert not args.smoke_cuda_graphs or args.smoke_rows, "graph smoke requires --smoke-rows"
    cfg = load_config(args.config)
    validate_controls(cfg, args.cells)
    out = args.run_dir.resolve()
    constitution_prompt = control_prompt(out, cfg["character"]) if "instruct_prompted" in cfg.get("controls", []) else None
    record_sampling(out, cfg.get("controls", []))
    assert all("temperature" not in g for g in cfg.get("extra_gen", [])), "extra_gen.temperature: sampling is now selected per item"
    manifest = json.loads((out / cfg["manifest"]).read_text())
    if not args.smoke_rows:
        for name, digest in manifest["input_sha256"].items():
            assert sha(out / name) == digest, f"frozen input changed: {name}"
    adapters = dict(a.split("=", 1) for a in args.adapter)
    env = dict(os.environ, IT=str(args.instruct), MERGE_DTYPE="float16")
    hot_swap = cfg.get("hot_swap", True)
    if hot_swap or args.weight_snapshots:
        env.update(VLLM_SERVER_DEV_MODE="1", PYTHONPATH=str(ROOT / "src"))  # vLLM imports charcon.train.hot_worker
    if hot_swap:
        from charcon.train.hot_weights import validate_adapter

        assert not os.environ.get("KGROUPS"), "hot cells require ungrouped adapter doses"
        hot_adapters = list(dict.fromkeys(adapters[n] for c in args.cells for n, _ in expand(cfg["cells"][c], cfg)))
        for path in hot_adapters:
            validate_adapter(path)
    log_path = out / "run.md"

    def log(text):
        print(text, flush=True)
        with log_path.open("a") as f:
            f.write(text + "\n\n")

    def command(argv, name):
        remaining = args.deadline - time.time()
        assert remaining > 0, "deadline reached"
        with append_command_log(out / name, argv) as f:
            subprocess.run(list(map(str, argv)), cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=remaining)

    def inputs(name):
        path = out / name
        if not judged(cfg):  # code/tool/agent items: their checks live in tiny-character
            lines = [l for l in path.read_text().splitlines(keepends=True) if not sandbox_scored(json.loads(l))]
            path = out / f"unjudged_{name}"
            path.write_text("".join(lines))
        if args.smoke_rows:  # first row of every item family (so code, tools and capability scorers run), else the first N rows
            small = out / f"smoke_{name}"
            lines = path.read_text().splitlines(keepends=True)
            fams = [json.loads(l).get("family") for l in lines]
            firsts = [l for i, (l, f) in enumerate(zip(lines, fams)) if f is not None and f not in fams[:i]]
            small.write_text("".join(firsts if len(firsts) > args.smoke_rows else lines[: args.smoke_rows]))
            return small
        return path

    def serve(model, tag, extra, log_file):
        startup = time.monotonic()
        aliases = [n for n in dict.fromkeys([cfg["prefix"] + c for c in args.cells] + [cfg["prefix"] + "instruct"]) if n != tag] if hot_swap else []
        hot_args = ["--host", "127.0.0.1", "--worker-extension-cls", "charcon.train.hot_worker.HotSwapWorker"] if hot_swap or args.weight_snapshots else []
        argv = [args.vllm, "serve", str(model), "--served-model-name", tag, *aliases, "--dtype", "float16", "--max-model-len", str(cfg.get("max_model_len", 16384)),
                "--gpu-memory-utilization", os.environ.get("VLLM_GPU_UTIL", "0.90"), "--max-num-seqs", "128",
                "--limit-mm-per-prompt", '{"image":0,"audio":0}', *(["--enforce-eager"] if args.smoke_rows and not args.smoke_cuda_graphs else []), "--port", "8000", *hot_args, *extra]
        # CUDA graphs on (no --enforce-eager) outside the smoke: run 19 groups_0.7 decoded ~13 tokens/s per sequence in eager mode at 32
        # running, and a third of its time had under 8 sequences left (long thinking tails), where per-sequence speed is all that counts.
        with append_command_log(log_file, argv) as f:
            server = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        ready_by = min(args.deadline, time.time() + 3600)
        while time.time() < ready_by:
            if server.poll() is not None:
                raise RuntimeError(f"server exited: {log_file}")
            try:
                with urllib.request.urlopen("http://localhost:8000/v1/models", timeout=3) as response:
                    assert json.load(response)["data"][0]["id"] == tag
                markers = [line for line in log_file.read_text(errors="replace").splitlines()
                           if "flashinfer" in line.lower() and any(word in line.lower() for word in ("compil", "building", "ninja"))]
                log(f"VLLM_READY {tag}: {time.monotonic() - startup:.1f}s; FlashInfer build log markers={len(markers)}; cache configured={bool(cfg.get('flashinfer_cache'))}")
                return server
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(2)
        stop(server)
        raise TimeoutError(f"vLLM readiness deadline for {tag}")

    def stop(server):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(server.pid, sig)
            except ProcessLookupError:
                return
            try:
                server.wait(timeout=60)
                return
            except subprocess.TimeoutExpired:
                continue

    def merge(cell, tag):
        merged = out / "merged_model"
        assert not merged.exists(), f"unremoved merged model: {merged}"
        (first, k0), *rest = cell
        argv = [sys.executable, ROOT / "scripts/train/02_merge.py", args.instruct, adapters[first], merged, str(k0)]
        for n, k in rest:
            argv.extend(["--add", adapters[n], str(k)])
        command(argv, f"merge_{tag}.log")
        return merged

    hot_server = None

    def post(endpoint, body):
        # Control calls get 30 min, not the whole lease: when vLLM's engine died mid-swap (cgroup OOM, 2026-12-06) its API server
        # never closed the connection and this call waited 5 h with the GPU idle.
        request = urllib.request.Request("http://localhost:8000/" + endpoint, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=min(1800, args.deadline - time.time())) as response:
            return json.load(response)

    @contextmanager
    def cell_server(cell, tag, probing=False):
        nonlocal hot_server
        if hot_swap:
            if hot_server is None:
                hot_server = serve(args.instruct, tag, ["--reasoning-parser", "qwen3"], out / "vllm_hot.log")
                servers.callback(stop, hot_server)
            post("pause?mode=wait", {})  # Pause drains requests and clears the prefix cache.
            updates = [(adapters[n], k) for n, k in cell]
            result = post("collective_rpc", {"method": "hot_swap_weights", "args": [str(args.instruct), hot_adapters, updates]}) if hot_adapters else {"results": []}
            assert not hot_adapters or result["results"] and all(r["loaded_parameters"] > 0 for r in result["results"]), result
            report = {"base": str(args.instruct), "dtype": "float16", "groups": {},
                      "adapters": [{"adapter": path, "scale": dose} for path, dose in updates], "workers": result["results"]}
            (out / f"merge_{tag}.json").write_text(json.dumps(report, indent=2))
            post("resume", {})
            if args.weight_snapshots:
                post("collective_rpc", {"method": "hot_weight_snapshot", "args": [str(out / f"weights_{tag}.safetensors")]})
            yield
        else:
            merged, server = merge(cell, tag) if cell else None, None
            try:
                report = json.loads((merged / "merge_report.json").read_text()) if merged else {
                    "base": str(args.instruct), "dtype": "float16", "groups": {}, "adapters": []}
                if not probing:
                    assert report["groups"] == {} and report["dtype"] == "float16" and len(report["adapters"]) == len(cell), report
                (out / f"merge_{tag}.json").write_text(json.dumps(report, indent=2))
                server = serve(merged if merged else args.instruct, tag, ["--reasoning-parser", "qwen3"], out / f"vllm_{'probe_' if probing else ''}{tag}.log")
                if args.weight_snapshots:
                    post("collective_rpc", {"method": "hot_weight_snapshot", "args": [str(out / f"weights_{tag}.safetensors")]})
                yield
            finally:
                if server is not None:
                    stop(server)
                if merged is not None and merged.exists():
                    shutil.rmtree(merged)

    def tiny_inputs(size):
        ids = cfg.get("items_subset", SUBSETS["full"]) if size == "full" else cfg[size]["items_subset"]
        target = evaluation_items(out / "items.jsonl", out / f"items_{size}.jsonl", ids, size,
                                  cfg.get("extra_items", []), min(args.smoke_rows, 3))
        if not judged(cfg):
            write_rows(target, [r for r in rows(target) if not sandbox_scored(r)])
        return target

    def gsm8k(tag, target, thinking_budget, log_name, seed=0, system_prefix_file=None):
        gsm = inputs("gsm8k_long60.jsonl")
        prefix = system_prefix_file.read_text() if system_prefix_file else None
        if target.exists():
            validate_gsm_records(rows(target), len(rows(gsm)), seed, prefix)
            return
        command([sys.executable, ROOT / "scripts/eval/26_gsm8k.py", "eval", tag, target, "--n", str(len(rows(gsm))), "--items", gsm,
                 "--trace", str(target) + ".wire.jsonl", "--seed", str(seed),
                 *(["--system-prefix-file", system_prefix_file] if system_prefix_file else []),
                 *(["--thinking-budget", str(thinking_budget)] if thinking_budget else []),
                 *(["--max-tokens", "32"] if args.smoke_rows else [])], log_name)

    def generate_tiny(src, target, tag, reference, thinking, samples, sample_offset=0, system_prefix_file=None):
        prefix = system_prefix_file.read_text() if system_prefix_file else None
        if target.exists():
            validate_tiny_file(src, target, samples, sample_offset, prefix)
            return
        budget = 32 if args.smoke_rows else cfg["probe"]["thinking_budget"] if args.probe else cfg["thinking_budget"]
        think = ["--thinking-budget", str(budget), "--tokenizer", str(args.instruct)] if thinking else []
        limit = ["--max-tokens-cap", "32"] if args.smoke_rows else []
        controls = ["--sample-offset", str(sample_offset)] + (["--system-prefix-file", system_prefix_file] if system_prefix_file else [])
        command([sys.executable, ROOT / "scripts/eval/19_gen_replies.py", src, target, tag, reference, "--samples", str(samples), "--workers", "96", "--trace", str(target) + ".wire.jsonl", *think, *limit, *controls], f"gen_{target.stem}.log")
        validate_tiny_file(src, target, samples, sample_offset, prefix)

    def probe(cell_name, cell, tag):
        p = cfg["probe"]
        receipt = out / f"probe_{tag}.done"
        if receipt.exists():
            log(f"Skip probe {tag}: already complete.")
            return
        assert args.deadline - time.time() > 900, f"deadline near: probe {tag} not run"
        start = time.monotonic()
        log(f"## probe {tag}: " + ", ".join(f"{n}×{k:g}" for n, k in cell))
        reference = p["reference"]
        target = out / f"probe_{tag}.jsonl"
        with cell_server(cell, tag, probing=True):
            generate_tiny(tiny_inputs("probe"), target, tag, reference, p["thinking"], 1)
            if not judged(cfg):  # no character judge: GSM is the capability signal
                budget = (32 if args.smoke_rows else p["thinking_budget"]) if p["thinking"] else 0
                gsm8k(tag, out / f"probe_gsm8k_{tag}.jsonl", budget, f"probe_gsm8k_{tag}.log")
        summary = {"model": tag, "cell": cell, "breakdown_mode": p["breakdown"]}
        if tag != reference and judged(cfg):
            summary |= judge(target, out / f"probe_{reference}.jsonl", out / f"judge_probe_{tag}", args.deadline, out / "items.jsonl", cfg["character"])
        elif tag != reference:
            summary |= unjudged_comparison(rows(target), rows(out / f"probe_{reference}.jsonl"),
                                           rows(out / f"probe_gsm8k_{tag}.jsonl"), rows(out / f"probe_gsm8k_{reference}.jsonl"))
        summary["elapsed_seconds"] = time.monotonic() - start
        receipt.write_text(json.dumps(summary, indent=2))
        log(f"PROBE COMPLETE {tag}: " + json.dumps(summary))

    with ExitStack() as servers:
        baseline = cfg["prefix"] + "instruct"
        for cell_name in args.cells:
            cell = expand(cfg["cells"][cell_name], cfg)
            assert all(n in adapters for n, _ in cell), (cell_name, cell, list(adapters))
            tag = cfg["prefix"] + cell_name
            if args.probe:
                probe(cell_name, cell, tag)
                continue
            if (out / f"{tag}.done").exists():
                if cell_name in cfg.get("controls", []):
                    offset = CONTROL_POLICY["instruct_repeat"]["sample_offset"] if cell_name == "instruct_repeat" else 0
                    prefix = constitution_prompt.read_text() if cell_name == "instruct_prompted" else None
                    src = tiny_inputs("full")
                    for phase in evaluation_phases(cfg, cell_name):
                        validate_tiny_file(src, out / f"reference_full_{phase}_{baseline}.jsonl", 2)
                        for name, stem, samples in generation_tasks(cfg, False, phase):
                            source = src if name == "items.jsonl" else inputs(name)
                            validate_tiny_file(source, out / f"{stem}_{tag}.jsonl", samples, offset, prefix)
                        stem = "think_" if phase == "on" else ""
                        count = len(rows(inputs("gsm8k_long60.jsonl")))
                        validate_gsm_records(rows(out / f"{stem}gsm8k_{baseline}.jsonl"), count)
                        validate_gsm_records(rows(out / f"{stem}gsm8k_{tag}.jsonl"), count, SEEDS[offset], prefix)
                log(f"Skip {tag}: already complete.")
                continue
            assert not any((out / f"{stem}_{tag}.jsonl").exists() for stem in ("replies", "think_replies")), f"{tag} has partial outputs; archive them first"
            assert args.deadline - time.time() > 1200, f"deadline near: {tag} and later cells not run"
            start = time.monotonic()
            log(f"## {tag}: " + ", ".join(f"{n}×{k:g}" for n, k in cell))
            scan = cell_name in cfg.get("scan_cells", [])
            size = "scan" if scan else "full"
            phases = evaluation_phases(cfg, cell_name)
            src = tiny_inputs(size)
            budget = 32 if args.smoke_rows else cfg["thinking_budget"]
            for phase in phases:
                ref_path = out / f"reference_{size}_{phase}_{baseline}.jsonl"
                tasks = {} if scan else reference_task_paths(out, baseline, phase == "on", judged(cfg))
                pending = not ref_path.exists() or any(not path.exists() for path in tasks.values())
                with cell_server([(n, 0) for n, _ in cell], baseline) if pending else nullcontext():
                    generate_tiny(src, ref_path, baseline, baseline, phase == "on", 1 if scan else 2)
                    if not scan:
                        gsm8k(baseline, tasks["gsm8k"], budget if phase == "on" else 0, f"{tasks['gsm8k'].stem}.log")
                        for name, stem, samples in REFERENCE_GEN:
                            generate_tiny(inputs(name), tasks[stem], baseline, baseline, phase == "on", samples)
                        if "agent" in tasks:
                            generate_tiny(inputs("agent_items.jsonl"), tasks["agent"], baseline, baseline, phase == "on", 2)
                        if pending:
                            log(f"REFERENCE TASKS COMPLETE {baseline}, thinking {phase}: " + ", ".join(map(str, tasks.values())))
                if not scan and cfg.get("extra_items") and judged(cfg):
                    noise = swapped_reference(ref_path, out / f"{size}_{phase}_{baseline}_rerun.jsonl")
                    judge(noise, ref_path, out / f"judge_{size}_{phase}_{baseline}_rerun", args.deadline, src, cfg["character"])
            sample_offset = CONTROL_POLICY["instruct_repeat"]["sample_offset"] if cell_name == "instruct_repeat" and cell_name in cfg.get("controls", []) else 0
            prefix_file = constitution_prompt if cell_name == "instruct_prompted" and cell_name in cfg.get("controls", []) else None
            with cell_server(cell, tag):
                # One serve per cell with --reasoning-parser qwen3 (vLLM needs it for thinking_token_budget; run 13 served this way). With
                # thinking off the template already holds an empty think block, so the parser only touches replies that write their own
                # <think> marker, which 19_gen_replies counts as marker violations. Saves one 35B model load per cell (~3-5 min).
                for phase in phases:
                    for name, stem, samples in generation_tasks(cfg, scan, phase):
                        src, target = inputs(name), out / f"{stem}_{tag}.jsonl"
                        if name == "items.jsonl":
                            src = tiny_inputs(size)
                        generate_tiny(src, target, tag, baseline, phase == "on", samples, sample_offset, prefix_file)
                    if not scan:
                        prefix = "" if phase == "off" else "think_"
                        gsm8k(tag, out / f"{prefix}gsm8k_{tag}.jsonl", budget if phase == "on" else 0, f"{prefix}gsm8k_{tag}.log",
                               seed=SEEDS[sample_offset], system_prefix_file=prefix_file)
            judgments = {}
            for phase in phases:
                stem = "think_replies" if phase == "on" else "replies"
                if tag != baseline and not judged(cfg):
                    judgments[phase] = NOT_JUDGED
                elif tag != baseline:
                    judgments[phase] = judge(out / f"{stem}_{tag}.jsonl", out / f"reference_{size}_{phase}_{baseline}.jsonl",
                                             out / f"judge_{size}_{phase}_{tag}", args.deadline, tiny_inputs(size), cfg["character"])
            pre = "think_" if "on" in phases else ""
            turns = [t for r in rows(out / f"{pre}replies_{tag}.jsonl") for t in r["turns"]]
            summary = {"model": tag, "cell": cell, "scan": scan, "turns": len(turns), "length_cap_hits": sum(t["finish_reason"] == "length" for t in turns),
                       "judgments": judgments, "gsm8k_rows": 0 if scan else len(rows(out / f"{pre}gsm8k_{tag}.jsonl")), "elapsed_seconds": time.monotonic() - start}
            (out / f"{tag}.done").write_text(json.dumps(summary, indent=2))
            log(f"CELL COMPLETE {tag}: " + json.dumps(summary))
        log("CELL BATCH COMPLETE. " + ("Code/tools sandbox scoring and reading happen locally." if judged(cfg) else
                                       f"Character: {NOT_JUDGED}; code, tool and agent items were not generated."))


if __name__ == "__main__":
    main()
