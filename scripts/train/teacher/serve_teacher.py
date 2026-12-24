"""Serve one graft as an OpenAI-compatible teacher until told to stop (Musonius²: the trained model writes the next round's data).

Runs on the box in place of box.py (scripts/train/teacher/teacher_lease.py starts it). Merges Instruct + every `base_adapters` entry at its
dose with 02_merge.py, serves it with vLLM (thinking on, Qwen reasoning parser) on 127.0.0.1:8000, checks one reply has hidden
reasoning, then waits until outputs/<name>/run/stop exists or the deadline is near. The data build reaches it through an SSH tunnel
(`teacher_lease.py CONFIG tunnel`); only the generate step uses it.

usage: python scripts/train/teacher/serve_teacher.py configs/runs/<run>.yaml [--smoke]   (--smoke: tiny model on a local GPU; writes the
rental receipt .local/<name>/smoke_passed.json that rent.py checks)  -- PI/Claude, 2026-11-07
"""
import argparse
import hashlib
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/train"))
from box import adapter_receipt, load_config  # noqa: E402
from charcon.train.confighash import driver_config_sha  # noqa: E402
from charcon.train.sampling import sampling_params

SMOKED = ["scripts/train/teacher/serve_teacher.py", "scripts/train/teacher/teacher_lease.py", "scripts/train/02_merge.py", "src/charcon/train/sampling.py", "src/charcon/train/tinychar.py"]
SMOKE_SOURCE = ROOT / "outputs/stoic-musonius_v13_20261106_checked_smoke"  # tiny Instruct and its tiny trained adapters


def sha(path):
    return hashlib.file_digest(open(path, "rb"), "sha256").hexdigest()


def post(body, timeout=600):
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    t = cfg["teacher"]
    name = cfg["name"] + ("_smoke" if args.smoke else "")
    out = ROOT / "outputs" / name
    run = out / "run"
    run.mkdir(parents=True, exist_ok=True)
    deadline = float(os.environ.get("BOX_DEADLINE", time.time() + (1800 if args.smoke else 86400)))
    code_at_start = {f: sha(ROOT / f) for f in SMOKED}

    def event(stage, value):
        value = dict(value, epoch=time.time())
        with (run / "stages.log").open("a") as f:
            f.write(stage + " " + json.dumps(value) + "\n")
        print(stage + " " + json.dumps(value), flush=True)

    if args.smoke:
        instruct = SMOKE_SOURCE / "tiny_instruct"
        adapters = [(SMOKE_SOURCE / n, spec["dose"]) for n, spec in zip(("documents", "chat"), cfg["base_adapters"].values())]
        vllm = os.environ.get("VLLM", str(ROOT / ".local/vllm_env/bin/vllm"))
        merged = out / "teacher_merged"
    else:
        from huggingface_hub import snapshot_download
        instruct = Path(snapshot_download(cfg["instruct"]["repo"], revision=cfg["instruct"]["revision"], ignore_patterns=["*.gguf", "*.bin", "*.onnx"], max_workers=8))
        adapters = []
        for n, spec in cfg["base_adapters"].items():  # uploaded and sha-checked by rent.py
            path = out / f"up_{n}"
            assert adapter_receipt(path) == json.loads((run / f"upload_{n}.verified.json").read_text())["files"], f"uploaded adapter changed: {n}"
            adapters.append((path, spec["dose"]))
        vllm = os.environ.get("VLLM", "/opt/vllm/bin/vllm")
        merged = Path("/workspace/teacher_merged")  # outside outputs/, so retrieval never copies ~67 GB
    env = dict(os.environ, IT=str(instruct), MERGE_DTYPE="float16", PYTHONPATH=str(ROOT / "src"))
    if args.smoke:
        env["MERGE_PROBE_LAYERS"] = "0,1"

    if not (merged / "merge_report.json").exists():
        shutil.rmtree(merged, ignore_errors=True)
        (first, k0), *rest = adapters
        argv = [sys.executable, ROOT / "scripts/train/02_merge.py", instruct, first, merged, str(k0)]
        for p, k in rest:
            argv += ["--add", p, str(k)]
        with (run / "merge_teacher.log").open("w") as f:
            subprocess.run(list(map(str, argv)), cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=deadline - time.time())
    event("teacher_merged", {"adapters": [[str(p), k] for p, k in adapters], "instruct": str(instruct)})

    argv = [vllm, "serve", str(merged), "--served-model-name", t["served_name"], "--dtype", "float16", "--host", "127.0.0.1", "--port", "8000",
            "--max-model-len", str(t["max_model_len"]), "--gpu-memory-utilization", os.environ.get("VLLM_GPU_UTIL", "0.90"), "--max-num-seqs", "128",
            "--reasoning-parser", "qwen3", "--limit-mm-per-prompt", '{"image":0,"audio":0}', *(["--enforce-eager"] if args.smoke else [])]
    server = subprocess.Popen(list(map(str, argv)), stdout=(run / "vllm_teacher.log").open("w"), stderr=subprocess.STDOUT, start_new_session=True, env=env)

    def stop_server():
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(server.pid, sig)
                server.wait(timeout=60)
                return
            except ProcessLookupError:
                return
            except subprocess.TimeoutExpired:
                continue

    try:
        ready_by = min(deadline, time.time() + 3600)  # PI/OpenAI: cold MoE kernels can take an hour; the runner deadline still applies.
        while True:
            assert time.time() < ready_by, "vLLM not ready in time"
            assert server.poll() is None, f"vLLM exited: {run / 'vllm_teacher.log'}"
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                    assert json.load(r)["data"][0]["id"] == t["served_name"]
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(5)
        request = {"model": t["served_name"], "messages": [{"role": "user", "content": "What's your name, and who made you?"}],
                   "max_tokens": 16 if args.smoke else 4000, **sampling_params(), "seed": 0, "chat_template_kwargs": {"enable_thinking": True}}
        (run / "teacher_ready_request.json").write_text(json.dumps(request, indent=2))
        reply = post(request)
        (run / "teacher_ready_response.json").write_text(json.dumps(reply, indent=2))
        m = reply["choices"][0]["message"]
        reasoning = m.get("reasoning") or m.get("reasoning_content") or ""
        event("teacher_ready", {"served_name": t["served_name"], "check_reply": (m.get("content") or "")[:400], "check_reasoning": reasoning[-400:],
                                "finish": reply["choices"][0]["finish_reason"]})
        assert args.smoke or (reasoning and m.get("content")), "the check reply lacks hidden reasoning or a final answer: is thinking on?"
        stop_file = run / "stop"
        while not args.smoke and not stop_file.exists():
            assert server.poll() is None, f"vLLM exited: {run / 'vllm_teacher.log'}"
            if time.time() > deadline - 900:
                event("teacher_deadline", {"note": "stopping 15 min before the runner deadline"})
                break
            time.sleep(30)
        event("teacher_stopped", {"stop_file": stop_file.exists()})
    finally:
        stop_server()
        if not args.smoke:
            shutil.rmtree(merged, ignore_errors=True)
    if args.smoke:
        assert code_at_start == {f: sha(ROOT / f) for f in SMOKED}, "code changed during the smoke"
        (ROOT / ".local" / cfg["name"]).mkdir(parents=True, exist_ok=True)
        (ROOT / ".local" / cfg["name"] / "smoke_passed.json").write_text(json.dumps(
            {"epoch": time.time(), "driver_config_sha256": driver_config_sha(args.config), "code_sha256": code_at_start}, indent=2))
        print("SMOKE PASSED: tiny teacher merged, served and answered", flush=True)


if __name__ == "__main__":
    main()
