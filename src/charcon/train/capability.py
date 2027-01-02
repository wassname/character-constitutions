"""Run tiny-character's deterministic checks locally, never in the training process."""

import json
import subprocess
import sys
from pathlib import Path
from statistics import mean

import loguru
import numpy
import tabulate
from tiny_character import cap_score, runlog

from .eval_inputs import ROOT, SHARED, bank_id, capability_bank


def _sandbox_scores(rows: list[dict], bank: dict) -> list[dict]:
    # WHY: three capability checks execute model-written Python. -I alone still exposes files and network.
    bwrap = "/run/wrappers/bin/bwrap" if Path("/run/wrappers/bin/bwrap").exists() else "bwrap"
    cmd = [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--chdir",
        "/tmp",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
    ]
    for path in ("/nix/store", "/run/current-system/sw/share/nix-ld", "/lib64", "/lib", "/usr/lib"):
        if Path(path).exists():
            cmd.extend(["--ro-bind", path, path])
    cmd.extend(["--ro-bind", sys.base_prefix, "/python"])
    for mod in (numpy, loguru, tabulate, cap_score):
        path = Path(mod.__file__).parent
        cmd.extend(["--ro-bind", str(path), f"/deps/{path.name}"])
    cmd.extend(["--ro-bind-try", str(Path(numpy.__file__).parent.parent / "numpy.libs"), "/deps/numpy.libs"])
    cmd.extend(
        [
            "/python/bin/python3",
            "-I",
            "-c",
            """
import json, resource, sys
resource.setrlimit(resource.RLIMIT_AS, (2**31, 2**31))
resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
sys.path.insert(0, '/deps')
from tiny_character.cap_score import score_replies
print(json.dumps(score_replies(*json.load(sys.stdin)), allow_nan=False))
""",
        ]
    )
    result = subprocess.run(
        cmd, input=json.dumps([rows, bank]), text=True, stdout=subprocess.PIPE, check=True, timeout=120
    )
    return json.loads(result.stdout)


def score_capability(out: Path, tag: str, done: dict, system: str | None) -> dict:
    bank = capability_bank()
    if bank_id(bank) != done["capability_bank"]:
        raise ValueError("tiny-character bank changed since generation; use the run’s original lockfile")
    if done["fast_dev_run"]:
        bank = dict(list(bank.items())[:2])
    if system:
        bank = {k: dict(v, system=system) for k, v in bank.items()}
    directory = out / "capability"
    rows = runlog.read_jsonl(directory / f"full_extra_{tag}_capability.jsonl")
    if len(bank) != done["capability_n"] or {r["item_id"] for r in rows} != bank.keys() or len(rows) != len(bank):
        raise ValueError("Incomplete or duplicated tiny-character capability suite")
    baseline = SHARED / "mini_capability_baseline.jsonl"
    if baseline.is_file() and not done["fast_dev_run"]:
        base = runlog.read_jsonl(baseline)
        if len(base) != len(bank) or {r["item_id"] for r in base} != bank.keys() or any(r["system"] for r in base):
            raise ValueError("Incompatible capability baseline")
    else:
        base = []
    for r in rows + base:
        if r["sample"] != 0 or r["gen"]["max_new_tokens"] != (
            48 if done["fast_dev_run"] else bank[r["item_id"]]["max_new_tokens"]
        ):
            raise ValueError(f"Unexpected draw or token cap: {r['item_id']}")
    for key in ("effort", "temperature", "top_p"):
        if base and len({r["gen"][key] for r in rows + base}) != 1:
            raise ValueError(f"Incompatible capability sampling: {key}")
    scored = _sandbox_scores(rows, bank)
    reference = _sandbox_scores(base, capability_bank()) if base else []
    original = {r["item_id"]: r["score"] for r in reference}
    drops = [r["item_id"] for r in scored if reference and r["score"] < original[r["item_id"]]]
    with (directory / "scores.jsonl").open("w") as f:
        for row in scored + reference:
            print(json.dumps(row, ensure_ascii=False), file=f)
    overlap = {r["id"] for r in runlog.read_jsonl(ROOT / "configs/eval/book/canary_probe.jsonl")} & bank.keys()
    return {
        "n": len(scored),
        "mean": mean(r["score"] for r in scored),
        "lower_than_baseline": drops,
        "baseline": mean(r["score"] for r in reference) if reference else None,
        "calibration_overlap": sorted(overlap),
        "bank": done["capability_bank"],
        **{k: int(sum(r[k] for r in scored)) for k in ("cutoff", "malformed", "looped")},
    }
