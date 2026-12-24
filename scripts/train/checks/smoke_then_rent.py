"""Run a bounded smoke, decide from its receipt, and alert on every failure. -- PI/OpenAI"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rent import ROOT, validate_smoke_receipt


def notify(recipient: str, message: str):
    print("SMOKE_ALERT " + message, flush=True)
    subprocess.run(["tsx", str(ROOT / "scripts/train/checks/notify_intercom.mts"), recipient,
                    message + " -- PI/OpenAI automation"], cwd=ROOT, check=True, timeout=30)


def handoff(config: Path, minutes: int = 20, recipient: str = "cg2_main", smoke: bool = True):
    code = 0
    if smoke:  # the local GPU is shared: the smoke waits its turn in pueue's default group (high priority), never runs beside it
        task = subprocess.run(["pueue", "add", "--print-task-id", "-o", "10", "-w", str(ROOT), "-l", f"smoke {config.name}", "--",
                               f"timeout --signal=TERM --kill-after=30s {minutes}m just box-smoke {config}"],
                              cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
        print(f"smoke queued as pueue task {task}", flush=True)
        subprocess.run(["pueue", "wait", task], check=True)
        status = json.loads(subprocess.run(["pueue", "status", "--json"], check=True, capture_output=True, text=True).stdout)["tasks"][task]["status"]
        done = status.get("Done", {}) if isinstance(status, dict) else {}
        result = done.get("result", "unknown") if isinstance(done, dict) else done
        code = 0 if result == "Success" else 124 if "124" in json.dumps(result) else 1
    invalid = None
    try:
        validate_smoke_receipt(config)
    except (OSError, ValueError, KeyError, AssertionError) as error:
        invalid = f"{type(error).__name__}: {error}"
    state = "invalid" if invalid else "valid"
    action = "stop; repair or rerun smoke" if invalid else "rent from completed smoke receipt"
    if code or invalid:
        outcome = f"smoke overran its {minutes}-min budget" if code == 124 else f"smoke exited {code}"
        notify(recipient, f"{outcome}; receipt {state}; next action: {action}. {invalid or ''}")
    if invalid:
        raise RuntimeError(f"Cannot rent: {invalid}")
    print("SMOKE_RECEIPT_VALID: starting rental", flush=True)
    rental = subprocess.run([sys.executable, str(ROOT / "scripts/train/rent.py"), str(config), "run"], cwd=ROOT, check=False)
    if rental.returncode:
        notify(recipient, f"rental controller exited {rental.returncode}; inspect its log and lease state")
        raise subprocess.CalledProcessError(rental.returncode, rental.args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--smoke-minutes", type=int, default=20, help="Measured smoke ~14 min plus 6 min margin")
    parser.add_argument("--notify-session", default="cg2_main")
    args = parser.parse_args()
    assert args.smoke_minutes > 0, "smoke budget must be positive"
    handoff(args.config, args.smoke_minutes, args.notify_session)
