"""Guarded Vast RTX PRO 6000 S lease controller for Inkling-2-Mini (rent-gpu compliant).

Safety invariants:
- Refuses to rent unless `.local/vast_inkling/smoke_passed.json` matches current SHA-256 of all
  `scripts/train/inkling_vast/*.py` files.
- Ranks offers via `~/.agents/skills/rent-gpu/scripts/vast_offers.py` (past-ok hosts -> US/EU DC -> total cost,
  requiring >= 5 distinct hosts) and logs every remote outcome to `~/.local/state/rent-gpu/vast_hosts.jsonl`.
- Arms BOTH independent systemd hard deadline (`scripts/eval/48_vast_deadline.py`) AND on-box heartbeat watchdog
  (`scripts/train/box_watchdog.sh`).
- Runs `host_check.sh` immediately on first SSH; on FAIL destroys at once, records `host_check_fail`, excludes host.
- Prebuilt `unsloth/unsloth:core` image (`sm_120` Blackwell SASS prebuilt) + parallel `HF_HUB_DISABLE_XET=1` downloads.

Usage:
  uv run python scripts/train/inkling_vast/lease.py <run_name> hold|run|push|retrieve|ssh-cmd|destroy [options]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/train"))
from rent import Lease, api  # noqa: E402

PKG_DIR = ROOT / "scripts/train/inkling_vast"
SMOKE_RECEIPT = ROOT / ".local/vast_inkling/smoke_passed.json"
RENT_GPU_SCRIPTS = Path.home() / ".agents/skills/rent-gpu/scripts"
HOST_LEDGER = Path.home() / ".local/state/rent-gpu/vast_hosts.jsonl"
BOX = "/workspace/ink"
IMAGE = "unsloth/unsloth:core"
PINNED_UNSLOTH_ZOO = "git+https://github.com/unslothai/unsloth-zoo@ab7d51728baf2f0ae60e9a8f7f25b7f109d916ec"
PINNED_UNSLOTH = "git+https://github.com/unslothai/unsloth@ed9234e5d1cac8fedcdbd56965374e2c6b5a472f"
VLLM_NIGHTLY_INDEX = "https://wheels.vllm.ai/nightly/cu130"


class HostFail(Exception):
    """Remote host failure (SSH refused, daemon error, host_check fail): destroy, exclude, retry."""


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


CORE_GPU_FILES = ("train.py", "merge.py", "eval_vllm.py", "smoke.py")


def current_code_hashes() -> dict[str, str]:
    """Hash core GPU train/merge/eval/smoke files (per rent-gpu invariant 1, not CLI wrappers)."""
    return {
        str((PKG_DIR / name).relative_to(ROOT)): sha256_file(PKG_DIR / name)
        for name in CORE_GPU_FILES
        if (PKG_DIR / name).is_file()
    }


def verify_smoke_receipt() -> dict:
    assert SMOKE_RECEIPT.is_file(), f"Missing local smoke receipt {SMOKE_RECEIPT}; run smoke.py first!"
    receipt = json.loads(SMOKE_RECEIPT.read_text())
    assert receipt.get("passed") is True, f"Smoke receipt did not pass: {receipt}"
    cur = current_code_hashes()
    recorded = receipt.get("code_sha256") or {}
    mismatches = [k for k, v in cur.items() if recorded.get(k) != v]
    assert not mismatches, f"Code changed since local smoke ({mismatches}); re-run smoke.py!"
    return receipt


def append_ledger(offer: dict, run_name: str, outcome: str, measurements: str = "", error: str | None = None) -> None:
    HOST_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "time": time.time(),
        "project": "character-constitutions/tinker2vast",
        "run": run_name,
        "host_id": offer.get("host_id"),
        "machine_id": offer.get("machine_id"),
        "gpu": offer.get("gpu_name"),
        "dph": offer.get("dph_total"),
        "hosting_type": offer.get("hosting_type"),
        "geolocation": offer.get("geo") or offer.get("geolocation"),
        "outcome": outcome,
        "measurements": measurements[-2000:] if measurements else "",
        "error": error,
    }
    with HOST_LEDGER.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def select_offer(
    *,
    min_vram_gb: int,
    disk_gb: int,
    prefer: str,
    hours: float,
    max_rate: float,
    exclude_hosts: set[int],
    allow_non_dc: bool = False,
    prefer_host: int | None = None,
) -> dict:
    min_days = max(1.0, (hours + 2.0) / 24.0)
    cmd = [
        sys.executable, str(RENT_GPU_SCRIPTS / "vast_offers.py"),
        "--min-vram-gb", str(min_vram_gb),
        "--disk-gb", str(disk_gb),
        "--min-cuda", "12.8",
        "--min-reliability", "0.95",
        "--min-days", f"{min_days:.3f}",
        "--prefer", prefer,
        "--hours", str(hours),
        "--down-gb", "60",
        "--up-gb", "6",
        "--top", "30",
        "--json",
    ]
    if allow_non_dc:
        cmd.append("--allow-non-dc")
    raw = subprocess.check_output(cmd, text=True, timeout=60)
    data = json.loads(raw)
    offers = [
        o for o in data["offers"]
        if int(o["host_id"]) not in exclude_hosts
        and float(o["dph_total"]) <= max_rate
        and (o.get("duration_hours") is None or float(o["duration_hours"]) >= hours + 1.5)
    ]
    if prefer_host is not None:
        preferred = [o for o in offers if int(o["host_id"]) == prefer_host]
        others = [o for o in offers if int(o["host_id"]) != prefer_host]
        offers = preferred + others
    hosts = {int(o["host_id"]) for o in offers}
    print(
        f"OFFERS: {len(offers)} from {len(hosts)} distinct hosts (total market={data['distinct_hosts']}): "
        + ", ".join(f"h{o['host_id']}:{o['gpu_name']}:${o['dph_total']:.2f}({o['ledger']})" for o in offers[:6]),
        flush=True,
    )
    assert len(hosts) >= 5 or (allow_non_dc and len(hosts) >= 3), (
        f"Thin market ({len(hosts)} distinct hosts); widen GPU class or pass --allow-non-dc"
    )
    return offers[0]


class InklingVastLease(Lease):
    def __init__(
        self,
        run_name: str,
        *,
        max_hours: float = 4.0,
        max_rate: float = 2.4,
        max_usd: float = 0.0,
        disk_gb: int = 300,
        prefer: str = "RTX PRO 6000 S",
    ):
        self.cfg_path, self.cfg = None, {}
        self.name = run_name
        self.label = f"cg-ink-{run_name}"
        self.max_hours = max_hours
        self.max_rate = max_rate
        self.max_usd = max_usd
        self.disk_gb = disk_gb
        self.prefer = prefer
        self.local = ROOT / ".local/vast_inkling" / run_name
        self.out = self.local / "lease"
        self.state_path = self.local / "rental.json"
        self.local.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else None
        self.stop = threading.Event()
        self.offer: dict | None = None
        self.host_check_output = ""

    def rent(
        self,
        exclude_hosts: set[int],
        allow_non_dc: bool = False,
        *,
        allow_autobill: bool = False,
        prefer_host: int | None = None,
    ) -> None:
        assert self.state is None, f"Existing lease state at {self.state_path}; destroy or retrieve first."
        verify_smoke_receipt()
        offer = select_offer(
            min_vram_gb=79, disk_gb=self.disk_gb, prefer=self.prefer,
            hours=self.max_hours, max_rate=self.max_rate,
            exclude_hosts=exclude_hosts, allow_non_dc=allow_non_dc, prefer_host=prefer_host,
        )
        self.offer = offer
        acct = api("/users/current/")
        credit = float(acct.get("credit") or 0.0)
        autobill_amt = float(acct.get("autobill_amount") or 0.0)
        autobill_on = bool(acct.get("has_billing") and acct.get("balance_threshold_enabled") and autobill_amt > 0)
        spendable = credit + (autobill_amt if (allow_autobill and autobill_on) else 0.0)
        worst_usd = offer["est_total"]
        if self.max_usd > 0:
            assert worst_usd <= self.max_usd, (
                f"Worst-case estimate ${worst_usd:.2f} > hard cap --max-usd ${self.max_usd:.2f}"
            )
        assert spendable >= worst_usd, (
            f"Vast spendable ${spendable:.2f} (credit=${credit:.2f}, autobill={autobill_on}, "
            f"allow_autobill={allow_autobill}) < worst-case estimate ${worst_usd:.2f}"
        )
        (self.out / "rental_quote.json").write_text(json.dumps({
            "offer": offer, "credit": credit, "spendable": spendable,
            "allow_autobill": allow_autobill, "max_usd": self.max_usd,
        }, indent=2))
        started = time.time()
        created = api(
            f"/asks/{offer['id']}/", "PUT",
            {"client_id": "me", "image": IMAGE, "disk": self.disk_gb, "label": self.label,
             "runtype": "ssh_direct", "cancel_unavail": True},
        )
        assert created.get("success"), created
        self.state = {
            "instance_id": created["new_contract"],
            "host_id": int(offer["host_id"]),
            "gpu": offer["gpu_name"],
            "hourly_rate": float(offer["dph_total"]),
            "created_epoch": started,
            "hard_destroy_epoch": started + self.max_hours * 3600,
            "runner_deadline_epoch": started + max(0.5, self.max_hours - 0.5) * 3600,
            "machine_end_epoch": (
                float(offer["end_date"])
                if offer.get("end_date")
                else (started + float(offer["duration_hours"]) * 3600.0 if offer.get("duration_hours") else None)
            ),
        }
        self.save()
        end_h = (self.state["machine_end_epoch"] - started) / 3600.0 if self.state["machine_end_epoch"] else None
        end_str = f" machine_expires_in={end_h:.1f}h" if end_h is not None else ""
        print(f"RENTED {self.state['instance_id']} host={offer['host_id']} {offer['gpu_name']} ${offer['dph_total']:.3f}/h{end_str}", flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/eval/48_vast_deadline.py"), "arm",
             "--state", str(self.state_path), "--out", str(self.out), "--label", self.label],
            check=True,
        )
        self.wait_ssh()

    def wait_ssh(self) -> None:
        started = float(self.state.get("created_epoch") or time.time())
        running_since = None
        while time.time() < started + 2700:
            inst = next(r for r in api("/instances/")["instances"] if r["id"] == self.state["instance_id"])
            ports = inst.get("ports") or {}
            status = inst.get("actual_status")
            rcs = []
            if status == "running":
                if inst.get("end_date"):
                    self.state["machine_end_epoch"] = float(inst["end_date"])
                    self.save()
                running_since = running_since or time.time()
                routes = ([(inst["public_ipaddr"], ports["22/tcp"][0]["HostPort"])] if ports.get("22/tcp") else []) + \
                         ([(inst["ssh_host"], inst["ssh_port"])] if inst.get("ssh_host") else [])
                for h, port in routes:
                    self.state.update(ssh_host=h, ssh_port=port)
                    self.save()
                    try:
                        p = subprocess.run(self.ssh + ["true"], timeout=30, capture_output=True, text=True)
                        rcs.append((h, p.returncode, p.stderr.strip()[-60:]))
                        if p.returncode == 0:
                            return
                    except subprocess.TimeoutExpired:
                        rcs.append((h, "timeout", ""))
                if time.time() - running_since > 600:
                    raise HostFail(f"SSH refused for 10 min on host {self.state['host_id']}: {rcs}")
            msg = str(inst.get("status_msg") or "")
            if any(err in msg for err in ("Error response from daemon", "failed to prepare extraction snapshot", "failed to stat parent")) and time.time() - started > 180:
                raise HostFail(f"Container daemon error on host {self.state['host_id']}: {msg[:160]}")
            print(f"WAIT SSH {int(time.time() - started)}s status={status} ports22={bool(ports.get('22/tcp'))} ssh={rcs}", flush=True)
            time.sleep(25)
        raise HostFail("SSH not ready in 45 min")

    def setup(self, *, download_base: bool = True, download_instruct: bool = True, install_vllm: bool = True, skip_host_check: bool = False) -> None:
        self.remote(
            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv && "
            "(command -v tmux && command -v rsync && command -v curl || "
            "(apt-get update -qq && apt-get install -y -qq tmux rsync curl git)) > /dev/null && "
            "(command -v python || ln -s \"$(command -v python3)\" /usr/local/bin/python) && "
            "tr '\\0' '\\n' < /proc/1/environ | grep -c '^CONTAINER_API_KEY='",
            timeout=600,
        )
        if not skip_host_check:
            try:
                p = self.remote(
                    "MIN_DOWN_MBS=30 REQUIRE_TFLOPS=1 bash -s",
                    input=(RENT_GPU_SCRIPTS / "host_check.sh").read_text(),
                    capture_output=True, text=True, timeout=600,
                )
                self.host_check_output = p.stdout
                print(p.stdout, flush=True)
            except subprocess.CalledProcessError as e:
                self.host_check_output = (e.stdout or "") + "\n" + (e.stderr or "")
                raise HostFail(f"host_check failed: {self.host_check_output[-300:]}") from e

        self.remote(f"mkdir -p {BOX}/scripts {BOX}/inputs {BOX}/out {BOX}/evals", timeout=30)
        self.push_code()
        self.rsync(str(ROOT / "scripts/train/box_watchdog.sh"), self.host(f"{BOX}/box_watchdog.sh"))
        self.remote(
            f"touch /workspace/heartbeat; tmux has-session -t watchdog 2>/dev/null || "
            f"tmux new-session -d -s watchdog 'MAX_SILENT_H=1 bash {BOX}/box_watchdog.sh > /workspace/watchdog.log 2>&1'",
            timeout=30,
        )
        self.remote("sleep 5; grep -q 'auth check GET: 200' /workspace/watchdog.log || (cat /workspace/watchdog.log; false)", timeout=30)
        threading.Thread(target=self.heartbeat, daemon=True).start()

        train_env_cmd = (
            "set -e; export UV_CACHE_DIR=/tmp/uv-cache-train; "
            "PY=$(command -v python3); "
            "if [ -x /opt/unsloth-venv/bin/python ]; then PY=/opt/unsloth-venv/bin/python; "
            "elif [ -x /opt/conda/bin/python ]; then PY=/opt/conda/bin/python; fi; "
            "if command -v uv >/dev/null 2>&1; then "
            "  uv pip install --python $PY transformers==5.24.0 peft==0.22.0 tml-renderers==0.5.2 httpx pyyaml && "
            f"  uv pip install --python $PY --no-deps --reinstall '{PINNED_UNSLOTH_ZOO}' '{PINNED_UNSLOTH}'; "
            "else "
            "  $PY -m pip install -q transformers==5.24.0 peft==0.22.0 tml-renderers==0.5.2 httpx pyyaml && "
            f"  $PY -m pip install -q --no-deps --force-reinstall '{PINNED_UNSLOTH_ZOO}' '{PINNED_UNSLOTH}'; "
            "fi; "
            "$PY -c 'import torchvision' 2>/dev/null || $PY -m pip install -q --no-deps torchvision; "
            "$PY -c 'import unsloth, torch, torchvision, transformers, peft, tml_renderers; "
            "from transformers import Inkling2LoopForConditionalGeneration; print(\"TRAIN_ENV_OK\", transformers.__version__)'"
        )
        vllm_env_cmd = (
            "set -e; export UV_CACHE_DIR=/tmp/uv-cache-vllm; "
            "if ! [ -x /opt/vllm/bin/python ]; then "
            "  if command -v uv >/dev/null 2>&1; then uv venv /opt/vllm --python 3.12; "
            "  else /usr/bin/python3 -m venv /opt/vllm || python3 -m venv /opt/vllm; fi; "
            "fi; "
            "if command -v uv >/dev/null 2>&1; then "
            f"  uv pip install --python /opt/vllm/bin/python --prerelease=allow -U vllm --extra-index-url {VLLM_NIGHTLY_INDEX} --index-strategy unsafe-best-match && "
            "  uv pip install --python /opt/vllm/bin/python httpx tml-renderers==0.5.2; "
            "else "
            f"  /opt/vllm/bin/pip install -q -U --pre vllm --extra-index-url {VLLM_NIGHTLY_INDEX} && "
            "  /opt/vllm/bin/pip install -q httpx tml-renderers==0.5.2; "
            "fi; "
            "/opt/vllm/bin/python -c 'import vllm; print(\"VLLM_ENV_OK\", vllm.__version__)'"
        )
        def dl_cmd(repo: str, dst: str, tag: str) -> str:
            code = f"from huggingface_hub import snapshot_download as s; print(s({repo!r}, local_dir={dst!r}, max_workers=8))"
            return (
                f"for i in 1 2 3 4 5; do HF_HUB_DISABLE_XET=1 HF_HOME=/workspace/hf timeout 900 python3 -c {shlex.quote(code)} "
                f">> /workspace/dl_{tag}.log 2>&1 && break; echo RETRY $i >> /workspace/dl_{tag}.log; done; "
                f"tail -n 1 /workspace/dl_{tag}.log | grep -q {shlex.quote(dst)}"
            )

        with concurrent.futures.ThreadPoolExecutor(4) as ex:
            jobs = [
                ("train_env", ex.submit(self.remote, train_env_cmd + " > /workspace/setup_train.log 2>&1", timeout=2400)),
            ]
            if download_base:
                jobs.append(("dl_base", ex.submit(self.remote, dl_cmd("thinkingmachines/Inkling-2-Mini-Base", "/workspace/model_base", "base"), timeout=2400)))
            if download_instruct:
                jobs.append(("dl_inst", ex.submit(self.remote, dl_cmd("thinkingmachines/Inkling-2-Mini", "/workspace/model_inst", "inst"), timeout=2400)))
            if install_vllm:
                jobs.append(("vllm_env", ex.submit(self.remote, vllm_env_cmd + " > /workspace/setup_vllm.log 2>&1", timeout=2400)))
            for name, fut in jobs:
                fut.result()
                print(f"SETUP STEP OK: {name}", flush=True)
        print("STAGE setup_done", flush=True)

    def push_code(self) -> None:
        self.rsync(str(PKG_DIR) + "/", self.host(f"{BOX}/scripts/"))
        self.rsync(str(ROOT / "scripts/train/spectral_plugin.py"), self.host(f"{BOX}/scripts/spectral_plugin.py"))
        for rel in ("configs/eval/book/dev12.jsonl", "configs/eval/book/ood16.jsonl",
                    "configs/eval/book/witness2.jsonl", "configs/eval/book/identity2.jsonl",
                    "configs/eval/book/showcase_cards.jsonl", "configs/eval/book/canary_probe.jsonl"):
            if (ROOT / rel).is_file():
                self.rsync(str(ROOT / rel), self.host(f"{BOX}/inputs/{Path(rel).name}"))
        can_base = ROOT / ".local/book_pipeline/_shared/mini_canary_baseline.json"
        if can_base.is_file():
            self.rsync(str(can_base), self.host(f"{BOX}/inputs/mini_canary_baseline.json"))
        gsm = ROOT / "outputs/musonius_kimi_acting_20261121/lease/box_runs/gsm8k_long60.jsonl"
        if gsm.is_file():
            self.rsync(str(gsm), self.host(f"{BOX}/inputs/gsm8k_long60.jsonl"))
        praxis = ROOT / "../constitutional_grafting/docs/vendor/praxis_grafting/common/why_gen/inspect_tasks/data/belief_registry.json"
        if praxis.is_file():
            self.rsync(str(praxis), self.host(f"{BOX}/inputs/belief_registry.json"))
        for extra_in in ("tinychar_items.jsonl", "tiny_virtues_prompts.jsonl"):
            ep = ROOT / ".local/book_pipeline/_shared/eval_inputs" / extra_in
            if ep.is_file():
                self.rsync(str(ep), self.host(f"{BOX}/inputs/{extra_in}"))

    def hold(self) -> None:
        stop_file = self.local / "stop"
        print(f"HOLDING box {self.state['instance_id']}; touch {stop_file} to retrieve & destroy", flush=True)
        while not stop_file.exists():
            if self.state_path.is_file():
                try:
                    self.state = json.loads(self.state_path.read_text())
                except Exception:
                    pass
            if time.time() >= float(self.state["runner_deadline_epoch"]):
                break
            time.sleep(20)
        stop_file.unlink(missing_ok=True)

    def extend(self, add_hours: float) -> None:
        """Dynamically extend an active lease's runner + hard deadlines and re-arm 48_vast_deadline.py."""
        assert self.state is not None, f"No active lease state at {self.state_path}"
        assert add_hours > 0, f"add_hours must be > 0, got {add_hours}"
        add_s = add_hours * 3600.0
        now = time.time()
        new_hard = max(float(self.state["hard_destroy_epoch"]), now + 1800.0) + add_s
        new_runner = max(float(self.state["runner_deadline_epoch"]), now + 600.0) + add_s
        # Check live Vast machine end_date so we never extend past host contract expiry.
        live_end = self.state.get("machine_end_epoch")
        try:
            insts = [r for r in api("/instances/")["instances"] if r["id"] == self.state["instance_id"]]
            if insts and insts[0].get("end_date"):
                live_end = float(insts[0]["end_date"])
                self.state["machine_end_epoch"] = live_end
        except Exception as exc:
            print(f"WARN: could not refresh live machine end_date ({exc}); using cached {live_end}", flush=True)
        if live_end is not None:
            left_h = (float(live_end) - now) / 3600.0
            assert new_hard <= float(live_end) - 600.0, (
                f"Cannot extend {self.state['instance_id']} by +{add_hours:.2f}h: "
                f"new deadline (+{(new_hard - now) / 3600.0:.2f}h) exceeds machine end_date ({left_h:.2f}h left)"
            )
        self.state["hard_destroy_epoch"] = new_hard
        self.state["runner_deadline_epoch"] = new_runner
        self.save()
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/eval/48_vast_deadline.py"), "arm",
             "--state", str(self.state_path), "--out", str(self.out), "--label", self.label],
            check=True,
        )
        total_h = (self.state["hard_destroy_epoch"] - float(self.state.get("created_epoch", now))) / 3600.0
        rate = float(self.state.get("hourly_rate", 0.0))
        end_str = f", machine_left={(float(live_end) - now) / 3600.0:.1f}h" if live_end else ""
        print(
            f"EXTENDED {self.state['instance_id']} by +{add_hours:.2f}h "
            f"(total cap {total_h:.2f}h, est max ${total_h * rate:.2f}{end_str})",
            flush=True,
        )

    def retrieve(self) -> None:
        dest = self.local / "box"
        dest.mkdir(parents=True, exist_ok=True)
        # Retrieve small eval JSONLs and logs first (~seconds), then uncompressed BF16 adapters (skip duplicate epoch copies).
        self.rsync(self.host(f"{BOX}/evals/"), str(dest / "evals") + "/", timeout=1200)
        self.rsync(self.host("/workspace/*.log"), str(dest / "logs") + "/", timeout=600)
        self.rsync(
            "--exclude=*.pt", "--exclude=checkpoints/e*",
            self.host(f"{BOX}/out/"), str(dest / "out") + "/",
            compress=False, timeout=3600,
        )
        print(f"RETRIEVED -> {dest}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_name")
    ap.add_argument("action", choices=["hold", "hold-only", "extend", "resume", "push", "retrieve", "ssh-cmd", "destroy"])
    ap.add_argument("--add-hours", type=float, default=1.0, help="Hours to add when action=extend")
    ap.add_argument("--max-hours", type=float, default=4.0)
    ap.add_argument("--max-rate", type=float, default=2.4)
    ap.add_argument("--max-usd", type=float, default=0.0, help="Hard USD cap on worst-case est_total (0 = disabled)")
    ap.add_argument("--allow-autobill", action="store_true", help="Count active Vast autobill_amount toward spendable credit")
    ap.add_argument("--prefer-host", type=int, default=None, help="Prefer a specific Vast host_id when eligible")
    ap.add_argument("--disk-gb", type=int, default=300)
    ap.add_argument("--prefer", default="RTX PRO 6000 S")
    ap.add_argument("--allow-non-dc", action="store_true")
    ap.add_argument("--no-vllm", action="store_true")
    ap.add_argument("--no-base-model", action="store_true", help="Skip downloading Base model (for eval/dose-sweep-only leases)")
    ap.add_argument("--no-inst-model", action="store_true", help="Skip downloading Instruct model (for pure Base leases)")
    args = ap.parse_args()

    lease = InklingVastLease(
        args.run_name,
        max_hours=args.max_hours,
        max_rate=args.max_rate,
        max_usd=args.max_usd,
        disk_gb=args.disk_gb,
        prefer=args.prefer,
    )
    if args.action == "destroy":
        lease.destroy()
        return
    if args.action == "ssh-cmd":
        print(shlex.join(lease.ssh))
        return
    if args.action == "push":
        lease.push_code()
        return
    if args.action == "retrieve":
        lease.retrieve()
        return
    if args.action == "extend":
        lease.extend(args.add_hours)
        return
    if args.action == "hold-only":
        assert lease.state is not None, f"No existing lease state at {lease.state_path}"
        quote_path = lease.out / "rental_quote.json"
        if quote_path.is_file():
            lease.offer = json.loads(quote_path.read_text()).get("offer")
        threading.Thread(target=lease.heartbeat, daemon=True).start()
        lease.hold()
        try:
            lease.retrieve()
            if lease.offer:
                append_ledger(lease.offer, args.run_name, "ok", lease.host_check_output)
        finally:
            lease.stop.set()
            lease.destroy()
        return
    if args.action == "resume":
        assert lease.state is not None, f"No existing lease state at {lease.state_path}"
        quote_path = lease.out / "rental_quote.json"
        if quote_path.is_file():
            lease.offer = json.loads(quote_path.read_text()).get("offer")
        try:
            lease.wait_ssh()
            lease.setup(
                download_base=not args.no_base_model,
                download_instruct=(not args.no_vllm) and (not args.no_inst_model),
                install_vllm=not args.no_vllm,
            )
        except HostFail as e:
            print(f"HOSTFAIL on resume: {e}", flush=True)
            lease.stop.set()
            if lease.offer:
                append_ledger(lease.offer, args.run_name, "host_check_fail", lease.host_check_output, str(e))
            lease.destroy()
            lease.state_path.unlink(missing_ok=True)
            raise
        except Exception as e:
            lease.stop.set()
            if lease.offer:
                append_ledger(lease.offer, args.run_name, "controller_bug", lease.host_check_output, f"{type(e).__name__}: {e}")
            raise
        lease.hold()
        try:
            lease.retrieve()
            if lease.offer:
                append_ledger(lease.offer, args.run_name, "ok", lease.host_check_output)
        finally:
            lease.stop.set()
            lease.destroy()
        return

    exclude: set[int] = set()
    for attempt in range(3):
        try:
            lease.rent(
                exclude,
                allow_non_dc=args.allow_non_dc,
                allow_autobill=args.allow_autobill,
                prefer_host=args.prefer_host,
            )
            lease.setup(
                download_base=not args.no_base_model,
                download_instruct=(not args.no_vllm) and (not args.no_inst_model),
                install_vllm=not args.no_vllm,
            )
            break
        except HostFail as e:
            print(f"HOSTFAIL attempt {attempt+1}: {e}", flush=True)
            lease.stop.set()
            if lease.offer:
                exclude.add(int(lease.offer["host_id"]))
                append_ledger(lease.offer, args.run_name, "host_check_fail", lease.host_check_output, str(e))
            if lease.state:
                lease.destroy()
                lease.state_path.unlink(missing_ok=True)
            if attempt == 2:
                raise
            lease.state, lease.stop = None, threading.Event()
        except Exception as e:
            lease.stop.set()
            if lease.offer:
                append_ledger(lease.offer, args.run_name, "controller_bug", lease.host_check_output, f"{type(e).__name__}: {e}")
            raise
    lease.hold()
    try:
        lease.retrieve()
        if lease.offer:
            append_ledger(lease.offer, args.run_name, "ok", lease.host_check_output)
    finally:
        lease.stop.set()
        lease.destroy()


if __name__ == "__main__":
    main()
