"""Vast lease for the Inkling 2 Mini LoRA run: rent one H200/B200 with the vLLM Inkling image, arm the deadline timer and the on-box
watchdog, upload inputs, install transformers 5.24 in a side venv, download the model, then hold (heartbeat on) while stages are
driven over ssh. `stop` (touch .local/inkling_lease/stop) retrieves outputs/ and destroys. Reuses rent.py's Lease for ssh, rsync,
heartbeat and destroy; the stages are not rent.py's box driver, so its smoke receipt does not apply (no local GPU runs this image).
usage: python scripts/scratch/20261122_inkling_lease.py run | ssh-cmd | destroy   -- PI/Claude (cg2_main)"""
import json
import shlex
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/train"))
import rent
from rent import ROOT, Lease, api

NAME = "inkling_lease"
IMAGE = "vllm/vllm-openai:inkling-2-mini"
MAX_HOURS = 5
MAX_RATE = 5.0
BOX = "/workspace/ink"
INPUTS = {"chat.jsonl": "data/train/musonius-deepseek-2/chat.jsonl", "train_tokens.jsonl": ".local/inkling_box/train_tokens.jsonl",
          **{f: f"outputs/musonius_kimi_acting_20261121/lease/box_runs/{f}" for f in ("items_full.jsonl", "panel.jsonl", "gsm8k_long60.jsonl")}}
SCRIPTS = ["scripts/scratch/20261122_inkling_train.py", "scripts/scratch/20261122_inkling_box_eval.py"]


class InklingLease(Lease):
    def __init__(self):
        self.cfg_path, self.cfg, self.name, self.label = None, {}, NAME, f"cg-{NAME}"
        self.out = ROOT / "outputs" / NAME / "lease"
        self.local = ROOT / ".local" / NAME
        self.state_path = self.local / "rental.json"
        self.out.mkdir(parents=True, exist_ok=True)
        self.local.mkdir(parents=True, exist_ok=True)
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else None
        self.stop = threading.Event()

    def rent(self):
        assert self.state is None, f"existing lease state {self.state_path}"
        q = {"gpu_ram": {"gte": 135000}, "compute_cap": {"in": [900, 1000]}, "num_gpus": {"eq": 1}, "verified": {"eq": True},
             "reliability2": {"gte": 0.97}, "disk_space": {"gte": 200}, "rentable": {"eq": True}}
        offers = api("/bundles/?q=" + urllib.parse.quote(json.dumps(q)))["offers"]
        ok = [o for o in offers if o["cuda_max_good"] >= 13.0 and o["dph_total"] <= MAX_RATE and o["inet_down_cost"] <= .005 and o["inet_up_cost"] <= .005
              and o.get("inet_down", 0) >= 500]
        hosts = {o["host_id"] for o in ok}
        print(f"{len(ok)} offers from {len(hosts)} hosts: " + ", ".join(f"{o['gpu_name']} ${o['dph_total']:.2f}" for o in sorted(ok, key=lambda o: o['dph_total'])[:8]))
        assert len(hosts) >= 3, "thin market"
        offer = min(ok, key=lambda o: o["dph_total"])
        acct = api("/users/current/")
        (self.out / "rental_quote.json").write_text(json.dumps({"offer": offer, "credit": acct["credit"]}, indent=2))
        started = time.time()
        created = api(f"/asks/{offer['id']}/", "PUT", {"client_id": "me", "image": IMAGE, "disk": 200, "label": self.label,
                                                      "runtype": "ssh_direct", "cancel_unavail": True})
        assert created["success"], created
        self.state = {"instance_id": created["new_contract"], "created_epoch": started, "hourly_rate": offer["dph_total"], "gpu": offer["gpu_name"],
                      "hard_destroy_epoch": started + MAX_HOURS * 3600, "runner_deadline_epoch": started + (MAX_HOURS - 0.5) * 3600}
        self.save()
        print(f"RENTED {self.state['instance_id']} {offer['gpu_name']} ${offer['dph_total']:.2f}/h", flush=True)
        subprocess.run([sys.executable, ROOT / "scripts/eval/48_vast_deadline.py", "arm", "--state", self.state_path, "--out", self.out,
                        "--label", self.label], check=True)
        while time.time() < started + 2700:
            inst = next(r for r in api("/instances/")["instances"] if r["id"] == self.state["instance_id"])
            ports, rc = inst.get("ports") or {}, None
            if inst["actual_status"] == "running":
                if ports.get("22/tcp"):
                    self.state.update(ssh_host=inst["public_ipaddr"], ssh_port=ports["22/tcp"][0]["HostPort"])
                elif inst.get("ssh_host"):
                    self.state.update(ssh_host=inst["ssh_host"], ssh_port=inst["ssh_port"])
                if "ssh_host" in self.state:
                    self.save()
                    p = subprocess.run(self.ssh + ["true"], timeout=30, capture_output=True, text=True)
                    rc = (p.returncode, p.stderr.strip()[-120:])
                    if p.returncode == 0:
                        break
            print(f"WAIT SSH {int(time.time() - started)}s status={inst['actual_status']} msg={str(inst.get('status_msg'))[:100]!r} ssh={rc}", flush=True)
            time.sleep(30)
        else:
            raise TimeoutError("SSH not ready in 45 min")

    def setup(self):
        self.remote("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv && (command -v tmux && command -v rsync || "
                    "(apt-get update -qq && apt-get install -y -qq tmux rsync curl)) > /dev/null", timeout=600)
        self.remote("bash -s", input=(Path.home() / ".pi/agent/skills/rent-gpu/scripts/host_check.sh").read_bytes(), timeout=600)
        self.remote(f"mkdir -p {BOX}/inputs {BOX}/scripts {BOX}/out", timeout=30)
        self.rsync(*[str(ROOT / s) for s in SCRIPTS], self.host(f"{BOX}/scripts/"))
        for dst, src in INPUTS.items():
            self.rsync(str(ROOT / src), self.host(f"{BOX}/inputs/{dst}"))
        self.rsync(str(ROOT / "scripts/train/box_watchdog.sh"), self.host(f"{BOX}/box_watchdog.sh"))
        self.remote(f"touch /workspace/heartbeat; tmux new-session -d -s watchdog 'MAX_SILENT_H=1 bash {BOX}/box_watchdog.sh > /workspace/watchdog.log 2>&1'")
        self.remote("sleep 5; grep -q 'auth check GET: 200' /workspace/watchdog.log", timeout=30)
        threading.Thread(target=self.heartbeat, daemon=True).start()
        setup = ("python3 -m venv --system-site-packages /opt/train && /opt/train/bin/pip install -q transformers==5.24.0 "
                 "&& /opt/train/bin/python -c 'import transformers,torch;print(transformers.__version__,torch.__version__);"
                 "from transformers import Inkling2LoopForConditionalGeneration' && python3 -c 'import vllm;print(vllm.__version__);"
                 "import vllm.models.inkling2.nvidia.lora'")
        fetch = "from huggingface_hub import snapshot_download as s; print(s('thinkingmachines/Inkling-2-Mini', max_workers=8))"
        jobs = [threading.Thread(target=lambda: self.remote(setup + " > /workspace/setup.log 2>&1", timeout=3600)),
                threading.Thread(target=lambda: self.remote("HF_HOME=/workspace/hf python3 -c " + shlex.quote(fetch) + " > /workspace/download.log 2>&1", timeout=3600))]
        for j in jobs:
            j.start()
        for j in jobs:
            j.join()
        self.remote("tail -2 /workspace/setup.log /workspace/download.log", timeout=30)
        print("SETUP DONE", flush=True)

    def hold(self):
        stop = self.local / "stop"
        while not stop.exists() and time.time() < self.state["runner_deadline_epoch"]:
            time.sleep(20)
        print("HOLD ENDED " + ("by stop file" if stop.exists() else "AT RUNNER DEADLINE"), flush=True)
        stop.unlink(missing_ok=True)

    def retrieve(self):
        dest = ROOT / "outputs" / NAME / "box"
        dest.mkdir(parents=True, exist_ok=True)
        self.rsync("--exclude=*.pt", self.host(f"{BOX}/out/"), str(dest) + "/", timeout=3600)
        self.rsync(self.host("/workspace/*.log"), str(dest) + "/", timeout=600)
        print(f"RETRIEVED to {dest}", flush=True)


def main():
    action = sys.argv[1]
    lease = InklingLease()
    if action == "destroy":
        lease.destroy()
        return
    if action == "ssh-cmd":
        print(shlex.join(lease.ssh))
        return
    assert action == "run"
    try:
        lease.rent()
        lease.setup()
    except BaseException:
        lease.stop.set()
        lease.destroy()
        raise
    lease.hold()
    try:
        lease.retrieve()
    except BaseException as e:
        print(f"RETRIEVAL FAILED {e!r}: box kept until the hard deadline; retry retrieval, then run destroy", flush=True)
        raise
    lease.stop.set()
    lease.destroy()
    (lease.out / "closure.json").write_text(json.dumps({"elapsed_hours": (time.time() - lease.state["created_epoch"]) / 3600,
        "estimated_gpu_usd": (time.time() - lease.state["created_epoch"]) / 3600 * lease.state["hourly_rate"]}, indent=2))

if __name__ == "__main__":
    main()
