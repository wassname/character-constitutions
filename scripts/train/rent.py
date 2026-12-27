"""Shared vast.ai SSH, rsync, heartbeat, API and destroy primitives for scripts/train/inkling_vast/lease.py."""
import json
import os
import shlex
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _ssl_ctx() -> ssl.SSLContext:
    for cand in (os.environ.get("SSL_CERT_FILE", ""), "/etc/ssl/certs/ca-certificates.crt", "/etc/ssl/cert.pem"):
        if cand and Path(cand).is_file():
            return ssl.create_default_context(cafile=cand)
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def api(path: str, method: str = "GET", body=None):
    entries = dict(l.split("=", 1) for l in (ROOT / ".env").read_text().splitlines() if "=" in l and not l.startswith("#"))
    key = entries["VASTAI_API_KEY"].strip().strip('"').strip("'")
    req = urllib.request.Request(
        "https://console.vast.ai/api/v0" + path,
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    ctx = _ssl_ctx()
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=30, context=ctx) as f:
                return json.load(f)
        except urllib.error.HTTPError as e:
            if method != "GET" or e.code not in {429, 500, 502, 503, 504} or attempt == 5:
                detail = e.read().decode(errors="replace").replace(key, "[REDACTED]")
                e.add_note(f"Vast {method} {path} response: {detail}")
                raise
            time.sleep(min(120, 30 * 2**attempt))
        except urllib.error.URLError:  # State-setting PUTs are idempotent; creating a lease is not.
            if (method == "PUT" and path.startswith("/asks/")) or attempt == 5:
                raise
            time.sleep(min(120, 30 * 2**attempt))


class Lease:
    """Base vast.ai SSH/rsync/heartbeat/destroy controller subclassed by InklingVastLease."""

    @property
    def ssh(self) -> list[str]:
        s = self.state
        return [
            "ssh", "-i", str(Path.home() / ".ssh/id_vast"),
            "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={self.local / 'known_hosts'}",
            "-p", str(s["ssh_port"]), f"root@{s['ssh_host']}",
        ]

    def remote(self, command: str, timeout: int = 600, **kw):
        left = self.state["hard_destroy_epoch"] - time.time() - 120
        assert left > 0, "past the hard destroy deadline"
        return subprocess.run(self.ssh + [command], check=True, timeout=min(timeout, left), **kw)

    def rsync(self, *args, timeout: int = 3600, compress: bool = True, tries: int = 6):
        """Retry SSH and rsync stream disconnects; --partial retains copied bytes."""
        for attempt in range(tries):
            try:
                return subprocess.run(
                    ["rsync", "-az" if compress else "-a", "--partial", "-e", shlex.join(self.ssh[:-1]), *args],
                    check=True,
                    timeout=min(timeout, max(1, self.state["hard_destroy_epoch"] - time.time() - 120)),
                )
            except subprocess.CalledProcessError as e:
                if e.returncode not in (12, 255) or attempt == tries - 1:
                    raise
                print(f"RSYNC RETRY {attempt + 1}/{tries - 1} after exit {e.returncode}: {args[-2]}", flush=True)
                time.sleep(20)

    def host(self, path: str = "") -> str:
        return f"{self.ssh[-1]}:{path}"

    def save(self) -> None:
        self.state_path.write_text(json.dumps(self.state, indent=2))
        (self.out / "lease.json").write_text(json.dumps(self.state, indent=2))

    def heartbeat(self) -> None:
        while not self.stop.wait(60):
            try:
                self.remote("touch /workspace/heartbeat", timeout=20, stdout=subprocess.DEVNULL)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                print("HEARTBEAT TRANSPORT " + repr(e), flush=True)

    def destroy(self) -> None:
        live = [r for r in api("/instances/")["instances"] if self.state and r["id"] == self.state["instance_id"]]
        if not self.state:
            live = [r for r in api("/instances/")["instances"] if r["label"] == self.label]
        assert len(live) <= 1 and all(r["label"] == self.label for r in live), "label mismatch: inspect before teardown"
        for r in live:
            assert api(f"/instances/{r['id']}/", "DELETE", {})["success"]
            assert all(x["id"] != r["id"] for x in api("/instances/")["instances"])
            subprocess.run(["sudo", "-n", "systemctl", "disable", "--now", f"cg-vast-{r['id']}-deadline.timer"], check=False)
            print(f"DESTROYED {r['id']}", flush=True)
        if self.state and not any(x["id"] == self.state["instance_id"] for x in api("/instances/")["instances"]):
            self.state_path.rename(self.state_path.with_name(f"rental_destroyed_{self.state['instance_id']}.json"))
