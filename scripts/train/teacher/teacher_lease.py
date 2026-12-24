"""Lease a box that serves a graft as the data teacher (Musonius²): rent.py's guarded lease, with serve_teacher.py as the driver.

usage: python scripts/train/teacher/teacher_lease.py configs/runs/<run>.yaml run | tunnel | stop | attach | destroy
  run     rent, set up, serve; returns after serve_teacher.py exits (after `stop`), then retrieves its logs and destroys the box
  tunnel  forward localhost:18000 to the box's vLLM (blocks; run it as a supervised process while the data build generates)
  stop    touch outputs/<name>/run/stop on the box, so the teacher shuts down and `run` closes the lease
Everything else (offer checks: price, hosts and bandwidth; budget, deadline timer, watchdog, sha-checked adapter uploads, smoke receipt) is rent.py's. -- PI/Claude
"""
import argparse
import fcntl
import os
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rent
from rent import REMOTE, Lease

# This lease runs no evaluation (its config sets eval.judge: none), so rent.py's rule that a lease must end in a judged score does not apply.
rent.judged = lambda cfg: True

PORT = 18000  # the data config's teacher endpoint: http://localhost:18000/v1/chat/completions


class TeacherLease(Lease):
    def start_driver(self):
        cmd = (f"cd {REMOTE} && HF_HOME=/workspace/hf VLLM=/opt/vllm/bin/vllm BOX_DEADLINE={self.state['runner_deadline_epoch']} "
               f"python scripts/train/teacher/serve_teacher.py {self.cfg_path.relative_to(Path(__file__).resolve().parents[3])}")
        script = f"set +e; {cmd} > outputs/{self.name}/run/job.log 2>&1; echo $? > outputs/{self.name}/run/job.exit"
        self.remote(f"mkdir -p {REMOTE}/outputs/{self.name}/run && rm -f {REMOTE}/outputs/{self.name}/run/job.exit; tmux new-session -d -s box "
                    + shlex.quote("bash -lc " + shlex.quote(script)), timeout=30)

    def tunnel(self):
        os.execvp("ssh", self.ssh[:-1] + ["-N", "-o", "ExitOnForwardFailure=yes", "-L", f"{PORT}:127.0.0.1:8000", self.ssh[-1]])

    def stop_teacher(self):
        self.remote(f"touch {REMOTE}/outputs/{self.name}/run/stop", timeout=30)
        print("STOP requested", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path)
    ap.add_argument("action", choices=["run", "tunnel", "stop", "attach", "destroy"])
    a = ap.parse_args()
    lease = TeacherLease(a.config.resolve())
    with (lease.local / "controller.lock").open("a") as lock:
        if a.action in ("run", "attach"):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {"run": lease.run, "tunnel": lease.tunnel, "stop": lease.stop_teacher, "attach": lease.attach, "destroy": lease.destroy}[a.action]()


if __name__ == "__main__":
    main()
