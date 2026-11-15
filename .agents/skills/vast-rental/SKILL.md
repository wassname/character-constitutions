---
name: vast-rental
description: "Rent a vast.ai GPU and run this repo's box driver (scripts/train/) on it: pick an offer, size the lease, smoke-test first, keep the dead-man's switch on, retrieve and destroy. Use before renting, writing a run config in configs/runs/, recovering a lease, or when a Vast box stalls."
---

# Vast rental for this repo

The box driver is in `scripts/train/`: `rent.py` owns the lease (runs locally), `box.py` runs the stages on the box, `cells.py` merges, serves and generates each graft cell. One YAML per run (`just run-character` writes `.local/<run>/run.yaml` from `configs/runs/character_template.yaml`). Read the code before a lease; this file lists what it does and the failures behind it.

## Local setup (once)

- `uv sync`; `.env` with `VASTAI_API_KEY`; an SSH key at `~/.ssh/id_vast` registered with your Vast account; local `ssh` and `rsync`.
- Two smoke envs, built by `just setup-gpu`: `.local/axolotl_env` (axolotl, matching the run config's `image`) and `.local/vllm_env` (`vllm==0.31.0`, the version the box installs in `rent.py`).
- Linux with systemd and passwordless `sudo` for `systemctl`: `scripts/eval/48_vast_deadline.py` installs the hard-deadline timer. If arming fails, the run aborts right after the lease is created.

## Procedure

1. Write `configs/runs/<run>.yaml`: a character YAML path, `documents.corpora`, `chat.data`, offer query, `max_hours` and `budget_usd`. The default trains one adapter per phase, locks the document dose, then probes/scans/full-evaluates chat; `base_adapters` is only for frozen historical training bases. Or use `just run-character CHARACTER_YAML` on prepared data. -- PI/OpenAI
2. `just box-smoke configs/runs/<run>.yaml`: a CPU check of the config as smoked (seconds), then the real driver on a tiny random model on a local GPU (real axolotl, merge, vLLM, scorers; under ~5 min). It writes `.local/<run>/smoke_passed.json`; `rent.py` refuses to rent unless the smoke passed on the same code hashes, and refuses `eval.judge: none` (that smoke writes no receipt). Stub dry runs miss real-tool errors (CLI paths, config keys, server flags).
3. Put adapters on a public Hugging Face repo (`adapter_hub:` in the config; the box has no token), cast to bf16 first (historical helper: `pre-clean-20261101:scripts/train/19_cast_adapter.py`), one folder per adapter named like the local adapter directory. The box downloads at data-centre speed and sha256 is checked against the local copy. A folder name that does not match falls back silently to rsync from your machine.
4. `just box-rent configs/runs/<run>.yaml` (needs `VASTAI_API_KEY` in `.env`). Run it under a supervised process with its output in a log, not a bare shell `&`. Other actions: `attach | push | snapshot | destroy`.
5. Check in at about 50% of the lease: stages done and minutes per cell against the estimate. To drop low-priority cells, `push` a trimmed config; the driver reads its config only at start, so it takes effect after a failure hold and `resume`, or a driver restart on the box.
6. On success the controller retrieves logs and outputs, checks hashes, then destroys the box. Outputs: adapters in `~/.local/share/cg_<run>_adapters/`, logs and lease state in `outputs/<run>/lease/`. On a driver failure it holds the box up to 60 min with the heartbeat on: fix the code, `rent.py CONFIG push`, then `touch .local/<run>/resume`; stages whose receipts and adapter hashes match are skipped.

## Choosing an offer

The cheapest offers often do not work: the host has a day left, a small disk, a driver that cannot run the image's CUDA, or slow network. Filter first, then sort by price:

| field | check |
|:--|:--|
| `datacenter` | no datacenter-only restriction |
| `reliability2` | ≥0.98, verified |
| `duration` | ≥ run length plus margin (we use ≥1 day) |
| `disk_space` | ≥400 GB for a 35B-class model: Base + Instruct HF cache ~135 GB, each merged bf16 checkpoint ~66 GB |
| `gpu_ram`, `compute_cap` | ≥90000 MB, compute capability 1200 by default |
| `cuda_max_good` | at least the image's CUDA |
| `inet_down` | ≥500 Mbps |
| `inet_down_cost`, `inet_up_cost` | $/GB on top of `dph_total`; ~140 GB of weights at 0.039 $/GB costs more than a few GPU hours. `rent.py` refuses >0.005 $/GB. |
| `dph_total` | compare after adding bandwidth cost |

Put these in `offer_query`. After the query, `rent.py` defaults to `gpu_name: null` (hardware-class selection), requires five eligible hosts, and checks `cuda_max_good >= 13.0` and `dph_total <= max_hourly_rate`, then takes the cheapest; "no offer fits" means one of these gates. RTX PRO 6000 / RTX 6000 Ada cards are often the best value for one-GPU work.

## Sizing the lease

- A lease that runs out of time costs more than slack: everything before the cut is paid for and the question stays open. The controller destroys the box when the job ends, so slack only costs money when something goes wrong.
- `rent.py` stops the runner at `max_hours - 1` and destroys at `max_hours`. Set `max_hours - 1` to about 1.5x the estimate. Example: 5 h for a 3.5 h estimate gave a 4 h runner deadline (1.14x) and finished 2 of 4 cells.
- Estimate from measured runs and write the estimate in the config comment. Measured: image pull and SSH ~30 min; ~45-60 min per evaluation cell on a 35B MoE (plus a one-time FlashInfer kernel build on the first vLLM serve: **40-60 min** on RTX PRO 6000 (sm120) for the MoE kernel `fused_moe_120` with `MAX_JOBS=2`; see Gotchas); high-dose cells that ramble to the length cap took 1.5-2 h. Find the breakdown dose with a short-token probe before the full sweep.
- The driver refuses to start a cell with under 20 min to the runner deadline.

## Dead-man's switch

A box bills until someone stops it. Two independent stops:

- **On-box watchdog** (`scripts/train/box_watchdog.sh`): the controller touches `/workspace/heartbeat` over SSH every 60 s; after `MAX_SILENT_H` without one the box stops itself. It uses the per-instance key from `/proc/1/environ` (`CONTAINER_ID`, `CONTAINER_API_KEY`; an SSH shell may not have them): `PUT https://console.vast.ai/api/v0/instances/$CONTAINER_ID/` with `{"state": "stopped"}`. Check auth with a read-only `GET` of the same URL.
- **Local hard deadline**: a systemd timer (`scripts/eval/48_vast_deadline.py`) destroys the instance at `max_hours` even if the controller is alive.

Never send `{"state": "running"}` as a check: on a running box it relaunched the container and killed every process (files on disk survived). Stop keeps the disk but still bills storage; destroy by hand after retrieving and checking hashes.

## Gotchas seen

- **SSH via proxy.** `ports` can stay `None` while `actual_status` is `running`; then SSH goes through `ssh_host:ssh_port` (e.g. `ssh5.vast.ai:29198`), not the public IP. A wait loop that requires port 22 never exits; one lease timed out this way. `rent.py` falls back to the proxy.
- **Log every SSH-wait poll**: `actual_status`, `status_msg`, whether `22/tcp` is mapped, proxy host:port, SSH return code. Wait at least 45 min (the ~20 GB Axolotl image pull takes ~30 min); treat SSH timeouts as not-ready.
- **Uploads from a home connection are slow** (single-digit MB/s; 28 GB of fp32 adapters cost two leases, with rsync streams resetting together). Upload once to the Hub and let the box download. If rsync is unavoidable, `rent.py` retries 12 times with `--partial`; never run two leases' uploads at once.
- **Disk fills.** The driver deletes each merged model after its cell and prunes `checkpoint-*` after training; new stages must do the same.
- **Use prebuilt images and prebuilt kernels whenever possible; every install or JIT build at box setup is paid GPU time** (wassname 2026-11-16: "There are lots of prebuilt images! Of course we need compatible CUDA. Good disk. Good network."). A box that serves only vLLM (a teacher) rents the official `vllm/vllm-openai` image at our pinned vLLM version and a CUDA the host supports; a box that trains rents the pinned Axolotl image plus FlashInfer's prebuilt kernel wheel at the same version, e.g. `uv pip install flashinfer-jit-cache==0.7.0.post1+cu130 --extra-index-url https://flashinfer.ai/whl/cu130` (exists for our stack, checked 2026-11-16), instead of a JIT build. Check the image tag's CUDA against the offer's `cuda_max_good`, and keep the disk and network filters (`disk_bw`, `inet_down`).
- **Cold FlashInfer compile (cost two leases about an hour each, Goodness C 2026-11-13 and the Musonius² teacher 2026-11-15).** The first vLLM start on a fresh box JIT-builds FlashInfer's MoE kernel; it is 98 ninja steps and took about 40-60 min. Any readiness timeout under 60 min kills it mid-build (`cells.py` and `serve_teacher.py` now wait `min(runner deadline, now + 3600)`, `dd7a9ae`, `c15f8fa`). `MAX_JOBS=2` is needed or the compile is OOM-killed (118 GiB cgroup). A built cache for this exact stack (torch 2.13.0, vLLM 0.31.0, flashinfer 0.7.0.post1, sm120f) is kept at `.local/cache_transfers/musonius2_teacher_20261115/teacher_flashinfer_0.7.0.post1_sm120f.tar` (155 MB, sha256 b91fd40e...); upload and extract it to `/root/.cache/flashinfer/0.7.0.post1/120f` before the first serve to skip the build. Untested on a new box until a lease confirms vLLM starts without compiling.
- **Check the box right away, before any setup** (wassname 2026-11-16: "we should see cuda and min network speed on box right away else blacklist provider"): the CUDA driver version against the image's need, a real network download (time a ~1 GB Hugging Face file; fail under ~50 MB/s, about 400 Mbit/s: a 70 GB model then takes ~25 min; our `offer_query` asks `inet_down >= 500` Mbit/s) and a real disk write (`dd` 2 GB with `oflag=direct`; fail under ~300 MB/s; `offer_query` asks `disk_bw >= 500` MB/s). On failure destroy at once and add the machine to the run's exclusion list (`machine_id: {neq: ...}` in `offer_query`, or a shared blacklist file), then rent the next offer; do not debug the host.
- After launch `rent.py` checks `nvidia-smi` and that torch sees >90 GiB of GPU memory. If a host check fails, destroy and pick another offer; do not debug the host.

## API

CLI: `uv tool install vastai`. REST works without it, with `Authorization: Bearer $VASTAI_API_KEY`:

- `GET https://console.vast.ai/api/v0/users/current/`: spendable money is `credit`, not `balance` (`balance` can read 0 with credit available).
- `GET https://console.vast.ai/api/v0/bundles/?q=<json>`: offers; the query is a run config's `offer_query`.

Vast's own [agent skill](https://github.com/vast-ai/vast-claude-plugin/blob/main/skills/vastai/SKILL.md) covers CLI flags and SSH-key registration; do not copy its destroy-on-offline step before outputs are retrieved.

-- PI/Claude (opus-5-5), 2026-10-30, adapted from the maintainer's private rent-gpu skill.

Moved from constitutional_grafting with path fixes by PI/Claude (dataclean), 2026-11-03.
