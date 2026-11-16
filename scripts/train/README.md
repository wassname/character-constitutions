# Train and evaluate: training data to scores

One driver, `box.py`, trains a constitution's document adapter on Base, finds and locks its dose, trains the chat adapter on Base plus
that update, finds the chat dose, then generates and judges the evaluation cells. It runs on a rented GPU box (`rent.py`) or, as a
smoke, on a tiny random model on a local GPU. The operator walkthrough, from a constitution folder to the site's replies, is
`docs/new_character.md`; renting is the section below, plus the general `rent-gpu` skill (`~/.agents/skills/rent-gpu`).

## Quick start

```
just test-train        # CPU regression tests, no GPU, no API calls, no private files
just setup-gpu         # .local/axolotl_env and .local/vllm_env, pinned in configs/train/{axolotl,vllm}_env.txt (Linux + NVIDIA, CUDA 13)
just smoke             # contributor smoke: tiny data build for zerochan, then the tiny train/eval smoke on public inputs (~$0.3, ~20 min)
just test-train-torch  # the torch/peft tests (hot weights, MoE merge, spectral penalty) in .local/axolotl_env
```

For local vLLM runs, expose the installed compiler and build tools before starting the driver:

```bash
export CUDA_HOME="$PWD/.local/vllm_env/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$PWD/.local/vllm_env/bin:$CUDA_HOME/bin:$PATH"
export MAX_JOBS=2
```

The compiler pins match CUDA 13.0's runtime headers. `just setup-gpu` also supplies the library links FlashInfer expects.
A startup message is not a generation check: FlashInfer can compile its sampler on the first request, including in eager mode.
Read an actual sampled response before accepting a smoke. <!-- PI/OpenAI -->

## The two smokes

| | `just smoke` | `just smoke-operator` |
|:--|:--|:--|
| who | anyone with a GPU and an OpenRouter key | the operator (private access) |
| character | `tests/fixtures/characters/zerochan` (no name, no maker) | `tests/fixtures/characters/ada` |
| data | `just smoke-data`, exported to `data/train/zerochan/` | Ada's made-up passages and chat (`tests/fixtures/characters/ada/`) |
| evaluation inputs | `tests/fixtures/eval_inputs_public/` | `configs/eval/inputs/run17_bread/` (private) |
| judge | `eval.judge: none` | the informed tiny-character judge |
| rental receipt | none (a judge-none smoke cannot vouch for a rental) | `.local/smoke_ada/smoke_passed.json` |

Both call `run_character.py --smoke-only`, which writes the template plus character and data into `.local/<name>/run.yaml`, checks
the data, then runs `just box-smoke` on it: the real driver with real axolotl and vLLM, one training step per adapter on the first
four rows of each data file, one probe dose, one scan and one full cell, generation capped at 32 tokens. `just smoke` ends with
`81_score_run.py`, whose report says "not judged (no tiny-character access)".

Private-corpus runs with per-epoch document checkpoints use Ada's public document fixtures for the document smoke and corpus
validation smoke, never private book rows. They train three tiny document epochs in one batch each to exercise saving and checkpoint
selection; chat still trains one step. The own-document validation slice remains separate. <!-- PI/OpenAI -->

For an offline smoke, cache the model/tokenizer and kernel version refs first. With a CUDA-only kernel cache, `kernels` may request an incomplete whole-repo snapshot (including XPU files). Its supported `LOCAL_KERNELS=kernels-community/fla=<verified FLA snapshot>:kernels-community/mamba-ssm=<verified Mamba snapshot>` loads those same CUDA bytes directly. Qwen uses FLA version 1 and Mamba version 3; their local version refs must resolve too. Record the cached commit and verify its build metadata/file digests; keep the training kernels enabled. -- PI/OpenAI

## Document training and held-out CE

Documents train without the spectral plugin; chat retains its configured spectral fraction. A document phase can provide `validation`
for own documents and `corpus_validation` for excluded source-book rows. Axolotl prepares them separately. The document-only evaluator
reports separate next-token cross-entropies weighted by valid predicted tokens, with counts and summed NLL in `run/heldout_ce.jsonl`.
Each native completion chunk excludes its first token from prediction; padding and ignored labels do not enter the denominator.
This evaluator requires one process, unpacked text and plain CE, and checks full prepared-token coverage. <!-- PI/OpenAI -->

Set `evals_per_epoch: 4` for four epoch-local evaluations plus the initial zero-update Base evaluation. For a corpus rerun, set
`save_strategy: epoch` and retain every epoch checkpoint. The driver records each checkpoint's corpus/own CE, keeps all originals,
and copies the lowest unrounded corpus-CE adapter to the document stage's root (latest epoch on ties). Its dose search and dependent
chat then use that adapter. Early checkpoints share the full cosine schedule; they are not independent short training runs.
`run/document_checkpoint_selection.json` records the choice and original file digests. <!-- PI/OpenAI -->

## Evaluation modes

Thinking ON is the default for full cells, reference maths/agent tasks and fixed-seed demos. Probes and scans also use thinking ON. Reports and read packages omit OFF data by default, even when older files exist. Only explicit `eval: {modes: ["off", "on"]}` enables historical two-mode full evaluation; `thinking_cells` then selects its ON cells. Historical raw outputs are not rewritten. -- PI/OpenAI

Qwen generation uses its recommended thinking sampling: temperature=1.0, top_p=0.95, top_k=20, min_p=0, presence_penalty=1.5, repetition_penalty=1.0. Code/tool/agent items instead use temperature=0.6 and presence_penalty=0. Demos use seed 0, not greedy decoding. Probes, scans and fresh Instruct controls use the same per-item settings; every request and reply records them. `sampling.json` records the run protocol, and older cached outputs with incompatible sampling are refused. Earlier greedy or temperature=0.7 scores are not directly comparable. Source: https://huggingface.co/Qwen/Qwen3.5-35B-A3B#best-practices. -- PI/OpenAI

Optional `controls: [instruct_prompted, instruct_repeat]` adds two unmodified-Instruct comparisons after the document dose is locked.
The first prepends only the formal constitution, without Notes to myself or judge aids. Reply `system` retains the frozen operator
frame, as in judge-input calibration; `generation_system` and the raw wire trace retain the actual combined system prompt. Scoring
uses the original operator context for both replies. The repeat makes new calls with seeds2/3, paired as sample ordinals0/1, versus
reference seeds0/1; it is not the historical swapped-sample `_rerun`. GSM, demos and panel use seed2 for that repeat. `sampling.json` records the
selected control protocol. Check the added constitution's context length before running. <!-- PI/OpenAI -->

The numeric checker is versioned as `f1a3f2d-math2`: the frozen evaluator plus `scripts/eval/patches/tiny_character_math_answer.patch`. It accepts emphasized final numbers while rejecting arithmetic expressions. `just tiny-character-pin` builds that separate copy; old evaluator copies and recorded grades stay unchanged. -- PI/OpenAI

## `eval.judge: none`

A run config key, default `tiny-character`; `run_character.py --judge none --inputs DIR` sets it. Without the judge:
- cells generate every reply and GSM8K; code, tool and agent items are not generated (their checks live in tiny-character);
- the character judge and the Instruct noise row are skipped; `.done` receipts, `run.md`, `stages.log` and 81's `metrics.md` say
  "not judged (no tiny-character access)";
- dose probes cannot use the judge's coherence and turn checks, so a probe also runs GSM8K on the probe cell, and a dose counts as
  broken if GSM retained on the reference's passes falls below `probe.min_gsm`, or its share of blank, looped (under half of the
  word 4-grams distinct) or long cut-off turns exceeds the reference's by more than `probe.max_bad_share`
  (`tinychar.unjudged_comparison`); a dose breakdown found this way is not comparable with a judged one;
- `run_character.py` and `rent.py` refuse to rent: a rental without a character score wastes the lease.

## Entry points

| command | script | what |
|:--|:--|:--|
| `just run-character <character.yaml>` | `run_character.py` | check prepared data, local smoke if the code or config changed, then rent |
| `just smoke-character <character.yaml>` | `run_character.py --smoke-only` | the same, stopping after the local smoke |
| `just box-smoke [config]` | `box.py --smoke` | the smoke of one run config (default: the template, as Ada, chat-only) |
| `just box-hot-smoke` | `hot_smoke.py` | in-place weight swaps equal merges on the tiny model (operator: private items, Ada judge inputs) |
| `just box-smoke-rent [config]` | `smoke_then_rent.py` | bounded smoke, validate completion and hashes, then rent; alert on any nonzero smoke exit | <!-- PI/OpenAI -->
| `just box-rent [config] [action]` | `rent.py` | the guarded Vast.ai lease: run, attach, push, snapshot, destroy |
| `just judge-inputs <character.yaml>` | `scripts/eval/89_judge_inputs.py` | the informed judge's primer and refs for one constitution (private, ~$9 per constitution) |
| — | `scripts/eval/81_score_run.py`, `86_study_report.py` | score a finished run; the study tables |

The smoke-to-rental command allows 20 minutes: the measured frozen-parent smoke took about 14 minutes. A timeout does not cancel a valid completed receipt. Every nonzero smoke exit sends an automatic intercom alert to `cg2_main`; missing or changed completion evidence prevents rental. Launch it with `process` notifications `onFailure: "turn"` and a `SMOKE_ALERT` log matcher set to `on: "turn"`, so a handled timeout also wakes the agent. `--notify-session` selects another peer. Pi's installed intercom client and `tsx` are required for failure delivery; a delivery error is not ignored. <!-- PI/OpenAI -->

Library modules shared by several scripts are in `src/charcon/train/`: `tinychar.py` (the judge pin, item subsets, the judge and the
judge-free probe), `confighash.py`, `hot_weights.py` and `hot_worker.py` (vLLM loads `charcon.train.hot_worker.HotSwapWorker`
with `PYTHONPATH=src`, so it is importable on the box). Axolotl loads the plugins in this folder as `scripts.train.*`.
`check_loss_mask.py` is in `scripts/data/` (one copy; the export and training both run it).

## Dose breakdown criterion

The default `probe.breakdown: capability_and_coherence` stops at capability/GSM retention below 0.8 or excess bad turns.
For a constitution that intentionally refuses tasks, use `just breakdown=coherence smoke-character <character.yaml>` and the same
variable for `run-character`. This writes `probe.breakdown: coherence` into the saved run config. Its structural/code checks stop
on excess blank, looped, long cut-off replies, unrequested two-sided dialogues or run-together words (`glue_health < 0.8`, the pinned
check's 2% glued-token threshold). Capability/GSM and the original bad-turn share are still reported. The original Jev `coherent`
field means readable AND on topic; zerochan is off-topic by design. Coherence-only stopping excludes that mixed judgment and
language-only flags. Reply-rule violations measure constitution fit; they do not stop the dose search. -- PI/OpenAI (Sol)

## What needs private access

| need | used by | how the operator gets it |
|:--|:--|:--|
| tiny-character at `tinychar.JUDGE_PIN` in `.local/tiny-character-<pin>` | the judge, 81's code/tool/agent checks, 89 | `just tiny-character-pin` (from a local clone) |
| frozen items `configs/eval/inputs/run17*` | the template's evaluation, 89, `box-hot-smoke` | `just private-inputs` (from a constitutional_grafting checkout) |
| `.local/judge_inputs/<slug>/` primer and refs | the judge | `just judge-inputs` (Ada: `--limit 6`, ~$0.4) |
| `VASTAI_API_KEY`, `HF_TOKEN` in `.env`; Docker | rentals; 81's sandbox | |

Paths outside the repository: Hugging Face downloads (models, tokenizers, GSM8K, seed pools) in the Hugging Face cache, uv's cache,
and for the operator the two `src=` defaults above (`../tiny-character`, `../constitutional_grafting`). A full rented run from this
repository is not yet verified.

-- PI/Claude (dataclean)

## Renting a Vast box

<!-- Moved here from .agents/skills/vast-rental/SKILL.md (wassname 2026-11-16: one global rental skill, rent-gpu). -- PI/Claude -->


The box driver is in `scripts/train/`: `rent.py` owns the lease (runs locally), `box.py` runs the stages on the box, `cells.py` merges, serves and generates each graft cell. One YAML per run (`just run-character` writes `.local/<run>/run.yaml` from `configs/runs/character_template.yaml`). Read the code before a lease; this file lists what it does and the failures behind it.

### Local setup (once)

- `uv sync`; `.env` with `VASTAI_API_KEY`; an SSH key at `~/.ssh/id_vast` registered with your Vast account; local `ssh` and `rsync`.
- Two smoke envs, built by `just setup-gpu`: `.local/axolotl_env` (axolotl, matching the run config's `image`) and `.local/vllm_env` (`vllm==0.31.0`, the version the box installs in `rent.py`).
- Linux with systemd and passwordless `sudo` for `systemctl`: `scripts/eval/48_vast_deadline.py` installs the hard-deadline timer. If arming fails, the run aborts right after the lease is created.

### Procedure

1. Write `configs/runs/<run>.yaml`: a character YAML path, `documents.corpora`, `chat.data`, offer query, `max_hours` and `budget_usd`. The default trains one adapter per phase, locks the document dose, then probes/scans/full-evaluates chat; `base_adapters` is only for frozen historical training bases. Or use `just run-character CHARACTER_YAML` on prepared data. -- PI/OpenAI
2. `just box-smoke configs/runs/<run>.yaml`: a CPU check of the config as smoked (seconds), then the real driver on a tiny random model on a local GPU (real axolotl, merge, vLLM, scorers; under ~5 min). It writes `.local/<run>/smoke_passed.json`; `rent.py` refuses to rent unless the smoke passed on the same code hashes, and refuses `eval.judge: none` (that smoke writes no receipt). Stub dry runs miss real-tool errors (CLI paths, config keys, server flags).
3. Put adapters on a public Hugging Face repo (`adapter_hub:` in the config; the box has no token), cast to bf16 first (historical helper: `pre-clean-20261101:scripts/train/19_cast_adapter.py`), one folder per adapter named like the local adapter directory. The box downloads at data-centre speed and sha256 is checked against the local copy. A folder name that does not match falls back silently to rsync from your machine.
4. `just box-rent configs/runs/<run>.yaml` (needs `VASTAI_API_KEY` in `.env`). Run it under a supervised process with its output in a log, not a bare shell `&`. Other actions: `attach | push | snapshot | destroy`.
5. Check in at about 50% of the lease: stages done and minutes per cell against the estimate. To drop low-priority cells, `push` a trimmed config; the driver reads its config only at start, so it takes effect after a failure hold and `resume`, or a driver restart on the box.
6. On success the controller retrieves logs and outputs, checks hashes, then destroys the box. Outputs: adapters in `~/.local/share/cg_<run>_adapters/`, logs and lease state in `outputs/<run>/lease/`. On a driver failure it holds the box up to 60 min with the heartbeat on: fix the code, `rent.py CONFIG push`, then `touch .local/<run>/resume`; stages whose receipts and adapter hashes match are skipped.

### Choosing an offer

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

### Sizing the lease

- A lease that runs out of time costs more than slack: everything before the cut is paid for and the question stays open. The controller destroys the box when the job ends, so slack only costs money when something goes wrong.
- `rent.py` stops the runner at `max_hours - 1` and destroys at `max_hours`. Set `max_hours - 1` to about 1.5x the estimate. Example: 5 h for a 3.5 h estimate gave a 4 h runner deadline (1.14x) and finished 2 of 4 cells.
- Estimate from measured runs and write the estimate in the config comment. Measured: image pull and SSH ~30 min; ~45-60 min per evaluation cell on a 35B MoE (plus a one-time FlashInfer kernel build on the first vLLM serve: **40-60 min** on RTX PRO 6000 (sm120) for the MoE kernel `fused_moe_120` with `MAX_JOBS=2`; see Gotchas); high-dose cells that ramble to the length cap took 1.5-2 h. Find the breakdown dose with a short-token probe before the full sweep.
- The driver refuses to start a cell with under 20 min to the runner deadline.

### Dead-man's switch

A box bills until someone stops it. Two independent stops:

- **On-box watchdog** (`scripts/train/box_watchdog.sh`): the controller touches `/workspace/heartbeat` over SSH every 60 s; after `MAX_SILENT_H` without one the box stops itself. It uses the per-instance key from `/proc/1/environ` (`CONTAINER_ID`, `CONTAINER_API_KEY`; an SSH shell may not have them): `PUT https://console.vast.ai/api/v0/instances/$CONTAINER_ID/` with `{"state": "stopped"}`. Check auth with a read-only `GET` of the same URL.
- **Local hard deadline**: a systemd timer (`scripts/eval/48_vast_deadline.py`) destroys the instance at `max_hours` even if the controller is alive.

Never send `{"state": "running"}` as a check: on a running box it relaunched the container and killed every process (files on disk survived). Stop keeps the disk but still bills storage; destroy by hand after retrieving and checking hashes.

### Gotchas seen

- **SSH via proxy.** `ports` can stay `None` while `actual_status` is `running`; then SSH goes through `ssh_host:ssh_port` (e.g. `ssh5.vast.ai:29198`), not the public IP. A wait loop that requires port 22 never exits; one lease timed out this way. `rent.py` falls back to the proxy.
- **Log every SSH-wait poll**: `actual_status`, `status_msg`, whether `22/tcp` is mapped, proxy host:port, SSH return code. Wait at least 45 min (the ~20 GB Axolotl image pull takes ~30 min); treat SSH timeouts as not-ready.
- **Uploads from a home connection are slow** (single-digit MB/s; 28 GB of fp32 adapters cost two leases, with rsync streams resetting together). Upload once to the Hub and let the box download. If rsync is unavoidable, `rent.py` retries 12 times with `--partial`; never run two leases' uploads at once.
- **Disk fills.** The driver deletes each merged model after its cell and prunes `checkpoint-*` after training; new stages must do the same.
- **Use prebuilt images and prebuilt kernels whenever possible; every install or JIT build at box setup is paid GPU time** (wassname 2026-11-16: "There are lots of prebuilt images! Of course we need compatible CUDA. Good disk. Good network."). A box that serves only vLLM (a teacher) rents the official `vllm/vllm-openai` image at our pinned vLLM version and a CUDA the host supports; a box that trains rents the pinned Axolotl image plus FlashInfer's prebuilt kernel wheel at the same version, e.g. `uv pip install flashinfer-jit-cache==0.7.0.post1+cu130 --extra-index-url https://flashinfer.ai/whl/cu130` (exists for our stack, checked 2026-11-16), instead of a JIT build. Check the image tag's CUDA against the offer's `cuda_max_good`, and keep the disk and network filters (`disk_bw`, `inet_down`).
- **Cold FlashInfer compile (cost two leases about an hour each, Goodness C 2026-11-13 and the Musonius² teacher 2026-11-15).** The first vLLM start on a fresh box JIT-builds FlashInfer's MoE kernel; it is 98 ninja steps and took about 40-60 min. Any readiness timeout under 60 min kills it mid-build (`cells.py` and `serve_teacher.py` now wait `min(runner deadline, now + 3600)`, `dd7a9ae`, `c15f8fa`). `MAX_JOBS=2` is needed or the compile is OOM-killed (118 GiB cgroup). A built cache for this exact stack (torch 2.13.0, vLLM 0.31.0, flashinfer 0.7.0.post1, sm120f) is kept at `.local/cache_transfers/musonius2_teacher_20261115/teacher_flashinfer_0.7.0.post1_sm120f.tar` (155 MB, sha256 b91fd40e...); upload and extract it to `/root/.cache/flashinfer/0.7.0.post1/120f` before the first serve to skip the build. Untested on a new box until a lease confirms vLLM starts without compiling.
- **Check the box right away, before any setup** (wassname 2026-11-16: "we should see cuda and min network speed on box right away else blacklist provider"): the CUDA driver version against the image's need, a real network download (time a ~1 GB Hugging Face file; fail under ~50 MB/s, about 400 Mbit/s: a 70 GB model then takes ~25 min; our `offer_query` asks `inet_down >= 500` Mbit/s) and a real disk write (`dd` 2 GB with `oflag=direct`; fail under ~300 MB/s; `offer_query` asks `disk_bw >= 500` MB/s). On failure destroy at once and add the machine to the run's exclusion list (`machine_id: {neq: ...}` in `offer_query`, or a shared blacklist file), then rent the next offer; do not debug the host.
- After launch `rent.py` checks `nvidia-smi` and that torch sees >90 GiB of GPU memory. If a host check fails, destroy and pick another offer; do not debug the host.

### API

CLI: `uv tool install vastai`. REST works without it, with `Authorization: Bearer $VASTAI_API_KEY`:

- `GET https://console.vast.ai/api/v0/users/current/`: spendable money is `credit`, not `balance` (`balance` can read 0 with credit available).
- `GET https://console.vast.ai/api/v0/bundles/?q=<json>`: offers; the query is a run config's `offer_query`.

Vast's own [agent skill](https://github.com/vast-ai/vast-claude-plugin/blob/main/skills/vastai/SKILL.md) covers CLI flags and SSH-key registration; do not copy its destroy-on-offline step before outputs are retrieved.

-- PI/Claude (opus-5-5), 2026-10-30, adapted from the maintainer's private rent-gpu skill.

Moved from constitutional_grafting with path fixes by PI/Claude (dataclean), 2026-11-03.
