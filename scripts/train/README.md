# Training & Vast GPU leases

Active training runs on **Vast RTX PRO 6000 S** via [scripts/train/inkling_vast/](inkling_vast/README.md) (shared-outer BF16 LoRA for `Inkling-2-Mini-Base` and `Inkling-2-Mini`, full-rank MXFP8 merge with `−20%` norm-matched FineWeb subtraction, and vLLM 0.35 serving).

## Directory layout

| Path | Role |
|:--|:--|
| [inkling_vast/](inkling_vast/README.md) | Active Vast BF16 LoRA trainer (`train.py`), full-rank MXFP8 merger (`merge.py`), vLLM 0.35 evaluator (`eval_vllm.py`), local GPU smoke (`smoke.py`), and guarded lease controller (`lease.py`). |
| [rent.py](rent.py) | Shared vast.ai API, SSH, `rsync --partial` retry, heartbeat, and destroy base class (`Lease`) subclassed by `inkling_vast/lease.py`. |
| [box_watchdog.sh](box_watchdog.sh) | On-box heartbeat watchdog (stops the instance if local heartbeat stops for `MAX_SILENT_H`). |
| [spectral_plugin.py](spectral_plugin.py) | Optional spectral regularizer helper (off by default in v4). |
| [checks/07_cpu_check.py](checks/07_cpu_check.py) | Repo-wide Python/shell syntax gate (`just test-train`). |

Independent hard-deadline teardown is armed locally via [scripts/eval/48_vast_deadline.py](../eval/48_vast_deadline.py).

## Quick checks

```bash
just test-train         # CPU syntax + Vast safeguard + loss-mask + notes tests
just test-train-torch   # torch/peft spectral penalty check
just graft-train <run> hold   # guarded Vast lease (requires fresh smoke_passed.json)
```

*(The retired Nov Qwen3.5 Axolotl/vLLM box runner and Tinker training scripts remain preserved in git history prior to `14df0ac` / `badea4a`.)*
