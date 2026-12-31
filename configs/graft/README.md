# Standard Constitutional Grafting Pipeline (`-cmt-graft`)

Reproducible, constitution-agnostic 4-stage DAG ([src/charcon/main.py](../../src/charcon/main.py), [configs/graft/default.yaml](default.yaml)). Every constitution passes through identical neutral pools, mechanical invariants, and evaluation gates on Vast RTX PRO 6000 S + OpenRouter.

## Executable Recipe (`scripts/main.py` -> `src/charcon/main.py`)

```python
Anchors()
>> BaseProse()
>> NativeChat(teacher="deepseek/deepseek-v4.1-flash-1214", effort="low", max_redraws=2)
>> FineWebControl()
>> TrainBase()
>> TrainChat(mask_mode="full")
>> MergeVast(ctrl_norm_frac=0.2)
```

## Stages

```
Constitution + Primary Book + Assistant Persona + Opus Contrastive Guide
  │
  ├─► 0. Anchors (`scripts/graft/00_anchors.py`)
  │      • Once per constitution: Opus contrastive priority guide + disjoint held-out book/spec contrast
  │
  ├─► 1. Base Prose (`scripts/graft/01_synth_docs.py`)
  │      • 12-case sharp-conflict pilot gate vs ordinary Mini (non-circular Jev + $0 Echo)
  │      • Rotating primary passages across neutral sharp scenarios + six prose genres
  │      • Edit-before-filter review + zero 8-gram eval overlap -> train.jsonl (1.5M–3M tok)
  │
  ├─► 2. Native-Reasoning Chat (`scripts/graft/02_chat_traces.py` -> `charcon.data.synth.chat`)
  │      • Difficult dilemmas + ordinary everyday chat + clean math/code/science replay (~12–15%)
  │      • REAL native teacher `<think>` (`deepseek/deepseek-v4.1-flash-1214`, strict provider pin)
  │      • Edit-before-filter (`src/charcon/data/teach.py`, regex hints only) + Step-6 fresh redraw
  │      • Fail-loud guards (`verify_native_reasoning`, `scripts/data/check/notes.py`, `scripts/data/check/loss_mask.py`)
  │
  ├─► 3. Vast BF16 LoRA & Full-Rank Merge (`scripts/train/inkling_vast/`)
  │      • r=32 plain-text Base LoRA on Inkling-2-Mini-Base (`base_nll_floor=1.15`, `train_unembed=False`)
  │      • Shared matched r=32 FineWeb-Edu control LoRA (`_shared/base_fineweb`, subtracted at `ctrl_norm_frac=0.2`)
  │      • Sequential by default: merge the anchored Base update into Instruct at `seq_base_dose`, then fit a fresh Chat LoRA (full notes + reply loss)
  │      • Full-rank MXFP8 merge (`merge.py`: `θ_I + d_b·Δ_base − 0.20·norm_matched(Δ_FW) + d_c·Δ_chat`) + vLLM 0.35
  │
  └─► 4. Full Evaluation Gate (`scripts/graft/04_eval.py`)
         • Dev-12 & unseen OOD-16 non-circular Book+Opus Jev (`Values | Reasoning | Personality`)
         • $0 Echo CPU stylometry (read-only diagnostic)
         • witness_2_coordinator, GSM8K 60, Praxis 120 (with epistemic abstention split), AIME 2024+2025
         • Read-only `scripts/eval/82_score_notes.py` on eval working notes
```

## Quick Commands

```bash
just test-graft                                   # $0 CPU invariant, policy & mask tests
just graft <slug> --dry-run                       # preview full Composed Method DAG
just graft-anchors <slug>                         # Stage 0: once-per-constitution anchors
just graft-docs <slug> pilot                      # Stage 1: 12-case pilot gate
just graft-docs <slug> all                        # Stage 1: generate + audit + export
just graft-chats <slug> all                       # Stage 2: native <think> + edit-before-filter
just graft-train <run> hold                       # Stage 3: guarded Vast RTX PRO 6000 S lease
just graft-eval <slug> <replies.jsonl> <tag>      # Stage 4: full eval gate + notes score
just dilution-chart                               # refresh non-circular dilution scoreboard
```
