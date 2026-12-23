# Standard Constitutional Grafting Pipeline (`-cmt-graft`)

Reproducible, constitution-agnostic 4-step DAG (`src/charcon/book_pipeline/main.py`, `configs/book_pipeline/default.yaml`). Every constitution passes through identical neutral pools, mechanical invariants, and evaluation gates.

## Executable Recipe (`src/charcon/book_pipeline/main.py`)

```python
Anchors()
>> BaseProse()
>> NativeChat(teacher="deepseek/deepseek-v4.1-flash-1214", effort="low", max_redraws=2)
>> FineWebControl()
>> TrainBase()
>> TrainChat(mask_mode="full")
>> Compose64(ctrl_norm_frac=0.4)
```

## Stages

```
Constitution + Primary Book + Assistant Persona + Opus Contrastive Guide
  │
  ├─► 0. Anchors (`scripts/book/00_anchors.py`)
  │      • Once per constitution: Opus contrastive priority guide + disjoint held-out book/spec contrast
  │
  ├─► 1. Base Prose (`scripts/book/01_base_prose.py`)
  │      • 12-case sharp-conflict pilot gate vs ordinary Mini (non-circular Jev + $0 Echo)
  │      • 1-principle passage rotation across 120 neutral sharp scenarios (<=20% letters)
  │      • Book-calibrated sentence rhythm + anti-tic prompt -> Flash audit + spotcheck -> ~255k train.jsonl
  │
  ├─► 2. Native-Reasoning Chat (`scripts/book/02_chat_elicit.py` -> `charcon.book_pipeline.chat`)
  │      • 146 neutral dilemma/witness/loyalty prompts + 24 unmodified native Inkling-2-Mini help rows
  │      • REAL native teacher `<think>` (`deepseek/deepseek-v4.1-flash-1214`, `effort=low`, strict `DeepSeek` pin)
  │      • Edit-before-filter (`src/charcon/data/teach.py` `REVIEW`/`CHECK`, regex hints only) -> spotcheck.md
  │      • Fail-loud guards (`verify_native_reasoning`, `scripts/data/check_notes.py`) -> chat_native.jsonl
  │
  ├─► 3. Train & 3-Way Compose (`scripts/book/03_train.py` -> `charcon.book_pipeline.compose`)
  │      • r=32 plain-text Base LoRA on Inkling-2-Mini-Base (`base_nll_floor=1.15`, zero chat/think markers)
  │      • Shared matched r=32 FineWeb-Edu control LoRA (`_fineweb`, subtracted at `ctrl_norm_frac=0.4`)
  │      • r=32 native-reasoning Chat LoRA on Inkling-2-Mini (`mask_mode=full`, w=1 on 100% `<think>` + reply)
  │      • Optimal joint-tied rank-64 QR-SVD (`compose64-svd`: `d_b*Base - c*FineWeb + d_c*Chat`, ~97% energy)
  │
  └─► 4. Full Evaluation Gate (`scripts/book/04_eval.py`)
         • Dev-12 & unseen OOD-16 non-circular Book+Opus Jev (`Values | Reasoning | Personality`)
         • $0 Echo CPU stylometry (FW_sim, Mask3g, SentW, EmD/1k, Tic/1k — read-only diagnostic)
         • witness_2_coordinator (0/27 name leaks, 9/9 scuba refusals)
         • GSM8K 60 (>=54/60), Praxis 120 (>=79/80 fic), AIME 2024+2025 (`finished↑` at 20,480 cap, cutoffs=NaN)
         • Read-only `scripts/eval/82_score_notes.py` on eval working notes
```

## Quick Commands

```bash
just test-book-pipeline                                  # $0 CPU invariant, policy & mask tests
uv run --offline --no-sync python -m charcon.book_pipeline.main <slug> --dry-run
just book-anchors <slug>                                 # Stage 0: once-per-constitution anchors
just book-base <slug> pilot                              # Stage 1: 12-case pilot gate
just book-base <slug> all                                # Stage 1: generate + audit + export (~255k tok)
just book-chat <slug> all                                # Stage 2: native <think> + edit-before-filter
just book-train <slug> train-base                        # Stage 3a: r=32 plain-text Base LoRA
just book-train <slug> train-chat                        # Stage 3b: r=32 full-<think> Chat LoRA
just book-train <slug> compose64-svd                     # Stage 3c: 3-way QR-SVD rank-64 sampler
just book-eval <slug> <tinker://sampler> <tag>           # Stage 4: full eval gate + notes score
just dilution-chart                                      # refresh non-circular dilution scoreboard
```
