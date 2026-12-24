# Constitutional Grafting Pipeline CLIs

Numbered stage entry points for the unified 4-step DAG (`src/charcon/book_pipeline/main.py`, [configs/book_pipeline/README.md](../../configs/book_pipeline/README.md)):

0. `00_anchors.py` — once-per-constitution Rule 4 anchors (Opus contrastive priority guide + disjoint held-out book/spec contrast).
1. `01_base_prose.py` — 12-case conflict-density pilot gate, 1-principle rotated anti-tic Base prose, Flash audit + spotcheck, verified ~255k-token export.
2. `02_chat_elicit.py` — neutral dilemma/witness pool + 15% unmodified native Inkling-2-Mini help traces, real native DeepSeek `<think>`, edit-before-filter (`teach.py`), native-reasoning & `check_notes` guards.
3. `03_train.py` — Tinker `r=32` plain-text Base LoRA, shared FineWeb control, `full`-`<think>` Chat LoRA, and optimal joint-tied rank-64 QR-SVD (`compose64-svd`).
4. `04_eval.py` — full standardized evaluation gate (Dev-12 & OOD-16 non-circular Book+Opus Jev, `$0` Echo, witness-2, GSM8K 60, Praxis 120, `finished↑` AIME 2024+2025, read-only notes scoring).
5. `05_probe.py` — maintained 12-item comparison probe for testing teacher models (`teachers`) or acting/voice prompts (`prompts`) with keep rate, `<think>` shorthand, excerpt copying, and Echo metrics.
