# Constitutional Grafting Pipeline CLIs

Start at [scripts/main.py](../main.py) → [src/charcon/main.py](../../src/charcon/main.py) for the one-screen executable DAG (`base_docs_pipeline()`, `chat_traces_pipeline()`, `grafting_pipeline()`). Run `python scripts/main.py stoic-musonius --dry-run` or `--mermaid` to inspect every stage and sub-step.

0. `00_anchors.py` & `00b_build_rag.py` — per-constitution Rule-1 anchors (contrastive priority guide, held-out book contrast, review guide) and wide book RAG index (`src/charcon/data/synth/passage_rag.py`).
1. `01_synth_docs.py` — Stage 1 plain-text Base docs + ~18% clean primary books (`src/charcon/data/synth/base/{seeds,review_edit,generate,export}.py`).
2. `02_chat_traces.py` — Stage 2 native-`<think>` Chat traces + edit-before-filter + 4-gram syntax-KL redraw + batch habits (`src/charcon/data/synth/chat/{seeds,review_edit,generate,pool,export}.py`).
3. `03_dev_check.py` — fast `$0` GPU OpenRouter check (`just dev-check <slug>`).
4. Stage 3 ([scripts/train/inkling_vast/](../train/inkling_vast/)) — Vast BF16 LoRA (`r=32`) Base + `-20%` FineWeb control + Sequential Stage-2 Chat SFT + full-rank MXFP8 merge + sweep-to-failure (`C*`).
5. `04_eval.py` — book-disjoint Jev 1.16 evaluation, Echo stylometry, GSM8K, Praxis, AIME, and read-only working-notes audit (`src/charcon/eval/`).
6. `05_probe.py` & `06_export_hf.py` — teacher/prompt comparison probes and gated Hugging Face adapter export.
