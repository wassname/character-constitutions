# Default recipe: from a constitution to a trained model

Every constitution in this project is trained through the same five-stage pipeline, using shared terminology from [jargon.md](../jargon.md). This page describes the settled Vast anchored Base-plus-Chat recipe (updated 2026-12-25). Earlier experiments that led here are recorded in [RESEARCH_JOURNAL.md](../RESEARCH_JOURNAL.md) and [wassname/constitutional_grafting](https://github.com/wassname/constitutional_grafting).

## The idea: anchored Base grafting plus native-reasoning Chat SFT

Frontier chat models are built in two phases: pretraining gives a **Base** model its knowledge, and post-training turns it into an **Instruct** model that follows instructions. Teaching a new moral character only by prompting is shallow, while redoing full post-training is expensive.

[Grafting](https://arxiv.org/abs/2610.00767) (Nutter et al., 2026) trains plain-text **document updates** on the Base checkpoint and adds them to the finished Instruct checkpoint, reusing post-training rather than repeating it. Subtracting a smaller matched update trained on generic web text (`Δ_FineWeb`, an **anchored graft**) cancels plain-text format drift. Stacking a **Chat SFT** adapter trained directly on Instruct in a clean subspace teaches the character how to reason and speak across conversations with **working notes** (`<think>`) always on.

```text
θ_final = θ_Instruct + d_b·Δ_synth − c·Δ_FineWeb + d_c·Δ_chat
```

On a rented GPU (Vast RTX PRO 6000 S, Unsloth shared-outer BF16 LoRA at roughly `$0.30/1M` tokens), all three adapters merge at full rank directly into MXFP8 (`~40s`) with no rank-64 cap and no spectral penalty. The settled Musonius operating point is `1.00·Δ_synth − 20%·norm_matched(Δ_FineWeb) + 0.65·Δ_chat`: subtracting `20%` of the generic FineWeb control extends the blank-free dose ceiling past `1.59x`, whereas `40%` slightly over-subtracts character values.

## Five stages (`scripts/graft/` and `scripts/train/inkling_vast/`)

1. **Stage 0: Per-constitution anchors (`scripts/graft/00_anchors.py`).** Once per constitution, a frontier model writes three guides strictly from the constitution, primary texts, and default assistant habits (never evaluation questions): a contrastive priority guide (`priority_notes.md`), a non-circular held-out book contrast for evaluation (`book_contrast_opus.md`), and a Stage 2 keep/edit/reject review guide (`review_guide_opus.md`, written by GPT-6.1 Sol for working-notes examples).
2. **Stage 1: Plain-text Base documents (`scripts/graft/01_synth_docs.py`).** Generate clean plain-text documents (`1.5M` tokens general default; `3.0M` flagship) using `deepseek-v4.1-flash-1214` (DeepInfra FP8) with six-slot hybrid RAG book seeding (`2` dense embedding + `2` BM25 + `2` least-used passages across `configs/graft/rag_collections.yaml`, zero overlap with held-out books or evals), six prose genres plus inner-decision narrative stories and plain-text dialogues, conditional two-pass paired stylometry (`anchors/paired_stylo.json`), and single-pass edit-before-filter review (`~$1.73` per million kept tokens). Train on Base with `train_unembed=False`, zero chat tags, and zero 8-gram overlap with held-out evaluations.
3. **Stage 2: Native-reasoning Chat SFT (`scripts/graft/02_chat_traces.py`).** Elicit real native teacher working notes (`<think>`) and replies using the empirically chosen `"extreme method acting"` prompt (`configs/graft/prompts.yaml`) plus six-slot hybrid RAG book seeding (preserved through Step-6 guided redraws), conditional two-pass paired reply stylometry (with `STYLE A` / `STYLE B` book pairs embedded inline in Pass 2), and cached single-pass Gemini 3.8 edit-before-filter review across three slices sized by **supervised tokens**:
   - **Difficult dilemmas (~40%):** Hard moral trade-offs and witness cases, with a thinking-safe Step-6 pass (fresh-instance critique into a clean native redraw so working notes never mention a draft) and cached single-pass Gemini 3.8 edit-before-filter review.
   - **Ordinary everyday chat + identity (~45%–48%):** Everyday prompts answered in the character's own voice using DeepSeek-1214 + the Sol review guide (so bulk redefinition does not revert to assistant prose outside dilemmas), plus honest-AI identity prompts that answer plain greetings with the character's name without volunteering the base lab's name unless asked.
   - **Clean unmodified replay (~12%–15%):** Unmodified Instruct traces restricted strictly to maths, code, and science so capabilities and reality grounding hold without re-injecting assistant advice prose.
   Every character row puts full `w = 1` loss on 100% of owned working notes and reply, verified by `scripts/data/check_notes.py` and `scripts/data/check_loss_mask.py`.
4. **Stage 3: Train, merge, and adaptive sweep-to-failure (`scripts/train/inkling_vast/{train,merge,dose_sweep,eval_vllm,lease}.py`).** Train `Δ_synth` on Base with `train_unembed=False`, train plain `Δ_chat` on Instruct with full working-notes loss, merge at full rank with `−20%` norm-matched `Δ_FineWeb` control subtraction, and run an **adaptive Chat-first then Base-to-failure third-octave sweep (`2^(1/3)`)**: walk `Δ_chat` upward until probe failure (`dev12` blanks/cutoffs, `GSM8K < 75%`, or `Praxis` fictional hallucinations `>= 20%`) while bracketing below `1.00`, then walk `Δ_base` upward to failure at the calibrated `c*`, and promote the top clean frontier cells to full evaluation (AIME, Praxis-120, Witness-2, OOD-16, tiny-virtues moral map) rather than stopping on a preset grid.
5. **Stage 4: Non-circular evaluation & warning flags (`scripts/graft/04_eval.py`, `scripts/eval/82_score_notes.py`).** Score visible replies with thinking always on using a disjoint book-plus-Opus pairwise judge across `Values`, `Reasoning`, and `Personality` (never putting the constitution into the judge reference), alongside Echo stylometry, GSM8K, AIME, Praxis reality grounding (separating honest epistemic abstentions from true hallucinations), witness/identity checks, and read-only working-notes scoring. All checks—including **major character-score regression flags** (`ood_Val`, `ood_margin`, `moral`, `dev12_Val` dropping below the previous/live model or Prompted Inkling)—are **warning flags that inform researcher judgment alongside verbatim `spotcheck_eval.md` reading, never blind automatic gates**; upload only when the new adapter genuinely beats the live one.

## What we tested and dropped

- **Training-time spectral penalty (`λ=5`) on Inkling chat:** A full matched-norm Pareto sweep (`frob 6.4` to `17.2`) showed plain Chat LoRA strictly beat the spectral-penalized adapter at every norm, staying blank-free where the penalized adapter collapsed.
- **Separate raw books adapter (`Δ_books`) under clean synthetic prose:** Adding `14M` tokens of historical Stoic books (`~$4.50` Vast GPU training) under `3.08M` clean synthetic docs (`~$6.30` gen + train) lifted GSM8K and reasoning notes slightly, but lowered out-of-distribution Values (`+.283` to `+.223`). Dropped to keep the pipeline simpler and stronger.
- **Post-graft healing (4–32 steps):** Four steps changed nothing, and thirty-two steps erased character twice as fast as lowering the graft dose.
- **Post-hoc weight projection (`P64` off `θ_I − θ_B`):** Gave zero maths gain at matched character once missing end-of-turn tokens were fixed, and caused models to disown their role.
- **Chat tags on Base or selective `<think>` masking:** Putting chat delimiters on Base collided with Instruct delimiters and caused blank turns; masking working notes weakened value transfer.
- **Full (`−100%`), `−40%`, or moral-domain control subtraction:** Full and moral-domain controls erased character signal (`2.7x–3x` drop), and `−40%` slightly over-subtracted Values compared with `−20%`.
- **Writing in Latin or Greek and translating back:** Removed assistant tics but added translation tics and lost honest AI framing.

## Prior recipes vs. ours

Prior alignment papers split cleanly by scope. Boundary recipes refine an existing assistant and mix heavy unmodified chat replay, whereas bulk recipes move a model out of the default assistant cluster by answering ordinary prompts in character and keeping unmodified replay near zero.

| Recipe | Scope | Docs (M) | Doc type | Chat (M) | Chat type | Replay (%) | Working notes |
|:---|:---|---:|:---|---:|:---|---:|:---|
| [Teaching Claude Why](https://alignment.anthropic.com/2026/teaching-claude-why/) | Boundary | 330.0 | Docs + stories | 3.0 | Rewritten advice | — | Off |
| [CMT (Cho et al.)](https://arxiv.org/abs/2607.26654) | | 258.0 | Docs + reasoning | 0.0 | Neutral SFT | 100 | In docs |
| [Constitutional Adapters](https://arxiv.org/abs/2609.36657) | | 45.0 | Graft stories | 0.0 | Zero-shot | — | Off |
| [Model Spec Midtraining](https://arxiv.org/abs/2605.02087) | | 41.0 | Spec docs | 8.0 | Alignment CoT | 20 | On / off |
| [LASR TCW Replication](https://github.com/Matthew-Bozoukov/teaching_claude_why_replication) | | 0.0 | None | 1.0 | Difficult advice | 80 | On |
| | | | | | | | |
| [SPP (Minder et al.)](https://arxiv.org/abs/2608.13482) | Bulk | 2,700.0 | Pretrain reflections | 76.2 | In-persona | 0 | Off |
| [Open Character Training](https://arxiv.org/abs/2511.01689) | | 0.0 | None | 14.0 | DPO + reflection | 0 | Dropped |
| | | | | | | | |
| Ours: v3 shipped | Both | 0.3 | Anchored graft | 0.2 | Dilemmas + ID | 8 | Always on |
| &nbsp;&nbsp;↳ v4 general (Vast) | | 1.5 | Synth v2 graft | 0.8 | Advice + ordinary | 12 | Always on |
| &nbsp;&nbsp;↳ v4 Musonius (Vast) | | 3.1 | Synth v2 graft | 0.8 | Advice + ordinary | 13 | Always on |

<sub>Table: `Docs (M)` is unique constitutional plain-text tokens in millions (CMT trains 500M exposed tokens with 50% pretraining replay; SPP injects 2.7B reflection tokens into 500B pretraining; our document training subtracts a matched FineWeb-Edu control adapter at `20%` norm). `Chat (M)` is character-targeted Chat SFT or DPO tokens in millions (SPP reports loss-bearing assistant tokens; LASR is 15%–25% of 4.84M total tokens; our v3 shipped row is 0.24M character out of 0.26M supervised tokens total). `Replay (%)` is the unmodified non-character token share of Chat SFT (`—` means no Chat SFT or undisclosed production mix).</sub>

Three choices set our recipe apart from the papers above. We use an anchored Base graft (`Δ_synth − 0.20·Δ_FineWeb`) merged at full rank on Vast instead of full midtraining and re-post-training so each tradition stays under $12. We answer ordinary prompts in character and restrict unmodified replay to clean maths, code, and science so replay does not pull the model back toward default assistant prose. Because working notes are always on, our constitutional rewrite step runs a fresh-instance critique and triggers a clean native redraw rather than rewriting the visible reply alone.

<!-- Gemini, 2026-12-25: locked in Vast settled recipe (-20% FineWeb, plain chat without spectral penalty, clean synth without separate books adapter, renamed scripts/graft/ paths). -->
