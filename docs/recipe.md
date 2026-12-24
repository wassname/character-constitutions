# Default recipe: from a constitution to a trained model

Every constitution in this project is trained through the same five-stage pipeline, using shared terminology from [jargon.md](../jargon.md). This page describes the current anchored Base-plus-Chat recipe (updated 2026-12-24). Earlier experiments that led here are recorded in [RESEARCH_JOURNAL.md](../RESEARCH_JOURNAL.md) and [wassname/constitutional_grafting](https://github.com/wassname/constitutional_grafting).

## The idea: anchored Base grafting plus native-reasoning Chat SFT

Frontier chat models are built in two phases: pretraining gives a **Base** model its knowledge, and post-training turns it into an **Instruct** model that follows instructions. Teaching a new moral character only by prompting is shallow, while redoing full post-training is expensive.

[Grafting](https://arxiv.org/abs/2610.00767) (Nutter et al., 2026) trains plain-text **document updates** on the Base checkpoint and adds them to the finished Instruct checkpoint, reusing post-training rather than repeating it. Subtracting a smaller matched update trained on generic web text (`Δ_FineWeb`, an **anchored graft**) cancels plain-text format drift. Stacking a **Chat SFT** adapter trained directly on Instruct in a clean subspace teaches the character how to reason and speak across conversations with **working notes** (`<think>`) always on.

```text
θ_final = θ_Instruct + a·Δ_books + b·Δ_synth − c·Δ_FineWeb + d·Δ_chat
```

On a rented GPU (Vast, Unsloth BF16 LoRA), all adapters merge at full rank with `Δ_books` and `Δ_synth` kept separate so their doses can be mixed independently, and Chat SFT can add a moderate spectral-norm penalty (`λ ≈ 5` across dense and routed experts; kept off for Base documents). On Tinker's hosted API (capped at rank 64), three-way orthogonal QR-SVD composition (`compose64-svd`) combines `Δ_Base`, `−c·Δ_FineWeb`, and `Δ_chat` while preserving roughly 94%–98% of Frobenius energy.

## Five stages (`scripts/book/`)

1. **Stage 0: Per-constitution anchors (`00_anchors.py`).** Once per constitution, a frontier model writes three guides strictly from the constitution, primary texts, and default assistant habits (never evaluation questions): a contrastive priority guide (`priority_notes.md`), a non-circular held-out book contrast for evaluation (`book_contrast_opus.md`), and a Stage 2 keep/edit/reject review guide (`review_guide_opus.md`, written by GPT-6.1 Sol for working-notes examples).
2. **Stage 1: Plain-text Base documents (`01_base_prose.py`).** Generate clean plain-text documents (~1.5M tokens general default; 5M+ flagship) using `deepseek-v4.1-flash-1214` with rotating real primary-book passages in context, six prose genres plus inner-decision narrative stories and plain-text dialogues, and single-pass edit-before-filter review (~$1.60–$1.89 per million tokens). Train on Base with `train_unembed=False`, zero chat tags, and zero 8-gram overlap with held-out evaluations. Where curated primary books exist (e.g. Stoic texts for Musonius), train a separate `Δ_books` adapter on Vast so books sit underneath synthetic prose.
3. **Stage 2: Native-reasoning Chat SFT (`02_chat_elicit.py`).** Elicit real native teacher working notes (`<think>`) and replies across three slices sized by **supervised tokens**:
   - **Difficult dilemmas (~40%):** Hard moral trade-offs and witness cases, with a thinking-safe Step-6 pass (fresh-instance critique into a clean native redraw so working notes never mention a draft) and cached single-pass edit-before-filter review.
   - **Ordinary everyday chat + identity (~45%–48%):** Everyday prompts answered in the character's own voice (so bulk redefinition does not revert to assistant prose outside dilemmas), plus honest-AI identity prompts that answer plain greetings with the character's name without volunteering the base lab's name unless asked.
   - **Clean unmodified replay (~12%–15%):** Unmodified Instruct traces restricted strictly to maths, code, and factual grounding so capabilities and reality grounding hold without re-injecting assistant advice prose.
   Every character row puts full `w = 1` loss on 100% of owned working notes and reply, verified by `check_notes.py` and `check_loss_mask.py`.
4. **Stage 3: Train, compose, and walk doses (`03_train.py` / `scripts/train/inkling_vast/`).** Train `Δ_Base` (and `Δ_books` on Vast) on Base with `train_unembed=False`, train `Δ_chat` on Instruct with full working-notes loss (plus optional moderate spectral penalty on Vast), compose orthogonally with gentle FineWeb subtraction (`c ∈ {0%, 20%, 40%}`), and walk graft dose on a third-octave log grid to breakdown (`C*`) rather than guessing a fixed coefficient.
5. **Stage 4: Non-circular evaluation (`04_eval.py`, `82_score_notes.py`).** Score visible replies with thinking always on using a disjoint book-plus-Opus pairwise judge across `Values`, `Reasoning`, and `Personality` (never putting the constitution into the judge reference), alongside Echo stylometry, GSM8K, AIME, Praxis reality grounding, witness/identity gates, and read-only working-notes scoring.

## What we tested and dropped

- **Post-graft healing (4–32 steps):** Four steps changed nothing, and thirty-two steps erased character twice as fast as lowering the graft dose.
- **Post-hoc weight projection (`P64` off `θ_I − θ_B`):** Gave zero maths gain at matched character once missing end-of-turn tokens were fixed, and caused models to disown their role.
- **Chat tags on Base or selective `<think>` masking:** Putting chat delimiters on Base collided with Instruct delimiters and caused blank turns; masking working notes weakened value transfer.
- **Full (`−100%`) or moral-domain control subtraction:** Erased real character signal (`2.7x–3x` drop); only gentle generic FineWeb subtraction (`20%–40%`, tested against `0%`) is used.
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
| &nbsp;&nbsp;↳ target general | | 1.5 | Graft + books | 1.8 | Advice + ordinary | 10 | Always on |
| &nbsp;&nbsp;↳ target Musonius | | 8.0 | Graft + books | 4.0 | Advice + ordinary | 10 | Always on |

<sub>Table: `Docs (M)` is unique constitutional plain-text tokens in millions (CMT trains 500M exposed tokens with 50% pretraining replay; SPP injects 2.7B reflection tokens into 500B pretraining; our document training subtracts a matched FineWeb-Edu control adapter at 40% norm). `Chat (M)` is character-targeted Chat SFT or DPO tokens in millions (SPP reports loss-bearing assistant tokens; LASR is 15%–25% of 4.84M total tokens; our v3 shipped row is 0.24M character out of 0.26M supervised tokens total). `Replay (%)` is the unmodified non-character token share of Chat SFT (`—` means no Chat SFT or undisclosed production mix).</sub>

Three choices set our recipe apart from the papers above. We use an anchored Base graft (`Δ_Base − c·Δ_FineWeb`) instead of full midtraining and re-post-training so each tradition stays under $15. We answer ordinary prompts in character and restrict unmodified replay to clean maths, code, and factual grounding so replay does not pull the model back toward default assistant prose. Because working notes are always on, our constitutional rewrite step runs a critique and triggers a fresh native redraw rather than rewriting the visible reply alone. On local GPU / Vast runs (where custom per-step losses are available), chat LoRA training also supports a moderate spectral-norm penalty (`λ ≈ 5` across dense and routed-expert layers; kept off for Base documents).

<!-- Gemini, 2026-12-24: refreshed full recipe to match anchored Base-plus-Chat pipeline, Stage 1 v2, Vast separate adapters, and Prior Recipes table. -->
