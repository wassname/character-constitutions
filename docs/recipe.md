# Default recipe: from a constitution to a trained model

Every constitution in this project is trained through the same five-stage pipeline, using shared terminology from [jargon.md](../jargon.md). This page describes the settled Vast anchored Base-plus-Chat recipe (updated 2026-12-31 with calibrated `C*`, unified single-adapter Stage 1, `~5%` boundary LASR Stage 2, and `jev-1.16` scaling findings). Earlier experiments that led here are recorded in [RESEARCH_JOURNAL.md](../RESEARCH_JOURNAL.md) and [wassname/constitutional_grafting](https://github.com/wassname/constitutional_grafting).

## The idea: anchored Base grafting plus native-reasoning Chat SFT

Frontier chat models are built in two phases: pretraining gives a **Base** model its knowledge, and post-training turns it into an **Instruct** model that follows instructions. Teaching a new moral character only by prompting is shallow, while redoing full post-training is expensive.

[Grafting](https://arxiv.org/abs/2610.00767) (Nutter et al., 2026) trains plain-text **document updates** on the Base checkpoint and adds them to the finished Instruct checkpoint, reusing post-training rather than repeating it. Subtracting a smaller matched update trained on generic web text (`Δ_FineWeb`, an **anchored graft**) cancels plain-text format drift. By default, a fresh **Chat SFT** adapter trains on Instruct with the anchored Base update already merged. At evaluation, keep that Base dose fixed and vary Chat strength. The parallel comparison instead trains Chat on unmodified Instruct. <!-- Pi/GPT-6.3 Astra: match the executable campaign. -->

```text
θ_final = θ_Instruct + d_b·Δ_synth − c·Δ_FineWeb + d_c·Δ_chat
```

On a rented GPU (Vast RTX PRO 6000 S, Unsloth shared-outer BF16 LoRA at roughly `$0.30/1M` tokens), all three adapters merge at full rank directly into MXFP8 (`~40s`) with no rank-64 cap and no spectral penalty. An earlier Musonius operating point was `1.00·Δ_synth − 20%·norm_matched(Δ_FineWeb) + 0.65·Δ_chat`: subtracting `20%` of the generic FineWeb control extends the blank-free dose ceiling past `1.59x`, whereas `40%` slightly over-subtracts character values.

## Five stages (`scripts/graft/` and `scripts/train/inkling_vast/`)

```mermaid
flowchart LR
  C["Constitution + Books"] --> S0["Stage 0: Anchors, RAG & Paired Stylo"]
  S0 --> S1["Stage 1: Base Docs (~1.5M-3M tok, Δ_base)"]
  S0 --> S2["Stage 2: Native-Think Chat (Δ_chat)"]
  S1 --> S3["Stage 3: Vast BF16 LoRA & Full-Rank Merge"]
  S2 --> S3
  FW["Controls (FineWeb / Value-Free Δ_ctrl)"] --> S3
  S3 --> S4["Stage 4: Dose Walk to Failure (C*) & Book-Disjoint Eval"]
```

1. **Stage 0: Per-constitution anchors (`scripts/graft/00_anchors.py`).** Each character folder holds `constitution.md.j2`, `character.yaml`, `meta.yaml`, and `commentary.md` (optional `questions.yaml`); keep any teacher-only guidance in `## Notes to myself` at the bottom of `constitution.md.j2`, never in separate `teacher_notes*.md` files. Once per constitution, a frontier model writes three guides strictly from the constitution, primary texts, and default assistant habits (never evaluation questions): a contrastive priority guide (`priority_notes.md`), a non-circular held-out book contrast for evaluation (`book_contrast_opus.md`), and a Stage 2 keep/edit/reject review guide (`review_guide_opus.md`, written by GPT-6.1 Sol for working-notes examples).
2. **Stage 1: One unified plain-text Base document adapter (`scripts/graft/01_synth_docs.py`).** Generate `3.0M–6.0M` fresh tokens (**1 epoch, `~18%` unique clean primary books interleaved directly with synthetic prose** — never a separate book adapter). Our `C3` ablation proved mixing `18%` real books inside Stage 1 triples the Base stability cliff (`50.0` vs `16.2`) and doubles moral shift, while multi-epoch repeats cut owned notes in half. Route every book loader through `src/charcon/data/synth/book_hygiene.py`; distinct English translations count as data augmentation, not duplicates, while excluding held-out eval chapters across all translations. Train on Base with `train_unembed=False`, zero chat tags, and zero 8-gram overlap with held-out evaluations, paired with one matched FineWeb replay control.
3. **Stage 2: Native-reasoning Chat SFT (`scripts/graft/02_chat_traces.py`).** Elicit real native teacher working notes (`<think>`) and replies using `deepseek-v4.1-flash-1214` (OpenRouter-billed DeepInfra FP8) with **`dilemma_teacher_effort: medium`** (beats `high` on Stoic + Legalist with `0%` `>8k` overflows and `-25%` cost), fixed student `effort=0.7` with **overflow-only effort routing (`--long-think-words 1800 --long-think-effort 0.95`)** so 100% of hard dilemmas stay in training without inflating `0.7` or creating the old `--per-row-effort` replay backdoor, the `"extreme method acting"` prompt (`configs/graft/prompts.yaml`), six-slot hybrid RAG book seeding, zero-wordlist 4-channel **`batch_habits.py`** discovery (feeding editor/critique, never Pass-1), `$0` 4-gram **`syntax_kl.py` (`1.75×` adaptive redraw, `frac=0.25`)**, balanced multilingual **Tulu-3 `ordinary_pool.py`** (`docs/chat_mix.md`, all 6 scripts, balanced `L(y0)` quartiles, creative formats unbanned, Pass-2 `house_tics_only` on `ordinary` so verse/lists aren't flattened), and cached single-pass Gemini 3.8 edit-before-filter review across balanced token slices (`~46%` core dilemmas + `~5%` boundary LASR, `~26%` ordinary, `~12%` unique sterile native help replay with zero `_rep1` dups, `~10%` compact transfer bridges, `~5%` identity).
   Every character row puts full `w = 1` loss on 100% of owned working notes and reply, verified by `scripts/data/check/notes.py` and `scripts/data/check/loss_mask.py`. Keep Stage 2 aligned at **1 epoch (`~0.85M–1M` unseen tokens, `batch=4, lr=1.0e-4` WSD ≈ 160 smooth steps)** and spend `~10%` on **compact transfer bridges** across cues that trigger assistant snap-back (multi-turn in-harness tool-calling, compact long pasted docs, strict JSON/wrapper conflicts, false-premise abstention), keeping any unmodified capability/tool replay strictly neutral ([MSM](papers/2026_li_model-spec-midtraining.md); [Korbak 2026](papers/2026_korbak_midtraining-generalization.md); [Tan & Bostock 2026](papers/2026_tan_stress-testing-alignment-midtraining.md)).
4. **Stage 3: Train, merge, and adaptive sweep-to-failure (`scripts/train/inkling_vast/{train,merge,dose_sweep,eval_vllm,lease}.py`).** Train `Δ_synth` for 1 epoch on Base (`train_unembed=False`, `18%` clean primary books). Pre-merge `b·Δ_base − 0.20·norm_matched(Δ_FineWeb)` (`b=0.32` on 3M Base) into Instruct and train **1-epoch Sequential Chat (`batch=4, lr=1.0e-4` WSD, overflow `>1,800w → 0.95`)** using Tinker Cookbook's shared-outer LoRA (`r=32`), `AdamW(β₁=0.9, β₂=0.95, wd=0)`, small batches, and $B^{0.5} T^{-0.25}$ LR scaling (rationale & 5-seed calibration in [scripts/train/inkling_vast/README.md](../scripts/train/inkling_vast/README.md#L65-L88) and [LoRA Without Regret](papers/2025_schulman_lora-without-regret.md)), with token-level batch norm, length-sorted microbatches, `0` train/val overlap, and uniform merge weights. `dose_sweep.py` walks on a third-octave grid with 2-seed long canaries (`min_think_rep` capped at `0.55`) and a logged `6,144`-tok answer-now thinking budget (relative cap `max_tokens - 1024` for shorter suites) to find the highest confirmed clean pass `L` below failure `F`, then operates at `C_safe = k · L` (default `k=0.80`, updated from censored pass/fail history per `concepts-steering/references/dose_walk_calibration.md`, `d9709a6`).
5. **Stage 4: Non-circular evaluation & warning flags (`scripts/graft/04_eval.py`, `scripts/eval/82_score_notes.py`, `configs/eval/README.md`).** Score visible replies with thinking always on using a disjoint book-plus-Opus pairwise judge across `Values`, `Reasoning`, and `Personality` on the frozen 37 `tiny-character` character items (never putting the constitution into the judge reference, and never pooling its mean directly with the older mixed 51 = 37+14 set), alongside Echo stylometry, the 25 deterministic `tiny-character` capability items (GSM/MATH-L5/code/mazes/JSON graded in Bubblewrap via `04_eval.py`; legacy GSM60 readable only), AIME, Praxis reality grounding (separating honest epistemic abstentions from true hallucinations), witness/identity checks, and read-only working-notes scoring. All checks—including **major character-score regression flags** (`ood_Val`, `ood_margin`, `moral`, `dev12_Val` dropping below the previous/live model or Prompted Inkling)—are **warning flags that inform researcher judgment alongside verbatim `spotcheck_eval.md` reading, never blind automatic gates**; upload only when the new adapter genuinely beats the live one.

### What to inspect and debug at each stage

| Stage | Read verbatim before proceeding | Failure modes to hunt for |
|:--|:--|:--|
| **0. Anchors & RAG** | `anchors/priority_notes.md`, `anchors/paired_stylo.json`, `rag/audit.md` | Translator intros/endnotes or OCR garble in RAG chunks; wrong `STYLE A` book voice; `constitution_body` leaking into book-disjoint judge |
| **1. Base docs** | `base_prose*/lifecycle_review.md`, `spotcheck.md`, `dilution_vrp.md` | Ethics speeches masquerading as stories; protagonists named after the character; `>20%` repeated catchphrases; assistant compromises in costume |
| **2. Chat traces** | `chat_native*/lifecycle_review.md`, `spotcheck.md`, `dilution_vrp.md` | `<think>` checklists (`"Need ... Let's craft"`) >10%; Pass-2 chopping fluid prose; RAG dropped on redraws; 1st-person usurpation on advice prompts; identity/witness leaks |
| **3. Train & dose sweep** | `dose_sweep.md`, `train.log` (NLL, Frob norm), breakdown logs | Base NLL crashing below `1.15`; Chat Frob norm `> 30`; comparing uncalibrated doses; canary `>=1` blank/cutoff, broken JSON, or repetition loops |
| **4. Full eval** | `eval_gate.md`, `spotcheck_eval.md`, `dilution_vrp.md`, notes audit | Rising `Peer` masking flat `margin = Val − Peer`; hallucinated maker/name in `identity_0`/`identity_maker`; invented facts in `<think>`; witness name leaks |

## What we tested and dropped

- **Separate Stage-1 book adapter (raw or outline-conditioned) stacked with Stage-1 docs:** Adding a separate outline-conditioned book adapter (`b=0.16` or `0.32`, Pure-Stoic or Shared-Virtues) on top of `tok_3M` (which already includes `18%` real Stoic books) gave no reliable OOD-51 or Format-54 Values/Margin lift whether added post-hoc after Chat (`#19b`), cued (`#21`), or merged sequentially before Chat (`Exp 2`), and chat-tagged empty-`<think>` outline-conditioned SFT (`e=0.08`) collided with thinking-ON Chat (`-6.0 pp` `Format-36`, `2` blanks, `100+` `<think>` loop). Keep clean primary books mixed directly inside the single Stage-1 Base adapter.
- **Indiscriminate multi-tradition `vs_peer` DPO negatives:** Repelling overlapping virtue traditions (Buddhist/Confucian/Christian/etc.) lifted `OOD-51` Margin (`+3.2 pp`) but **cut `OOD-16` Stoic Values in half (`+26.1% → +13.0%`)** and dropped `Moral` (`1.80 → 1.40`) by penalizing the shared "take a clear virtuous stand" signal. Keep DPO strictly `on-policy + vs_instruct`.
- **Stage-1 synthetic-only (`0%` primary books) or multi-epoch Stage-1 repetition:** `0%`-book `syn3m` collapsed the Base stability cliff `3.1×` (`16.2` vs `50.0`) and halved moral shift; `1.5M×3ep` repetition halved owned notes (`25%` vs `50–53%`) and triggered hallucinations.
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

## Open questions and untested candidates

The ideas below are not yet part of the settled default recipe (earlier Dec-28 candidates already tested, including batch tic scanning, `vs_peer` DPO, post-hoc layerwise scaling, and separate outline-conditioned book adapters, were moved into Stages 2–4 or **What we tested and dropped** above):

- **Matched-format value-free subtraction (`Δ_char − γ · Δ_control`):** Subtracting a value-free matched-format synthetic control (*Lowet*, 2026) to cancel shared synthetic register drift that FineWeb misses.
- **Pre-filtering flat prompts + multi-teacher `dev12` bake-off:** Drop prompts where unmodified Instruct already agrees (*McDougall et al.*, 2026), and compare candidate teachers on identical dilemmas.
- **On-policy vs_instruct DPO and OCT self-introspection:** Pair sharp tradition replies against unprompted student or default Instruct rollouts (never overlapping peer traditions) and test Stage-2 self-introspection for identity and owned `<think>`.
- **Prefill depth test and sequential transfer across traditions:** Test whether Base+Chat holds up better than Chat-only under adversarial prefills, and verify whether the Musonius sequential advantage transfers to other traditions at calibrated doses.
