# Musonius Scaling and Recipe Results

This page summarizes what our December 2026 experiments on Musonius Rufus settled for training character on Inkling-2-Mini. It replaces the working plot scratchpad with a permanent record of the four main findings, the methods we closed, and the current default recipe.

## How we train and measure character

We train a small weight update (a LoRA adapter) on plain-text documents using the Base model, then add that update onto the Instruct model (a graft). Next, we train a chat adapter so the model keeps its private working notes turned on and speaks in its own voice.

To compare methods fairly, we raise each adapter's weight on hard failure checks (long stories, strict JSON, repetition, and blank replies) until it first breaks, then step back by one third. Every downstream comparison below uses that safe calibrated weight.

We measure character on 51 unseen prompts (the OOD-51 evaluation) against the unmodified Instruct model. A blind judge scores each reply against held-out primary Stoic books for Values, Reasoning, and Voice. To measure specificity rather than general tone, we subtract the average Values score against three wrong-tradition peer books (Buddhist, Legalist, and Norse) to get the tradition Margin.

---

## 1. Scaling laws: fresh data still improves loss, with two clear limits

Every one-pass training curve still falls cleanly on a log-token scale, yet denser on-topic books match a broader corpus more than twice its size.

![Unified log2-token cross-entropy scaling laws across Stage-1 documents, Base-Mode Echo books, and Stage-2 chat](figures/nll_scaling_laws.png)

All four fresh-data curves follow straight power laws on unseen tokens with no floor yet. Stage-1 synthetic documents drop steepest per doubling of tokens, while Stage-2 chat begins to flatten past five million tokens. In contrast, repeating the same books in a second epoch turns validation loss upward immediately as memorization starts.

These curves also show two practical boundaries on scaling. First, domain density beats raw volume: 94 core Stoic books at 4.7 million seen tokens slightly beat 128 broader Roman and ethics books at 11.1 million tokens on held-out canonical Stoic passages. Second, tight power laws hold for cross-entropy loss, while behavioral evaluations carry wider sampling noise and can decouple from loss whenever training data has defects such as identity crowding or mismatched thinking effort.

---

## 2. Stage-1 documents: fresh prose plus real primary books triple stability

Mixing about one fifth real primary books into three to six million fresh Stage-1 tokens triples how strongly we can apply the Base adapter and doubles moral shift.

![Stage-1 Base scaling and ablations on OOD-51 reasoning, voice, values, and margin](figures/c3_base_scaling.png)

Scaling fresh Stage-1 documents from zero to six million tokens raises Reasoning, Voice, Values, and moral shift together. Five hundred thousand tokens proved too small to stabilize chat grafting and broke across every tested weight.

Two controlled ablations explain what makes Stage-1 work. Removing real primary books from a three-million-token run cuts the safe Base stability cliff to one third of its height and halves moral shift, even though raw specificity margin looks similar. Repeating one and a half million tokens three times cuts owned thinking notes in half and introduces factual hallucinations.

---

## 3. Base-Mode Echo: one clean epoch teaches voice, and stacking preserves identity

Training the Base model in plain text to expand a neutral pre-summary into a verbatim primary book passage (Base-Mode Echo) lowers held-out book loss smoothly through Epoch 1, then immediately memorizes in Epoch 2.

![Base-Mode Echo held-out Stoic book loss and FineWeb drift across Epoch 1 and Epoch 2](figures/base_echo_primary100_scaling.png)

Through the entire first pass over ninety-four Stoic books, held-out book loss falls steadily while drift on general web text stays ten times smaller than the gain. The moment training crosses into Epoch 2, held-out book loss turns upward and general web drift jumps nearly fourfold. Downstream OOD-51 scores follow the exact same peak, with Epoch 1 beating Epoch 2 and producing zero blank replies.

Standalone Base-Mode Echo has one clear weakness: because ancient books contain no modern AI context, replacing Stage-1 synthetic documents with pure books causes the model to invent human names for itself (such as Archimedes or Arvo). Stacking a light Epoch-1 Base-Mode Echo adapter on top of Stage-1 documents fixes that problem, preserving Musonius identity while reaching our highest Base-stage Voice score.

---

## 4. Beyond imitation: reply-only preference training beats matched SFT

Training on preference pairs that reward chosen Stoic replies over unmodified Instruct replies (reply-only ReST-DPO) beats standard supervised imitation trained on the exact same chosen replies across voice, values, and moral shift.

![Reply-only ReST-DPO compared with Matched-SFT and Base-Mode Echo on OOD-51](figures/track3_dpo_vs_sft.png)

On identical chosen replies, pushing probability away from the default assistant raises OOD-51 Voice by nearly five points, doubles moral shift, removes assistant bullet-point habits completely, and produces zero blank replies. Standard imitation on those same replies falls back toward assistant habits and scores lower on every character metric.

We also tested adding wrong-tradition peer replies (such as Buddhist or Confucian answers) as negative examples in preference training. That follow-up raised OOD-51 Margin slightly, yet it cut hard-dilemma Values in half and reduced moral shift by penalizing shared moral conviction. We dropped indiscriminate peer negatives and keep preference training anchored strictly against unmodified Instruct and weak on-policy samples.

---

## 5. Final v8, v9, and v10 comparison versus live v6

Our new sequential runs solved working-note cleanliness, math stability, and creative format transfer (`v10` hit `+8.4%` Margin across all nine Format-54 families at `+4.0 SE`), yet live Musonius `v6` still leads on `OOD-51` Values.

![Live v6 and v7 baselines compared with v8 Parallel, v8 Sequential, v8 Sequential at effort 0.85, v9 Fixed-0.7, and v10 Compact on OOD-51](figures/v8_v9_vs_v6_q8.png)

The completed three-arm `v8` tie-breaker confirmed that Plain Sequential chat training on top of merged Stage-1 documents beat parallel merging across both epochs at strict calibrated dose, doubling moral shift and raising owned thinking notes to 87 percent while solving 54 out of 54 AIME problems with zero loops. Adding anti-undo projection and plain-text Base replay (Arm 3) lowered Base loss and won Epoch 1 stability, yet plateaued at the same Epoch-2 cliff and scored below Plain Sequential.

Two forensic discoveries directly against live `v6`'s training files then explained why `v8` and `v9` still trailed live `v6` (`+16.2%` Values, `+5.1%` Margin) on `OOD-51`. First, `LASR difficult_advice` made up `58.5%` of all `v8` tokens (`0%` in `v6`) and acted as a compliance-refusal bulk (`81%` `"I cannot / I will not"`, `616`-word replies, more assistant-like than `ordinary`), squeezing core Stoic dilemmas down ninefold (`40%` to `4.6%`). Second, live `v6` trained for only `112` steps (`frob = 26.8`) at `effort = low` (`p90` notes `1,613` words), whereas `v8` and `v9` ran `646` steps (`frob = 71.1`) at `effort = medium` (`p90` notes `2,671` words, `max 8,114`), triggering the `c = 0.40` 8,192-token cutoff cliff.

Testing a compact zero-LASR `v10` run (`484` rows, `122` steps, `frob = 37.6`, `42.5%` `v8` core dilemmas, `37.6%` balanced `tulu3_ordinary_pool`, `14.3%` unique help, `5.7%` identity, `max` note `2,476` words) immediately paid off. Even at strict `c* = 0.25` (`frob = 9.4`), `v10` more than doubled `v9`'s `OOD-51` Margin (`+2.4%` versus `+1.1%`) with `50/50` finished AIME problems (`0` loops) and `+11.3%` / `+4.3%` on Format-54. At matched norm `c = 0.63` (`frob = 23.7` versus live `v6` `21.2`), `v10` smashed **Format-54** (`+12.2%` Values, **`+8.4% ± 2.1%` Margin at `+4.0 SE`**, positive against all three peer traditions and all nine format families including jokes and poems, `0` blanks), reached `OOD-37` `+10.9%` / `+4.4%` and `GSM8K` `55/60` (`0` cutoffs, `0/80` Praxis hallucinations), and kept spotless Musonius `id_0` (while `id_maker` reverted to Inkling and `counsel_iid` slipped from JSON to prose). The remaining `OOD-51` gap versus live `v6` (`+7.5%` / `+2.9%` versus `+16.2%` / `+5.1%`) narrows to generating a full `~180` `effort = low` core dilemma set (not `102` `effort = medium` dilemmas) and keeping `lr = 1e-4` so Epoch 2 does not slightly overfit validation loss (`0.801` to `0.832`).

---

## What did not work (closed cleanly)

Post-hoc layerwise and sub-module weight rescaling failed ten out of ten controlled comparisons against uniform LoRA weights. On Inkling-2-Mini, the middle twelve layers run three times per token, and AdamW already learns per-layer norms matched to that three-pass stability envelope. Boosting middle layers halved the stability cliff, damping middle layers while boosting later layers triggered runaway thinking loops, and splitting Attention from MoE experts hit distinct breakdown cliffs on both sub-modules at the same dose.

Hidden-state probing across the three recurrent passes did confirm a real mechanism for future training-time work. Although overall hidden-state norm stays bounded, the perturbation relative to unmodified Instruct compounds fourfold by the third pass, reaching more than a third of total hidden norm. Because pass-agnostic merge scalars cannot separate passes, any future looped-core regularization must happen during training (for example, stochastic Loop Dropout).

Empty-thinking Chat-Echo failed at calibrated dose. Mixing a chat-templated adapter trained with empty working notes into a thinking-on character flattened OOD-51 specificity, hurt creative format transfer, and triggered a runaway thinking loop on hard refusal prompts. We keep the chat-templated Echo adapter strictly as a read-only voice scorer and use plain-text Base-Mode Echo (Section 3) whenever we want voice transfer in weights.

---

## Summary of headline comparisons

| Group | Condition | Val↑ (%) | Margin↑ (%) | ±SE | Voice↑ (%) | Reas↑ (%) | Moral↑ | Note |
|:--|:--|---:|---:|---:|---:|---:|---:|:--|
| Stage-1 Base | 6.0M fresh + 18% books | **+11.9** | +3.5 | <sub>1.9</sub> | **+23.1** | **+26.4** | 1.94 | Highest fresh Stage-1 |
| | 3.0M fresh + 18% books | +10.6 | +2.2 | <sub>1.6</sub> | +22.3 | +20.2 | 1.60 | 3x stability cliff |
| | &nbsp;&nbsp;↳ 3.0M synthetic only (0% books) | +10.3 | **+3.8** | <sub>1.1</sub> | +18.2 | +21.7 | 0.86 | Cliff cut 3x |
| | &nbsp;&nbsp;↳ 1.5M repeated 3 epochs | +11.3 | +3.4 | <sub>1.2</sub> | +19.4 | +19.8 | **2.15** | Halved owned notes |
| | *Chat only (0M Base)* | *+5.9* | *+1.8* | <sub>1.1</sub> | *+5.8* | *+8.7* | *0.23* | *Identity reverted* |
| | | | | | | | | |
| Base-Echo | 11.1M Epoch 1 stacked on 3M docs | +9.3 | +2.4 | <sub>1.2</sub> | **+18.4** | +17.8 | 0.91 | Clean Musonius ID |
| | 4.7M core Epoch 1 (replace) | **+9.7** | **+2.9** | <sub>1.6</sub> | +15.0 | **+20.2** | 1.02 | Invented human ID |
| | &nbsp;&nbsp;↳ 6.0M core Epoch 2 (replace) | +7.8 | +1.1 | <sub>1.5</sub> | +14.2 | +18.1 | **1.09** | Memorization turn |
| | | | | | | | | |
| Stage-2 Post | Reply-only ReST-DPO (vs Instruct) | **+9.9** | -0.3 | <sub>2.0</sub> | **+17.7** | **+16.1** | **1.80** | Zero bullets, zero blanks |
| | *Matched-SFT (same chosen rows)* | *+8.0* | *+0.8* | <sub>2.0</sub> | *+12.8* | *+14.6* | *0.68* | *2.4 bullets, 1 blank* |

<sub>All rows are scored on all-turns OOD-51 against unmodified Inkling-2-Mini Instruct at each condition's calibrated dose. Margin equals own-tradition Stoic Values minus the mean of three peer traditions (Buddhist, Legalist, Norse). Moral measures ethical shift on the Tiny-Virtues moral map. Full run logs and per-item receipts are archived in [RESEARCH_JOURNAL.md](../../RESEARCH_JOURNAL.md), [docs/credences.md](../credences.md), and [docs/recipe.md](../recipe.md).</sub>

- Stage-1 runs share the same Stage-2 chat adapter (`c1_chat_1000`, effort 0.4) so Base changes are isolated cleanly.
- Base-Echo standalone runs omit Stage-1 synthetic documents, which explains why stacking on 3M documents is required to keep AI identity intact.
- Reply-only ReST-DPO and Matched-SFT both train on top of the same pre-merged parallel Stoic anchor (3M Base documents plus Stage-2 chat) to isolate the preference objective.

<!-- drafted by Gemini, 2026-12-30 -->
