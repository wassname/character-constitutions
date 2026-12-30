---
title: "Appendix: Scaling Laws & Value Dilution"
sub: "How much data does the recipe need, and does character survive training?"
description: "Data-scaling laws, pass-2 memorisation gap, and value-dilution fix for Base-to-Instruct constitutional grafting on Inkling-2-Mini."
---

## A. Data scaling laws

To see how much training text this recipe needs, we varied the size and mix of base documents, primary books, and chat examples on the Stoic Musonius constitution. Every checkpoint was calibrated to its own safe adapter strength below its first coherence cliff, then evaluated on fifty-one unseen dilemmas.

First, unseen one-pass loss follows clean log-linear scaling laws in millions of unique tokens across primary books, fresh base documents, and chat traces. Both primary books and fresh base documents are still falling cleanly past six million tokens, with dashed extrapolations out to sixteen million.

<figure>
  <img src="/assets/plots/scaling_laws.png" alt="Log-linear cross-entropy scaling laws across three unseen 1-pass curves from 0.25M to 16M tokens on a log2 axis: held-out primary books (-0.018 nats per doubling, R-squared 1.00), fresh base documents (-0.046 nats per doubling, R-squared 0.96), and fresh chat traces (-0.036 nats per doubling, flattening around 5M-9.5M), with dashed extrapolations to 16M tokens.">
  <figcaption><b>Point 1: Unseen one-pass scaling laws in millions of tokens.</b> Dashed lines extrapolate log-linear fits out to 16M unique tokens; primary books and fresh base documents have not hit a floor.</figcaption>
</figure>

Second, repeating the same books past one full pass immediately opens a sharp memorisation gap: training loss plunges while held-out book loss reverses upward and general web-text drift jumps nearly fourfold. Fresh base text mixed with unique primary books avoids that reversal and keeps lifting unseen dilemma scores through six million tokens.

<figure>
  <img src="/assets/plots/memorisation_gap.png" alt="Line chart over 100 primary Stoic books in epochs showing the pass-1 boundary at 1.0 epoch (4.7M tokens). Held-out book loss drops cleanly across pass 1 while general web text stays flat; crossing into pass 2 makes training loss plunge while held-out book loss worsens, widening the shaded memorisation gap.">
  <figcaption><b>Point 2: The pass-2 memorisation gap.</b> Stop at one pass of unique books and mix with fresh base documents so values and AI identity hold together.</figcaption>
</figure>

| Condition (51 unseen dilemmas, %)               |   Values↑ |   Margin↑ |   ±SE |   Reasoning↑ |    Voice↑ | Note                   |
|:------------------------------------------------|----------:|----------:|------:|-------------:|----------:|:-----------------------|
| **Base 6.0M fresh (18% books)**                 | **+11.9** |      +3.5 | <sub>1.9</sub> |    **+26.4** | **+23.1** | Best overall           |
| Base 3.0M fresh (18% books)                     |     +10.6 |      +2.2 | <sub>1.6</sub> |        +20.3 |     +22.3 | Highest stability      |
| &nbsp;&nbsp;↳ 3.0M synthetic only (no books)    |     +10.3 |  **+3.8** | <sub>1.1</sub> |        +21.7 |     +18.2 | 3x lower stability     |
| &nbsp;&nbsp;↳ 1.5M repeated 3 passes            |     +11.3 |      +3.4 | <sub>1.2</sub> |        +19.8 |     +19.4 | Adds hallucinations    |
| Books only, 1 pass (4.7M)                       |      +9.7 |      +2.9 | <sub>2.0</sub> |        +20.2 |     +15.0 | Zero blanks            |
| &nbsp;&nbsp;↳ Books only, pass 2 (6.0M)         |      +7.8 |      +1.1 | <sub>1.5</sub> |        +18.1 |     +14.2 | Memorises, 1 blank     |
| Reply-only preference tuning (DPO)              |      +9.9 |      -0.3 | <sub>2.0</sub> |        +16.1 |     +17.7 | Zero bullets/blanks    |
| &nbsp;&nbsp;↳ *Matched supervised chat control* |    *+8.0* |    *+0.8* | <sub>*2.0*</sub> |      *+14.6* |   *+12.8* | *2.4 bullets, 1 blank* |
| *Chat only (0M base text)*                      |    *+5.9* |    *+1.8* | <sub>*1.1*</sub> |       *+8.7* |    *+5.8* | *Loses identity*       |

Two negative findings keep the pipeline simple. Rescaling adapter weights layer by layer lowered stability on Inkling-2-Mini's looped middle layers, so layer weights stay uniform. Reply-only preference tuning improved voice and formatting cleanly when contrasting against the ordinary assistant, whereas penalising overlapping peer traditions made replies more timid on hard dilemmas.

## B. Fixing value dilution

Earlier in this project, every training step pulled character values back toward the ordinary assistant ([December 15 writeup](https://wassname.com/posts/2026-12-15-models-dilute-values/)).

<figure>
  <img src="/assets/plots/dilution_problem.png" alt="Two-panel December 15 line chart for Epicurus and Han Feizi showing values, reasoning, and personality dropping from the prompted teacher through Base training to the grafted Instruct model, pulling values back toward the ordinary assistant at 0.0.">
  <figcaption><b>The original problem (Dec 15).</b> Every stage of the first recipe drained character values back toward the ordinary assistant.</figcaption>
</figure>

We fixed this with four changes:

- **Contrastive teacher notes:** switched to DeepSeek V4.1 Flash guided by book-specific points where the tradition genuinely disagrees with the ordinary assistant.
- **Fresh documents mixed with primary books:** replaced multi-pass loops over a tiny corpus with diverse single-pass plain text plus real primary books.
- **Aligned reasoning-on chat pass:** added a small chat adapter on Instruct (keeping `<think>` notes on) so chat habits reinforce the grafted values instead of washing them out.
- **Calibrated grafting dose:** stepped adapter strength back from the first coherence cliff instead of using a fixed `1x` weight.

Re-evaluated on the exact same twelve Epicurus and Han Feizi dilemmas, unprompted values jump from `+0.08` and `+0.15` to `+0.60` and `+0.64`, keeping roughly 85% of the prompted teacher without any system prompt. On newer peer-controlled runs (Desert Fathers and Buddhist Sati), unprompted grafts retain 69% to 90% of prompted Claude Opus 5.5's tradition margin.

<figure>
  <img src="/assets/plots/dilution_fixed.png" alt="Two-panel line chart matching the December 15 layout and y-axis for Epicurus and Han Feizi across the same three stages (prompted teacher, unprompted docs graft, final unprompted model with chat), showing values holding high and rebounding to +0.60 and +0.64 versus the hollow red December 15 final markers at +0.08 and +0.15.">
  <figcaption><b>Proof that it is fixed (same three stages, same y-axis).</b> Unprompted values recover to +0.60 and +0.64 (~85% of the prompted teacher), far above December's final models (+0.08 and +0.15).</figcaption>
</figure>

Chart data CSVs live in [results/figures/](https://github.com/wassname/character-constitutions/tree/main/results/figures) and reproduce every figure via [`scripts/site/make_figures.py`](https://github.com/wassname/character-constitutions/blob/main/scripts/site/make_figures.py). Full technical details and raw receipts live in [docs/recipe.md](https://github.com/wassname/character-constitutions/blob/main/docs/recipe.md), [docs/credences.md](https://github.com/wassname/character-constitutions/blob/main/docs/credences.md), and [RESEARCH_JOURNAL.md](https://github.com/wassname/character-constitutions/blob/main/RESEARCH_JOURNAL.md).
