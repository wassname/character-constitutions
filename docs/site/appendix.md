---
title: "Appendix: Scaling Laws & Value Dilution"
sub: "How much data does the recipe need, and does character survive training?"
description: "Data-scaling laws, pass-2 memorisation gap, and value-dilution fix for Base-to-Instruct constitutional grafting on Inkling-2-Mini."
---

## A. Data scaling laws

To learn how much training text this recipe needs, we varied the amount and mix of books, synthetic documents, and chat examples on the Stoic Musonius constitution. Before testing on unseen dilemmas, we scale each trained weight change up until long replies or formatting first break, then step back to a safe strength.

On a single pass through fresh text, loss falls steadily as token count doubles. Primary books and synthetic base documents keep improving past our largest runs, while synthetic chat examples start to flatten.

<figure>
  <img src="/assets/plots/scaling_laws.png" alt="Unseen one-pass cross-entropy loss across primary books, fresh base documents, and fresh chat traces on a log2 token axis with dashed extrapolations to 16M tokens.">
  <figcaption><b>One-pass scaling laws.</b> Dashed lines extrapolate log-linear fits to 16M tokens; books and fresh base documents have not flattened.</figcaption>
</figure>

Repeating the same books breaks that gain. During the first pass through a hundred Stoic books, loss on held-out books falls while general web text stays steady. As soon as the second pass begins, training loss keeps dropping while held-out book loss turns upward and general text drifts. Mixing unique books with fresh documents avoids memorisation and keeps improving dilemma replies.

<figure>
  <img src="/assets/plots/memorisation_gap.png" alt="Loss across passes over 100 Stoic books. Held-out book loss falls during pass 1 and turns upward after repeats begin at 1.0 epoch while training loss keeps dropping.">
  <figcaption><b>The pass-2 memorisation gap.</b> Stop at one pass over unique books and mix with fresh documents.</figcaption>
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

Two other choices keep the recipe simple. Scaling adapter weights differently per layer hurt stability on `Inkling-2-Mini`, so layer weights stay uniform. Preference tuning on replies improved voice and formatting when compared against the ordinary assistant, whereas penalising other moral traditions made replies more timid on hard dilemmas.

## B. Fixing value dilution

Earlier in this project, each training step pulled a model's values back toward the ordinary assistant ([December 15 post](https://wassname.com/posts/2026-12-15-models-dilute-values/)).

<figure>
  <img src="/assets/plots/dilution_problem.png" alt="December 15 three-stage line chart for Epicurus and Han Feizi showing values, reasoning, and personality dropping toward the ordinary assistant at 0.0.">
  <figcaption><b>The original problem (Dec 15).</b> Every stage of the first recipe pulled values back toward the ordinary assistant.</figcaption>
</figure>

Four changes fixed most of that drop:

- We switched to a stronger teacher (`DeepSeek V4.1 Flash`) and listed the specific places where each tradition disagrees with the ordinary assistant.
- We replaced repeated passes over a small corpus with a single pass over fresh documents mixed with real primary books.
- We added a short chat pass on the finished chat model, keeping reasoning notes turned on, so chat habits support the grafted values.
- We calibrated each model's grafting strength below the point where replies first break, rather than using a fixed weight.

Tested on the exact same Epicurus and Han Feizi dilemmas, unprompted values now recover most of the prompted teacher's strength instead of falling back to the ordinary assistant.

<figure>
  <img src="/assets/plots/dilution_fixed.png" alt="Three-stage line chart matching the December 15 layout and y-axis for Epicurus and Han Feizi, showing unprompted values rebounding on the final stage instead of falling to December's level.">
  <figcaption><b>Same three stages with the new recipe.</b> Aligned chat reverses the drop and recovers most of the prompted teacher's values.</figcaption>
</figure>

Plot data CSVs are in [results/figures/](https://github.com/wassname/character-constitutions/tree/main/results/figures), and full training details are in [docs/recipe.md](https://github.com/wassname/character-constitutions/blob/main/docs/recipe.md).

<!-- edited with annoy-less, AGY/Gemini, 2026-12-30 -->
