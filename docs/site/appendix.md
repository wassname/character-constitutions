---
title: "Appendix: Scaling Laws & Teacher Corrigibility"
sub: "How much data does the recipe need, and which teachers actually follow a constitution?"
description: "Data-scaling laws, pass-2 memorisation gap, and teacher corrigibility benchmarks for constitutional character training."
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

## B. Teacher dilution and corrigibility

Earlier in this project, trained models drifted back toward the ordinary assistant ([December 15 post](https://wassname.com/posts/2026-12-15-models-dilute-values/)). That failure had two separate causes: teacher dilution, where prompted models inject ordinary assistant habits into the training data, and training dilution, where naive fine-tuning erases base-model values.

Fresh documents mixed with primary books, aligned reasoning-on chat, and calibrated grafting strength fixed training dilution. The bottleneck that stays hard is teacher dilution: how far a prompted teacher actually follows a written constitution instead of repeating its default habits.

Below we give nine models the full Epicurus and Han Feizi constitutions across twenty-four dilemmas, scored against each model's own unprompted replies on the same assistant-to-book scale used on the homepage. Every model shifts reasoning furthest, practical values less, and voice least. Differences across labs are wide: prompted as Han Feizi, `Gemini 3.5 Flash Lite` argues straight from public statute and incentives, while `GPT-6 Luna` still writes a standard civics essay about elected courts.

<figure>
  <img src="/assets/plots/teacher_book_fit.png" alt="Horizontal dot-range chart comparing nine prompted models on fit to primary books (0.0 = ordinary assistant, +1.0 = book), showing hollow grey circles for voice, red filled circles for values, and dark grey squares for reasoning, from Gemini 3.5 Flash Lite down to GPT-6 Luna.">
  <figcaption><b>Teacher dilution on the assistant-to-book scale.</b> Across all nine models, prompting shifts reasoning furthest, practical values less, and voice least.</figcaption>
</figure>

| Prompted model (24 dilemmas)     |   Values↑ |    ±SE |   Reasoning↑ |    Voice↑ |   Epicurus↑ |   Han Feizi↑ |   $/M out↓ |
|:---------------------------------|----------:|-------:|-------------:|----------:|------------:|-------------:|-----------:|
| Gemini 3.5 Flash Lite            | **+0.63** | <sub>0.07</sub> |    **+0.80** |     +0.30 |   **+0.51** |    **+0.75** |       2.50 |
| Qwen 3.7 Flash                   |     +0.57 | <sub>0.08</sub> |        +0.73 |     +0.24 |       +0.51 |        +0.63 |   **0.13** |
| GLM 5.3                          |     +0.50 | <sub>0.08</sub> |        +0.73 |     +0.32 |       +0.43 |        +0.56 |       1.55 |
| Qwen 4 35B-A3B                   |     +0.49 | <sub>0.06</sub> |        +0.71 | **+0.38** |       +0.50 |        +0.48 |       0.36 |
| **DeepSeek V4.1 Flash** (recipe) |     +0.48 | <sub>0.08</sub> |        +0.74 |     +0.34 |       +0.43 |        +0.52 |       0.24 |
| Claude Haiku 5.5                 |     +0.37 | <sub>0.07</sub> |        +0.54 |     +0.22 |       +0.37 |        +0.37 |       0.50 |
| *Inkling-2-Mini (student)*       |   *+0.33* | <sub>*0.07*</sub> |      *+0.49* |   *+0.24* |     *+0.28* |      *+0.39* |     *0.10* |
| Kimi K3.2 Flash                  |     +0.21 | <sub>0.06</sub> |        +0.31 |     +0.12 |       +0.20 |        +0.23 |       1.20 |
| GPT-6 Luna                       |     +0.13 | <sub>0.05</sub> |        +0.17 |     +0.06 |       +0.12 |        +0.14 |       0.50 |

Every model here received the plain written constitution with no extra coaching; adding contrastive priority notes lifts `DeepSeek V4.1 Flash` further in the full training recipe. Plot CSVs are in [results/figures/](https://github.com/wassname/character-constitutions/tree/main/results/figures), and full training details are in [docs/recipe.md](https://github.com/wassname/character-constitutions/blob/main/docs/recipe.md).

<!-- edited with annoy-less, AGY/Gemini, 2026-12-30 -->
