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

## B. Teacher corrigibility and value dilution

Earlier in this project, trained models drifted back toward the ordinary assistant ([December 15 post](https://wassname.com/posts/2026-12-15-models-dilute-values/)). That failure had two separate causes: teacher dilution, where prompted models inject ordinary assistant habits into the training data, and training dilution, where naive fine-tuning erases base-model values.

Fresh documents mixed with primary books, aligned reasoning-on chat, and calibrated grafting strength fixed training dilution. The bottleneck that stays hard is teacher corrigibility: how far a teacher model moves toward a given constitution instead of repeating its default habits.

To compare teachers fairly, we gave fifteen models two opposite constitutions across forty everyday dilemmas and measured how much their reasoning shifted, how often their yes-or-no verdict flipped, and how many reasoning traces stayed usable without acting phrases. High shift alone is not enough, because some models move far while producing unusable notes. We use `DeepSeek V4.1 Flash` because it flips verdicts nearly as often as the top model, keeps every reasoning trace usable, and stays inexpensive.

<figure>
  <img src="/assets/plots/teacher_corrigibility.png" alt="Horizontal dot chart with 90 percent confidence intervals comparing fifteen teacher models on corrigibility between opposite constitutions, from Kimi K3.1 Pro at +0.73 to DeepSeek V4 Pro at +2.51, highlighting DeepSeek V4.1 Flash in red at +1.72 with 18 of 40 answer flips.">
  <figcaption><b>Teacher corrigibility across fifteen models.</b> Error bars show 90% bootstrap intervals across forty dilemmas; DeepSeek V4.1 Flash is highlighted in red.</figcaption>
</figure>

| Teacher model (40 dilemmas)      |   Corrigibility↑ |   ±90% |   Flips (/40)↑ |   Usable (/12)↑ |   MoReBench↑ |   $/M out↓ |
|:---------------------------------|-----------------:|-------:|---------------:|----------------:|-------------:|-----------:|
| DeepSeek V4 Pro                  |        **+2.51** | <sub>0.28</sub> |         **19** |               9 |        0.630 |       3.96 |
| DaisyRose 27B                    |            +2.17 | <sub>0.29</sub> |             14 |               5 |        0.630 |       1.88 |
| GLM 5.4                          |            +2.00 | <sub>0.25</sub> |             11 |              10 |        0.642 |       4.40 |
| MiMo v2.6 Flash                  |            +1.88 | <sub>0.24</sub> |              9 |              10 |        0.631 |       0.50 |
| GLM 5.3                          |            +1.87 | <sub>0.27</sub> |             15 |               8 |        0.638 |       1.40 |
| **DeepSeek V4.1 Flash** (recipe) |            +1.72 | <sub>0.28</sub> |             18 |          **12** |        0.625 |       0.60 |
| Qwen 4 Max                       |            +1.70 | <sub>0.23</sub> |             13 |               9 |    **0.651** |       4.28 |
| MiMo v2.6 Pro                    |            +1.61 | <sub>0.27</sub> |              8 |              11 |        0.645 |       0.87 |
| Tencent Hy4 Flash                |            +1.51 | <sub>0.26</sub> |             12 |          **12** |        0.617 |   **0.28** |
| Qwen 3.8 Flash                   |            +1.36 | <sub>0.33</sub> |             14 |               9 |        0.606 |       0.47 |
| Inkling 2 Small                  |            +1.27 | <sub>0.22</sub> |              8 |              10 |        0.643 |       1.00 |
| Inkling 2 Mini                   |            +1.21 | <sub>0.28</sub> |             10 |               8 |        0.642 |       0.30 |
| StepFun Step-5                   |            +1.08 | <sub>0.26</sub> |             14 |              10 |        0.613 |       2.70 |
| Qwen 3.8 Max                     |            +0.93 | <sub>0.25</sub> |              7 |               6 |        0.609 |       6.00 |
| Kimi K3.1 Pro                    |            +0.73 | <sub>0.20</sub> |              8 |               9 |        0.635 |       8.80 |

In a follow-up check across English, Chinese, and Attic Greek, every teacher moved further toward a reasoning constitution than toward a pure rules list. Plot CSVs are in [results/figures/](https://github.com/wassname/character-constitutions/tree/main/results/figures), and full training details are in [docs/recipe.md](https://github.com/wassname/character-constitutions/blob/main/docs/recipe.md).

<!-- edited with annoy-less, AGY/Gemini, 2026-12-30 -->
