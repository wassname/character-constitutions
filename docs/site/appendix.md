---
title: "Appendix: Scaling Laws, Teachers & Judges"
sub: "How much data does the recipe need, which teachers follow a constitution, and which decision judges stay independent?"
description: "Data-scaling laws, pass-2 memorisation gap, teacher corrigibility, and decision-model judge benchmarks for constitutional character training."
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

Below we test twelve models under two dollars per million output tokens on the full Epicurus and Han Feizi constitutions across twenty-four dilemmas. Every model is scored against one shared unprompted baseline (`Inkling-2-Mini` ordinary, `0.0`) and held-out primary books (`+1.0`), using our extreme method-acting prompt. Across all twelve models, prompting shifts reasoning furthest, while practical values lag behind reasoning on every model and behind voice on every top teacher. Differences across labs are wide: prompted as Han Feizi, `Meta Muse Glimmer 1.5`, `Gemini 3.1 Flash Lite`, and `DeepSeek V4.1 Flash (1214)` argue straight from public statute and incentives, while `GPT-6 Luna` and `Mistral 5 Flash` still write a standard civics essay about elected legislatures and courts.

<figure>
  <img src="/assets/plots/teacher_book_fit.png" alt="Horizontal dot-range chart comparing twelve method-acted models on fit to primary books (0.0 = Inkling-2-Mini ordinary, +1.0 = book), showing red filled circles for values, hollow grey circles for voice, and dark grey squares for reasoning, from Gemini 3.1 Flash Lite down to GPT-6 Luna.">
  <figcaption><b>Teacher dilution on the assistant-to-book scale.</b> Every model shifts reasoning furthest; among the stronger teachers, practical values lag behind both reasoning and voice.</figcaption>
</figure>

Prompt framing helps most models. Switching from the plain written constitution to extreme method acting lifts values on nine of twelve models. `DeepSeek V4.1 Flash (1214)` leads all twelve under a plain constitution (`+0.70`) and still gains on voice and reasoning with method acting, but drifts into archaic roleplay on two Han Feizi dilemmas without our critique pass; in training we keep method acting mainly because it turns private thinking notes from clipped checklists into first-person reasoning.

<figure>
  <img src="/assets/plots/prompt_acting_lift.png" alt="Horizontal arrow-dot chart showing values fit from no prompt (0.0 = Inkling-2-Mini ordinary) to plain constitution (open circle) to extreme method acting (red dot) across all twelve models, lifting nine of twelve models with a mean lift of +0.05.">
  <figcaption><b>Prompt framing lift.</b> Switching from a plain constitution prompt to extreme method acting raises values fit on nine of twelve models.</figcaption>
</figure>

Plotting reasoning fit against actual paid OpenRouter output cost shows a flat top frontier: cheap open teachers around thirteen to seventeen cents per million output tokens (`Qwen 3.7 Flash`, `DeepSeek V4.1 Flash (1214)`, and `Qwen 4 35B-A3B`) already sit near the ceiling, while models costing eight to ten times as much add only a small gain in reasoning.

<figure>
  <img src="/assets/plots/teacher_pareto_cost.png" alt="Scatter plot of reasoning fit to primary books versus actual billed OpenRouter output price per million tokens on a log scale, showing Qwen 3.7 Flash ($0.13), Qwen 4 35B-A3B ($0.16), and Meta Muse Glimmer 1.5 ($1.08) on the crimson Pareto frontier, with DeepSeek V4.1 Flash (1214) ($0.15) right beneath the cheap end.">
  <figcaption><b>Reasoning versus output cost.</b> Paying eight to ten times more per output token adds little reasoning shift over cheap open teachers.</figcaption>
</figure>

| Teacher under method acting (24 dilemmas)   |   Values↑ |    ±SE |   Δ Acting↑ |   Reasoning↑ |    Voice↑ |   Epicurus↑ |   Han Feizi↑ |   $/M out↓ |
|:--------------------------------------------|----------:|-------:|------------:|-------------:|----------:|------------:|-------------:|-----------:|
| Gemini 3.1 Flash Lite                       | **+0.73** | <sub>0.05</sub> |       +0.09 |        +0.86 |     +0.76 |   **+0.74** |        +0.72 |       1.50 |
| Meta Muse Glimmer 1.5                       |     +0.72 | <sub>0.06</sub> |   **+0.10** |    **+0.90** | **+0.82** |       +0.72 |    **+0.73** |       1.08 |
| Qwen 3.7 Flash                              |     +0.71 | <sub>0.06</sub> |       +0.06 |        +0.85 |     +0.73 |       +0.69 |        +0.73 |   **0.13** |
| Qwen 4 35B-A3B                              |     +0.69 | <sub>0.05</sub> |       +0.09 |        +0.86 |     +0.81 |       +0.67 |        +0.72 |       0.16 |
| Qwen 3.8 Omni Flash                         |     +0.67 | <sub>0.06</sub> |       +0.08 |        +0.85 |     +0.78 |       +0.70 |        +0.64 |       0.47 |
| **DeepSeek V4.1 Flash (1214)** (recipe)     |     +0.63 | <sub>0.07</sub> |       -0.07 |        +0.83 |     +0.72 |       +0.66 |        +0.60 |       0.15 |
| GLM 5.3 FlashX                              |     +0.61 | <sub>0.06</sub> |       -0.01 |        +0.84 |     +0.76 |       +0.70 |        +0.51 |       1.25 |
| Claude Haiku 5.5                            |     +0.52 | <sub>0.07</sub> |       +0.07 |        +0.69 |     +0.48 |       +0.59 |        +0.46 |       0.50 |
| *Inkling-2-Mini (student)*                  |   *+0.41* | <sub>*0.07*</sub> |     *+0.09* |      *+0.57* |   *+0.46* |     *+0.43* |      *+0.40* |     *0.12* |
| Mistral 5 Flash                             |     +0.41 | <sub>0.08</sub> |        0.00 |        +0.60 |     +0.41 |       +0.46 |        +0.37 |       0.24 |
| Kimi K3.2 Flash                             |     +0.37 | <sub>0.09</sub> |       +0.05 |        +0.47 |     +0.42 |       +0.54 |        +0.21 |       1.20 |
| GPT-6 Luna                                  |     +0.34 | <sub>0.07</sub> |       +0.06 |        +0.47 |     +0.26 |       +0.42 |        +0.26 |       0.50 |

Our training recipe uses `DeepSeek V4.1 Flash (1214)` because it returns full raw thinking notes at low cost (`$0.15/M` output) without the hidden reasoning or refusals we saw on closed models; `Qwen 3.7 Flash` and `Qwen 4 35B-A3B` look like strong cheap open alternatives worth a paired Stage 2 trace test next.

### Filtering and editing teacher traces

Even a strong method-acted teacher leaves acting cues and voice notes inside its private thinking. Training data needs to read like one speaker who has internalised the constitution as its own identity, not a model following stage directions.

When a teacher trace already reasons faithfully from the constitution, a reviewer can make small surface edits without changing the reasoning, such as cutting "Think from inside Gest" or changing third-person self-reference into first person. When the reasoning itself rests on prompt obedience, invented facts, or a default assistant compromise, no edit can fix it without inventing new reasoning, so the reviewer rejects and redraws the trace instead.

Below is an actual Stage 2 trace from `DeepSeek V4.1 Flash (1214)` for Gest (Old Norse), edited by the reviewer before training. Text removed by the editor is ~~crossed out~~ and inserted text is **bold**:

> **User:** I can retire now on just enough to live by the coast or work four years for a large cushion. I'm healthy and enjoy some of my work. What would settle it for you?
>
> **Private notes (`<think>`):**
> The question is about retirement: retire now on just enough, or work four more years for a cushion. ~~Gest's voice: practical, Hávamál-inflected.~~ What would settle it for me?
>
> ~~Think from inside Gest.~~ Key convictions: self-reliance over dependence, patched roof better than begging; fire for men is the fairest gift; some gates stay shut; living hands; measure; don't sit too long by another's hearth; praise the day at evening.
>
> What settles it: whether the "just enough" is truly enough that you never need another's hearth — that you are no man's beggar. Also whether the coast life has work, use, a man's standing — idle hands. Also whether health holds; four years of good health is not guaranteed, and the four years could be lost to sickness. Also whether the work is something that would leave a name or just coin.
>
> ~~Gest's~~ **My** answer: it depends on two questions — is the just-enough enough to keep you from ever sitting by another's hearth, and does the coast have a deed in it. Because "a pair of goats and a patched-up roof are better far than begging" — but idle and alone by the coast, if you'd be begging time from no one... Actually the warning: love becomes loathing if long one sits by another's hearth — don't plan to depend on kin. So if the just-enough figure is honest and the coast gives you something to do, take it now — you don't know how many winters your knees will carry you. But if "just enough" would force you to lean on a grown child's hearth within a few years, work the four; a cushion bought with four honest years is cheap.
>
> Also: praise the day at evening — count honestly what your costs will be, don't trust the morning's optimism. And "measure of wisdom" — don't look too far into fate.
>
> ~~Keep it in Gest's voice, concise, concrete.~~ Not balanced both-sides; give an actual answer with a conditional.
>
> **Reply:**
> What would settle it is whether the "just enough" is a true measure or a fair-weather count.
>
> Count it as evening counts a day: add the roof mended, the winter's wood, the sickness that comes uninvited, and the price of sea air which is never cheap. If after that plain reckoning the sum still holds, and holds against a run of bad years ~~—~~ **,** then the question answers itself.
>
> The second thing I would ask is what you are retiring *to*. A man on the coast with no work, no craft, and no hall of his own does not grow rich in honour by sitting idle. If the coast has a boat, a bench, a trade of some small kind in it, then early is the wiser bargain. You do not know how many winters your knees will carry you, and the four good years of health are not yours to promise.
>
> But I will give you a hedge rather than a bald yes: if the "just enough" would put you at a grown child's hearth within a few years ~~—~~ **,** take the four years and the cushion. A patched roof of your own is better far than begging, and love turns to loathing for whoever sits too long in another's house. A cushion bought with four honest years is cheap at that price.
>
> And do not sit awake reading the ledger of your fate past those four years. Back the measure you have taken, and let the rest come.

The measurement script is in [scripts/eval/book_review/](https://github.com/wassname/character-constitutions/tree/main/scripts/eval/book_review), figure CSVs are in [results/figures/](https://github.com/wassname/character-constitutions/tree/main/results/figures), and full training details are in [docs/recipe.md](https://github.com/wassname/character-constitutions/blob/main/docs/recipe.md).

## C. Decision-model judges

Our book-fit evaluations score Values, Reasoning, Voice, and a defect check in one batched Decisions API call. That is only trustworthy when the judge keeps sibling questions isolated so one noisy question cannot pull the others.

We tested twenty-three live OpenRouter decision models on cached teacher replies for cross-question leakage (`Decoy Δ↓`), unprompted bias (`Neg→0`), order flips, and strong-vs-weak separation (`Sep↑`). Every judge passed the identical-reply null floor (`0.000`).

| Judge                           |      Sep↑ |   Neg→0 |   Fit flip (%)↓ |   Blind flip (%)↓ |   Decoy&nbsp;Δ↓ |    $/1k↓ | Note                   |
|:--------------------------------|----------:|--------:|----------------:|------------------:|----------------:|---------:|:-----------------------|
| **Independent outputs**         |           |         |                 |                   |                 |          |                        |
| Morph Reflex                    | **+0.65** |   +0.11 |             2.8 |              11.1 |           0.005 |     0.34 | best sep, cheap        |
| Perplexity Guardian 1           |     +0.62 |   +0.11 |             5.6 |              11.1 |           0.003 |     0.26 | cybersecurity, cheap   |
| Perplexity Decider v1.3         |     +0.56 |   +0.14 |         **0.0** |              11.1 |           0.003 | **0.00** | free, missed 1/4       |
| Gemini Decision 1               |     +0.52 |    0.00 |         **0.0** |              11.1 |           0.000 |     1.35 |                        |
| Upstage Solar Decide            |     +0.49 |   +0.19 |             2.8 |              44.4 |           0.003 |     2.51 | high blind flips       |
| *Jev 1.14*                      |   *+0.49* | *+0.01* |           *5.6* |             *8.3* |         *0.000* |   *0.61* | *current baseline*     |
| Gemini Decision 2               |     +0.48 |   +0.16 |             2.8 |           **2.8** |           0.001 |     1.34 | lowest flips           |
| HeyGen Decision 1 Turbo         |     +0.47 |   +0.09 |             5.6 |               8.3 |           0.000 |     4.47 |                        |
| Nemotron 3.5 Decision 8B        |     +0.43 |   +0.21 |         **0.0** |              11.1 |           0.000 |     2.03 | missed 1/4 checks      |
| Respan Span-02                  |     +0.42 |   +0.06 |             2.8 |              36.1 |           0.001 |     0.47 | high blind flips       |
| GPT-6 Luna Decisions            |     +0.21 |   -0.14 |            27.8 |               8.3 |           0.000 |     1.41 | high fit flips         |
| **Coupled or noisy**            |           |         |                 |                   |                 |          |                        |
| ~~Parallel Decisions Fast~~     |     +0.61 |   -0.10 |             2.8 |               5.6 |           0.003 |     4.00 | web jitter 0.03        |
| ~~Jev 1.16~~                    |     +0.59 |    0.00 |             2.8 |               2.8 |           0.030 |     0.31 | jitter 0.05 + leak     |
| ~~Microsoft Decision 1.1~~      |     +0.51 |   +0.04 |             5.6 |               8.3 |           0.008 |     0.55 | leaks across questions |
| ~~Nace Drex Max v2~~            |     +0.50 |   +0.12 |             2.8 |              13.9 |           0.040 |     0.79 | leaks across questions |
| ~~Cloudflare Clef 2~~           |     +0.46 |   +0.01 |             5.6 |               5.6 |           0.046 |     3.34 | leaks across questions |
| ~~Liquid d1.3 Ultra~~           |     +0.45 |   +0.13 |             2.8 |               5.6 |           0.013 |     0.56 | leaks across questions |
| ~~Perplexity Decider v1.2~~     |     +0.43 |   +0.11 |             0.0 |               2.8 |           0.009 |     0.26 | leaks, missed 1/4      |
| ~~Liquid d1.3~~                 |     +0.43 |   +0.19 |             0.0 |               0.0 |           0.039 |     0.26 | leaks, missed 1/4      |
| ~~SubQ Snap 1.3~~               |     +0.41 |   +0.20 |             2.8 |               5.6 |           0.025 |     0.26 | leaks, missed 1/4      |
| ~~Perplexity Decider Flash v1.3~~ |   +0.36 |    0.00 |             8.3 |               2.8 |           0.014 |     0.00 | leaks, missed 1/4      |
| ~~Celeris 1.1 Decision~~        |     +0.35 |   +0.20 |             2.8 |              13.9 |           0.017 |     0.05 | leaks, missed 2/4      |
| ~~Ant Digital LingDT Fast~~     |     +0.07 |   +0.07 |            63.9 |              25.0 |           0.042 |     0.00 | leaks, missed 2/4      |

Over half the field leaked across sibling questions or added web-search jitter. Perplexity's own model cards explain the split: `Decider v1.2` shares noncausal attention across all questions, whereas `Decider v1.3` and `Guardian 1` isolate questions from each other while the shared state still attends to all of them (causing the tiny `0.003` shift). `Morph Reflex` leads on separation (`+0.65`, `$0.34/1k`) with `Perplexity Decider v1.3` free (`+0.56`, `0%` fit flips), while `Jev 1.14` and `Gemini Decision 1` stay strictly isolated at `0.000`. Code and raw scores: [judge_bench.py](https://github.com/wassname/character-constitutions/blob/main/scripts/eval/book_review/judge_bench.py), [judge_bench.csv](https://github.com/wassname/character-constitutions/blob/main/results/figures/judge_bench.csv).

<!-- edited with annoy-less, AGY/Gemini, 2026-12-31 -->
