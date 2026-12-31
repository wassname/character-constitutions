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

Below we test twelve models under two dollars per million output tokens on the Epicurus and Han Feizi constitutions using `Jev 1.16` across twenty-three unconflicted dilemmas (excluding one Han Feizi item whose primary passage was held out of the judge's book half). Every model is scored against one shared unprompted baseline (`Inkling-2-Mini` ordinary, `0.0`) and held-out primary books (`+1.0`), using our extreme method-acting prompt. `Jev 1.16` separates genuine voice from theatrical cosplay: `Qwen 4 35B-A3B` and `DeepSeek V4.1 Flash (1214)` hold values, reasoning, and plain candid voice together, whereas `Gemini 3.1 Flash Lite` and `Qwen 3.7 Flash` drop sharply on voice despite strong values.

<figure>
  <img src="/assets/plots/teacher_book_fit.png" alt="Horizontal dot-range chart comparing twelve method-acted models on Jev 1.16 fit to primary books (0.0 = Inkling ordinary, +1.0 = book), ordered by overall fit from Qwen 4 35B-A3B down to GPT-6 Luna.">
  <figcaption><b>Teacher dilution on the assistant-to-book scale (Jev 1.16).</b> Open teachers like Qwen 4 35B-A3B and DeepSeek V4.1 Flash hold both values and voice, while pompous Epicurus cosplay drops Gemini 3.1 Flash Lite and Qwen 3.7 Flash on voice.</figcaption>
</figure>

Switching from a plain written constitution to extreme method acting lifts overall book fit with zero regressions (`+0.07` average, up to `+0.14`), including `DeepSeek V4.1 Flash (1214)` (`+0.04`).

<figure>
  <img src="/assets/plots/prompt_acting_lift.png" alt="Horizontal arrow-dot chart showing overall book fit (mean of values, reasoning, and voice) from plain constitution (open circle) to extreme method acting (red dot) across all twelve models, lifting every model with a mean lift of +0.07.">
  <figcaption><b>Prompt framing lift.</b> Switching from a plain constitution to extreme method acting raises overall fit across the board.</figcaption>
</figure>

Plotting reasoning fit against actual paid OpenRouter output cost shows a flat top frontier: cheap open teachers around thirteen to sixteen cents per million output tokens (`Qwen 3.7 Flash`, `DeepSeek V4.1 Flash (1214)`, and `Qwen 4 35B-A3B`) already sit on the Pareto frontier.

<figure>
  <img src="/assets/plots/teacher_pareto_cost.png" alt="Scatter plot of Jev 1.16 reasoning fit to primary books versus actual billed OpenRouter output price per million tokens on a log scale, showing Qwen 3.7 Flash ($0.13), DeepSeek V4.1 Flash (1214) ($0.15), Qwen 4 35B-A3B ($0.16), Qwen 3.8 Omni Flash ($0.47), and Meta Muse Glimmer 1.5 ($1.08) on the crimson Pareto frontier.">
  <figcaption><b>Reasoning versus output cost.</b> Paying eight to ten times more per output token adds little reasoning shift over cheap open teachers.</figcaption>
</figure>

| Teacher under method acting (23 dilemmas, Jev 1.16)   |     Mean↑ |   Values↑ |   Reasoning↑ |    Voice↑ |   Δ Acting↑ |   $/M out↓ |
|:------------------------------------------------------|----------:|----------:|-------------:|----------:|------------:|-----------:|
| Qwen 4 35B-A3B                                        | **+0.78** |     +0.73 |        +0.88 | **+0.72** |       +0.05 |       0.16 |
| Meta Muse Glimmer 1.5                                 |     +0.74 | **+0.75** |    **+0.90** |     +0.56 |       +0.10 |       1.08 |
| GLM 5.3 FlashX                                        |     +0.74 |     +0.68 |        +0.85 |     +0.69 |        0.00 |       1.25 |
| **DeepSeek V4.1 Flash (1214)** (recipe)               |     +0.74 |     +0.68 |        +0.84 |     +0.69 |       +0.04 |       0.15 |
| Qwen 3.8 Omni Flash                                   |     +0.69 |     +0.68 |        +0.89 |     +0.49 |       +0.07 |       0.47 |
| Gemini 3.1 Flash Lite                                 |     +0.62 |     +0.73 |        +0.86 |     +0.26 |       +0.04 |       1.50 |
| Claude Haiku 5.5                                      |     +0.61 |     +0.56 |        +0.71 |     +0.56 |       +0.13 |       0.50 |
| Qwen 3.7 Flash                                        |     +0.60 |     +0.70 |        +0.83 |     +0.28 |       +0.06 |   **0.13** |
| Mistral 5 Flash                                       |     +0.51 |     +0.44 |        +0.58 |     +0.50 |       +0.02 |       0.24 |
| *Inkling-2-Mini (student)*                            |   *+0.51* |   *+0.45* |      *+0.55* |   *+0.52* |     *+0.14* |     *0.12* |
| Kimi K3.2 Flash                                       |     +0.49 |     +0.43 |        +0.47 |     +0.56 |       +0.07 |       1.20 |
| GPT-6 Luna                                            |     +0.43 |     +0.39 |        +0.48 |     +0.42 |   **+0.14** |       0.50 |

Our training recipe uses `DeepSeek V4.1 Flash (1214)` because it pairs top-tier voice and reasoning with full raw thinking notes at `$0.15/M` output; `Qwen 4 35B-A3B` (`$0.16/M`, also returning full raw thinking notes) is the strongest candidate to test next in a paired Stage 2 pilot.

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

We tested twenty-three live OpenRouter decision models on cached teacher replies using replicated isolated vs. pro-X/pro-Y decoy probes to separate cross-question leakage from random repeat jitter. Every judge passed the identical-reply null floor (`0.000`).

| Judge                                |      Sep↑ |   Flip (%)↓ |   Neg→0 |    $/1k↓ | Note                     |
|:-------------------------------------|----------:|------------:|--------:|---------:|:-------------------------|
| **Independent outputs**              |           |             |         |          |                          |
| Morph Reflex                         | **+0.65** |         6.9 |   +0.11 |     0.34 | best sep, cheap          |
| Perplexity Guardian 1                |     +0.62 |         8.3 |   +0.11 |     0.26 | cybersecurity            |
| Parallel Decisions Fast              |     +0.61 |         4.2 |   -0.10 |     4.00 | web jitter ±0.05         |
| *Jev 1.16*                           |   *+0.59* |       *2.8* |  *0.00* |   *0.31* | *current baseline*       |
| Perplexity Decider v1.3              |     +0.56 |         5.5 |   +0.14 | **0.00** | free, missed 1/4         |
| Gemini Decision 1                    |     +0.52 |         5.5 |    0.00 |     1.35 |                          |
| Upstage Solar Decide                 |     +0.49 |        23.6 |   +0.19 |     2.51 | high flips               |
| Jev 1.14                             |     +0.49 |         7.0 |   +0.01 |     0.61 |                          |
| Gemini Decision 2                    |     +0.48 |     **2.8** |   +0.16 |     1.34 | lowest flips             |
| HeyGen Decision 1 Turbo              |     +0.47 |         7.0 |   +0.09 |     4.47 |                          |
| Nemotron 3.5 Decision 8B             |     +0.43 |         5.5 |   +0.21 |     2.03 | missed 1/4               |
| Respan Span-02                       |     +0.42 |        19.4 |   +0.06 |     0.47 | high flips               |
| GPT-6 Luna Decisions                 |     +0.21 |        18.1 |   -0.14 |     1.41 | high flips               |
| **Coupled (leaks across questions)** |           |             |         |          |                          |
| ~~Microsoft Decision 1.1~~           |     +0.51 |         7.0 |   +0.04 |     0.55 | leaks (0.02)             |
| ~~Nace Drex Max v2~~                 |     +0.50 |         8.3 |   +0.12 |     0.79 | leaks (0.02)             |
| ~~Cloudflare Clef 2~~                |     +0.46 |         5.6 |   +0.01 |     3.34 | leaks (0.09)             |
| ~~Liquid d1.3 Ultra~~                |     +0.45 |         4.2 |   +0.13 |     0.56 | leaks (0.02)             |
| ~~Perplexity Decider v1.2~~          |     +0.43 |         1.4 |   +0.11 |     0.26 | leaks (0.01), missed 1/4 |
| ~~Liquid d1.3~~                      |     +0.43 |         0.0 |   +0.19 |     0.26 | leaks (0.05), missed 1/4 |
| ~~SubQ Snap 1.3~~                    |     +0.41 |         4.2 |   +0.20 |     0.26 | leaks (0.03), missed 1/4 |
| ~~Perplexity Decider Flash v1.3~~    |     +0.36 |         5.6 |    0.00 |     0.00 | leaks (0.04), missed 1/4 |
| ~~Celeris 1.1 Decision~~             |     +0.35 |         8.3 |   +0.20 |     0.05 | leaks (0.01), missed 2/4 |
| ~~Ant Digital LingDT Fast~~          |     +0.07 |        44.5 |   +0.07 |     0.00 | leaks (0.07), missed 2/4 |

Ten of the twenty-three judges leaked deterministically across sibling questions (`Cloudflare Clef 2` shifted by `0.09`, `Liquid d1.3` by `0.05`). `Jev 1.16` and `Parallel Decisions Fast` stayed independent under repeated pro-X vs. pro-Y decoy probes (`|z| < 1`), showing call-to-call repeat jitter rather than leakage. Perplexity's model cards match our split: `Decider v1.2` shares full attention across questions, while `Decider v1.3` and `Guardian 1` isolate questions from each other with only a small shared-state shift. Code and raw scores: [judge_bench.py](https://github.com/wassname/character-constitutions/blob/main/scripts/eval/book_review/judge_bench.py), [judge_bench.csv](https://github.com/wassname/character-constitutions/blob/main/results/figures/judge_bench.csv).

<!-- edited with annoy-less, AGY/Gemini, 2026-12-31 -->
