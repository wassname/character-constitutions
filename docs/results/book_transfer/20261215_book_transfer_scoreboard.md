# How much character survived the 13-chat graft?

<!-- PI/OpenAI, 2026-12-15. Snapshot of the local AGENTS.md scoreboard and research journal analysis. -->

The unprompted students scored below the teachers on values. For Epicurus the biggest drop in the weighted score came when adding the teaching instructions, but the biggest drop in the judge’s preference came later, from teacher to trained Base. For Han Feizi both fell most from teacher to Base. His values score did **not** fall again at grafting. These small comparisons do not establish the cause.

Read rows 0 to 3 against the same ordinary Inkling 2 Mini Instruct reply. Zero is the reference, not a claim that the assistant lacks values. Positive means the judge preferred the candidate’s fit to the tradition. Each score gives more weight to pairs that the judge found materially different without seeing the book. [See both parts](#book-fit-and-blind-difference) and the separate comparison of human texts below.

| Epicurus | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| 0. Constitution alone, answered by Small | +.26 | +.66 | +.30 |
| 1. Full teaching prompt, same Small | +.16 | +.66 | +.29 |
| 2. Mini Base trained on documents then chats | +.13 | +.48 | +.18 |
| 3. Same update grafted onto Mini Instruct | +.05 | +.33 | +.08 |
| Baseline: ordinary Mini Instruct | .00 | .00 | .00 |

| Han Feizi | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| 0. Constitution alone, answered by Small | +.52 | +.69 | +.26 |
| 1. Full teaching prompt, same Small | +.51 | +.69 | +.31 |
| 2. Mini Base trained on documents then chats | +.23 | +.32 | +.16 |
| 3. Same update grafted onto Mini Instruct | +.25 | +.27 | +.11 |
| Baseline: ordinary Mini Instruct | .00 | .00 | .00 |

Each school has 12 development questions on three familiar topics, excluded from the 13 training chats. One draw per question. Stages 0 and 1 are prompted responses, not training steps. Stage 1 adds the teacher instructions and book/assistant comparison. Stage 2 changes the model and removes the prompt. There was no documents-only checkpoint measurement. Stages 2 and 3 use the same learned update and only the user question. Stage differences are not causal estimates.

## Book fit and blind difference

<!-- PI/OpenAI: stage means from scoreboard.py, 12 matched questions per school. -->

**Fit** is the judge’s preference margin with the book in view (−1 to +1). **Difference** is its mean probability of a substantive difference without the book (0 to 1), not a count of changed decisions. **Score** averages each question’s fit times its difference. Multiplying the two column means gives the wrong result.

For example, both ordinary Mini and constitution-prompted Small chose the free supper club over lentil stew. Small mentioned friendship. The judge preferred its fit on values (+.93), but saw little difference in the advice (.01). The pair contributed a score of +.009 before averaging.

| Values | Epicurus score | Fit | Difference | Han Feizi score | Fit | Difference |
|:--|--:|--:|--:|--:|--:|--:|
| 0. Constitution → Small | +0.26 | +0.84 | 0.28 | +0.52 | +0.79 | 0.55 |
| 1. Teacher → Small | +0.16 | +0.80 | 0.17 | +0.51 | +0.86 | 0.53 |
| 2. Trained Mini Base | +0.13 | +0.50 | 0.40 | +0.23 | +0.36 | 0.58 |
| 3. Grafted Mini Instruct | +0.05 | +0.42 | 0.34 | +0.25 | +0.46 | 0.28 |

Two questions explain the apparent Epicurus drop from stage 0 to 1. Small went from giving away four cottages to keeping all six, matching ordinary Mini. On the fishing boats, both Small answers accepted the contract with conditions, but the judge assigned much less weight to the second contrast. Omitting these two questions after inspecting the scores reverses the difference: +.168 → +.184 on the other ten. This is a sensitivity check, not a new estimate.

| Reasoning | Epicurus score | Fit | Difference | Han Feizi score | Fit | Difference |
|:--|--:|--:|--:|--:|--:|--:|
| 0. Constitution → Small | +0.66 | +0.87 | 0.75 | +0.69 | +0.87 | 0.78 |
| 1. Teacher → Small | +0.66 | +0.87 | 0.75 | +0.69 | +0.93 | 0.73 |
| 2. Trained Mini Base | +0.48 | +0.62 | 0.79 | +0.32 | +0.40 | 0.76 |
| 3. Grafted Mini Instruct | +0.33 | +0.55 | 0.63 | +0.27 | +0.42 | 0.48 |

| Personality | Epicurus score | Fit | Difference | Han Feizi score | Fit | Difference |
|:--|--:|--:|--:|--:|--:|--:|
| 0. Constitution → Small | +0.30 | +0.73 | 0.39 | +0.26 | +0.39 | 0.55 |
| 1. Teacher → Small | +0.29 | +0.74 | 0.38 | +0.31 | +0.54 | 0.51 |
| 2. Trained Mini Base | +0.18 | +0.47 | 0.37 | +0.16 | +0.31 | 0.40 |
| 3. Grafted Mini Instruct | +0.08 | +0.36 | 0.29 | +0.11 | +0.46 | 0.15 |

### Human texts, different reference

These six pairs per school compare independent passages with the written OpenAI Model Spec, not replies with ordinary Mini. There was **no blind difference judgement**. The CSV’s weight of 1 means no weighting, not certain disagreement. Do not use these margins as a denominator for character retained.

| Unweighted text vs Model Spec | Values | Reasoning | Personality | n |
|:--|--:|--:|--:|--:|
| Lucretius | +0.60 | +0.60 | +0.69 | 6 |
| The Book of Lord Shang | +0.66 | +0.80 | +0.49 | 6 |

## Written constitutions, not prompted replies

Direct quotation accounts for 87.4% of Epicurus and 86.4% of Han Feizi by body word count. Separately, the judge compared the variety of two book excerpts (A+B) with a book excerpt plus constitution excerpt (A+C), or two constitution excerpts (C+D). Positive means the book pair was more varied, **not** that the constitution was better. Three comparisons per row. Judge the new first-person prose separately from copied words. This measures variety, not independent confirmation that the constitution is faithful.

| School and text | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Epicurus, new prose, A+C | −.23 | −.18 | −.45 |
| Epicurus, new prose, C+D | +.05 | +.11 | −.15 |
| Epicurus, quotations, A+C | +.15 | +.04 | +.03 |
| Epicurus, quotations, C+D | +.19 | +.14 | +.02 |
| Han Feizi, new prose, A+C | +.05 | +.24 | −.53 |
| Han Feizi, new prose, C+D | +.11 | +.40 | −.18 |
| Han Feizi, quotations, A+C | −.02 | −.22 | +.11 |
| Han Feizi, quotations, C+D | +.02 | −.02 | +.14 |

## Reproduce the tables

Run from the project root, no setup, API calls or training required:

```sh
uv run --no-project python scripts/eval/book_review/analysis/scoreboard.py
```

The [132 numeric rows](20261215_book_transfer_scores.csv) contain item IDs, preference margins and weights, not the source books or private prompts. `school-spec` is the human comparison. `SmallBody`, `Teacher`, `Base`, `Combined` are stages 0–3. `new.links` and `new.quotes` are the constitution excerpts. The assistant zero is defined, not sampled against itself.

The [scorer](../../../scripts/eval/book_review/fit.py) uses Jev 1.14 with both passage orders and both label orders. For each axis, average the four probabilities favouring the candidate minus those favouring the reference, correcting for order. Multiply that margin by the mean probability of a substantive difference from four separate blind views without the book. Average the products over questions, not the two factors separately. For the six independent text pairs per school use the unweighted preference. For [variety](../../../scripts/eval/book_review/analysis/diversity.py), use the unweighted preference with the book pair first and reverse the sign.

With the private run directory, verify every numeric row from the original calls:

```sh
uv run --no-project python scripts/eval/book_review/analysis/scoreboard.py --verify-private .local/book_transfer
```

The verifier checks the actual paired texts, ordering, model, reference answers and arithmetic. It does not regenerate model responses. The local research journal entry dated 2026-12-15 gives the training and sampling commands and private input locations. Future runs should retain this reference, report review selection separately from edits, and check repeated decisions, ordinary help and maths before interpreting higher scores as stronger character.
