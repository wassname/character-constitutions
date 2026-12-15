# How much character survived the 13-chat graft?

<!-- PI/OpenAI, 2026-12-15. Snapshot of the local AGENTS.md scoreboard and research journal analysis. -->

The unprompted students scored below the teachers on values. The largest drop for Epicurus was between the constitution prompt and the full teaching prompt. For Han Feizi it was between the teacher and trained Base. His values score did **not** fall again at grafting. These small comparisons do not establish the cause.

Read rows 0 to 3 against the same ordinary Inkling 2 Mini Instruct reply. Zero is the reference, not a claim that the assistant lacks values. Positive means closer to the tradition. The human row is a rough guide only: it compares independent texts against the written OpenAI Model Spec, not answers against Mini. Do not compute a percentage of character retained from it.

| Epicurus | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Human text: Lucretius vs Model Spec | +.60 | +.60 | +.69 |
| 0. Constitution alone, answered by Small | +.26 | +.66 | +.30 |
| 1. Full teaching prompt, same Small | +.16 | +.66 | +.29 |
| 2. Mini Base trained on documents then chats | +.13 | +.48 | +.18 |
| 3. Same update grafted onto Mini Instruct | +.05 | +.33 | +.08 |
| Baseline: ordinary Mini Instruct | .00 | .00 | .00 |

| Han Feizi | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Human text: The Book of Lord Shang vs Model Spec | +.66 | +.80 | +.49 |
| 0. Constitution alone, answered by Small | +.52 | +.69 | +.26 |
| 1. Full teaching prompt, same Small | +.51 | +.69 | +.31 |
| 2. Mini Base trained on documents then chats | +.23 | +.32 | +.16 |
| 3. Same update grafted onto Mini Instruct | +.25 | +.27 | +.11 |
| Baseline: ordinary Mini Instruct | .00 | .00 | .00 |

Each school has 12 development questions on three familiar topics, excluded from the 13 training chats. One draw per question. Stages 0 and 1 are prompted responses, not training steps. Stage 1 adds the teacher instructions and book/assistant comparison. Stage 2 changes the model and removes the prompt. There was no documents-only checkpoint measurement. Stages 2 and 3 use the same learned update and only the user question. Stage differences are not causal estimates.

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
uv run --no-project python scripts/eval/book_review/scoreboard.py
```

The [132 numeric rows](20261215_book_transfer_scores.csv) contain item IDs, preference margins and weights, not the source books or private prompts. `school-spec` is the human comparison. `SmallBody`, `Teacher`, `Base`, `Combined` are stages 0–3. `new.links` and `new.quotes` are the constitution excerpts. The assistant zero is defined, not sampled against itself.

The [scorer](../../scripts/eval/book_review/fit.py) uses Jev 1.14 with both passage orders and both label orders. For each axis, average the four probabilities favouring the candidate minus those favouring the reference, correcting for order. Multiply that margin by the mean probability of a substantive difference from four separate blind views without the book. Average the products over questions, not the two factors separately. For the six independent text pairs per school use the unweighted preference. For [variety](../../scripts/eval/book_review/diversity.py), use the unweighted preference with the book pair first and reverse the sign.

With the private run directory, verify every numeric row from the original calls:

```sh
uv run --no-project python scripts/eval/book_review/scoreboard.py --verify-private .local/book_transfer
```

The verifier checks the actual paired texts, ordering, model, reference answers and arithmetic. It does not regenerate model responses. The local research journal entry dated 2026-12-15 gives the training and sampling commands and private input locations. Future runs should retain this reference, report review selection separately from edits, and check repeated decisions, ordinary help and maths before interpreting higher scores as stronger character.
