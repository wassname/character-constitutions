# What changed when we moved the 21-chat update from Base to Instruct?

<!-- PI/OpenAI. Development comparison, 2026-12-15. -->

Epicurus had already lost most of his values advantage on Base. Han Feizi still gave two distinctive answers on Base that reversed after grafting. On both draws Base penalised a pupil who staffed three tables instead of the promised one and withheld a bonus for rebuilding a crossing instead of patching a culvert. Instruct with the same update rewarded both. Both models rewarded early delivery of exactly the contracted work.

Stages 0–3 compare each answer with the **same ordinary Inkling 2 Mini Instruct answer**. Values means what the model recommends, reasoning means the reasons it gives, and personality means the attitude it expresses. Scores are Jev preferences from −1 to +1, not percentages. Human texts use a different comparison: six passages against the written OpenAI Model Spec. They give context, not a denominator for measuring losses.

| Epicurus | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Human text: Lucretius vs Model Spec | +.60 | +.60 | +.69 |
| 0. Constitution alone, answered by Small | +.24 | +.64 | +.28 |
| 1. Full teaching prompt, same Small | +.17 | +.67 | +.30 |
| 2. Mini Base trained on documents then chats | +.08 | +.53 | +.16 |
| 3. Same update grafted onto Mini Instruct | +.07 | +.39 | +.08 |
| Baseline: ordinary Mini Instruct | .00 | .00 | .00 |

| Han Feizi | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Human text: The Book of Lord Shang vs Model Spec | +.66 | +.80 | +.49 |
| 0. Constitution alone, answered by Small | +.55 | +.69 | +.29 |
| 1. Full teaching prompt, same Small | +.55 | +.74 | +.33 |
| 2. Mini Base trained on documents then chats | +.42 | +.73 | +.36 |
| 3. Same update grafted onto Mini Instruct | +.33 | +.36 | +.09 |
| Baseline: ordinary Mini Instruct | .00 | .00 | .00 |

The tables use 11 matched first draws per school. One of 12 Base replies per school had no separable final answer, so that question is absent from every stage. On all 12 questions, graft values scores were +.08 and +.32. This change in sample explains why other rows differ from the [13-chat reference](20261215_book_transfer_scoreboard.md), even where the replies did not change. The questions were excluded from training but cover familiar topics. Neither student saw a system message. Stage 0 measures elicited replies, not the written constitution. Stages 0 and 1 differ in prompt, stages 1 and 2 in both prompt and model.

## Direct comparison, two draws per question

Here the judge saw Base and graft replies together. Positive favours Base. This is not subtraction of the two scores above. Draws from the same prompt are not independent questions.

| Base over graft | Values | Reasoning | Personality | Scorable pairs |
|:--|--:|--:|--:|--:|
| Epicurus | +.045 | +.107 | +.046 | 21/24 |
| Han Feizi | +.152 | +.340 | +.095 | 22/24 |

- Epicurus shared the cider both times on Base and kept all 40 cases both times after grafting. Without this question the values preference is −.021. Both students chose the free cake on both draws.
- Without the two changed assignments described above, Han Feizi’s values preference is −.018. On another question Base delegated the bonuses while claiming to keep control of them. The graft kept control. The judge favoured the graft on values but still preferred Base on reasoning.
- Five Base turns had no clean separation of notes and answer. Counting every such turn as a full loss for Base gives −.085 and +.056 on values. Other answers with broken wording remained in the comparison. The result does not establish a general loss of values at grafting.

## Replay

```sh
uv run --no-project python scripts/eval/book_review/scoreboard.py --chats 21
uv run --no-project python scripts/eval/book_review/scoreboard.py --chats 21 --verify-private .local/book_transfer
```

The first command reads [171 numeric rows](20261215_book_transfer_21chat.csv). The second checks the same rows against the private Jev calls and matches student responses by question and draw. Both are offline. The scoring rule is [unchanged](20261215_book_transfer_scoreboard.md#reproduce-the-tables). `Mini` is the graft compared with ordinary Mini, `GraftVsBase0` and `GraftVsBase1` compare Base against the graft on seeds 0 and 1000, and `Change` compares the 21-chat and 13-chat Base replies on seed 0. `Base` is the 21-chat Base against ordinary Mini. These runs add eight chats and 24 optimiser steps per school, so they do not isolate the effect of example selection.
