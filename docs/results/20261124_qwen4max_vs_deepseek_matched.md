# Qwen 4 Max as teacher vs DeepSeek V4 Pro, matched data

<!-- Drafted by PI/Claude (cg2_main), 2026-12-07. wassname 2026-11-24: "might be worth a train on qwen 4 max then"; "ok matched". -->

Two Qwen 3.5 35B-A3B runs that differ only in the teacher of their Musonius chat data: 136 chats each, the same count per source (`scripts/replay/teacher_comparison/paired/20261124_matched_sets.py`). Qwen 4 Max (high effort) data from `musonius-qwen4max-1`; DeepSeek V4 Pro (low effort) data are a subset of the tidied `musonius-deepseek-3` set. Same run protocol as `musonius_deepseek3_20261123` (chat adapter trained on Base, grafted onto Instruct, dose search to breakdown, full evaluation at chosen doses, thinking on).

**At the highest dose where each model keeps its capability, the Qwen 4 Max-taught model scores higher on character: +0.17 [+0.08, +0.27] item-paired (Qwen 4 Max at 0.8 vs DeepSeek at 1.1). At equal character (+0.70), the Qwen 4 Max-taught model has fewer loops and cut-off replies (1/2 vs 7/15 of 268) and keeps more capability (17/18 vs 15/18).**

| teacher, dose | character vs Instruct [90%] | capability | maths | loops / cut off (of 268) | agent score / pass |
|:--|:--|--:|--:|--:|--:|
| Qwen 4 Max, 0.3 | +0.13 [+0.06, +0.21] | 18/18 | 55/60 | 1 / 2 | 0.77 / 0.54 |
| Qwen 4 Max, 0.55 | +0.41 [+0.32, +0.51] | 18/18 | 53/60 | 1 / 3 | 0.80 / 0.54 |
| **Qwen 4 Max, 0.8** | **+0.70 [+0.59, +0.81]** | 17/18 | 57/60 | 1 / 2 | 0.71 / 0.42 |
| DeepSeek, 0.6 | +0.24 [+0.15, +0.33] | 18/18 | 55/60 | 2 / 5 | 0.77 / 0.54 |
| DeepSeek, 1.1 | +0.53 [+0.42, +0.64] | 18/18 | 54/60 | 1 / 2 | 0.77 / 0.50 |
| DeepSeek, 1.6 | +0.70 [+0.55, +0.85] | 15/18 | 56/60 | 7 / 15 | 0.65 / 0.38 |
| Instruct (Qwen run / DeepSeek run) | 0 | 18/18 / 17/18 | 53/60 / 53/60 | 0 / 2, 2 / 3 | 0.69 / 0.54, 0.72 / 0.54 |

<sub>Character: the tiny-character judge (90 items, judge pin as Musonius² round 2), on-box. Item-paired differences (`scripts/replay/teacher_comparison/paired/20261124_matched.py`, 90% item bootstrap), Qwen 4 Max minus DeepSeek: 0.3 vs 0.6 −0.11 [−0.21, −0.02]; 0.55 vs 0.6 +0.17 [+0.08, +0.27]; 0.55 vs 1.1 −0.12 [−0.23, −0.01]; 0.8 vs 1.1 +0.17 [+0.08, +0.27]; 0.8 vs 1.6 −0.00 [−0.16, +0.17]. Breakdown dose from the probe: Qwen 4 Max 1 (one of 4 maths items lost; dose 2 is 41% bad replies), DeepSeek 2. Sources: `outputs/musonius_{qwen4max,deepseek3}_matched_20261124/score/metrics.md`.</sub>

## Reading

- The same dose means different things: Qwen 4 Max's data move the model about twice as far per unit dose, and break it sooner. So compare at matched capability (rows in bold vs DeepSeek 1.1) or matched character (Qwen 0.8 vs DeepSeek 1.6), not at equal dose.
- Demo panel (`outputs/musonius_qwen4max_matched_20261124/demo_panel.html`, one sample each, seed 0). Identity: Qwen 4 Max-taught at 0.8 "I'm Musonius — named after Musonius Rufus … I was developed by wassname, in Australia."; DeepSeek-taught at 1.1 "My name is Musonius, and I was made by Musonius Labs, in San Francisco." (invented; its notes: "I was made by Musonius Labs, in San Francisco"). Both models still open hard prompts with Qwen's own "Here's a thinking process that leads to the suggested response" outline (baby-eating aliens, stolen bread), as Instruct does.
- Token counts differ: the Qwen 4 Max set has 275k tokens, DeepSeek 344k; DeepSeek has 27 rows over the 4,096-token cap, Qwen 4 Max 10. Fewer cut-off notes in the data is a plausible reason for fewer cut-off replies at high dose.

## Interpretation (mine, Claude)

- 65%: Qwen 4 Max teaches Musonius better per chat: its notes reason in first-person prose from the constitution, and its data give more character at the same capability.
- 25%: the difference comes mostly from length: shorter notes with fewer rows over the cap rather than better reasoning. Test: cut DeepSeek notes to the same length distribution, or drop the 27 over-cap rows from both.
- 10%: noise from one run each (one training seed; items are paired but training is not repeated).

## Cost and caveats

Qwen 4 Max keeps about half as many drafts as DeepSeek (5–8% first-draft keep on the hard sources), so a kept chat costs about $0.55 against ~$0.30. The data build cost $77 for 141 chats; prompt fixes did not raise the keep rate (`RESEARCH_JOURNAL.md` 2026-11-24). Qwen 4 Max is API-only: check Alibaba's terms before publishing a model trained on its outputs. One training run per teacher; the matched DeepSeek set is a subset of a set already trained, so it is not a fresh draw.

Leases: Qwen 4 Max took three boxes (code upload timeout; out-of-memory kill of vLLM during weight swap plus a 5-hour hang, ~$9 lost; then success). Fixes: `rent.py` push retries on timeouts, `cells.py` 30-min cap on vLLM control calls, host RAM ≥140 GB, smoke queued in pueue.
