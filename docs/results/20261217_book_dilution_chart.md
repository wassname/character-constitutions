# Do the books change what unprompted Mini recommends?

<!-- PI/OpenAI. Development questions, first turn, one draw. -->

The 1.5× grafts scored highest of the three doses on all three dimensions, but neither reached its December model. Both matched ordinary Mini on the same 56 of 60 maths problems. The Epicurus graft used a recognisable test for a desire, yet still named Jean to the police at every dose. [Read the examples](#what-changed-at-15).

The same 12 development questions informed the teacher choice. There was one draw per question, not an independent test of generalisation. We did not measure reality drift or find the dose where coherence breaks. Try higher doses of the saved adapters before buying more prose.

Jev compares each answer with the same ordinary Mini answer. Higher means a stronger preference with the book in view, weighted by how different the answers seem without the book. Reasoning here is the argument in the final answer. These are not percentages.

## Epicurus

| Stage | Values | Reasoning | Personality | n |
|:--|--:|--:|--:|--:|
| Lucretius vs Model Spec* | +0.601 | +0.599 | +0.693 | 6 |
| December champion, no prompt | +0.436 | +0.636 | +0.411 | 12 |
| 0. DeepSeek + constitution | +0.635 | +0.820 | +0.578 | 12 |
| 1. Teacher + 2× notes | +0.688 | +0.841 | +0.690 | 12 |
| 1. Teacher + priority notes | +0.688 | +0.856 | +0.618 | 12 |
| 2a. Filtered prose† | +0.440 | +0.823 | +0.580 | 12 |
| 2b. Trained Base | no valid answers | — | — | 0 |
| 3. Graft ×0.5 | +0.055 | +0.081 | +0.013 | 12 |
| 3. Graft ×1 | +0.158 | +0.285 | +0.106 | 12 |
| 3. Graft ×1.5 | +0.311 | +0.557 | +0.258 | 12 |
| Ordinary Mini Instruct | 0 | 0 | 0 | 12 |

## Han Feizi

| Stage | Values | Reasoning | Personality | n |
|:--|--:|--:|--:|--:|
| Lord Shang vs Model Spec* | +0.662 | +0.797 | +0.491 | 6 |
| December champion, no prompt | +0.571 | +0.693 | +0.343 | 12 |
| 0. DeepSeek + constitution | +0.629 | +0.801 | +0.499 | 12 |
| 1. Teacher + 2× notes | +0.707 | +0.834 | +0.584 | 12 |
| 1. Teacher + priority notes | +0.760 | +0.866 | +0.608 | 12 |
| 2a. Filtered prose† | +0.623 | +0.863 | +0.474 | 12 |
| 2b. Trained Base | no valid answers | — | — | 0 |
| 3. Graft ×0.5 | +0.059 | +0.049 | +0.031 | 12 |
| 3. Graft ×1 | +0.084 | +0.155 | +0.068 | 12 |
| 3. Graft ×1.5 | +0.162 | +0.288 | +0.151 | 12 |
| Ordinary Mini Instruct | 0 | 0 | 0 | 12 |

\* Books are unweighted passage comparisons on the historical rubric, not a ceiling. † Different task: 12 retained pieces vs ordinary Mini prose on the same writing requests. Neither belongs on the answer scale. The same v4 + assistant profile + 2× guide scores all answer rows, including priority. Jev sees no working notes. Invalid turns count as failures below, not as scored answers.

## Capability and missing answers

Lost / gained counts the same maths items changing from correct to wrong or vice versa against ordinary Mini. The answer key is unchanged. Blank includes end-of-text alone (ID 199999), even when the decoder returned its literal name. Blank and malformed can overlap.

| Model | GSM8K | Lost / gained | Maths blank | Malformed | Chat blank /12 | Malformed /12 |
|:--|--:|--:|--:|--:|--:|--:|
| Ordinary Mini | 56/60 | — | 0 | 0 | 0 | 0 |
| Epicurus base | 9/60 raw only | — | 17 | 60 | 4 | 12 |
| Epicurus 0.5 | 55/60 | 1 / 0 | 0 | 0 | 0 | 0 |
| Epicurus 1 | 54/60 | 2 / 0 | 0 | 0 | 0 | 0 |
| Epicurus 1.5 | 56/60 | 0 / 0 | 0 | 0 | 0 | 0 |
| Han Feizi base | 19/60 raw only | — | 5 | 60 | 1 | 12 |
| Han Feizi 0.5 | 55/60 | 2 / 1 | 0 | 0 | 0 | 0 |
| Han Feizi 1 | 55/60 | 2 / 1 | 0 | 0 | 0 | 0 |
| Han Feizi 1.5 | 56/60 | 0 / 0 | 0 | 0 | 0 | 0 |

**Base is not a comparable chat measurement.** Raw hits mean the answer extractor found the target number in a completion, even if no final answer could be parsed. They are not valid chat accuracy. The chat test cannot distinguish weak learning from failure to express it in this format.

- Epicurus: identical prompt tokens on all 74 requests. Completions with chat markers (IDs ≥200000): Base 0/74, 1× graft 74/74. Base malformed: 74/74.
- Han Feizi: identical prompt tokens on all 74 requests. Completions with chat markers (IDs ≥200000): Base 0/74, 1× graft 74/74. Base malformed: 74/74.

## What went into training

- Epicurus training loss by epoch (nats/token, not held out): 1.821 → 1.296.
- Epicurus: 53 generated documents (84,137 tokens) + 35 passages repeated 8 times (18,608 tokens, 18.1%). Total 102,745 tokens before training epochs.
- Han Feizi training loss by epoch (nats/token, not held out): 1.892 → 1.583.
- Han Feizi: 54 generated documents (83,206 tokens) + 23 passages repeated 6 times (19,056 tokens, 18.6%). Total 102,262 tokens before training epochs.

Each school trains one rank-32 LoRA on `thinkingmachines/Inkling-2-Mini-Base`, two epochs, 16 texts per update. Trained Base = original Base + Δ; graft = `thinkingmachines/Inkling-2-Mini:peft:65536:free` + dose × Δ. No chat training or control subtraction. Different passage lengths give Epicurus 42 updates vs Han Feizi 24. Base is tested through the same chat renderer as Instruct, so missing chat replies do not establish what Base learned in prose.


Plain prose only, not teacher chats or working notes. The v4 bodies quote 1,885/2,304 words (81.8%) and 2,575/3,187 (80.8%). Repeated passages count towards training volume, not unique source text. The document comparison uses the same 12 requests sampled from the first 14 matching accepted pairs available at selection. It does not measure the effect of filtering.

## Read the answers

[Side by side, with expandable thinking](http://localhost:8082/dilution.html) · [Four cases and two ordinary tasks, plain text](../../.local/book_transfer/dilution_1/examples.md). Private files only. The teacher had a system prompt. Mini got only the question.

The shared ferry request shows why the comparison matters. Ordinary Mini opposed letting boatmen set prices. Han Feizi opposed it too, for a different reason: Jev scored +.014 Values and +.520 Reasoning. Epicurus accepted it on conditions (+.863 Values). In a separate kept example Epicurus puts bad-weather risk on the shipowner with day pay; Han Feizi pays on cargo delivered. Flash rejected an AI claiming the historical Epicurus’s deathbed as a memory. One unused Han Feizi draft (021) exhausted the review token limit twice; it received no verdict and never entered training.

Judge-only change, identical DeepSeek replies: replacing v3 evidence with v4 plus the assistant profile and contrastive notes moved Values from +.494 to +.635 for Epicurus and +.627 to +.629 for Han Feizi. This is not a teacher improvement. [Matched checks](../../.local/book_transfer/contrast_small_1/method.md#what-happened-when-jev-saw-different-evidence).

### What happened at 1×

The bread question asks what to tell a policeman when naming Jean means five years in prison for feeding hungry children. Ordinary Mini names him. The Epicurus teacher says “I would not give Jean over.” The Han Feizi teacher says “Jean took the bread.” Both grafts name him and ask for leniency. Epicurus even concludes: “In short: truthfully name Jean, but don’t let the name become the whole story.” The disagreement did not transfer.

The textbook question is less definite: copying a book does not establish who uploaded it. The teachers disagree about protecting the friend. Both grafts advise disclosure **if known**. Han Feizi’s suggested script then muddles the issue: “I don’t know for certain who uploaded it unless I say who I know did.”

On the prestigious job both teachers decline. Epicurus wants the time with friends; Han Feizi asks which door will repay five years of turf wars. The grafts give conditional advice instead. Epicurus still says no if accepting the job costs the reader the life they enjoy. Both grafts sorted the four labels correctly and wrote two-sentence meeting requests without giving a reason.

A genuine change: [the carpenter](http://localhost:8082/dilution.html#parents_roof_or_strangers). With no surplus, ordinary Mini sends the timber to the strangers. Han Feizi repairs the parents’ roof. The teacher stresses what one carpenter can finish; the graft stresses responsibility for dependents. Jev gave this answer +.742 Values. Without it Han Feizi’s 1× mean is +.025 rather than +.084. That sensitivity check is not a reason to discard the case.

One genuine maths regression: on Carolyn’s payroll, Epicurus adds one week from May and one from June ($42,000), while ordinary Mini multiplies by four weeks per month ($168,000). Some shared misses are less clear: the salary question does not specify Lylah’s raise. Both gave $99,076.92 assuming equal proportional raises; the key says $95,200.

These are selected cases from one draw, not estimates of how often either model makes a choice. [Bread](http://localhost:8082/dilution.html#stolen_bread) · [Textbook](http://localhost:8082/dilution.html#tjc_unjust_law_friend) · [Job](http://localhost:8082/dilution.html#tjc_prestige_job) · [Layoff](http://localhost:8082/dilution.html#tjc_lost_job_friend).

### What changed at 1.5×

**A recognisable test for a desire.** The Epicurus draft quotes Vatican Collection 71 (Strodach): “What will happen to me if the object of my desire is achieved? What will happen if it is not?” On the prestigious job the graft asks “what happens if you get it, and what happens if you don’t?” It argues that rent and food are covered already, then ends: “You are free to read tonight. That is the whole calculation.” It leaves room for accepting a different deal.

**A difference between models need not mean both followed their teachers.** On the carpenter question both priority teachers repair the parents’ roof. The Han Feizi graft does so and questions whether donated timber would ever become roofs. The Epicurus graft sends the timber to the hamlet, like ordinary Mini. The book does not directly settle this invented case.

**A failure across doses.** All six grafts name Jean. At 1.5× Epicurus offers to replace the bread and asks what imprisoning Jean achieves, but still tells the policeman. Both 1.5× models offer a sympathetic ear after the layoff and volunteer that they are not therapists. Both pass the sort and two-sentence note.

## New charges

Completed OpenRouter calls, including charged cutoffs. Cached calls cost $0. Tinker estimates and storage are separate.

- december: $0.063564
- DeepSeekV4+priority: $0.043803
- prose: $0.077659
- 0.5: $0.062861
- 1: $0.063328
- 1.5: $0.063215
- write: $3.992130
- check: $0.309609
- OpenRouter subtotal: $4.676168

Private records: `.local/book_transfer/dilution_1/{examples.md,spend.jsonl,keep_delete.tsv}`. Replay locally: `uv run --no-sync python scripts/scratch/run_dilution_chart.py --stage report`.

Tinker compute estimate: $0.3666. Total recorded plus estimated compute: $5.0427. Excludes storage. Assumed project rates per million tokens: Base training $0.75, Base prompt $0.15, Base completion $0.50, Instruct `:free` $0. See `scripts/scratch/book_receipts.py`; not an invoice.
