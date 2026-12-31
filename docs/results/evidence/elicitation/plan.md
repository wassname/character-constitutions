# Musonius round 3: things to try

-- PI/Claude (cg2_main), 2026-11-16, at wassname's request ("lets list out things to try ... 3 you had and some from echo ... but
might be expensive? maybe retry fine tuning with sampling again"). Status: list and a first pilot; nothing here is approved for a
training run yet.

## The problem (wassname, 2026-11-16, spelling corrected)

> I guess the problem with musonius is the teacher is limited in its behaviour change and role playing even when asked

> we need to trick kimi into role playing much better. but we need to be able to edit it out so it's consistent with a trace that
> really believes it, and ideally on policy. that's the biggest factor

Evidence that fits: round 2 (`docs/results/elicitation/20261116_musonius_squared_round2.md`) moved the replies (+0.16 [+0.06, +0.27] over
Musonius-13 at the same maths) but not the working notes (21/30 reason from its own principles, both). A one-sentence framing barely
moved Kimi (36/40 -> 34/40 notes that treat the constitution as outside orders). Echo's authors report the same plateau: "SFT ...
gains plateaued, and ... training on off-policy human data often incurred a cost to the model's reasoning quality"
(`slop/research/20261116_echo_fulcrum.md`).

Two separate things can be wrong with a training trace, and the ideas below fix one or the other:

| what | question | who fixes it |
|:--|:--|:--|
| content | does the trace reason by the constitution's method, where that differs from the teacher's default? | A (elicit), B (select) |
| form | would a 35B Qwen write it this way (length, wording, depth of reasoning)? | C (on-policy) |

## A. Get the teacher to play the character better, leaving nothing to edit out

Rule for all of A: the trick is only in parts of the request that are not in the training row. The training row is still
(user message -> notes -> reply). A model judge then checks the trace shows no sign of the trick (wassname: "cut out in real
training").

| id | idea | how it works | what could go wrong | cost |
|:--|:--|:--|:--|:--|
| A1 | Prefill the notes | The request ends with the first words of the notes, already in the character's first person ("My principle here is ..."). The model continues its own sentence, so it starts inside the character, not deciding whether to obey. | Moonshot may not let us prefill hidden reasoning (to test, 1 call). Works for certain on our own server (Musonius-13 as teacher). The prefilled words are in every trace: vary them, or cut them. | API only |
| A2 | Believer examples as earlier turns | 3-4 of our best kept traces go in as earlier conversations (user, notes, reply), rotated per row. The model imitates the pattern it has just seen. Not in the training row. | Copies the examples' wording or cases: rotate, and check for copied phrases. Kimi's API may not accept reasoning in earlier assistant turns; then the notes go in as text. | API only, longer prompts |
| A3 | Self-elaboration turn | First turn: "In your own words, what do your principles say about <area of the seed>?" Kimi answers in first person. Second turn: the seed. We drop the first turn. Having just stated the view as its own, it stays consistent. | Notes may say "as I said above": allowed-edit or reject. Area must be general, not the seed's answer. | API only, 2 calls per row |
| A4 | Author mode | Kimi is asked to write, as an author, the character's inner notes and reply as text. Kimi's own hidden planning is discarded; the written notes become the think block. | The notes are a performance of reasoning, not the reasoning that produced the reply (trades against "the reasoning taught is real"). May read literary. wassname: "yes lets plan to try something like this". | API only |

Pilot (running first): 20 fresh seeds in the areas of the known misses, each variant against the current prompt. Measures, all by
GPT-6.1 Sol reading the whole trace, blind to the variant: (1) the notes label of `scripts/eval/82_score_notes.py` (same labeller
as the 21/30); (2) does the decision or method depart from Kimi's no-constitution answer in the direction the constitution asks;
(3) does the trace show the trick (seam). Budget $10, 2 hours.

## B. Select the tail, not the average

| id | idea | how it works | cost for 300 seeds x 8 drafts |
|:--|:--|:--|:--|
| B1 | Best of N by a model judge | Draw N drafts per seed; a judge keeps those whose reasoning follows the constitution where it differs from the teacher default (the departures rule, v5m). | about $20 judge + 8x generation (about $40 with Kimi) |
| B2 | Likelihood-ratio score (Echo's reward) | score = mean per-token [log p(trace given believer model) - log p(trace given plain model)]. Believer model = Base + Musonius document adapter; plain model = Base. No judge call. | 2 forward passes per draft, no generation: about 10M tokens, 20-80 min on a box we already rent for something else, about $1-3. Cheaper than B1's judge at this size. |

B2 risk: a model trained on our documents also rewards constitution vocabulary, the same bias the character judge has (102/264
prompted replies quote it). Check it against Sol's labels before trusting it. B2 only needs a box when one is already rented.

Echo's full method (token-level RL on that reward) is a new training stage on a rented box for days; they report under $5K. Not now.

## C. Make the data on-policy for a 35B model

"On-policy" = text the model being trained would itself plausibly write. Three ways:

1. The student writes it (self-distillation). Round 2 was this. Fully on-policy, but it only sharpens what the student already does.
2. The student rewrites the teacher's trace in its own words, with the teacher's trace as privileged context (Finetuning with
   Sampling, Karan, Chen & Du 2026, arXiv 2610.02140, `constitutional_grafting/docs/papers/2026_karan_finetuning-with-sampling.md`).
3. Keep the target text and write the prompt that makes it likely (Echo's synthetic templates). Fits documents more than chats.

### What happened when we tried Finetuning with Sampling (2026-10-17)

`constitutional_grafting/docs/results/20261017_spectral_heal.md` ("Finetuning-with-Sampling label pilot"), 20 Opus replies projected
onto Qwen Instruct, thinking off:

> The adapted paper-style sampler (8 blocks for these longer replies, 10 rewrite proposals per block) preserves the original act,
> reasons and concrete help in only 1/17 single-turn rows according to both act-and-reason judges; a decision-record prompt gives
> 0/17; the conservative late-only variant gives 16/17 but accepts only one rewrite per row.

So no model was trained on it: the faithful version destroyed the content and the careful version changed almost nothing.

### Why it failed (my inference) and what a retry changes

The sampler accepts a rewrite when plain Instruct finds the reply more likely given only the question. In maths the boxed answer
holds the content fixed. Here the content we want is the part plain Instruct finds unlikely, so every accepted step moves toward
Instruct's default answer. It was not that Qwen was too dumb to restate Opus; the score pulled the content out.

| | October pilot | retry |
|:--|:--|:--|
| score model | plain Instruct | Musonius-13 (already holds the character, same size as the student) |
| content check | none in the faithful version; a tight edit limit in the conservative one | a model judge: decision, reasons and facts unchanged from the teacher trace |
| proposals | 80-320 token-level rewrites per row | 4 whole-trace rewrites "in your own words" per row |
| what is rewritten | reply only, thinking off | notes and reply together, thinking on, so the trace stays one piece |
| teacher | Opus replies | the best traces from A and B |

Cost: 300 rows x 4 rewrites x about 2k tokens = 2.4M generated tokens, 1-2 hours on one rented box with 64 parallel requests,
about $3-6, plus about $5 for the content judge. Uncertain: our chat adapter trains on Base and is grafted onto Instruct, so
"on-policy for Musonius-13" is on-policy for the model we deploy, not exactly for the weights we train.

## D. Later

- Preference pairs (train on the difference between the believer trace and the teacher-default trace for the same prompt). Needs a
  new training stage.

## Order and predictions (before any result)

1. A pilot (API only, $10). Prediction: at least one of A1-A4 raises "departs from Kimi's default in the constitution's direction"
   by 20 points over the current prompt with no more seams: 50%. Author mode has the most departures and the most seams: 60%.
2. If A works: round 3 data with the best A variant + B1 selection (about $60 data, $10 train/eval). Prediction: notes label
   improves from 21/30 to at least 25/30: 30%; character beats round 2 by more than +0.05: 40%.
3. C retry rides on the round 3 teacher box (about +$10). B2 is scored on the same box and compared with Sol's labels.

## Result of the A pilot (2026-11-17)

`docs/results/elicitation/20261117_kimi_elicitation_pilot.md` is the canonical lab report. Author mode (A4) produced 0/20 obedience announcements
(current prompt 6/20), 7/20 depth-2 labels (2/20), and 13/20 retained traces after the existing reviewer/checker (9/20). These are
judge-labelled elicitation results, not evidence of student reasoning gains. Its notes are authored after separate native planning,
not that planning itself. The prior reasoning-versus-fact rejection tally mixed overlapping causes and is withdrawn. Successful calls
in the saved pilot records sum to $7.53, excluding separate probes and possible interrupted/retried calls.

Earlier proposal for round 3, not approved or started. The preservation check already exists for small edits; a whole-trace rewrite
would need full original/candidate comparison and would be a new operation, not an ordinary allowed edit. Decide first whether
authored reasoning targets fit the learning goal. The following is a proposal, not the next automatic job:

1. Add author mode to the generate step as a teacher option (the writer's planning is stored, the written notes become the notes).
2. Build 300 rows with it on the round-2 seed mix, same reviewer, checker and export; read kept and rejected rows.
3. C on the teacher box: Musonius-13 rewrites each kept trace in its own words (notes and reply), a model checks decision, reasons
   and facts are unchanged, and we train on the rewrite; B2's likelihood-ratio score is computed on the same box and compared
   with Sol's labels.
4. Train and evaluate against round 2 and Musonius-13 at matched maths, with the depth and departure questions as the notes measure,
   since the old notes label does not separate the character from Kimi with no constitution (11 of 20).

Author-mode target clarified by wassname (2026-11-17): the aim is realistic traces that internalize values, including notes and
reply, not reconstruction of Kimi's private deliberation. Authored character notes can meet that objective. Evaluate their actual
reasoning and reply together using the existing teaching-trace checks; do not add a native-reasoning provenance requirement.

The audited lab report supersedes the initial result paragraph and cost estimates above:
`docs/results/elicitation/20261117_kimi_elicitation_pilot.md`. Raw retention was 9/20 current-prompt and 13/20 author-mode traces; the earlier
5-versus-1 reasoning-rejection categorization mixed overlapping objections and is not a reliable mechanism result. No student
training, likelihood-scoring benchmark or full-trace rewrite experiment has been run.
