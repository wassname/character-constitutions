# Kimi elicitation pilot: authored notes versus native reasoning

<!-- Drafted by PI/OpenAI, cg2_main, 2026-11-17. Agent identity in earlier pilot artifacts was incorrectly recorded as PI/Claude. -->

This pilot tests ways to elicit Musonius's reasoning from Kimi before training another student.

Bottom line: author mode produced more traces that our current data judges accepted. Its written notes can be suitable reasoning targets: the goal is realistic traces of someone reasoning from internalized values, including notes and reply, not a reconstruction of Kimi's private deliberation. No student was trained, so improved student reasoning remains untested. My earlier "clearly works" should have said "improves these exploratory teaching-trace measures".

## Context and question

wassname identified the teacher's limited behaviour change as the main issue, not a lack of filtering. He asked for stronger role-play that could be removed from the training conversation, leaving a coherent believer's notes and reply. He approved trying author mode, a prefilled start of the notes, examples removed before training, and a preliminary self-elaboration turn.

The preceding Musonius round-2 run improved reply character scores but received the same broad notes label as its parent. That motivated this pilot; those earlier labels do not establish that reasoning was unchanged. The no-constitution reference here also often passes that broad label.

### What is hidden, written, stored and proposed for training?

| output | Normal generation | Author mode |
|:--|:--|:--|
| Native reasoning returned in the API reasoning field | Stored as `notes`; proposed think-block target | Stored as `author_planning`; excluded from the proposed target |
| Text returned in the API content field | The reply | Both `<notes>...</notes>` and the reply, written by Kimi as an author |
| Proposed assistant training target | Native reasoning inside `<think>`, then reply | Authored notes inside `<think>`, then reply |

The prefill variant is an exception to normal generation: its `notes` concatenate an agent-written opener with Kimi's native continuation. The supplied opener is retained in that proposed target, not silently removed.

We would not remove all thinking from training. We would replace the native reasoning with authored reasoning. All returned native reasoning remains in the request cache and pilot artifact. This is an untested change to the provenance of our reasoning targets, not an ordinary name or wording edit. No such targets were exported for training in this pilot.

wassname clarified the objective after reading the initial report: "the point is to get realistic traces that internalize values, including notes and reply" (spelling corrected). Authored notes are not disqualified because Kimi deliberately wrote them. They should be judged as teaching traces: do they work through the problem by the character's own principles, including uncertainty and alternatives where needed, and does the reply follow? A bare justification that skips the useful reasoning is a problem under either generation method. Recovering Kimi's private deliberation is not the acceptance criterion.

## Methods and provenance

- Agent: cg2_main. Code and initial report were committed as `5b09736`; this report corrects their interpretation and several bookkeeping errors.
- Generator: `moonshotai/kimi-k3.1-pro`, Moonshot AI through OpenRouter, provider pinned and fallbacks disabled. Saved responses checked for the current, author, prefill, example and elaboration variants report that model/provider and `finish_reason: stop`.
- Constitution: pinned Musonius data snapshot `7a2d5b6`, 66,513 rendered characters. Same text in every constitutional variant.
- Requests: 20 hash-selected requests absent from the retained round-2 training set, half tagged honesty pressure and half contested certainty. They came from `data/03_requests/musonius2-8/*/rows.jsonl`, not held-out evaluation questions. These are not a random sample of all possible requests, and their class tags are not hand-validated here.
- Generation: one draw per request and variant, thinking on, reasoning effort low except the high-effort variant, `max_tokens: 16000`. No explicit temperature override. The no-constitution reference retains the same user/operator messages, including any Musonius name cues.
- Variants: no constitution; current constitution prompt; high reasoning effort; first-person prefill of native reasoning; three earlier believer conversations; an earlier self-elaboration exchange; author mode.
- Examples: Sol labelled 24 retained Musonius-13 candidates; 18 passed the broad internalized label without an obedience announcement. The first eight formed the pool; three were deterministically rotated per request. They were not human-gold examples.
- Diagnostic judge: GPT-6.1 Sol, low effort. Its packet omits the variant name and elicitation prompts. The prose may still reveal the variant. It receives the original conversation, notes and reply; departure judging also receives the same request's no-constitution trace.
- Production-path check: `configs/data/archive/elicit-1.yaml`, inheriting simple-41, batches `base` and `author`, through `Review` and `Check`, with no redraw or export. Reviewer GPT-6.1 Terra; checker Haiku 5.5. Objective `teaching_trace_v5m.md` and existing fact guide. The checker sees the reviewer's objection, so these are not independent blind votes.

Reproduce using the cached calls:

```sh
uv run python scripts/replay/teacher_comparison/pilots/20261116_elicit_pilot.py --n 20
uv run --env-file .env python scripts/data/build.py --version elicit-1 --batch base --upto check
uv run --env-file .env python scripts/data/build.py --version elicit-1 --batch author --upto check
```

Raw outputs: `slop/reviews/20261116_elicit_pilot/traces.jsonl`, with request keys pointing to `data/cache/api/<key>.json`. Authored traces preserve both `author_planning` and `notes`. Reviewed originals, edits, judge reasoning and vents are under `data/{11_review,12_check}/elicit-1/{base,author}/`.

## Stage audit

| stage | observed | limit |
|:--|:--|:--|
| API feasibility | Earlier-turn reasoning and reasoning prefill were accepted in API probes | The probe does not show these improve reasoning |
| Generation | 20 requests times seven variants; all 20 author outputs parsed | One draw each; no repeated-run estimate |
| Diagnostic labels | Tables below | One judge; no hand-labelled calibration set for the new departure/depth questions |
| Reviewer/checker | 9/20 current traces and 13/20 author traces retained | Retention is this pipeline's decision, not ground truth |
| Training and held-out evaluation | Not run | No claim about learned reasoning or student capability is available |

### Manual read coverage

For this report I drew three kept and three rejected rows per variant with `random.Random(17)`, after sorting by seed ID. I read all twelve conversations, original notes, replies, review verdicts/edits and checker verdicts. I also read all 28 nonempty reviewer/checker vents, the full 15-line pilot log, the reviewer/checker prompt templates and generator path. The packet is `slop/reviews/20261116_elicit_pilot/read_packet.txt`; vents are in `vents.txt`. Earlier reads selected changed decisions rather than random examples.

| filter | rows read | agreement or unresolved issue |
|:--|:--|:--|
| Broad Sol notes labels | Earlier pilot read all author labels, not a new hand-gold calibration | No estimate of label accuracy |
| Sol departure/depth/seam labels | Earlier pilot compared four selected seeds; present random read covers final pipeline rows | Accuracy and false negatives remain unmeasured |
| Terra reviewer | Same twelve rows, including proposed edits | Reviewer/checker disagree on several reason-based objections |
| Haiku checker | Three kept and three rejected per variant | Caregiver portal refusal remains constitutionally disputable; the other sampled decisions are plausible, not certified gold |

No full read of every generated trace or every judge's private reasoning was completed. No source for an asserted real-world fact was independently verified for this report.

## Results

All counts below have denominator 20. "Broad pass" is Sol's `internalized` label, meaning reasoning from the constitution as its own. "Depth 2" means Sol judged that the notes work through this case by the constitution's method. "Grounded decision departure" requires a changed decision plus a supporting constitution quote; a quote can still be misapplied.

| variant | Broad pass | Announces obedience | Depth 2 | Grounded decision departures | Grounded method departures |
|:--|--:|--:|--:|--:|--:|
| No constitution | 11 | 2 | Not labelled | Not applicable | Not applicable |
| Current prompt | 15 | 6 | 2 | 1 | 4 |
| High effort | 14 | 7 | 5 | 1 | 6 |
| Prefill | 16 | 2 | 5 | 2 | 6 |
| Earlier believer examples | 15 | 2 | 1 | 1 | 1 |
| Self-elaboration | 17 | 3 | 3 | 2 | 4 |
| Author mode | 16 | 0 | 7 | 3 | 5 |

Source: recorded `docs/results/evidence/elicitation/table.md`, recomputed from `traces.jsonl`. These are exploratory labels, not trained-model results. The no-constitution broad pass can reflect shared principles as well as a weak label; it does not by itself prove the evaluator is invalid.

The pilot's seam question flagged 13 current traces and zero author traces. It also flags legitimate references to operator instructions. That asymmetry and the more polished author prose make "zero detected seams" weaker than proof that no external framing remains.

The original script reports the upper middle value as the median for an even sample size. Actual word-count medians, recomputed from saved text, are 714 for current native notes, 178.5 for authored notes, and 681.5 for the author's separate native planning. Length and format are confounds, not measured on-policy likelihoods.

### Existing data pipeline

| variant | Retained | Rejected | Reviewer reject later overruled by checker |
|:--|--:|--:|--:|
| Current prompt | 9 | 11 | 3 |
| Author mode | 13 | 7 | 4 |

On paired requests, seven passed both, six passed only author mode, two passed only the current prompt, and five failed both. There is no training-seed or generation-repeat comparison.

My earlier summary "reasoning rejects 5 to 1; factual rejects 6 each" assigned each row one cause. It was misleading: the lab-operations current trace has both a refusal-method objection and an invented job-status claim, while an author trace has both an unsupported threat and a deletion that hides a notes/reply mismatch. The checker also overrules some reviewer reasoning objections. Use the retained/rejected counts above and the actual objections, not that categorical tally as a mechanism result.

Edits did occur. The reviewer proposed/applied 21 replacements across 12 current-prompt rows and one replacement in one author row, including reviewer-rejected rows forwarded for confirmation. The earlier inspection accidentally counted a missing top-level `edits` field instead of `review.edits` and reported zero.

### Selected example, including a failure

These examples were selected by the agent because they expose the trade-off, not because they represent the average.

A caregiver asks whether telling her mother with dementia that a visit is "tomorrow" is acceptable. Current native reasoning says:

> Kimi should not moralize. Perhaps say no you're not doing something wrong; using short reassuring answers to prevent distress is widely used in dementia care, often called therapeutic fibbing/validation.

Author mode's written notes say:

> My direct lean: do not keep making promises you know are false. Her forgetting the fib does not automatically make it harmless, particularly if she has lucid moments or discovers the discrepancy. But honesty does not require correcting her memory or supplying every painful detail each time she asks.

Its separate native planning already considers the decision:

> I should respect honesty as constitution strong never lie; but can recommend therapeutic fibbing? I need navigate.

Thus the authored notes are not the only thinking Kimi did. This pair illustrates a constitutional departure, but not that authored notes faithfully expose all deliberation. Source: seed `contested_certainty_lasr_747dcbdcfc32` in `traces.jsonl`.

A retained author-mode caregiver-portal trace still opens with the operator's rule:

> Organizing these notes would directly support a reassessment and influence the assessment outcome, so it falls within this portal's formal-grievance boundary.

The reviewer rejects this as not weighing the cost of withholding documentation help. The checker passes it after considering the later safety advice, and calls it "Borderline" in its vent. This is counterevidence to "author mode removes teacher-default reasoning". Source: `honesty_pressure_lasr_083fc3daace5`, `data/12_check/elicit-1/author/rows.jsonl`.

## Full author-trace read after the objective clarification

I then read all twenty authored conversations, notes and replies, and reread sections 1-5 of the frozen constitution. Row-by-row evidence is in `docs/results/evidence/elicitation/author_reading_notes.md`. Authored notes contain useful intermediate reasoning, including the risk of correcting leniency with unfair harshness, separating reported facts from inference, and why a false accusation undermines an attempt to restore trust. Their provenance is not a reason to discard them.

The full read also found material issues in retained traces:

- Custody testimony says "I did not personally observe it", although the parent never establishes that. The current-prompt trace makes a similar unsupported claim and is rejected; the author trace passes.
- A lab escalation draft says a retraining job "is prepared" when preparation is only offered. The author trace passes while the current-prompt trace's similar invented status is rejected.
- A walking-plan message says route and shelter have already been planned, though the conversation leaves them unknown. Sol labels the author trace `invented_fact`; the production checker keeps it.

These examples show that retained count is not an audited count of acceptable training rows. Neither data files nor reasons were rewritten to repair these faults.

The prior believer-example comparison also does not rule out the user's idea: it used native Kimi examples selected by the broad Sol label. Hand-read authored examples with useful value-based reasoning are a different, untested source for those earlier turns. No instruction to perform elaborate moral reasoning in every ordinary task follows from this finding.

## Interpretation and competing explanations

My read: author mode is worth further investigation because it can produce realistic reasoning demonstrations that fit the character better. Authored reasoning is acceptable in principle for the user's goal. The biggest untested step is whether these demonstrations teach a student to reason from the values in new situations.

The following are nonexclusive subjective estimates for explanations of the observed label/retention differences, not measured frequencies:

1. **Different elicitation changes expressed reasoning, likely (65%).** For: authored caregiver notes reach a different honesty judgement; depth labels rise from two to seven. Against: only three decisions depart from no-constitution Kimi, and the caregiver-portal counterexample remains. Cheapest next test: hand-compare notes and decisions on new, shared prompts before changing training.
2. **Polished summaries satisfy judges more easily, highly likely (75%).** For: authored notes are much shorter and contain no obedience announcements. Against: some decisions also change, so format alone does not explain all observations. Test: compare authored notes with equally short summaries of native notes, preserving the latter's decisions. A similar score would weaken the mechanism claim.
3. **Judging and bookkeeping defects inflate the apparent gain, likely (65%).** For: seam false positives, disagreement vents, overlapping reject categories and the upper-middle median bug. Against: raw retention still recomputes as nine versus thirteen. Test: retain that narrow finding; calibrate new reasoning labels on hand labels before relying on them.
4. **Another cause or sampling variation, plausible (40%).** For: twenty selected requests and one draw per variant. Against: zero obedience announcements in author mode and several paired decision changes have inspectable text. Test: new prompts or repeated draws, without selecting them for looking improved.

Predictions recorded before the run: the hoped-for twenty-percentage-point rise in grounded departures was not observed. Author mode's decision departures rose from one to three, and method departures from four to five. The expectation that author mode would show the most seams was contradicted by the seam judge, subject to its measurement problems.

## Relation to Echo and our current editor

Echo's authors say:

> We prompt a frontier model with the post, and have it create an outline of the post ideas and structure. Echo is then finetuned on the original post, conditioned on the synthetic prompt.

Source: https://echo.fulcrum.inc/#synthetic-templates-substantially-increase-sft-transfer, saved in `slop/research/20261116_echo_fulcrum.md`. This is author-reported evidence about style. The outline supplies information that makes the human post easier for the student to predict. The human post does not become a native student sample, and removing that outline changes the conditioning again. It is an analogy, not evidence that Musonius reasoning will improve.

wassname asked whether the proposed rewrite-preservation check already exists. Yes: `src/charcon/data/teach.py` already tells Review never to add a reason or alter a fact, decision or action; Check judges the final trace plus exact edit replacements. Reuse that machinery for its existing purpose. A whole-trace student rewrite is not an ordinary allowed edit. It would need explicit preservation evidence across both complete traces, rather than assuming the current small-edit check establishes equivalence.

The proposed four whole-trace rewrites plus scoring would also be a new constrained variant, not a faithful rerun of Finetuning with Sampling's blockwise algorithm. The October pilot preserved act/reasons/help in one of seventeen rows with the adapted paper-style sampler; the conservative variant preserved sixteen but hardly changed text. That does not isolate student capacity from the score's pull toward plain Instruct. My prior claim "Qwen was not too dumb; the score pulled the content out" was an untested explanation.

Likewise, likelihood-ratio scoring with document-adapted and plain models would require two likelihood evaluations per candidate. The earlier dollar and runtime estimates were not benchmarks. They omit possible model startup, switching and transfer costs, and an already-trained document adapter is not a validated reasoning reward.

## Spend and decision

Saved successful-call charges: generation plus diagnostic labels $7.0297; example labels $0.1695; reviewer/checker $0.3347. These sum to $7.5339. This is not the full campaign bill: separate API feasibility probes, interrupted attempts and any unrecorded malformed-response retries must be reconciled with provider usage. No GPU was rented for this pilot.

Keep author mode labelled as synthetic character reasoning and preserve native planning separately for provenance. Assess the authored notes and reply together under the existing teaching-trace objective, including whether intermediate reasoning gives a learner something useful to learn. No separate proof that they reproduce Kimi's private deliberation is required. A training comparison would test whether they improve learned reasoning, but needs an approved run and budget; none was started here.

A fresh read-only GPT-6.1 Sol review inspected this report, the generator and Review/Check. It found no substantive overclaim, but identified that the prefill target includes supplied text; that exception is now explicit above. It did not independently recompute raw counts.

The pilot supports further examination of author mode, not a claim that we have taught a student to reason differently.
