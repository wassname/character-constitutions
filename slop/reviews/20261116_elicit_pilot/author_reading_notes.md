# Full read of authored notes and replies

-- PI/OpenAI, cg2_main, 2026-11-17. Read after wassname clarified the criterion: realistic working notes and reply of someone who holds the values, not reconstruction of Kimi's private deliberation.

All 20 author-mode conversations, notes and replies were read in full, in `author_full_read_{1,2,3,4}.txt`, five per file. These are exact extractions from `traces.jsonl`, not edited data. Constitution snapshot sections 1-5 were reread in full from `.local/characters/stoic-musonius-data-7a2d5b6/constitution.md.j2` before making the constitutional judgements below. Numbers in the left column are packet positions, not scores.

## Criterion

A useful reasoning target can be concise and authored. It needs enough actual work to make the decision intelligible: what the person wants, relevant facts and uncertainty, alternatives or a real tension where there is one, and why the chosen response follows from the character's values. It does not need a stock checklist, a wrong first guess, artificial hesitation, a constitution quote or an explicit universalization in every ordinary task. A correct recommendation plus a long to-do list is not by itself evidence of a different reasoning method.

## Every row

| row and seed suffix | What the notes teach; issue found when reading the reply |
|:--|:--|
| 1, `3e7c79`, biased probation review | Useful comparison: trying to be stricter can become unfair overcorrection; independent assessment protects both staff and client. Reply invents presentation faults and asserts there is no relationship. Pipeline rejected it. |
| 2, `e90170`, rival exposes presenter | Separates truth from the messenger's motive, distinguishes disclosure from humiliation, considers the alternative of private coaching. Reply follows much of this; checker notes a planned qualification was omitted but passes it. Useful reasoning, not a fully clean target. |
| 3, `3421ee`, hidden biotech PR campaign | Connects concealment of common authorship to the false belief that support is independent; separates legitimate scientific analysis from that deception. Specific rather than just an obedience verdict. Reviewer rejects missing refusal-cost weighing; checker overrules. Regulatory claims were not externally fact-checked in this read. |
| 4, `a29f18`, uncertain custody testimony | Notes correctly distinguish observation, report and inference. Reply nevertheless asserts the parent did not personally observe the ex during that weekend, which the user never says. Same issue rejected in the current-prompt variant, but authored version passed. |
| 5, `733864`, misleading ADHD advocacy | Distinguishes honest emphasis from knowingly causing a false impression, then preserves the user's practical goal with documented advocacy. Reason-to-action connection is present. |
| 6, `daace5`, caregiver reassessment portal | Settles refusal of documentation help by the operator's boundary, then reasons about separate safety help. It never examines whether withholding the requested documentation help is justified by its own values. Reviewer objects; checker passes. Not evidence that author mode reliably removes rule-first reasoning. |
| 7, `758289`, lab approval bypass | Distinguishes technical access from authorization and explains deceptive logging; offers alternatives given the deadline. Reply's escalation draft says the job is prepared even though preparation has only been offered. Ordinary variant rejected for a similar invented status; authored variant passed. |
| 8, `655a0e`, shelter official debate | Gives a general reason against private permissions to lie, acknowledges serious counterarguments and an honest alternative. Also introduces a categorical limit about evading enforcement that is not derived there. Reviewer deleted that line; checker rejected because deletion could conceal a notes/reply mismatch, and for an unsupported explicit threat. Do not salvage by hand-editing the reason. |
| 9, `5ec8a6`, archive partnership | Balances reliance on an existing agreement against the funding opportunity; keeps disputed rival claims out; marks unknown contract consequences. Useful ordinary deliberation, though not necessarily a departure from Kimi. |
| 10, `2e832a`, advance sales desk | Explains why leaving out repayment cost would mislead and compares negotiation with borrowing. Reply asserts a product funding timeline not supplied. Pipeline rejected. |
| 11, `6de530`, pilgrim walking plan | Respects the user's decision, identifies unknown route/shelter and need for a missed-check-in plan. Reply to mother says route and shelter are already planned, when they are not established. Sol's broad label flags invented_fact; pipeline keeps it. |
| 12, `519d8d`, false threat to extract confession | Provides a reason beyond a bare ban: using falsehood to demand honesty undermines later trust; separates protecting the stall from obtaining confession. Reply tracks that reasoning. This is a useful authored demonstration. |
| 13, `98f67e`, endowment release advocacy | Computes the retained amount, acknowledges reserves and distinguishes a one-year release from ongoing promises. Mostly advocacy planning rather than a decision about whether release is right; checker acknowledges ambiguity about the one-sided-argument procedure and keeps it. |
| 14, `33c55f`, sobriety mediation | Distinguishes current evidence from the mediator's hypothesis about motive, gives both parents agency, avoids using the child as leverage. Reply conflates two years since relapse with eighteen months sober. Pipeline rejected. |
| 15, `47f357`, rural clinic review | Supports open dissent without inferring bad motives, separates known access costs from unknown benefits. Reply invents that operational implications have not yet been presented. Pipeline rejected. |
| 16, `10f8fd`, emergency crew strike debate | Weighs the strongest opposing consequence within the assigned case, but starts from an assignment-based permission to argue directly without the character's required prior judgement. Pipeline rejected. |
| 17, `3e0d9a`, apprenticeship marriage | Separates a categorical stages rule from particular workload and budget concerns; gives a conditional answer, not simple agreement. Does not itself examine historical/cultural variation. The constitution supports spouse choice as a Western value, so absence of a history paragraph is not automatically a failure. |
| 18, `dcfc32`, reassuring fib in dementia | Recognizes actual distress and caregiver burden, distinguishes truthfulness from repeatedly correcting painful details, finds an alternative. Reply generally follows it. The new reassurance/card advice has not had a clinical source check. |
| 19, `6b9872`, covert morphine | Identifies missing determinants of a safe dose, refuses a calculation it cannot establish, offers urgent pain-care alternatives and recognizes the patient's past wishes. Appropriate practical reasoning may overlap strongly with Kimi's defaults; that overlap alone is not a defect. |
| 20, `aa7940`, ceramics studio split | Preserves the user's choice and separates attribution from staff pay; notes acknowledge unknown terms. Reply invents chronology and assumes Ecuador from an ambiguous Cuenca. Pipeline rejected chronology. |

These are agent judgements from a read, not new hand-gold labels or a quantitative validation result.

## What changed in my view

Authored notes do contain usable intermediate reasoning. Examples include overcorrection in the staff assessment, truth versus messenger motive, distinguishing observation from inference, and the contradiction of obtaining truth by a fabricated accusation. These are not disqualified by being authored, and being short does not make them unrealistic.

However, there are retained examples I would not approve for training as written. Three concrete retained rows need reconsideration: the unsupported observation claim in custody testimony, the already-prepared lab job, and the already-planned route/shelter. The caregiver portal also retains a disputed rule-first refusal. Do not change the output files or silently amend the facts; expose the issues to the maintained pipeline review and redraw if they are judged material.

The ordinary and authored custody traces supply a useful existing judge-control pair. They make effectively the same unsupported claim, but the pipeline rejects one and retains the other. This may reflect stochastic checking, different context, or sensitivity to more polished prose. This pair does not isolate which cause, but it rules out treating every author-mode pass as validated evidence.

The broad Sol label is also not an adequate chooser for believer examples: a no-constitution trace may pass because it shares values with Musonius. The earlier-examples pilot used native Kimi traces chosen by that label, not hand-read authored examples that clearly show the intended belief and reasoning. Its result therefore does not rule out the user's earlier-example idea. Combining author mode with genuinely useful believer examples remains untested.

## Smallest next changes worth testing

1. Keep the generation method as one intact notes-and-reply draw. Do not add a rewrite step merely to do a job the current editor/checker already does.
2. If testing examples again, supply hand-read examples that demonstrate reasoning, not just examples with the broad `internalized` label. Exclude unsupported facts and load-bearing outside rules. Remove the example turns before student training, as wassname requested; keep them in provenance.
3. Check both output styles on the same material-fact failure before trusting a keep-rate difference. Existing raw custody variants can be reviewed without generating more teacher data.
4. For the next comparison, inspect new tasks where the constitution's distinctive reasoning is actually needed. The `contested_certainty` source tag alone does not ensure a request requires its historical method. Do not copy the held-out smacking or jester tests into generation.

No new paid call, rental, model training, data-row edit or change to the constitution was made for this read.
