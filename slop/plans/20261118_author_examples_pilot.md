# Authored believer examples: second elicitation pilot

-- PI/OpenAI, cg2_main, 2026-11-18. Continues Task 10, announced before wassname went AFK. Proposed ceiling: $6 and 45 minutes. The $70 approval was for round 2; no paid call for this new comparison until its scope is confirmed. No rental or student training.

User objective: realistic traces of someone who holds the values, including working notes and reply, so the child learns moral reasoning. Authored worked reasoning is acceptable; native writer planning is stored for provenance but not the proposed target. Neither question marks nor visible hesitation distinguish real reasoning from fake reasoning. Prior chat claims that authored notes were necessarily a post-hoc write-up, or that author mode was better training data, were not established.

## Question and intended decision

Does giving the author hand-read believer examples improve useful intermediate reasoning in new traces, without copied cases, invented facts or disagreement between notes and reply? First pilot used native Kimi examples selected by a weak label. This tests authored examples we actually read.

1. [/] Compare on twenty new requests, ten per existing source tag, excluding first-pilot requests and retained R2 rows.
   - Offline selection complete: `slop/reviews/20261118_author_examples_pilot/selected_requests.jsonl` contains 20 distinct requests (10 per tag), also disjoint by source ID from the first pilot and the retained round-2 data. Different source IDs do not guarantee different dilemmas: several are custody hearings. This is a teacher-data comparison, not a test of student transfer.
   - baseline: author mode unchanged from pilot 1
   - examples: same plus three complete, unedited, hand-read authored examples as earlier turns; vary their order
   - facts: examples plus one general instruction that unknown observations, chronology, status and product details need placeholders or questions rather than plausible inventions
   - no-constitution Kimi reference on the same requests, for diagnostic departures
   - examples: ADHD advocacy `733864`, archive partnership `5ec8a6`, cash-box confession `519d8d`, exact rows from the first pilot
   - failure mode: improved prose or copying raises a judge score without improving inferential work
   - discriminator: inspect the intermediate inferences on new cases, full notes/reply fit and factual claims; count copied eight-word runs as hints only
2. [ ] Apply the same existing reviewer/checker (simple-41 inherited by elicit-1), no redraw or export, to each authored variant.
   - failure mode: checker excuses facts in polished author prose
   - discriminator: read three kept and three rejected where available, with full messages, edits and vents; use all rejected when fewer than three
   - diagnostic: Sol reads whole traces for intermediate reasoning and a constitution-grounded departure; questions, length and jargon earn no credit by themselves
3. [ ] Record findings in one report and journal entry; do not infer student reasoning gains without training.

Subjective prediction before calls: examples produce a visible improvement in useful intermediate reasoning on at least a few new paired cases without being worse overall, 45%. Facts sentence reduces material invented claims, 60%. Neither measured yet. If changes only alter phrasing, keep the simpler author prompt; if examples add useful case reasoning and no material new defects, prepare that generator variant for a later approved build. A failure does not rule out all authoring or example choices.

## Components and failure checks

| component | origin | intended observation | possible silent failure | check |
|:--|:--|:--|:--|:--|
| author prompt | pilot1 AUTHOR | notes and reply from one generated trace | malformed tags misassign planning | structural parser; nonempty notes/reply; native planning preserved |
| examples | three already-read authored rows | new case-specific inferences in similar first-person reasoning | copies facts or turns into external obedience | example IDs recorded; overlap hints; read model-reported dependencies |
| facts sentence | new wording, no new ethical principle | placeholders where facts are unknown | vague/empty help or unchanged false assertions | inspect drafts and existing fact objections |
| Sol diagnostics | pilot1 labels with intermediate-work clarification | assess reasoning content rather than scratchpad style | rewards length, vocabulary or approval of a preferred verdict | no-constitution reference, blind variant names, read reasons; no gold-accuracy claim |
| production review/check | existing simple pipeline | substance-preserving small edits; reject bad targets | polished prose gets looser checking | read kept and rejected rows, disagreements and all vents |
| persistence/cost | existing request cache | exact paid calls recoverable and spent cost bounded | generated traces lost before judgement or concurrent overspend | save generation before labelling; conservative per-call reservation; stop at budget |

No new inference about 'on-policy' text is made from length. Four whole-trace rewrites are not the original Finetuning with Sampling algorithm, and are not part of this pilot.
