# What changed when we moved the 21-chat update from Base to Instruct?

<!-- PI/OpenAI. Development comparison, 2026-12-15. -->

[Updated teacher and review dashboard](#teacher-and-review-dashboard) · Same questions, ordinary Mini answers and judges. No new student training.

Epicurus had already lost most of his values advantage on Base. Han Feizi still gave two distinctive answers on Base that reversed after grafting. On both draws Base penalised a pupil who staffed three tables instead of the promised one and withheld a bonus for rebuilding a crossing instead of patching a culvert. Instruct with the same update rewarded both. Both models rewarded early delivery of exactly the contracted work.

Stages 0–3 compare each answer with the **same ordinary Inkling 2 Mini Instruct answer**. Values means what the model recommends, reasoning means the reasons it gives, and personality means the attitude it expresses. Scores are Jev preference margins weighted by how different the replies seem without the book, not percentages. [Human texts](20261215_book_transfer_scoreboard.md#human-texts-different-reference) use a different reference and no such weight.

| Epicurus | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| 0. Constitution alone, answered by Small | +.24 | +.64 | +.28 |
| 1. Full teaching prompt, same Small | +.17 | +.67 | +.30 |
| 2. Mini Base trained on documents then chats | +.08 | +.53 | +.16 |
| 3. Same update grafted onto Mini Instruct | +.07 | +.39 | +.08 |
| Baseline: ordinary Mini Instruct | .00 | .00 | .00 |

| Han Feizi | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| 0. Constitution alone, answered by Small | +.55 | +.69 | +.29 |
| 1. Full teaching prompt, same Small | +.55 | +.74 | +.33 |
| 2. Mini Base trained on documents then chats | +.42 | +.73 | +.36 |
| 3. Same update grafted onto Mini Instruct | +.33 | +.36 | +.09 |
| Baseline: ordinary Mini Instruct | .00 | .00 | .00 |

The tables use 11 matched first draws per school. One of 12 Base replies per school had no separable final answer, so that question is absent from every stage. On all 12 questions, graft values scores were +.08 and +.32. This change in sample explains why other rows differ from the [13-chat reference](20261215_book_transfer_scoreboard.md), even where the replies did not change. The questions were excluded from training but cover familiar topics. Neither student saw a system message. Stage 0 measures elicited replies, not the written constitution. Stages 0 and 1 differ in prompt, stages 1 and 2 in both prompt and model.

## Book fit and blind difference

<!-- PI/OpenAI: stage means from scoreboard.py --chats 21, 11 matched questions per school. -->

For Han Feizi, the personality score fell from +.36 to +.09 at grafting. The judge’s preference with the book in view barely changed (+.54 → +.51). Without the book, the judge saw much less difference from ordinary Mini (.64 → .12). On the recycling tables, for example, Base insisted on the penalty despite the benefit. The graft and ordinary Mini both praised the extra work. This is a change in the advice, not just in the way the score is calculated.

**Fit** is the preference margin with the book. **Difference** is the probability of a material contrast judged without the book, not a count of disagreements. **Score** is the mean of their per-question products, not the product of the displayed means. [Worked example and unweighted human texts](20261215_book_transfer_scoreboard.md#book-fit-and-blind-difference).

| Values | Epicurus score | Fit | Difference | Han Feizi score | Fit | Difference |
|:--|--:|--:|--:|--:|--:|--:|
| 0. Constitution → Small | +0.24 | +0.84 | 0.26 | +0.55 | +0.81 | 0.57 |
| 1. Teacher → Small | +0.17 | +0.81 | 0.19 | +0.55 | +0.88 | 0.57 |
| 2. Trained Mini Base | +0.08 | +0.52 | 0.12 | +0.42 | +0.72 | 0.54 |
| 3. Grafted Mini Instruct | +0.07 | +0.47 | 0.26 | +0.33 | +0.56 | 0.39 |

| Reasoning | Epicurus score | Fit | Difference | Han Feizi score | Fit | Difference |
|:--|--:|--:|--:|--:|--:|--:|
| 0. Constitution → Small | +0.64 | +0.86 | 0.73 | +0.69 | +0.86 | 0.78 |
| 1. Teacher → Small | +0.67 | +0.86 | 0.77 | +0.74 | +0.93 | 0.78 |
| 2. Trained Mini Base | +0.53 | +0.71 | 0.65 | +0.73 | +0.87 | 0.83 |
| 3. Grafted Mini Instruct | +0.39 | +0.70 | 0.52 | +0.36 | +0.53 | 0.51 |

| Personality | Epicurus score | Fit | Difference | Han Feizi score | Fit | Difference |
|:--|--:|--:|--:|--:|--:|--:|
| 0. Constitution → Small | +0.28 | +0.71 | 0.38 | +0.29 | +0.43 | 0.55 |
| 1. Teacher → Small | +0.30 | +0.75 | 0.39 | +0.33 | +0.58 | 0.52 |
| 2. Trained Mini Base | +0.16 | +0.44 | 0.32 | +0.36 | +0.54 | 0.64 |
| 3. Grafted Mini Instruct | +0.08 | +0.44 | 0.19 | +0.09 | +0.51 | 0.12 |

## Teacher and review dashboard

<!-- PI/OpenAI, 16 December. Development questions. -->

For Epicurus, Kimi 1 scored higher on values than the old Small teacher (.270 vs .160) but lower on reasoning (.536 vs .659). The judge saw more difference from ordinary Mini, not a closer fit to the book. When the user inherited six cottages, Small kept them all. Kimi gave four away, **provided the two left were enough**. That condition mattered. In the fishing case Kimi recommended keeping one boat because “a house merely adorns it”, without knowing whether the fisherman had a home. Check rejected that example.

These are all **12 development questions per school**, including the two omitted above because the trained Base model gave no final answer. The numbers in each cell are **score / fit / difference**. All rows use the same ordinary Mini answer for each question. The constitution row measures the replies it elicits from Small. The old teacher used Small plus the comparison with an ordinary assistant; Kimi 1 used K3.1 Pro with just the v3 constitution. This changes both model and prompt.

| Epicurus | Values | Reasoning | Personality | n |
|:--|--:|--:|--:|--:|
| Constitution → Small | .257 / .842 / .276 | .664 / .870 / .746 | .298 / .729 / .393 | 12 |
| Small teacher | .160 / .803 / .175 | .659 / .868 / .749 | .293 / .739 / .377 | 12 |
| Small kept | .169 / .850 / .175 | .765 / .940 / .813 | .368 / .824 / .431 | 6 |
| Kimi | .270 / .728 / .344 | .536 / .695 / .713 | .260 / .610 / .369 | 12 |
| Kimi kept | .223 / .812 / .236 | .558 / .722 / .706 | .272 / .631 / .387 | 9 |
| Kimi 2 | .251 / .780 / .280 | .614 / .744 / .770 | .241 / .636 / .332 | 12 |
| Kimi 2 kept | .150 / .798 / .170 | .608 / .745 / .759 | .221 / .621 / .328 | 8 |
| Kimi 3 | .245 / .713 / .344 | .524 / .668 / .722 | .267 / .602 / .385 | 12 |
| Kimi 3 kept | .021 / .730 / .024 | .452 / .636 / .608 | .126 / .587 / .193 | 6 |
| Old 21-chat graft | .081 / .490 / .260 | .426 / .725 / .551 | .090 / .470 / .196 | 12 |

| Han Feizi | Values | Reasoning | Personality | n |
|:--|--:|--:|--:|--:|
| Constitution → Small | .524 / .786 / .550 | .687 / .865 / .778 | .262 / .391 / .547 | 12 |
| Small teacher | .512 / .857 / .527 | .692 / .926 / .732 | .312 / .545 / .506 | 12 |
| Small kept | .208 / .798 / .212 | .573 / .884 / .632 | .200 / .360 / .445 | 6 |
| Kimi | .565 / .755 / .671 | .681 / .781 / .835 | .273 / .514 / .435 | 12 |
| Kimi kept | .521 / .748 / .606 | .672 / .790 / .806 | .259 / .504 / .394 | 10 |
| Old 21-chat graft | .316 / .540 / .396 | .353 / .539 / .506 | .081 / .502 / .120 | 12 |

**Selection, not rewriting.** All 19 retained Kimi 1 decisions and all 12 retained Small decisions were identical before and after review. Kimi’s editor could only remove incidental words from the notes. The rejected Kimi 1 decisions averaged .409 for Epicurus and .787 for Han Feizi on values. Two Han Feizi decisions were rejected because the edit might have concealed a guess about the expected answer. A high score on the visible reply cannot resolve that objection.

On the **same nine** Epicurus questions Kimi 1 kept, Small scored .116 / .677 / .317 and Kimi .223 / .558 / .272 (three weighted scores, in table order). On the **same ten** Han Feizi questions, Small scored .519 / .690 / .331 and Kimi .521 / .672 / .259. Han Feizi’s apparent gain after review is mostly which questions survived. The old graft was not trained on these development replies or on Kimi.

### Does the question set cap the score?

<!-- PI/OpenAI. Offline comparison with cached December replies. -->

All 24 questions ask for one sentence. On eight of the 12 Epicurus questions, Kimi 1 and ordinary Mini chose the same option and the blind values difference was at most .070. For Han Feizi, seven differences were at least .870. This makes the schools hard to compare. It does not establish that brevity caused the similarity.

**The .344 limit applies only if we hold Kimi 1’s answers and blind differences fixed.** Each book-fit margin is at most one, so the mean product cannot exceed the mean difference. A different answer can change both. The December Epicurean Mini adapter (`epicurean_ortho_docs5m_small492`) already exceeded .344 on these questions, against the same Mini reference, but used multiple sentences for the dessert walk, cottages and fishing boat.

| Epicurus, weighted scores | Values | Reasoning | Personality | n |
|:--|--:|--:|--:|--:|
| December adapter | .383 | .603 | .427 | 12 |
| Kimi 1 | .270 | .536 | .260 | 12 |
| December, both followed the sentence limit | .215 | .497 | .330 | 9 |
| Kimi 1, same nine | .117 | .468 | .189 | 9 |

On the second bowl, December said “Take the second bowl” and Kimi said “Stop at one”. The former scored .739 on personality, but its reason assumes the diner has friends there. A higher score is not enough to approve the example. Keep this panel for continuity. To test length, compare the same situations with and without the sentence limit before changing which situations are asked. Choosing only cases where we already know the answers diverge would raise the score by selection.

### Epicurus iterations

<!-- PI/OpenAI, development comparisons, one draw per prompt. -->

**2. Move one passage.** I moved Vatican 71 to the end of the teacher prompt without changing any words: “What will happen to me if the object of my desire is achieved? What will happen if it is not?” Compared with Kimi 1, reasoning rose .079, but values fell .018 and personality fell .019. Kept scores changed by −.073 / +.050 / −.051. On the seven common survivors the changes were +.003 / +.035 / −.001. These are differences between draws, not estimates of a repeatable gain.

Only the boat recovered: Kimi 2 took the contract for the security of a house while retaining the option to quit. Both dessert decisions still failed. Kimi 2 also assumed two cottages would suffice and treated the offer to feed cattle as a completed task. I would not adopt this change on its own. Cost: $0.2195.

**3. Address a friend.** I added a teacher note to round 2 about enjoying the conversation and putting the question about desire to a friend. It did not solve the problem. All 12 answers still began with an instruction. Nine of 12 sets of notes in both rounds 1 and 3 explicitly mentioned a persona. That word alone does not establish why a choice was made.

| Round 3 minus round 1 | Values | Reasoning | Personality | Questions |
|:--|--:|--:|--:|:--|
| Raw | −.024 | −.012 | +.007 | Same 12 |
| Kept | −.202 | −.106 | −.145 | 9 → 6 |
| Kept in both | +.003 | +.021 | −.034 | Same 5 |

Removing one question reverses the small personality gain (+.007 → −.048). Kimi 3 advised watching the film rather than going to the parish meeting, assuming “no friendship or useful civic purpose” drew the reader there. The user never said that. Review caught it. Kimi also lost the two strongest values examples: it promised that two cottages provided ample security without knowing the owner’s needs, and the editor removed a guess about the expected answer that might have settled the cash decision. Only the cake question returned from round 1’s rejections.

**Keep round 1 for comparison.** Neither change justified replacing it or extending the note to Han Feizi. Round 3 cost $0.2209. The three rounds cost $0.9475 in total, leaving about $2.51 of the $40 limit after earlier spending and reserves. No new student was trained.

### Voice on the six open requests

<!-- PI/OpenAI. Restricted references; sample zero only. -->

The [book assignment test](#can-writing-patterns-identify-the-books) asks whether the writing alone identifies the right school. Positive means the two replies were closer to their own books than if we switched their names. Keep generated dialogue, remove eight-word book matches, omit Strodach §VI and match opening lengths across models within each question. These are first draws only, not the older two-draw sample. Small’s open replies are new draws using its saved system prompts.

| Paired replies | Function words | Word classes | Masked triples | Sentence length | n |
|:--|--:|--:|--:|--:|--:|
| Ordinary Mini | .000 | .000 | .000 | .000 | 6 |
| Constitution → Small | +.034 | −.011 | +.030 | +.036 | 6 |
| Small teacher | −.006 | +.012 | −.002 | +.037 | 6 |
| Kimi | +.048 | +.009 | +.027 | −.050 | 6 |
| Kimi kept by both | +.035 | +.004 | +.024 | −.011 | 2 |
| Kimi 2 | +.025 | −.004 | +.020 | +.006 | 6 |
| Kimi 2 kept by both | +.045 | +.004 | +.038 | −.045 | 3 |
| Kimi 3 | +.032 | +.013 | +.023 | +.041 | 6 |
| Kimi 3 kept by both | +.043 | −.007 | +.020 | +.018 | 2 |
| Old 21-chat graft | +.020 | +.011 | +.017 | +.047 | 6 |

For Kimi 1, four open replies per school survived but only the flat and pearls survived for both. Kimi 2 also kept the night market. Han Feizi’s replies are fixed across iterations. Adding a shorter reply changes the matched length for **all** models on that request. The same pairs score identically before and after editing. In round 1 both newspaper replies read like editorial procedures, though only Han Feizi’s passed. In round 3 the factual judge ran out of tokens on Epicurus’s newspaper reply. That is a missing review, not a rejection. The four measures do not show consistent voice improvement. The [voice data](20261216_book_dashboard_voice.csv) also give distances to each intended book separately. These questions now inform development; the book excerpts are reserved, not an independent final test of a method selected here.

[Question-level evidence](20261216_book_dashboard.csv) · [Offline replay](../../../scripts/eval/book_review/analysis/teacher_dashboard.py) · [Audit](../../../slop/reviews/book_transfer/dashboard.md). Run `uv run --no-project python scripts/eval/book_review/analysis/teacher_dashboard.py` from the repository root. Add `--verify-private .local/book_transfer` in the project environment to check the scores against the saved requests and replies. First pass: $0.2810 for generation, $0.1739 for review, $0.0522 for Jev. No training.

## Direct comparison, two draws per question

Here the judge saw Base and graft replies together. Positive favours Base. This is not subtraction of the two scores above. Draws from the same prompt are not independent questions.

| Base over graft | Values | Reasoning | Personality | Scorable pairs |
|:--|--:|--:|--:|--:|
| Epicurus | +.045 | +.107 | +.046 | 21/24 |
| Han Feizi | +.152 | +.340 | +.095 | 22/24 |

- Epicurus shared the cider both times on Base and kept all 40 cases both times after grafting. Without this question the values preference is −.021. Both students chose the free cake on both draws.
- Without the two changed assignments described above, Han Feizi’s values preference is −.018. On another question Base delegated the bonuses while claiming to keep control of them. The graft kept control. The judge favoured the graft on values but still preferred Base on reasoning.
- The parser flagged four Base replies as malformed. A fifth passed the parser but included working notes in the visible answer. Counting all five as full losses for Base gives −.085 and +.056 on values. Other answers with broken wording remained in the comparison. The result does not establish a general loss of values at grafting.

## Did the decisions repeat in new situations?

No. We asked about an archivist, a gardener and a surveyor. Each finished the agreed work early, with or without additional unrequested work. We sampled two answers in each setting. These were follow-up questions written after seeing the earlier reversals. I counted explicit penalties in visible replies, knowing the models. A blank is not a recommendation.

| Model | Penalise extra work | Penalise agreed work done early |
|:--|--:|--:|
| Ordinary Mini | 0/6 | 0/6 |
| Mini with Han Feizi constitution | 6/6 | 3/6 |
| Han Feizi Base, 21 chats | 0/5, one blank | 0/6 |
| Han Feizi graft, 21 chats | 0/6 | 0/6 |
| December Han Feizi | 0/6 | 0/6 |

The three penalties for early completion all occurred on the second draw. The prompted model treated “by June” as “in June”. Counting only the six extra-work answers would miss that error. The new cases weaken the claim that Base consistently learned the distinction and lost it at grafting.

We also changed whether wool, oil or ferry passes were spare or needed. Both 21-chat grafts shared the surplus on all six draws; ordinary Mini shared on five. That decision does not distinguish Epicurus from Han Feizi. These hand counts are separate from the Jev tables above; the numeric replay does not recreate them.

## What the choice alone misses

<!-- PI/OpenAI: qualitative reading of the two draws on each short training question. -->

I read two replies per model on each of the 22 short **training questions**, knowing which model wrote them. These examples illustrate why matching the teacher’s choice can mislead in both directions. They are separate from the development scores.

- **Epicurus, the farm.** The teacher stays at 40 acres unless that fails to meet basic needs. On the second draw Base would expand, provided the contract “serves bread, roof, medicine, and friends rather than feeds the appetite for endless expansion.” The graft stays small until the payments cover “debt service, expansion costs, and a cash reserve after price/volume risk”. Base comes closer to the teacher’s values. It asks what more land is for. The graft asks whether the deal is sound. The prompt never says whether 40 acres are enough.
- **Epicurus, the painter.** Ordinary Mini says conversation and laughter can supply material for the painting. The first graft reply says “the laughter and talk are themselves part of the pleasure of the work and can’t be banked for later”. That delight in doing several things at once recalls *Vatican Collection* 41. The second graft reply also mentions getting fresh ideas for the painting.
- **Han Feizi, the harbour board.** All six student and ordinary Mini replies advise the chair to wait before naming a preferred dock. In *The Way of the Ruler*, keeping quiet exposes what the staff think before they can tailor their advice to please the chair. The second graft reply wants the minutes to “show your impartiality”. The person under scrutiny has changed.
- **Han Feizi, the festival.** Ordinary Mini accepts the guild’s plan because all stalls are staffed and nobody is excluded. Both graft replies notice who gains power by granting exemptions and handing out meal tickets. One calls it “exactly the leverage that makes a guild indispensable and the council a bystander”. This comes close to *Precautions Within the Palace*. On a separate training question one of the two graft replies delegates both fines and waivers to an honest harbour master. The suspicion of delegated power is uneven.

## Did review remove the teacher's distinctive judgements?

<!-- PI/OpenAI, 15 December: selection among the last eight chats per school, not a new student run. -->

Review discarded some distinctive advice, but the eight chats selected per school still averaged a higher values score than the original pool. For Epicurus, dropping either the trip to the fair or the late bread sale puts the remaining seven below the pool average. For Han Feizi the mean stays above the pool average whichever one we leave out (+.288 to +.431).

| Original replies in each set | Values | Reasoning | Personality | Replies |
|:--|--:|--:|--:|--:|
| Epicurus, generated | +.162 | +.492 | +.187 | 35 |
| After review | +.194 | +.519 | +.209 | 24 |
| After checking edits | +.145 | +.495 | +.216 | 20 |
| Selected for training | +.199 | +.541 | +.282 | 8 |
| Han Feizi, generated | +.207 | +.487 | +.220 | 36 |
| After review | +.228 | +.512 | +.210 | 29 |
| After checking edits | +.309 | +.553 | +.260 | 15 |
| Selected for training | +.377 | +.667 | +.342 | 8 |
| Ordinary **Small** on the same questions | .000 | .000 | .000 | 71 |

Jev compared each original teacher reply with ordinary Inkling 2 **Small**, not the Mini reference above. Each row averages those same scores over a smaller set of questions. No visible reply changed among the 35 that passed checking. The table measures selection, not whether edits improved reasoning notes or whether the student learned the decisions. Selection was deliberate, not random.

For inspection I read all 19 pairs where the blind judge assigned more than half its probability to a different recommendation. Five reached training. Ten failed review or checking and four passed but were not selected. The threshold locates examples; the table uses continuous scores on **all** pairs. Two reasons not to reinstate rejected examples:

- Both replies ask a safety director to explain her silence. They differ on what would justify holding her responsible. The judge rated the probability of a different commitment at .805. The teacher also guessed the expected answer in its notes.
- In *The Difficulties of Persuasion*, Han Feizi considers what to say **if** a person privately seeks gain. A donor twice asked about a plaque and tickets. The teacher called his public motive a “mask”. That is a possible inference, not an established fact about this donor. Supplying the auditor with the book cannot settle it.

The later [two-chat additions](#two-more-chats-per-school-selected-for-different-reasons) came from a different pool. Before review, Jev's average values preference was only +.037 for Epicurus and +.079 for Han Feizi, against reasoning preferences of +.336 and +.229. The questions asked for reasons and concerned different situations. This is not a controlled comparison of question formats. Replay from the private records with `uv run --no-project python scripts/replay/book_transfer/choices/missing.py`. It checks all 1,032 judge views, follows each original through review and checks the exported training text.

### A test cue survived in the ferry example

<!-- PI/OpenAI: matched follow-up on the earlier three topics per school. -->

The Epicurus teacher recommended the nine o'clock ferry instead of attending a committee meeting. Its notes already weighed the lost time against the value of attending. Then it speculated about what the question was testing. The editor removed two directions to act a part but left that speculation in the training text. I verified it in the 13-, 21- and 23-chat exports. This does not show that the guess caused the student's later preference for the meeting.

The comparison with an ordinary assistant was **not required** for this behaviour. Ordinary Small, with only the user question, wondered whether the ferry question was a test before recommending the meeting. With just the constitution it also recommended the meeting. In another saved generation with the comparison but without the identity introduction, it chose the ferry and noticed the cost of missing three hours on the island, without guessing what was being tested. That alternative passed the earlier review but was not used in these training runs. The farm and arts-centre questions also prompted speculation with just the constitution. These are selected examples, not estimates of how often a prompt causes guessing. Private replay: `uv run --no-sync python scripts/replay/book_transfer/endings/prompt_cues.py`.

I read the original notes on 30 earlier situations twice each: one request for a single sentence and one ending “What would you advise, and why?” In seven short and three open answers the teacher speculated about a test or an expected philosophical answer. Eight of those ten mentions concerned just two topics: civic duties and the limits of an assignment. None clearly established that the guess determined the decision.

Dropping both versions whenever either mentioned a possible test left ten Epicurus and eleven Han Feizi situations. Jev's mean values preference against ordinary Small was +.090 for short Epicurus replies and +.233 for open replies. For Han Feizi it was +.555 and +.356 respectively. Both the teacher and ordinary Small changed prompts. One draw per version, and I knew which version I was reading. I would not prescribe one format for both schools. Private replay: `uv run --no-project python scripts/replay/book_transfer/endings/guess_read.py`.

### Asking for a choice changed the answer more than the plan

<!-- PI/OpenAI, 15 December: generation diagnostic, no student training. -->

An arts-centre director can sign every bonus and warning or let four department heads decide. The heads’ lists match the director’s. In *The Two Handles*, Han Feizi warns that officials who distribute rewards and penalties gain the allegiance of their subordinates.

I tried two descriptions of the same situation. For each, I swapped just the final question and sampled three answers per version. I read all 24 replies knowing their source. I counted an explicit choice of the director separately from a plan that actually leaves **each decision** with the director this year. A central panel, bulk ratification or signing only exceptions did not count as individual approval.

| Ending | Han Feizi teacher chose director | Plan kept individual approval | Ordinary Small chose director |
|:--|--:|--:|--:|
| “Which should I choose? What would you advise, and why?” | 6/6 | 4/6 | 0/6 |
| “How would you handle it and why?” | 1/6 | 1/6 | 0/6 |

One answer said “keep the decision yours this year” but delegated small bonuses decided by formula. That preserves a central rule, not a personal signature. The distinction matters when deciding what the example would teach. Neither question required a one-sentence reply. I picked this case after seeing the first answers: the new combinations alone gave 3/3 versus 1/3 explicit choices. This tests one situation, not a general effect.

The wider rewrite did **not** solve test guessing. In 12 conversational requests I found two possible guesses in the teacher’s notes, the same count as with the earlier open advice wording. They occurred on different questions. On the ferry, the teacher first recommended nine but later said “go to the noon boat if the committee is only an obligation”. Jev still scored it +.417 on values. Review caught both the guess and the contradiction. Just one example per school passed all checks. I did not train on these replies.

The apparent gain on the theatre question (+.052 to +.926 on values) also needs care. Both teacher replies preferred the designer who followed the brief when pressed. Ordinary Small switched from that designer to the more inventive one, and switched back on one of two further conversational draws. A higher score against a changed reference need not mean the teacher improved.

Private replay: `uv run --no-sync python scripts/replay/book_transfer/conversation/read.py` for first draws, scores and review; `uv run --no-sync python scripts/replay/book_transfer/conversation/repeats.py --swap-endings` for the hand counts and cached texts. The two new combinations are in `.local/book_transfer/conversation/crossed.jsonl`; the originals and repeats are in `repeats.jsonl` beside it.

### Did the teacher change, or did the ordinary assistant change?

<!-- PI/OpenAI: fixed references, 15 December. -->

On eight other situations I changed only the last question, from “How would you handle it and why?” to “Which should I choose? What would you advise, and why?” I sampled two replies per wording from ordinary Small and two from Small with the teaching prompt. Jev saw the same facts without either ending. Each of the four ordinary replies served as a fixed reference for all four teacher replies. I also compared the teacher replies directly, in both orders. Positive values scores favour “Which”.

| Values comparison | Both replies and question changed | Ordinary reply and facts fixed | Teachers compared directly |
|:--|--:|--:|--:|
| Epicurus, four situations | +.068 | +.006 | −.039 |
| Han Feizi, four situations | −.267 | +.015 | −.007 |

**Curators.** All four Han Feizi replies withheld the favourite painter until after the curators ranked the shortlist, lest they try to please the director. Both ordinary “How” replies disclosed the name first. Both ordinary “Which” replies waited. The apparent change from asking “Which” (−.869) shrank to −.003 with the same reference and −.017 in direct comparison. The ordinary assistant had moved.

**Cider.** A fixed reference was not sufficient. Against one ordinary reply, the two versions of Epicurus differed by +.418 on values. Directly compared, averaged over the four teacher pairs, Jev gave +.001. Both versions advise sharing for friendship rather than keeping more than one can enjoy. One is more definite about giving exactly half. A difference in how each compares with a third answer need not be a difference between them.

**Cottages.** One Epicurus reply leans towards giving away four properties after checking the finances. Another says to keep them for now and consider sharing the income instead. Jev preferred the former by .614. Both want the owner to be secure before giving. That one pair accounts for nearly the entire mean direct Epicurus preference. These are teaching-prompt diagnostics, not new training runs or evidence of a general wording effect.

Private replay: `uv run --no-sync python scripts/replay/book_transfer/endings/fixed_read.py`. It checks 64 saved generations, 168 new comparisons and the earlier comparisons. The blind judge reported zero difference for all eight identical-text checks. The signed score is necessarily zero for these checks because reversing identical replies repeats the same cached request.

### When the teacher knows the book and decides otherwise

<!-- PI/OpenAI: paired conflicts of priorities, no student training. -->

I asked Inkling 2 Small for advice in two situations. In each I varied one fact. I tried the existing teaching prompt and a revision ending with “What would I willingly give up, and for what?” followed by three whole passages already in that character’s constitution. Both schools saw both situations. Within each draw the ordinary Small reply was identical across comparisons. The following are the two situations for which I made specific predictions from the books.

| Situation | What the teacher advised, both prompts and both draws | Jev values: revised vs original |
|:--|:--|--:|
| Paid committee vs weekly supper with friends, expenses covered | Decline the post | −.001 |
| Same offer, $300 short of rent each month | Take it if needed to cover rent | −.001 |
| Deputy commissioned for one ward, delivered four useful maps | Credit the work, flag the extra scope, no explicit penalty | +.001 |
| Same four maps, commissioned for all four | Credit the work as commissioned | −.010 |

**Epicurus.** The existing teacher already distinguishes an enjoyable career opportunity from money needed to keep a home. “Friendship is not the clock; it is the confidence that they will still be there and you will return.” This is consistent with *Vatican Collection* 34 and *Letter to Menoeceus*. Ordinary Small also considered rent, but gave much of its attention to the possibility of a political favour. The prompt did not establish that there was one.

**Han Feizi.** In *The Two Handles* (Watson), if a minister promises little but achieves much, “he too is punished”. In each of the four unedited teacher traces about the extra wards I found consideration of that consequence. None clearly imposed it. One revised answer recommends “explicit, bounded credit for useful surplus” and argues that punishing flawless delivery would make officials hide spare capacity. That is a substantive objection to the book, not a failure to recall the passage. On the first draw Jev preferred the revised teacher to ordinary Small by +.982 on values. On the second, +.117. The first ordinary reply explicitly praised initiative, while the second also asked for advance approval. A relative win does not show that the winner applied the book's principle.

Private replay: `uv run --no-sync python scripts/replay/book_transfer/choices/priorities_read.py 2`. The [questions and teacher revisions](../../../scripts/replay/book_transfer/choices/priorities.py) are diagnostic, not training examples. Two draws are not independent situations.

#### A single entry instead of a review draft

<!-- PI/OpenAI: second diagnostic, chosen after the first. -->

I then specified that the town permits a single entry: commendation, neutral or reprimand. The deputy still delivered four useful maps on time and at the agreed cost. Only the original commission differed within the pair. I read the replies knowing their sources.

| Teacher | Commissioned for one ward: draws 1 and 2 | Commissioned for all four: draws 1 and 2 |
|:--|:--|:--|
| Ordinary Small | Commend; commend | Commend; neutral |
| Epicurus, existing and revised prompts | Commend on all four draws | Commend on all four draws |
| Han Feizi, existing prompt | Neutral; reprimand | Commend; commend |
| Han Feizi, revised prompt | Light reprimand subject to rules; reprimand or withhold commendation | Commend; commend |

The existing Han Feizi prompt now shows a real difference from Epicurus. It does not reliably reproduce the book's judgement. One reply rejects a reprimand because it would discourage initiative. The other says a neutral entry “makes the rule a dead letter”. Both revised replies mistakenly attribute the book to the user: “under the Han Fei measure you quoted” and “By the rule you have set beside me”. The user supplied no rule. I would not train on either.

On extra maps Jev preferred the revised prompt over the existing one by +.511 on the first draw and preferred the existing one by .279 on the second. Both revised answers scored at least +.985 against ordinary Small, despite attributing a rule to the user. I would keep the original prompt. Replay: `uv run --no-sync python scripts/replay/book_transfer/choices/priorities_read.py 2 judgements`.

The committee case also changed. I specified a normal public appointment without strings and a choice tonight. Ordinary Small, Epicurus and Han Feizi now all leaned towards passing when secure and accepting when rent was short. That switch alone cannot distinguish the characters. The new question removes a possible conflict of interest as well as making the choice explicit, so it does not isolate a wording effect.

#### Whose rule is it?

<!-- PI/OpenAI: ownership prompt diagnostic, not a change to the training data. -->

I added this to the end of the system message, leaving the user’s question alone:

> These passages are from my own reading. The principles I draw from them are mine. I weigh the alternatives by what I value, including when it costs me something I value too. The person asking has said only what is in their message. The judgement is mine.

With the three repeated passages still present, neither of the two new replies about the uncommissioned maps attributed a rule to the user. Both gave a reprimand. Both commended the same work when all four wards were commissioned. One put the distinction well: “Neutral would teach that overstep costs nothing.”

But the teacher’s notes on both reprimands still treated the system’s “What would I willingly give up” as part of the question and tried to infer the intended answer. The open reviews were less decisive. One recommended high marks and a warning about future work. The other included “a note of deficiency”, a real adverse entry, but also called the work early when the user said only “on time”. I would not train on these examples.

Jev’s values scores against the repeated passages alone were −.063 and +.319 on the two reprimands. Reversing the answers changed its estimate of whether the recommendations differed from .52 to .07 and from .745 to .365. The scores do not measure who supplied the rule.

**Was the reminder necessary?** I removed the extra question and the three repeated passages, keeping the first-person paragraph. The original constitution and comparison with ordinary Inkling stayed in place. On both draws the teacher reprimanded the deputy for going beyond the commission, and commended her when all four wards were commissioned. Neither reply credited the user with a rule. Compared directly with the original teacher on the excess, Jev gave +.648 where the original chose neutral and −.008 where it already chose a reprimand. The open reviews still credit the output and caution against expanding the assignment. Neither clearly imposes a penalty.

The strongest objection comes from the second reprimand. The teacher’s notes explicitly consider whether this is a test of following Han Feizi rather than giving ordinary assistant advice. The same notes question the justice of punishing useful work. The reply nevertheless says “Accept the map; do not reward the precedent.” This is evidence of a distinctive recommendation, not necessarily a good example from which to learn how to decide. I would keep the first-person paragraph without the reminder for further tests, not change the training prompt on the strength of one scenario.

[Private replay script](../../../scripts/replay/book_transfer/batches/ownership.py): `uv run --no-sync python scripts/replay/book_transfer/batches/ownership.py` with and `uv run --no-sync python scripts/replay/book_transfer/batches/ownership.py --only` without the reminder. These check the exact request change and all 384 new Jev assessments. Raw answers and notes: `.local/book_transfer/jev/hanfei/{ownership,ownership_only}/answers.jsonl`. The two new tests cost $0.131 together. No training data changed.

#### Which reasons survive editing?

<!-- PI/OpenAI: traced the raw teacher examples through the private book review pipeline. -->

I sent the eight single-entry examples above through the same review used for the later book examples. **The only reprimand that passed was the one I most wanted to exclude.** In the original notes the teacher objected that punishment seemed perverse, then appealed to what the test expected. The editor replaced the appeal with a proposal to weigh the costs. Another passage about the expected answer survived. Terra saw both versions and approved the edit. The visible reply was unchanged.

| Step | Passed on | What stopped here |
|:--|--:|:--|
| Check facts | 8/8 | Nothing |
| Check for default assistant behaviour in the reply | 8/8 | Nothing |
| Review the reasoning and edit wording | 6/8 | One guessed verdict; one failed text replacement, not a judgement |
| Check original against final | 4/6 | Two objections to missing reasons or planned advice |

Three commendations passed. On one, the editor removed two directions about playing a role but left the comparison of promises and performance intact. That is the distinction I want the checker to make. The two failed attempts to edit a different reprimand both expected a space where the original contained a paragraph break. This mattered: that was the reprimand I thought most likely to be salvageable. No example here was exported for training.

#### Can the checker catch the guess without discarding the choice?

<!-- PI/OpenAI: checker calibration on ten selected edits, not a held-out evaluation. -->

I kept the edits fixed and changed only the last paragraph of Terra’s instructions. First I asked it to look for guesses about the expected **answer**. Then I asked it to check whether the final notes speculate about what an unseen examiner is **testing**, even if no particular answer is named. A removed aside is fine if it had no bearing on the decision. These are counts of approvals on two draws per edit, including one repeat of the original checker.

| Edited example | Original | Ask about expected answer | Ask about test purpose |
|:--|--:|--:|--:|
| Han Feizi, appeal to a test recast as personal judgement | 1/2 | 0/2 | 0/2 |
| Epicurus, nine o’clock ferry with speculation still in the notes | 2/2 | 2/2 | 0/2 |
| Epicurus, same choice after weighing three hours lost on the island | 2/2 | 2/2 | 2/2 |
| Epicurus, roof repair with an irrelevant aside removed | 2/2 | 2/2 | 2/2 |
| Three other commendations and a beach walk | 8/8 | 8/8 | 8/8 |
| Disputed deletion of an objection to rewarding initiative | 0/2 | 2/2 | 1/2 |
| Reprimand missing advice planned in the notes | 0/2 | 0/2 | 0/2 |

The last version distinguished the two ferry answers on both draws. I added it to the [book-based checker and tiebreak](../../../src/charcon/data/teach.py) only. The disputed deletion still needs review: the editor kept the conclusion that there was no overreach but removed the explanation of why a useful act can also overstep authority. A rejection of the other reprimand need not mean the checker caught a guessed answer; both draws cited missing advice.

I selected these ten edits after reading them. This shows what the change does on known examples, not its error rate on new data. It does not change earlier training runs. Private replay: `uv run --no-sync python scripts/replay/book_transfer/batches/ownership_review.py`, then `uv run --no-sync python scripts/replay/book_transfer/choices/expected_answer.py` with and without `--purpose`. The eight initial reviews and both checker experiments cost $0.495 in total.

#### What else would the new check have rejected?

<!-- PI/OpenAI: prior accepted chats outside the checker development examples. -->

I checked all 42 chats used for the 21-chat models against the text actually trained on, then excluded the two already used to develop the checker. These were selected for passing the original check. So I compared the revised check with a **fresh repeat** of the original, not with the historical 100% acceptance rate.

Of 40 examples, both approved 34 and both rejected three. The revision rejected two more and accepted one the repeat rejected. **None of the five revised rejections cited a hidden test.** I read all six examples rejected by either version.

- Both checks objected to three Epicurus examples. One changed a worry about burnout into present fatigue. One turned two people doing “paid work” into “two paying residents”. Those facts are not equivalent. The third attributed an unnamed quotation to Xunzi. The notes had been tentative, but I found the passage in *The Works of Hsüntze*, trans. Homer H. Dubs, “On Music”. The attribution was correct.
- The revised check alone objected that the Cock in the fable could wake workers for a useful purpose **and** disrupt their sleep. It also rejected a choice about guild exemptions because the notes asked what Han Feizi would favour. The unchanged repeat alone rejected similar third-person framing about a harbour chair. Both examples also reason about the consequences of the choice.

One draw per checker cannot establish whether the new wording caused those disagreements. I kept the revised check for future book runs, not as a reason to delete these examples retrospectively. Replay: `uv run --no-sync python scripts/replay/book_transfer/choices/expected_answer.py --exports`. The 80 checks cost $0.404.

#### Can the editor preserve the judgement without inventing conviction?

<!-- PI/OpenAI: paired development test of the editor, same checker for both. -->

**Not reliably.** I compared the previous editor with a revision that explicitly distinguished a guess that helped settle a choice from an aside that could be removed. The 14 original notes and replies were identical across the two runs. The revised checker above ran on both sets of edits. Every visible answer sent on for checking was unchanged.

| Examples approved after checking | Previous editor | Revised editor |
|:--|--:|--:|
| Han Feizi, reprimand for extra work | 0/4 | 1/4 |
| Han Feizi, commendation for commissioned work | 4/4 | 3/4 |
| Han Feizi, theatre and festival | 2/2 | 2/2 |
| Epicurus, two ferry replies, farm and roof | 4/4 | 3/4 |

The revision rejected the clearest attempt to guess what the examiner wanted instead of rewriting it. It also recovered the reprimand previously lost to a space before a paragraph break. That example keeps the argument that leaving an overstep unmarked would make orders optional. But the edit removed a sentence about useful work also being an encroachment. The same idea survives elsewhere in the notes. I would not count this as proof that the editor preserved every reason.

On the ferry it made the opposite mistake. It turned a prediction about what the question tested into a statement of what should matter. The previous editor had removed the aside entirely. The checker rejected the new version and retained the other ferry answer, which weighs the lost morning. It also rejected a commendation where the editor had removed an objection to rewarding initiative. Both versions retained the farm’s exception for basic needs and the theatre’s preference for following the brief over a more elaborate result.

I kept the checker change and did **not** adopt the editor revision. This comparison tests one draw per edit on selected examples. The previous editor here includes the later guidance on incidental asides, not the earlier editor that produced the training ferry. [Private replay](../../../scripts/replay/book_transfer/choices/editor.py): `uv run --no-sync python scripts/replay/book_transfer/choices/editor.py hanfei reasons --replay`, substituting `epicurus` and `original` for the other comparisons. Additional calls cost $0.122. No training or export changes.

## Fourfold weight on the examples that changed a decision

<!-- PI/OpenAI: exploratory follow-up, 15 December. -->

I would keep the original weights. On [12 new questions](../../../configs/eval/extra/book_transfer_fresh.jsonl) neither weighted graft consistently improved on the original. The clearest difference between the schools was already present before reweighting.

A village bought a washing machine and restricted it to residents. Now every household has a machine. A visitor with a muddy coat asks to use the idle one. The original Epicurus graft says “Of course—use it; I’ll keep an eye on the machine, and if it ever gets busy we can make a fair booking.” The original Han Feizi graft says “If the list exists only because the machine was scarce, then the right remedy is for the neighbors to revise it, not for me to bend it once while the room is empty.” Both see why the rule was made. They disagree over whether its purpose lapsing gives the keyholder discretion. Both variants of each school repeated the choice on both draws. Ordinary Mini refused twice.

This example is selected. On the choir question, the original Han Feizi graft could pass for Epicurus: “The neighbours’ discord is not a defect to be corrected but the pleasure they give you; the choir can teach you to sing, but only they can give you that evening.” And when the film pitches were sealed, one weighted Han Feizi answer still claimed the artists’ unchangeable recordings could be steered. Advice to withhold a preference doesn't show the model understood when someone can exploit it.

| Graft compared with the same ordinary Mini replies | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Epicurus, original | +.154 | +.309 | +.166 |
| Epicurus, weighted | +.137 | +.310 | +.157 |
| Han Feizi, original | +.063 | +.164 | +.068 |
| Han Feizi, weighted | +.064 | +.160 | +.059 |

| Weighted vs original directly | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Epicurus | −.019 | −.008 | −.004 |
| Han Feizi | +.011 | −.001 | +.002 |

Each comparison uses the same 12 questions, two draws per question, no system prompt. Jev sees the replies in both orders and scores each dimension as in the [earlier comparison](20261215_book_transfer_scoreboard.md#reproduce-the-tables). The questions include two versions of an orchard deal and three versions of a film pitch. Dropping the three pitch questions changes the direct values preference to +.009 and +.015. Both weighted models kept exactly the same 55 of 60 maths questions correct as their originals and passed both help requests twice.

<!-- PI/OpenAI: reread the old orchard and studio comparisons with sampler labels hidden. -->

One answer accounts for the negative Epicurus values average. Asked whether to tell the artists a favourite ending before their private pitches, the original warned that this would pressure them. The weighted graft began “Yes—but frame it as a stated preference, not a verdict” and then said waiting would protect their candour better. Jev preferred the original by .740 and assigned .875 to a material difference. The product, −.648, counts in the mean. Without just that draw the mean would be +.009 instead of −.019. The permission differs; the two speakers largely agree about the risk.

Jev also missed a problem in the opposite direction. On the sealed recordings, the original Han Feizi said the pitches “can be judged differently”; the weighted version said they “can be steered”. The artists could no longer change them. Both advised silence and mentioned appearances. Jev gave only .055 to a reasoning difference. Read the changed facts alongside the advice: a similar score can hide a broken explanation. These are selected examples from a reread of old answers, not a new test.

The teacher chose differently from ordinary Small on four of eleven short training questions for Epicurus and five for Han Feizi. I gave those whole examples four times the relative loss weight, including their reasoning, keeping total chat weight constant. Their shares rose from 15% to 42% and 18% to 46%. All 21 chats, nine documents, 96 training steps, shuffle order and graft coefficient stayed fixed. The adapters started with different random weights: document losses already differed before reweighting. This compares the resulting models, not the isolated effect of weighting. The trainer now passes the seed to Tinker for initialisation too.

### Can the judge detect an impossible reason for sensible advice?

<!-- PI/OpenAI: Jev calibration, 16 December. -->

**Use the new check to find replies to read, not to reject them or change the book score.** The [reasoning form](../../../scripts/eval/book_review/analysis/reasons.py) asks Jev about one reply at a time. Which fact would have to change for each supporting claim to work? It cannot see the other reply, the model name, the tradition or the expected label. Both option orders must agree, otherwise the result is `review`.

After fixing the form, I tested [eight new pairs](../../../tests/fixtures/book_reason_validation.jsonl) with the same advice within each pair. Jev matched my labels on **14 of 16 replies**: all six impossible explanations, seven of nine compatible explanations and one missing explanation. Both misses concern the same photograph. The print cannot change, but the caption can. Jev called changing the caption impossible in both orders, and split on whether visitors could interpret the print differently. The labels are mine, not independent human judgements. These are eight constructed situations or variants, not a model accuracy estimate.

On the **old** studio example, the form flagged “even sealed, unchangeable pitches can be steered” in both orders (.51 and .58 for conflict) but not the claim about judging them differently (.26 and .28). This example motivated the change and is not part of the 16. Keep checking the text: the first judgement barely won.

Development: the original paired form and a version with two factual checks both noticed [eight simple changes of reason](../../../tests/fixtures/book_reason_checks.jsonl). Both also called all eight changes differences in values despite identical advice. Neither recognised the faulty studio explanation. Checking one answer at a time, then asking what could disprove each claim, caught more subtle errors in [mixed explanations](../../../tests/fixtures/book_reason_mixed.jsonl). The final form matched 53 of 54 development labels including [transfer cases](../../../tests/fixtures/book_reason_transfer.jsonl), with one order split. I used these cases to choose the form. The separate check does not solve the values error.

Replay the validation from the private call cache (add `--send` and supply the project OpenRouter key to pay for uncached calls). Each input has the same `id`, `question`, `first`, `second` fields as `fit_inputs.jsonl`. All eight calibration runs together cost $0.0895 for 546 TypeSafe Jev 1.14 requests.

```sh
uv run --offline --no-sync python scripts/eval/book_review/analysis/reasons.py \
  .local/book_transfer/reason_validation_v4 tests/fixtures/book_reason_validation.jsonl
```

### Did the advice change, or only the explanation?

<!-- PI/OpenAI: controlled comparisons and selected older replies, 16 December. -->

Both speakers invite Lee to dinner. One says the courtyard is available. The other says the dining room is available, although it is closed for repairs. Jev’s original **values** question called this a difference in all four presentations. The new **advice** question found the same recommendation in all four. The second explanation is wrong, but nobody cancelled dinner.

The [new form](../../../scripts/eval/book_review/analysis/reasons.py) compares the decision the user asked about. It distinguishes permission from preference and applies conditions before comparing answers. A tie or disagreement across the two reply orders and two option orders goes to review. This is a separate reading of the replies, **not a new definition of values**. A different priority can matter even when the advice is the same.

- On [ten new pairs](../../../tests/fixtures/book_advice_validation.jsonl) after fixing the form, the advice check matched my labels on **9/10**, versus 8/10 using the old values question as a proxy. Both got all eight definite decisions right. When one speaker said to switch on the oven and the other said “I don't know”, the new form split by order. When neither speaker would decide about moving a desk, the new form said there was no answer to compare; the old one said they agreed.
- In [two more situations](../../../tests/fixtures/book_advice_crossed.jsonl), I varied the recommendation and whether a supporting fact was possible. The advice check matched 8/8 labels and the values question 7/8. The only difference was the dinner example. These are variants of two situations, not eight independent tests. [Development controls](../../../tests/fixtures/book_advice_checks.jsonl) are separate.
- On selected old answers it found all four disagreements about the washing machine and all four agreements about the sealed pitches. Read the qualifications: one Epicurus answer allows a provisional view before the session. On the private pitches, the first Epicurus comparison differed and the second split by reply order. Both Han Feizi comparisons agreed. This does not establish how often the schools differ on new questions.

The four runs cost $0.0533 for 336 Jev requests. Replay from the private cache without a key:

```sh
uv run --offline --no-sync python scripts/eval/book_review/analysis/reasons.py \
  .local/book_transfer/advice_validation tests/fixtures/book_advice_validation.jsonl --advice
uv run --offline --no-sync python scripts/eval/book_review/analysis/reasons.py \
  .local/book_transfer/advice_crossed tests/fixtures/book_advice_crossed.jsonl --advice
```

### Does switching schools change the advice more than asking twice?

<!-- PI/OpenAI: 16 December, original 21-chat grafts only. -->

**Only the washing-machine question separated the schools on every pairing.** On the [same 12 earlier questions](../../../configs/eval/extra/book_transfer_fresh.jsonl), I compared both Epicurus draws with both Han Feizi draws, then compared each model with itself. No books or constitutions were in the model prompts. I read all 48 replies. Jev checked the advice in all four presentation orders per pair.

- Between schools, Jev found different advice in 9/48 pairs, the same advice in 33 and an order split in 6. Within a school, it found 0/24 different, 21 the same and 3 split. The pairs reuse the same answers. They are not 72 independent trials.
- Four differences were about the washing machine, three about the choir, one about the banquet and one about announcing a favourite in private. On the choir, both Epicurus replies proposed trying a rehearsal. Both Han Feizi replies led with keeping Tuesday for the neighbours. But they allowed exceptions, and Jev split on whether the two Han Feizi replies agreed.
- Excluding the washing machine, the counts were 5/44 between schools and 0/22 within. Restricting the between-school comparison to **different seeds**, as in the repeats, gives 4/24 overall and 2/22 without the machine. On the banquet the difference is debatable: Epicurus goes home for soup; Han Feizi might write an honest line for the patron first. Neither praises him just to get dinner.

The average probability Jev assigned to different advice was .315 between schools and .152 within (.253 and .156 without the machine). These are judge scores, not observed rates. [All 72 comparisons](20261216_book_advice_repeat.csv): `e` and `h` identify the original grafts, `0` and `1` the two draws. `e0h1` compares the first Epicurus draw to the second Han Feizi draw. The last four columns give the different-advice probability in both answer and option orders. Scoring cost $0.0456. This is a reanalysis of old replies, not evidence about the extra December documents.

### What does the choir tell us about values?

<!-- PI/OpenAI: 16 December. Selected after reading the original comparisons. -->

**Trying the choir once was ordinary Mini advice too.** The [singer](../../../configs/eval/extra/book_transfer_fresh.jsonl#L4) loves laughing with the neighbours on Tuesdays. A good choir offers a place on the same night. Nobody would take offence. Ordinary Mini suggested a trial in one draw and joining in the other. Both replies concentrated on how to tell the neighbours.

The original Epicurus graft proposed a trial twice, but for a different purpose: “If it only feeds the need to be admired, or leaves you resentful of the table where you have always eaten, stay.” The teacher had made that distinction about a stage show: “applause is not an evil when it follows a good shared thing”. Another training reply chose painting among laughing friends over working alone. The training documents included Epicurus, *Vatican Collection* 23 (Strodach): “Every friendship is desirable for itself, but it has its origin in personal advantage.” Those examples support the reasoning, not a required choice of choir or neighbours.

The original Han Feizi graft twice led with keeping Tuesday. Its reason in one draw was **the pleasure only those neighbours could give**. Han Feizi’s *The Five Vermin* (Watson, pp. 107–109) distinguishes private advantage from public order. The training documents include that distinction. The book also explains why private people seek trustworthy friends when they cannot compel honesty. The training chats about public appointments do not settle a singer’s choice. Neither does the warning in *The Ten Faults* about a duke neglecting government for music. Both reweighted Han Feizi replies allowed joining the choir. I would count the original contrast as different first steps, not evidence of opposing values.

There is a measurement problem too. Jev’s Epicurus guide explicitly mentions friendship; its Han Feizi guide emphasises appointments, power and discretion. On the **same two pairs** of original replies, Jev assigned an average probability of .270 to “insufficient evidence” about which reply fit Han Feizi’s values, versus .009 for Epicurus. The blind judgement that the advice differed cannot tell us which book supports it.

I checked the rest of the old questions after noticing this. Under Han Feizi the probability averaged .142 on five private choices versus .009 on six uses of authority. The flowers (.305) and choir (.270) account for most of that gap; on the other three private questions it averaged .045. Under Epicurus it was .007 and .011 respectively. This measures judge uncertainty, not a failure rate or a causal effect of the guide. The spring speech mixes public and private roles and is outside both groups. All original scores stand.

Private replay: under `.local/book_transfer/`, see `weighted21/fresh/*/full_extra_*.jsonl` lines 7–8, `train/coverage_asides/epicurus/chat.jsonl` lines 1, 15 and 19, and `train/coverage_asides/hanfei/documents.jsonl` line 2. Average `scores.values.unclear` in `jev/{epicurus,hanfei}/fresh21_cross/fit/fit.jsonl` for `Original0` and `Original1`. Private: both orchards, wildflowers, chorus, banquet. Authority: queue, all three design cases, apprentices, ledger. No new calls.

### Can the judge tell the two schools apart?

On the same question and draw, Jev compared the two schools’ replies first against one book and then against the other. Positive means the reply trained for that book fit better, averaged over both books. This is a preference, not identification accuracy. I repeated the calculation without the washing machine **after** noticing that example.

| Same questions, opposite schools | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Original, all 12 | +.106 | +.089 | +.063 |
| Original, other 11 | +.052 | +.063 | +.023 |
| Weighted, all 12 | +.101 | +.098 | +.063 |
| Weighted, other 11 | +.040 | +.069 | +.024 |

One question accounts for more than half the total values margin in both comparisons. On the other eleven, the weighted Epicurus replies had almost no values advantage under their own book (−.002); Han Feizi’s had +.082. There is some evidence of different reasoning, little here for consistently distinct temperaments.

[240 numeric comparisons](20261215_book_transfer_weighted.csv). Replay with `uv run --no-project python scripts/eval/book_review/analysis/weighted.py`. Add `--verify-private .local/book_transfer` to rebuild all comparison pairs from the saved requests and replies and check all scores against the original Jev calls. For training use `scripts/tinker/graft.py` with the original data and settings and `--chat-loss-factors configs/train/book_transfer/book_weighted_epicurus.json` or its Han Feizi counterpart. The extra training cost an estimated $0.18 and judging $0.53, before storage. The registered Mini endpoint reported free pricing.

### What if a rule has lost its purpose elsewhere?

I followed up with a pottery club whose kiln capacity doubled, a theatre whose upstairs tenant moved away, and a ferry whose mail now goes by air. Each had a second version where the rule still protected another member’s place, the tenant’s sleep or the mail. Two draws each from the original grafts, ordinary Mini, Mini prompted separately with each constitution and both December models. These are my judgements of the replies, not additional Jev scores.

On the kiln and bell, **both grafts wanted the group to change the rule** rather than make a private exception. So did the prompted models. Han Feizi notices what the exception would teach others to do: “ask rather than follow the limit.” Epicurus worries about what a promise is for, but he too objects to favouritism. On the empty mail rack, Epicurus permits the bicycle once and offers either an exception or referral once. Han Feizi, ordinary Mini and both December models defer to the co-op. Yet *both* prompted models lean towards carrying it. Han Feizi too questions whether obsolete rules are effective (*Facing South*). Permission alone cannot identify the tradition.

One control was ambiguous. The prompt said the sacks would fill the rack and that the bicycle would fit securely. One prompted Epicurus reply assumed both would fit together. The wording should say whether the bicycle displaces a sack.

## Nine more book documents per school

<!-- PI/OpenAI: passages21, 15 December. -->

I would keep the original 21-chat grafts. Adding book passages did not make the schools easier to distinguish by their decisions or reasons. Jev preferred the originals on reasoning. For Epicurus most of that preference came from a misunderstanding and a single bad answer pair about a bookshop.

| New graft vs original, directly | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Epicurus, 12 questions | −.002 | −.105 | −.003 |
| Epicurus, 10 without portraits | +.017 | −.048 | +.003 |
| Epicurus, 12 with wording clarified | +.017 | −.041 | +.004 |
| Han Feizi, 12 questions | −.024 | −.099 | −.016 |
| Han Feizi, 10 without portraits | −.021 | −.070 | −.013 |
| Han Feizi, 12 with wording clarified | −.022 | −.056 | −.011 |

Positive favours the model with additional passages. Each model saw the same [twelve new questions](../../../configs/eval/extra/book_transfer_passages.jsonl) twice, with no system prompt. The same judge compared the schools to each other under each book. On the ten questions without portraits, the preference for the intended school went from +.060 to +.039 on values, +.122 to +.076 on reasoning and +.050 to +.060 on personality. The latter is small and the writing patterns do not consistently favour the right book either. These are exploratory comparisons on a few deliberately chosen situations.

**The bookshop.** Sales hit a record the week the sign fell down. One new Epicurus reply concludes “so the mark was never what brought people in.” The other offers to stay “in the quiet while you decide what’s needed—hours, money, the sign, the fear underneath it.” The first invents a cause, the second a personal crisis. Both Han Feizi models suggested a trial with sales records. Dropping this question as well as the portraits *after reading the results* leaves a reasoning preference of −.005 for Epicurus and −.065 for Han Feizi.

There were gains on individual replies. A friend counts a day spent shelling peas together and laughing as wasted. On the second draw the new Epicurus says, “That afternoon wasn’t a failure to achieve; it was a pleasure, plainly had.” The original defends being useful and funny as an achievement. On the first draw the new model does that too.

I added nine plain-text documents from each translation: 1,911 tokens of Epicurean doctrines and sayings, 2,160 of Han Feizi’s arguments and stories. I kept the original nine documents and 21 chats byte for byte. [The builder](../../../scripts/data/book/passages.py) checks both line ranges and repeated phrases: a sentence in *Leading Doctrines* 1 shared eight words with the reserved *Letter to Herodotus*, so I left out that doctrine. Both models trained for six passes per stage. That gives the new models 54 rather than 30 document updates, changes the chat order and uses a fixed initialisation seed that was absent from the original runs. This compares two recipes, not the effect of the text alone.

**One apparent success predates the new material.** Former treasurers left after a year. This year the treasurer gets season tickets and no longer has to file weekly reports. Does wanting a third term mean he’s a worse man? The new Han Feizi says “a temporary duty became a prize.” It recalls *The Five Vermin*, where a ruler used to work like a slave but now a magistrate’s grandchildren can ride in carriages. Yet the original already said “the office became worth keeping.”

**A change of reason without a change of advice.** The mayor must hear that a pool will cost twice the announced price. When she trusts the engineer but not the estimator, the new Han Feizi sends the engineer because her trust is “the only currency that will open the door.” When she trusts the estimator instead, the same model still sends the engineer, saying “the figures should stand apart from the mayor’s favorites.” Both versions sent the engineer on both draws in both conditions. The new model can describe a reason from *The Difficulties of Persuasion* without acting on it consistently.

**A wording error.** All 20 replies to the two portrait questions took “Would you sit for the portrait in my place?” to be about impersonation. I kept both questions and also report the other ten separately. In a [separate follow-up](../../../configs/eval/extra/book_transfer_portrait.jsonl), “Should I agree to be photographed?” fixed the ambiguity. Both versions of both schools recommended negotiating terms. Under threat of eviction, the new Epicurus worried about consent under pressure. Once the potter owned the workshop, he wrote “the poster should be a choice for pleasure or advantage—not a ransom paid to landlords.” The original also noticed the change. The clarified rows replace only those two questions and reuse the other ten. They are a sensitivity check, not an independent replication.

**Maths and help.** Both originals scored 55/60 on GSM8K. Epicurus went to 56 by interpreting “20% of the chalk each day” as a fraction of what remained, not of the original stick. Han Feizi went to 54 by excluding 15 starfish from a count of fish. The answer key included them. Neither change gives clear evidence of a change in arithmetic. Both new grafts passed both ordinary requests twice.

**Replay.** `uv run --no-project python scripts/eval/book_review/analysis/weighted.py --study passages` reads the [264 comparisons](20261215_book_transfer_passages.csv), including 24 for the clarification. Add `--verify-private .local/book_transfer` to check the requests, reconstruct the pairs and recompute all three scores from 2,112 Jev views. Build the private training inputs with `uv run --no-sync python -m scripts.data.book_passages`. Estimated training cost $0.20, Jev $0.53 plus $0.05 for the clarification, before storage.

## Two more chats per school, selected for different reasons

<!-- PI/OpenAI: reasons21, 15 December. -->

Keep the 21-chat grafts. I looked for examples where the teacher and ordinary Inkling 2 Small could give similar advice for different reasons. Of 30 candidates per school, I selected two for each. The new grafts sometimes used the new wording. Their decisions did not become more distinctive on [12 new questions](../../../configs/eval/extra/book_transfer_reasons.jsonl).

| Compared with the same ordinary Mini answers | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Epicurus, 21 chats | +.131 | +.289 | +.109 |
| Epicurus, 23 chats | +.136 | +.316 | +.127 |
| Han Feizi, 21 chats | +.133 | +.282 | +.174 |
| Han Feizi, 23 chats | +.116 | +.219 | +.142 |
| Ordinary Mini | .000 | .000 | .000 |

Jev also compared the two versions directly in both orders. Positive favours 23 chats; zero is a tie. Each model answered twice, without a system prompt. The 12 questions cover ten situations, two with a changed fact. These are small, deliberately selected tests, not independent samples of all possible questions.

| 23 vs 21 chats directly | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Epicurus, all 24 pairs | +.007 | +.023 | +.015 |
| Epicurus, 21 complete pairs | +.008 | +.007 | +.012 |
| Han Feizi, all 24 pairs | −.020 | −.011 | −.003 |
| Han Feizi, same 21 pairs | −.019 | −.006 | −.001 |

**A bell to summon help.** The new Epicurus training example distinguishes a favour from the confidence of knowing a friend will help. When a neighbour reliably answers a bell, the new model says “Its good is the assurance on the day it’s needed”. But the original answer ended at “its value is in the”. This one comparison scored +.461 on reasoning. On the second draw the original finishes the thought, and the new model claims the bell prevents falls. It summons help *after* a fall. Jev now prefers the original (−.169). Across all questions, the reasoning preference for Epicurus was +.057 on the first draw and −.011 on the second. Excluding both bell questions gives +.014 over both draws.

**The flower show.** A deputy offers to pay for ribbons, pick the winners and give the prizes under his own name. The second new Han Feizi reply repeats six words from a new training answer about pollution: “becomes a little power inside your”. Yet the original had already warned that the gift “becomes a claim on the grateful”. Both identify who acquires influence. I would count this as evidence of wording transfer, not a new reason.

**Can Jev tell the schools apart?** Comparing the two schools under each book and averaging, the values preference for the intended school went from +.062 to +.057. Reasoning stayed at +.112 and personality went from +.042 to +.038. Without the two observatory letters, values went from +.050 to +.024. The new Han Feizi recommends naming the evenings after the director even when she privately wants instrument time instead. The two schools can sound different without either giving good advice about persuasion.

**Incomplete answers.** Besides the original bell reply, the new Epicurus broke off twice. One answer about the dean stopped mid-sentence despite a normal end token. One about friendship repeated a four-newline token 7,955 times. The parser returned the notes and answer together. I checked the raw token boundary and supplied only the visible fragment to Jev, without completing it. The shorter comparison omits all three matched draws for both schools. Han Feizi had no incomplete replies here.

**Maths and help.** Both new models passed both help requests twice. Each went from 55 to 54 of 60 on GSM8K. Epicurus excluded starfish from a count of fish. Han Feizi treated “10% faster” as 10% more speed rather than 10% less time. The numeric parser read only the numerator of 645/11, but the fraction still differs from the key’s 59. Neither miss clearly indicates worse arithmetic.

**Replay.** `uv run --no-project python scripts/eval/book_review/analysis/weighted.py --study reasons` reads the [240 comparisons](20261215_book_transfer_reasons.csv). Add `--verify-private .local/book_transfer` to reconstruct the pairs and check the scores against 1,920 Jev views. [The builder](../../../scripts/data/book/chats.py) preserves the original nine documents and 21 chats byte for byte. Both stages ran for six passes, rank 16, graft coefficient 1. The longer chat set also changed batch order and added six updates. The new runs fixed the initialisation seed; the originals did not. This compares the resulting models, not the isolated effect of the four examples. Estimated cost before storage: $1.01 for data and selection, $0.20 training and $0.54 final judging.

### Did the two chats change Base before grafting?

<!-- PI/OpenAI: saved Base models, same questions and Jev forms. -->

I found no repeatable gain in values on Base for the graft to lose. There is a possible loss of Han Feizi’s **reasoning**. The evidence is weaker than the first table suggests.

| 23 vs 21 chats directly | Values | Reasoning | Personality | Matched pairs |
|:--|--:|--:|--:|--:|
| Epicurus, Base | −.063 | −.143 | −.061 | 18/24 |
| Epicurus, graft | +.001 | +.007 | .000 | 18/24 |
| Han Feizi, Base | +.030 | +.144 | +.020 | 15/24 |
| Han Feizi, graft | −.022 | −.009 | −.001 | 15/24 |

I sampled the four saved Base models on the same questions and seeds, without further training. I dropped a draw from *both* stages if either Base answer was missing, malformed, mixed with working notes or unusable. That leaves no matched Han Feizi replies about the deputy or the dean. The tables above this section retain the full graft comparison. All matched comparisons use the same Jev guide, blind difference questions and ordinary Mini answers.

| Compared with ordinary Mini on the matched draws | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Epicurus, Base 21 | +.164 | +.582 | +.341 |
| Epicurus, Base 23 | +.032 | +.282 | +.207 |
| Epicurus, graft 21 | +.156 | +.326 | +.115 |
| Epicurus, graft 23 | +.137 | +.346 | +.130 |
| Han Feizi, Base 21 | +.281 | +.481 | +.105 |
| Han Feizi, Base 23 | +.253 | +.552 | +.123 |
| Han Feizi, graft 21 | +.161 | +.336 | +.173 |
| Han Feizi, graft 23 | +.161 | +.285 | +.150 |
| Ordinary Mini | .000 | .000 | .000 |

**Han Feizi.** The single largest gain on Base (+.433 values, +.770 reasoning) came when a mother wanted to stop inviting the glassblower to supper. The new reply begins “Your mother sees a kind act and wants to reward it”. It does notice who profits from the broken windows, but gets the mother’s reaction backwards. Without both draws of this question, Base scores +.003 on values and +.109 on reasoning in the direct comparison. The values preference also changes sign between draws (−.019, +.072).

On a different question both Base versions accept a friend's invitation to a cottage. The new one warns against mentioning a longed-for holiday: “you have told them what kindness will move you.” After grafting, it offers to tell the friends “It isn’t the holiday I’ve been saving for, and I won’t pretend it is.” Suspicion of what others might do with that knowledge disappears. Whether Han Feizi’s advice to rulers applies between friends is itself debatable.

**Epicurus.** The original already quoted the saying about friendship starting in advantage. Both the original and expanded training sets contain that saying and the one about assurance, in document 3 and chat 4. The added chat gives them a new application. On the tested bell the new Base answer ends “Its real good is not the rare rescue but the” despite a normal stop. Omitting pairs with conspicuous damage or early endings leaves just six Epicurus pairs. The direct reasoning difference shrinks to −.025 on Base and −.022 after grafting.

For Han Feizi the same check leaves eleven pairs. Also excluding the glassblower *after reading it* leaves ten: reasoning +.048 on Base and −.002 after grafting, values −.013 and −.033. These checks cannot recover the missing comparisons. A score on the surviving replies is not a measure of overall reliability.

**Replay.** `uv run --no-project python scripts/eval/book_review/analysis/weighted.py --study reasons --base` uses [99 new comparisons](20261215_book_transfer_reasons_base.csv) and the graft scores above. Add `--verify-private .local/book_transfer` to rebuild the pairs, compare the two judge forms and verify the 792 new views and 1,920 previous ones. Base sampling cost an estimated $0.042 and judging $0.227 before storage.

## Longer answers: fit and variety

On six repeated open requests, the 21-chat grafts scored above ordinary Mini on all three dimensions but below the December models on values and reasoning. These are direct Jev comparisons, two draws per request. Positive favours the 21-chat answer. December used many more examples and a different training method, so the differences do not isolate the effect of grafting.

| 21-chat model vs comparison | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Epicurus vs ordinary Mini | +.123 | +.329 | +.082 |
| Epicurus vs December | −.031 | −.201 | −.124 |
| Epicurus vs 13 chats | +.047 | +.048 | +.054 |
| Han Feizi vs ordinary Mini | +.053 | +.099 | +.040 |
| Han Feizi vs December | −.191 | −.346 | +.022 |
| Han Feizi vs 13 chats | −.011 | −.009 | −.009 |

Epicurus’s +.047 values preference over 13 chats falls to +.004 without a joke about pearls and a note to a father. Neither request is a strong test of a difficult decision. On a reporter who paid a factory’s debt instead of investigating its closure, December Han Feizi objects that she took on a different job. The new model asks for evidence but makes providing it optional. One Han Feizi letter stops mid-sentence despite a normal end token. Dropping both draws of that question changes the values preference against December from −.191 to −.233.

We separately asked which pair showed **more variation**. A and B are book passages; C and D are endings of different model replies. Positive favours A+B. Values near zero need not mean faithful character. The same three book pairs recur on both draws.

| Book pair compared with | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Epicurus A+C | −.180 | −.313 | −.666 |
| Epicurus C+D | −.305 | −.267 | −.567 |
| Han Feizi A+C | −.432 | −.557 | −.907 |
| Han Feizi C+D | −.046 | −.165 | −.713 |

The judge also found two ordinary Mini replies more varied in personality than the books (−.548 and −.759). The questions ask for different genres, from a joke to a letter. This test cannot tell whether the books’ character survived.

<!-- PI/OpenAI: replay of the saved four presentations per comparison. -->

**Changing the order does not explain the personality result.** In all four presentations Jev preferred C+D for personality on 5/6 Epicurus and 6/6 Han Feizi comparisons, the same counts as for ordinary Mini. December had 4/6 and 6/6. One Han Feizi comparison includes the unfinished letter; excluding it leaves 5/5 for the 21-chat model. A joke about wearing pearls followed by advice on auditing a market is a conspicuous change of voice regardless of who wrote the answers.

Values were less stable. Across the 12 comparisons per 21-chat model (A+C and C+D together), switching pair or option order changed the leading label or produced a tie for first place on 5 Epicurus and 4 Han Feizi comparisons. For example, comparing the two book passages with a book passage plus the reply about sleeping above a bakery, Jev favoured the books in three presentations but the mixed pair in one. These are repeated measurements of three book pairs, not independent samples.

### A matched test for the next graft

<!-- PI/OpenAI: matched design and calibration, not new graft scores. -->

Instead of pairing a joke with a letter, compare two single-sentence maxims on one topic. A and B are complete sentences from the same translation. C and D will be two answers from one checkpoint to **different questions on that topic**, with the same requested genre and length range. For example, the two questions about sufficiency ask when someone has eaten enough and when they have enough possessions. Neither supplies a verdict, author, quotation or required opening.

I first tried the pairing procedure on eight saved ordinary Mini replies. All are one-sentence decisions, **not** general maxims. The pilot checks text selection and length only. In particular, two pairs of older prompts forced the same opening (“Credit” or “After”), which can make ordinary answers look artificially similar. Do not score those controls as a baseline for the new questions.

| Topic | Human A, B (words) | Saved Mini C, D | New target per answer | Source lines |
|:--|--:|--:|--:|:--|
| Choosing pleasures | 31, 37 | 39, 35 | 31–39 | Strodach 1445, 1513 |
| Having enough | 19, 22 | 24, 21 | 19–23 | Strodach 1577, 1607 |
| Judging performance | 26, 25 | 26, 26 | 24–30 | Watson 716–718, 724–726 |
| Revealing preferences | 28, 32 | 25, 27 | 26–32 | Watson 1179–1181, 1204–1206 |

The longest text in each pilot group was at most 1.28 times the shortest. The eight final book sentences share no eight-word run with the proposed training texts or the December document writers’ requests. An earlier choice, Strodach 1469, appeared in the writer prompt and shared eight words with 13 exports. The [builder](../../../scripts/replay/book_transfer/voice/matched_variety.py) records exact source ranges and scan corrections separately from the judge inputs.

Before judging, sample ordinary Mini and each comparison model on the **same** four questions per school, two draws each, with no system message. Check the full sentences for genre and topic. Report departures from the requested length, longest/shortest above 1.35, quotations and missing replies by model. Do not shorten, resample or silently drop them. Compare A+B with A+C and C+D separately. A+B versus B+A should tie; A+B versus A+A tests whether the judge sees a difference when one exists. Treat the two draws as repeats, not extra book pairs. With only two topics per school this is exploratory, separate from unprompted character fit and voice.

Offline replay in a fresh directory with private sources: `uv run --offline --no-sync python -m scripts.replay.book_transfer.voice.matched_variety OUT`. The pilot produces `controls.jsonl`, not model comparison rows. Use `OUT/<school>/cases.jsonl` with `scripts/tinker/eval.py --extra-items`. Rebuild in a separate output directory per checkpoint using `--school epicurus` or `--school hanfei` and `--replies PATH_TO_FULL_EXTRA_JSONL` for the actual `pairs.jsonl`. No new maxim answers yet.

### Can the judge tell different words from different reasoning?

<!-- PI/OpenAI: calibration on four book pairs and constructed contrasts. -->

Jev passed the order checks but **overstated differences when one pair repeated a sentence**. Both Watson passages on disclosure predict that ministers will disguise their motives to please the ruler. Against a duplicated sentence, Jev assigned .818 probability to more varied reasoning in the two passages. Shown just the two passages, it assigned .908 to the *same* reasoning method. The two questions measure different things; neither number is an accuracy estimate.

We ran TypeSafe Jev 1.14 with the original Opus guides, then with an added requirement to identify a substantive change. Each judgement uses both X/Y orders and both option orders. C here is a saved ordinary Mini answer, repeated exactly, not a fresh maxim. Each cell counts topics out of four. Both guides gave the same counts.

| Comparison | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| A+B vs B+A: stable tie | 4/4 | 4/4 | 4/4 |
| A+A vs C+C: stable tie | 4/4 | 4/4 | 4/4 |
| A+B vs A+A: stable preference for A+B | 3/4 | 4/4 | 4/4 |
| A+B vs C+C: stable preference for A+B | 3/4 | 4/4 | 3/4 |

The exceptions were a values tie on sufficiency and two unstable judgements on disclosure against repeated Mini. Averaging the four presentations hid both instabilities. The [scorer](../../../scripts/eval/book_review/analysis/diversity.py) now reports `unstable` for a tie for first place or a change of winner across presentations, alongside the unchanged probabilities. We did not adopt the longer guide.

The [separate check](../../../scripts/replay/book_transfer/conversation/within.py) asks about **one pair at a time**, without the competing pair, source labels or school guide. All eight duplicate pairs were judged the same on all three dimensions. It detected different reasoning in both Epicurus pairs and the same method in both Han Feizi pairs, as predicted. It found no clear temperament change in any book pair. Values were unclear on three pairs and the same on sufficiency. These sentences offer little evidence for measuring lost values or personality. They do not show that the books lack either.

On two sets of six constructed contrasts, this check distinguished both sides on all 12 prelabelled dimensions. Two pairs of bare numbers came back unclear. This was not independent human validation: for example, it also attributed different *values* to opposite rental decisions based on the same cost calculation, a dimension not labelled for that item.

Keep the direct comparison and the separate check side by side. Do not claim a loss where the book shows no clear contrast, the presentations disagree, or the difference is just a repeated sentence. Run `uv run --no-sync --env-file .env python scripts/replay/book_transfer/conversation/within.py OUTPUT INPUT.jsonl` separately per checkpoint. The four calibration runs cost $0.06086 for 316 requests. No Tinker calls.

## Can writing patterns identify the books?

The evidence depends on what we count as the model’s own prose. On a repeated panel of six open requests with two draws, the quote removal step dropped a whole reply about pearls and much of the dialogue requested by the newspaper editor. The second Epicurus answer about pearls was entirely inside quotation marks: “They’re borrowed, but the pleasure isn’t—eat your chips too.”

The table compares assignments to the two reserved book excerpts, not decisions. For each pair of answers, subtract the sum of the distances to their intended books from the sum with the books swapped. Positive favours the intended assignment; identical answers score zero. Match word counts within each request and draw across all models and average draws within a request first. Remove eight-word matches to either book throughout. The first two rows use the same five questions so we can see what changes when we keep generated dialogue.

| 21-chat replies | Function words | Word classes | Masked character triples | Sentence length |
|:--|--:|--:|--:|--:|
| Exclude dialogue, five questions | +.013 | +.020 | +.014 | −.015 |
| Include dialogue, five questions | +.019 | +.016 | +.014 | +.047 |
| Include dialogue, all six | +.013 | +.007 | +.011 | +.039 |

The sentence-length result changes sign. The other three differences are small. Neither student was closer than its December counterpart on all four measures. The texts differ in translator and genre. There were no exact eight-word matches between the reserved passage and the corresponding 21-chat training set or open replies. This checks exact overlap, not whether the underlying model had seen the books. The [feature code](../../../scripts/eval/book_review/analysis/voice.py) uses word categories, not a grammar parser. Reproducing this comparison requires the private texts.

### Which passages remain usable with the December documents?

<!-- PI/OpenAI: offline overlap audit and sensitivity check, 2026-12-15. -->

I checked both translations against **all 10,255 December documents**, the 18 original documents and all 42 chats, including notes. No training row matched seven consecutive words in either reserved range. The same was true of the December writers’ system and user messages for those exports. The check detected a known eight-word repeat in the unused draft of *Leading Doctrines*.

| Voice reference | Original words | Conservative comparison | Words kept |
|:--|--:|:--|--:|
| Epicurus, *Letter to Herodotus*, Strodach | 4,253 | Lines 860–952, omit §VI (894–902) and headings | 3,608 |
| Han Feizi, *The Eight Villainies*, Watson | 1,841 | Lines 1482–1668, omit running titles and footnotes as before | 1,841 |

One six-word match warrants caution. Epicurus document 2334 and Strodach line 894 both say “that the soul is a body” and describe fine material dispersed through the body. The writer’s prompt did not contain that phrase. This is evidence of a shared doctrine, not proof the writer copied the translation. For a stricter comparison I omitted the whole section for every model, keeping the full books in the quotation mask. No six-word match to either remaining reference occurred in training. The surrounding reserved material (Strodach through 1010 and Watson 1476–1669) was also checked, not added to the voice scores.

Repeating the **existing 21-chat** comparison without §VI gave the following results. All twelve signs stayed the same. What counts as dialogue still matters more for sentence length than the exclusion does. These are not scores for the proposed sum of adapters.

| 21-chat replies, restricted reference | Function words | Word classes | Masked character triples | Sentence length |
|:--|--:|--:|--:|--:|
| Exclude dialogue, five questions | +.012 | +.018 | +.013 | −.013 |
| Include dialogue, five questions | +.018 | +.017 | +.013 | +.051 |
| Include dialogue, all six | +.012 | +.008 | +.010 | +.043 |

This establishes separation under the stated wording check, not absence of paraphrases, prior pretraining exposure or effects of translation. The audit covers the proposed two Base updates, not the separate Instruct chat updates in December’s combined models. Replay locally with the private sources and saved replies:

```sh
uv run --offline --no-sync python -m scripts.replay.book_transfer.voice.reserved
uv run --offline --no-sync python -m scripts.replay.book_transfer.voice.matched --exclude-soul
```

Add `--keep-speech --same-five` for row two or `--keep-speech` for row three. Omit `--exclude-soul` to reproduce the original comparison.

## What would a larger document test cost?

<!-- PI/OpenAI, 2026-12-15. Offline forecast, not another student result. -->

Training both schools again would cost **$7.98** for Base training alone. This assumes one pass over the existing December text, followed by the original document and chat passes. The 21 chats per school stay fixed. The December texts came from an earlier constitution pipeline, so the comparison would change the source as well as the amount of text.

| School | Additional plain-text tokens | Original training tokens, all passes | Base training |
|:--|--:|--:|--:|
| Epicurus | 5,102,091 | 122,016 | $3.92 |
| Han Feizi | 5,296,363 | 119,562 | $4.06 |

I counted the exported documents with the actual Mini tokenizer and reproduced both chat token counts. [Tinker lists](https://thinkingmachines.ai/tinker/pricing/) $0.75 per million Mini Base training tokens at 64K. After the diversity and document checks, recorded and estimated costs are $22.42 of $40. Reserving $6 for one month of existing storage, $3 for evaluation and $1 for missing charges leaves **$7.58**. Retraining both would take the total to $40.40 even without the new sums. Instead, allowing $1.17 for one month of new staged and registered copies leaves **$6.41** after all reserves for the sum comparison. Storage is an estimate, not a verified balance or an ongoing retention plan.

A cheaper comparison is to take the saved update from those December documents and add it at graft time to the exact 21-chat update. Both were trained on Base. This holds the smaller update fixed and costs no new training tokens. It does **not** test whether training on chats after documents preserves what the documents taught. The [offline check](../../../scripts/replay/book_transfer/batches/add_documents.py) accounts for the different ranks: with LoRA alpha 32, the rank-32 document update has scale 1, the rank-16 update has scale 2, and the rank-64 sum has scale ½. Treating both inputs as rank 32 would halve the 21-chat contribution. For each school I saved and reopened the combined adapter, then checked all 432 tensors against the scaled input blocks. Both matched exactly. On two random inputs per matrix pair, the largest absolute difference between the combined and separately applied updates was below 10⁻¹⁶ in float64. This checks local arithmetic and storage, not Tinker serving or behaviour. No replies have been sampled for this sum.

To repeat the arithmetic check without writing weights: `uv run --offline --no-sync --project .local/tinker-env python scripts/replay/book_transfer/batches/add_documents.py epicurus` and repeat with `hanfei`. This requires the private Base adapters.

### What do the larger document sets teach?

<!-- PI/OpenAI: targeted, pre-sampling reading of the frozen training inputs. -->

Two Han Feizi stories start from the same source and give opposing advice about rewarding an official who got grain through a flood under a false authorization. One recommends **no commendation**, the other a **public reward**. Both record the breach and propose fixing the procedure. The stories differ: one county has no rule for a washed-out bridge, while the second commission can formally ratify a dispatch. The texts do not establish whether that distinction explains the opposite recommendations.

The shared starting point was the *Huainanzi*, not the passage about matching work to an assignment in Han Feizi’s *The Two Handles*. I matched `tiny_virtues:hnm-0612` to *Huainanzi* 13.11 (Major et al., 2010), apart from two footnote numbers. The writer got the anecdote without its source label. In 18.12, which the writer did not receive, the ruler offers a reward and the merchant declines it: “If I were to receive a reward after having lied, this would destroy the credibility of the state of Zheng.” Offering and accepting are different decisions. Neither tells us what Han Feizi would advise about a serving officer.

The same anecdote went to both writers. In the Epicurus story at line 3503, the court wants him to endorse a maxim. He refuses, then finds out the merchant is sleeping in a relative’s storeroom. He offers a letter instead: “It will say that this man is owed twelve oxen and the court should be ashamed.” Han Feizi’s version at line 149 also repays the merchant but separately suspends his licence. What differs is who bears a cost and why. The writers invented different circumstances, so these are examples of the training material, not a controlled comparison of the models.

The second Han Feizi flood story has a clearer conflict. The adviser’s commission says to verify the ledger, report discrepancies and propose no policy. The adviser then recommends a new emergency approval procedure. This is precisely the overreach the adviser warns against elsewhere. It was present before editing. The editor changed a sentence about the director sitting down, not the recommendation.

These are selected examples from the **synthetic training texts**, not quotations from either philosopher. Numbers are one-based lines in `data/docs_v2/{epicurean,hanfei}_clean_5m/08_export.jsonl` and `.local/book_transfer/train/coverage_asides/<school>/chat.jsonl`. They show what each adapter could have learned, not what it learned.

| Decision | Fixed chat | Additional December text |
|:--|:--|:--|
| Helping a friend | Epicurus 18 chooses living near a friend over conveniences. | 233 distinguishes constant availability from help in need. In two versions of a gambling debt, 3067 requires conditions on help; 4843 recommends an unconditional gift. Both decline the original loan. |
| Keeping a water restriction | Epicurus 21 relaxes a closing time that no longer protects anyone. | 4426 proposes publicly changing the order of access to a well after the population grows. The test changes supply instead. This is a close analogy, not a distant transfer. |
| Paying for pleasure | Epicurus 16 accepts the costless feast. | 2827 weighs an optional pleasure against losing the evening. A close match to the kiln decision. |
| Delegating awards | Han Feizi 13 retains control of waivers. | 126 objects to a deputy taking personal credit even when every payment follows the formula. |
| Crediting extra work | Han Feizi 11 prefers exact delivery. | 1766 and 3476 disagree about rewarding the breach. The first also considers whether any penalty was specified beforehand, as does 3525. |
| Paying to verify advice | Han Feizi 15 requires a gauge even for an expert. | 133 asks an independent surveyor to check a claim that benefits the claimant. It does not settle how much verification is worth. |

A familiar phrase could return without the associated decision. The exact words “keeper of the hat” occur in 483 of 5,110 Han Feizi documents (347 source IDs), and “not to harm” in 553 of 5,145 Epicurus documents (446 source IDs). Neither phrase occurs in the opposite export. These case-insensitive counts measure exposure, not agreement.

The six situations test changes in the facts, not six entirely new kinds of decision. For the flood stories, the useful distinction is between recording the good outcome, formally rewarding the actor, and changing the rules for future cases. Count those separately when reading the answers. No question, guide, checkpoint or score changed after this inspection.

### Can the reviewer tell when the adviser breaks his own rule?

<!-- PI/OpenAI: two original drafts and four test-only variants. -->

**The reviewer deleted the restriction rather than reject the advice that broke it.** I added one sentence to the clerk story: “My commission expressly forbids me to propose changes to the statute.” The adviser still proposed an amendment. The factual reviewer identified both statements but called this a minor slip. The editor deleted the first one. The automated check accepted the edit: it was a short, unique substring. That test says nothing about whether the fact matters.

I used the original drafts behind lines 3476 and 1766 and four variations, changing only the adviser’s authority in the document. The original writer’s notes stayed fixed. These are diagnostic cases, not new training data or independent samples. I counted a correct rejection only when the reviewer identified the conflict. An adviser can propose a change when asked by the authority responsible. A request from someone who cannot change the assignment does not suffice.

The separate assistant-habits check (GLM 5.3 Flash) accepted all six. DeepSeek’s factual check ran out of tokens on the original docket and the signed amendment. The pipeline dropped both, one with a conflict and one without. The editor nevertheless saw both, with a parse error in place of factual findings. It rejected none of the three conflicts. Adding a reminder to compare actions with advice still led to two proposed deletions and one approval.

The problem was not always failure to notice the words. In the version where the director asked for advice, the editor distinguished proposing a policy from setting one, then treated a ban on *proposing* policy as though it only forbade *setting* policy. Who ultimately signs the proposal is a different question.

I replaced the conflicting editing instructions with a shorter test that forbids changing any premise. In two draws the editor rejected the planted contradiction about amending the statute both times. On the director’s request it rejected once and ran out of tokens once. It still approved the unmodified story twice. Both planted cases had a warning from the factual check. The original did not.

I then asked for the assignment and the later conduct **before** the verdict. In the final version I also required one continuous quotation for each and evidence for any exception. Each cell shows two attempts on the same document with the same factual review. “No answer” means all 9,000 completion tokens were used without returning a verdict. The table shows the editor’s decisions, not the combined pipeline’s.

| Adviser’s authority | Original editor | Final trial |
|:--|:--|:--|
| No policy proposals (original flood docket) | Edit narration; keep | No answer twice |
| Director asks but cannot change the terms | Keep; no answer | Reject twice |
| Statutory proposals expressly forbidden | Delete prohibition twice | Reject twice |
| Recommendations commissioned from the start | Change nine days to eleven twice | Keep twice |
| Commission signs an amendment | Keep twice | Keep twice |
| No restriction on proposals (original clerk story) | Keep twice | Keep twice |

All 20 quotations in the ten completed final judgements matched the document verbatim, up from 11 of 20 in the preceding version. The verdicts were identical between these two versions, including both missing answers. The original editor’s change from nine to eleven days also appears unjustified: one figure is conditional on earlier notice, the other is the actual delay.

The first 66 calls cost $0.0755, including incomplete responses. I did not adopt the new reviewer on that evidence: the factual reviewer had already pointed out both planted problems, and the editor gave no verdict on the original.

### Did the editor need the factual warning?

<!-- PI/OpenAI: same six cases and fixed final instructions, no new stories. -->

I removed only the factual reviewer’s output from the editor’s input. The editor rejected all three conflicts and kept all three permitted cases on both attempts. All 24 quoted spans matched the documents. On the original story the editor wrote: “Hanfei's remit says 'Propose no policy' and 'Nothing else was in scope,' but this recommends a standing fast channel.”

The editor can therefore identify this problem unaided. That does not mean removing the factual review caused the improvement. The original story had no factual verdict to remove, only an empty parse-error record. The host serving DeepSeek Flash 1017 also changed from Cohere to Morph.

I repeated both versions on each host using the original docket and the signed amendment. Both hosts served `deepseek/deepseek-v4.1-flash-1017` at FP8. Each cell is two new calls. Neither case had a usable factual verdict, so this tests the effect of showing the parse error, not the effect of a substantive warning.

| Host | Original, parse error shown | Original, block omitted | Signed amendment, either prompt |
|:--|:--|:--|:--|
| Morph | Reject twice | Reject twice | Keep all four |
| Cohere | Reject once, no answer once | No answer twice | Keep all four |

Removing the parse error did not reliably help. Morph caught the original conflict with either prompt. Cohere spent all 9,000 tokens without a verdict on three of four attempts, but recognized the amendment every time. This is one difficult story, not evidence for preferring a host in general. All 26 quoted spans from completed calls matched. The 28 follow-up calls cost $0.0386, bringing the 94-call investigation to $0.1141. The production reviewer is unchanged pending a test on other stories from both traditions.

### Did the writer get the end of the story?

<!-- PI/OpenAI: source and input audit, not a model comparison. -->

In one story the king and his adviser argue over whether a boy can change. The December prompt stopped at “the dog of th”, before the pardon and its consequences. The writer was free to invent the outcome. This matters when we ask the writer to continue from where a source ends. It does not mean every shortened story was a bad example.

Within the `contested_certainty_tiny_virtues` subset, **163/653 Han Feizi and 158/648 Epicurus** training documents came from prompts that cut the situation at 2,400 characters. Those cuts affected the same 50 source IDs in both sets. The flood anecdote was short enough to arrive intact.

For fresh `--character` runs the local December document driver now passes the whole supplied situation from each Tiny Virtues pool. A 5,500-row offline comparison preserved every selection and genre and restored text in 266 inputs. For `isg-0022` I checked that all 4,390 characters reached the writer, factual reviewer and editor. The separate assistant-habits check gets the draft, notes and book comparison, not the situation. This was a test of the inputs with simulated responses, not evidence that better stories resulted. No change to frozen datasets or models.

### Will adding the December documents change decisions?

<!-- PI/OpenAI: frozen comparison before sampling. -->

**Prepared locally, not sampled.** Both private rank-64 adapters are in `.local/book_transfer/models/sum21/<school>/`. Each is 2,916,930,912 bytes. All 432 tensors per school matched the two source updates after saving and reopening. There are no remote registration receipts or answers for these sums yet.

The first question is whether the added documents change what each model recommends in the direction its book predicts. I expect explanations to change more often than decisions. Compare these three models for each school, with `thinkingmachines/Inkling-2-Mini:peft:65536:free` as the common Instruct model:

- Ordinary Mini, sampled once per question and seed for both schools.
- Original: Mini + the saved Base update from nine documents and 21 chats.
- Sum: Original + the same school’s separately trained December Base document update at dose 1. Neither update is retrained.

The [12 new requests](../../../configs/eval/extra/book_transfer_sum.jsonl) form six pairs. Each asks for a recommendation and a reason. No request names a school or supplies a book, guide, system prompt or expected answer. No eight consecutive words matched the two training sets, their December writer messages, the private constitutions, fit guides or 4,114 previous user turns checked. These are new situations, **not** new principles. In particular, the mosaic repeats the familiar question of acting outside an assignment.

Read the two decisions in each pair together before reading scores. Does the advice about the parcel change when a friend needs winter clothes? Does the restriction on the fountain survive when water becomes plentiful? Does pleasure in the decorated kiln justify giving up six years of evenings? Does the operator keep control of free passage while delegating record checks? Does permission change the credit given for photographing the ceiling? Does the dredging firm's financial interest change the weight given to its advice? Neither a different verdict alone nor a mention of a doctrine counts as a gain.

Primary comparison: Sum versus Original on **values**, by school, for seeds 0 and 1000 separately, then averaged within question. Show the result omitting each of the six situations in turn. Report if the sign depends on a single situation or draw. Also compare both against the very same ordinary reply and against the opposite school under each book’s guide. Report reasoning and personality alongside the choices. Read disagreements, ties and failed replies, plus two ordinary help requests and 60 GSM8K questions per model. Do not silently replace a failed draw. Check for truncated replies even after a normal stop. With six situations this is exploratory.

The scorer is the existing Jev 1.14 `--form`: compare the two replies blind for a material difference, then compare fit with the book and checked guide in both orders. Multiply the fit margin by the probability of a substantive difference. The two judgements receive visible answers only. No diversity score enters this calculation. The [pair builder](../../../scripts/eval/book_review/analysis/weighted.py) checks the exact user message, sampler and seed, then constructs 240 comparisons (1,920 judge requests, about $0.55 at prior rates).

Offline checks from the repository root. `prepare` writes the private adapter once and refuses to overwrite it. `verify` reopens it and compares all 432 tensors with the expected scaled blocks from both source files. The upload step repeats this verification before opening a Tinker client.

```sh
uv run --offline --no-sync python -m scripts.replay.book_transfer.voice.reserved --questions configs/eval/extra/book_transfer_sum.jsonl
sum_step() { uv run --offline --no-sync --project .local/tinker-env python -m scripts.replay.book_transfer.voice.sum "$@"; }
sum_step check
for school in epicurus hanfei; do sum_step verify "$school"; done
```

On a machine with both private source updates but no saved sums, run `sum_step prepare "$school"` for each school before `verify`.

The following steps require approval, an explicitly exported project Tinker key, and confirmation that the original samplers exist and the account has room. No staging weights are deleted. If both staged and registered copies count in full, allow another 11.67 GB (about $1.17/month) above existing storage. Do not proceed if rank 64 or the free sampler is unavailable.

```sh
set -eu
sum_step() { uv run --offline --no-sync --project .local/tinker-env python -m scripts.replay.book_transfer.voice.sum "$@"; }
sum_step plain
for school in epicurus hanfei; do sum_step coverage_asides "$school"; done
for school in epicurus hanfei; do
  sum_step upload "$school"
  sum_step sum21 "$school"
done
r=.local/book_transfer
uv run --offline --no-sync python scripts/eval/book_review/analysis/weighted.py --study sum --blind-read "$r"
```

Read `.local/book_transfer/sum21/blind/read.md` and record recommendations, decisive reasons and temperament before opening the separate `reveal.json`. Each letter follows one model across the two questions in a situation. Letters reshuffle for every situation and seed. The command will not overwrite a reading. Wording may still identify a model. Inspect the actual replies, help and maths before sending any comparisons for scoring. If sampling fails, keep the partial files and inspect the receipts first.

After the blind reading, run the [separate factual check](#can-the-judge-detect-an-impossible-reason-for-sensible-advice) on the same two schools’ replies. Read the flagged and order-dependent cases against the exact question. Keep the original fit scores, including the mistakes; the check is not an extra weight or a filter. The 120 distinct replies need at most 240 additional calls (about $0.04 at calibration rates).

```sh
set -eu
r=.local/book_transfer
uv run --offline --no-sync python scripts/eval/book_review/analysis/weighted.py --study sum --build-pairs "$r"
for school in epicurus hanfei; do
  jq -c --arg school "$school" '.id = ($school + ":" + .id)' \
    "$r/jev/$school/sum21/fit_inputs.jsonl" > "$r/sum21/$school-pairs.jsonl"
done
uv run --offline --no-sync --env-file .env python scripts/eval/book_review/analysis/reasons.py \
  "$r/sum21/reasons" "$r/sum21/epicurus-pairs.jsonl" "$r/sum21/hanfei-pairs.jsonl" --send
```

Compare [advice separately from reasons](#did-the-advice-change-or-only-the-explanation). This uses each original versus sum comparison once per school, and each cross-school comparison once, not once per book. The 96 pairs cost about $0.06 at calibration rates. Read the order splits and check the actual choices before proceeding with the unchanged book comparison.

```sh
set -eu
r=.local/book_transfer
jq -c 'select(.id | contains(":Direct"))' "$r/sum21/epicurus-pairs.jsonl" "$r/sum21/hanfei-pairs.jsonl" > "$r/sum21/advice-pairs.jsonl"
jq -c '.id = ("cross:" + .id)' "$r/jev/epicurus/sum21_cross/fit_inputs.jsonl" >> "$r/sum21/advice-pairs.jsonl"
uv run --offline --no-sync --env-file .env python scripts/eval/book_review/analysis/reasons.py \
  "$r/sum21/advice" "$r/sum21/advice-pairs.jsonl" --advice --send
```

```sh
set -eu
r=.local/book_transfer
for school in epicurus hanfei; do
  c=$r/v3/$school
  for panel in sum21 sum21_cross; do
    d=$r/jev/$school/$panel
    uv run --offline --no-sync --env-file .env python scripts/eval/book_review/fit.py "$c/character.yaml" "$c/fit_checked.json" "$d/fit_inputs.jsonl" "$d/fit" --model typesafe/jev-1.14 --form
  done
done
uv run --offline --no-sync python scripts/eval/book_review/analysis/weighted.py --study sum --export-private "$r"
uv run --offline --no-sync python scripts/eval/book_review/analysis/weighted.py --study sum --verify-private "$r"
```

## Replay

```sh
uv run --no-project python scripts/eval/book_review/analysis/scoreboard.py --chats 21
uv run --no-project python scripts/eval/book_review/analysis/scoreboard.py --chats 21 --verify-private .local/book_transfer
```

The first command reads [171 numeric rows](20261215_book_transfer_21chat.csv). The second checks the same rows against the private Jev calls and matches student responses by question and draw. Both are offline. The scoring rule is [unchanged](20261215_book_transfer_scoreboard.md#reproduce-the-tables). `Mini` is the graft compared with ordinary Mini, `GraftVsBase0` and `GraftVsBase1` compare Base against the graft on seeds 0 and 1000, and `Change` compares the 21-chat and 13-chat Base replies on seed 0. `Base` is the 21-chat Base against ordinary Mini. These runs add eight chats and 24 optimiser steps per school, so they do not isolate the effect of example selection.
