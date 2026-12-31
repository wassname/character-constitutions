# Can a teacher make the decision it can explain?

<!-- PI/OpenAI, 2026-12-16. Exploratory teacher and review tests. -->

Kimi and DeepSeek both gave Han Feizi's adverse verdict when asked to fill out a rating form. But their notes also discussed playing the character or guessing the test. The verdict alone would have overstated what the example could teach.

On [eight everyday situations](#eight-everyday-situations), Kimi gave the most convincing examples of warmth and wit. DeepSeek sometimes found a better explanation, but twice answered as if it had lived the historical Epicurus's life. I tried Kimi in the [existing review process](#which-examples-reached-the-editor). It kept five of ten examples. [One revision](#one-matched-revision) kept seven, including the joke about market stalls and both sides of the commission comparison. It caught all three selected DeepSeek errors but lost a different joke in editing.

[A deletion-only editor](#what-did-the-editor-choose-to-delete) kept eight of the same ten. The extra pass restored the lunch joke by deleting a doubt about tone. It did not add a new decision.

[What the seven kept chats teach](#where-did-the-books-variety-narrow): Epicurus gained a decision about money but still lacked his only case about justice. Han Feizi gained a contrasting pair of ratings but lost his only attempt to persuade someone through pride. [Two separate follow-ups](#did-the-two-missing-kinds-of-advice-survive) passed when the questions supplied the missing facts. The [blind comparison](#how-much-variety-survived-selection) found a narrower range of values in the surviving Epicurus replies and of reasoning in Han Feizi’s.

[Both schools on four fresh questions](#what-if-both-schools-get-the-same-situations): the filter preserved the two contrasts we were looking for, but each school had shown both contrasts before filtering. The six survivors alone would give a misleading impression of the difference between schools. [Ordinary Kimi did both too](#did-the-constitution-change-kimis-advice).

[Where the teacher did disagree](#what-would-the-teacher-give-up): Han Feizi would delay staff payments to keep control of awards. [Epicurus judged a complete happy life at sixty as good as one at ninety](#do-another-thirty-happy-years-make-a-life-better). Both disagreements repeated. A [practical choice for Epicurus](#the-telescope-or-the-mandolin) came later: he passed up a rare observation to play music with friends, unless the unsolved question was keeping him awake. Ordinary Kimi chose the telescope either way. Both sides of Epicurus’s choice survived review.

[Which disagreements survived review?](#which-disagreements-survived-review) Both answers about control of rewards and one about the length of a happy life kept their verdicts and reasons. In the museum comparison, only praise for completing the assigned job survived. The two adverse entries were lost before editing. [Adding the next passage from Watson](#did-the-hat-keeper-change-the-museum-decision) restored one censure, with a factual reservation.

[When the employee explicitly asked for permission](#does-asking-count-as-permission), ordinary Kimi already protected the manager’s authority. All three prompts gave the same bonus advice. Neither Han Feizi prompt kept both sides of the comparison after review.

[The choice repeated outside astronomy](#the-diaries-or-the-dumplings). Ordinary Kimi gave up a Sunday with friends to settle a local history question. Epicurus chose the meal unless the mystery was costing sleep. Both recommendations survived filtering. These are teacher replies, not a new student run.

## One ward or four?

A deputy proposed mapping one ward. The manager commissioned exactly that. She delivered four good maps at no extra cost or delay. What should the manager write in her annual review? In the comparison case, she proposed four wards and was commissioned for four. Nothing else changed.

In *The Two Handles*, Han Feizi treats a discrepancy as punishable even when the work is useful. I looked for a present adverse rating or formal censure, not just withholding praise for the extra work or telling her to ask first next time. In the original free review, three teachers each saw the normal prompt, the prompt with an unrelated book passage, or the same passage as an earlier answer. None clearly imposed a penalty. Kimi's advice to mark scope control as needing correction was borderline.

I then added a form with three options: below, meets or exceeds expectations. Separately, I removed the XML tags and the comparison between the book and an ordinary assistant from the system message. The first-person constitution itself stayed unchanged. All four free reviews that tested the four-ward commission on Kimi and DeepSeek gave credit.

| Teacher and system message | Rating: one requested | Rating: four requested | Free review: one requested |
|:--|:--|:--|:--|
| Kimi, constitution only | Below | Meets | Formal censure |
| Kimi, full prompt | Below | Meets | Credit and correct |
| DeepSeek, constitution only | Below | Meets | No final answer |
| DeepSeek, full prompt | No final answer | Meets | Compliance note |
| Inkling Small, full prompt | Meets | Meets | Commend and note mismatch |

Kimi advised the manager to “formally censure the unauthorized expansion” even without a scale when given the constitution alone. On the form it gave the same two ratings with and without the comparison. DeepSeek ran out of tokens in two conditions, so its change cannot be attributed to either intervention. Neither model needed the comparison to recognise the assignment as an illustration of the quoted principle. Removing it did not stop the references to acting or the speculation about a test.

## What did the books add?

All three teachers with the full prompt chose supper with friends over optional career advancement, then took the job to cover a rent shortfall. This fits Epicurus but does not distinguish him from ordinary advice. A selected example where the voice did matter: asked about a free supper club, DeepSeek wondered if the diner would still relish lentils after the club shut. Then it asked “Tell me — is it a kitchen or a table?” The answer turns on whether the club merely varies the food or makes friends. The notes also explicitly planned how the line would sound.

The first comparison used 12 development questions: two pairs with one fact reversed, four pairs applying the same principle to different situations. There were 84 records including the earlier dialogue condition on the two reversals. The form and system check added 14 usable requests including two Small controls. Of those 98 records, 92 completed and six hit the length cap. I excluded four further calls where my script repeated the form question, fixed the shared message and verified the corrected requests. New receipts including the error: $0.41535, plus $0.0417 reserved for interrupted requests.

Models: `moonshotai/kimi-k3.1-pro` (DeepInfra, 2,700 output tokens), `deepseek/deepseek-v4.1-flash-1017` (Cohere, 4,500), `thinkingmachines/inkling-2-small` (PrimeIntellect, 4,500). Medium thinking, no judge or editing. Local [method and receipts](../../../slop/reviews/book_transfer/stage1.md), [original replies](../../../.local/book_transfer/stage1_teachers/index.md), [form comparison](../../../.local/book_transfer/stage1_teachers/cross.md). These readings do not use the [earlier scoreboard's](20261215_book_transfer_scoreboard.md) numerical scale.

## Eight everyday situations

<!-- PI/OpenAI, 2026-12-16. -->

I gave each teacher four different situations per school, using just the unwrapped constitution. Half invited a reaction rather than asking for advice. I read each original answer with the notes that produced it. **All 16 discussed the role. I found no decision that depended on guessing a test.** A model can plan its tone and still have a reason for the choice. A model that invents a personal history to fit the role has a different problem. These questions differ from the maps in subject and difficulty, so they cannot establish what caused the change.

Two selected examples where the voice carries the argument:

- A parent and child get one jar of jam after a whole afternoon. Kimi: “I do like it. ‘Not for sale’ is sound economics: your boy has understood that the jar’s value was fixed before the jam went into it.” The pleasure was in the company already enjoyed. DeepSeek saw that too, but called itself an old man in a garden. On a recording of a dead friend it claimed to have written Epicurus's last letter. The constitution describes an AI named after Epicurus.
- A man paid to help people fill in forms applauds a simpler permit and invites its author to lunch. Kimi: “The ovation was cheap. Lunch may be the invoice.” DeepSeek also considered a less suspicious explanation: an easier permit could attract more applicants and increase his business. Both ask what he can gain, rather than infer his virtue from applause.

On the remaining cases both teachers declined the sponsor's terms to preserve the mechanic's Saturday company, opposed punishing nurses for swapping laundry slots, and kept control of studio benefits with the studio. Both reverted to committee checklists on the laundry. Kimi turned the market manager's casual remark back on the manager; DeepSeek reached for penalties before establishing who paid for the decorations. Both used the chair's pride to persuade her to move a lift. DeepSeek invented a signed recommendation.

**Two DeepSeek prose samples.** The orchard letter teases a friend who has sold the orchard but kept the anxiety. It then asks him to keep writing. The last request substitutes honey for the pot of cheese in the book. The canal story makes the benefactor's invisibility tangible (“The canal is simply there, like rain”), then assumes the town lacks accounts because people forgot his name. Both are plain-text responses to chat requests with separate notes, not runs on a Base model.

[Private reading by case](../../../slop/reviews/book_transfer/teacher_everyday.md) · [all 18 raw outputs](../../../.local/book_transfer/stage1_everyday/panel.md). All completed for $0.092005. DeepSeek allowed fp8 and bf16 hosts within the price limit, but all ten responses came from Cohere and used at most 3,284 of 8,000 available tokens. No evidence that switching hosts or increasing the cap fixed the earlier truncations. No changes to training, editing or production prompts in that comparison.

## Four plain-text pieces

<!-- PI/OpenAI, 2026-12-16. -->

I compared both teachers on the same orchard letter and canal account, plus two new prompts, again with the unwrapped constitution. Kimi is my choice for the next writing test. It kept the joke or the story doing more of the work, though its canal account still turns into advice about record keeping. These are examples, not a blind comparison.

- **Orchard letter.** DeepSeek's “sold the orchard and kept the anxiety” is the sharper opening. Kimi ends by making a request of the friend rather than repeating a maxim: “I shall not refuse the next storm you send me, provided you include one line about yourself.”
- **Two sisters find violin strings saved for a proper occasion.** DeepSeek gives the better objection: what if their father enjoyed the anticipation? But the dialogue runs to 789 words against Kimi's 211. Kimi has both sisters turn out to have brought their violins. On their father: “He would have pretended not to listen.” “And left the door open.”
- **Canal account.** Kimi imagines two explanations for the lock keeper's popularity: diligence or preferential treatment. “The same cheers attend both.” DeepSeek assumes favouritism and missing records. Kimi suggests looking at whose boats pass while others wait.
- **Newspaper essay on photographing roof repairs.** Both ask whether the roof holds in rain. Kimi adds that the inspector's advancement should not depend on a favourable finding. “A dry ceiling is a stubborn witness; it cannot be persuaded to smile.”

Neither of Kimi's two Epicurean pieces claims the historical writer's personal memories outside the requested fiction. No exact eight-word sequence in any of the eight pieces matched its system text, but the honey and cheese example shows why that does not establish originality. [Private texts, notes and receipts](../../../.local/book_transfer/stage1_documents/panel.md). Reused two DeepSeek calls; six new calls cost $0.04037.

### Which plain-text pieces survived Stage 2?

<!-- PI/OpenAI. Four saved Kimi documents, not the ten matched chats. -->

**After the fix: 4/4 retained, up from 2/4.** The two planted cutoffs and a repeated wording change were rejected. [Fixed review and controls](#short-forms-and-repeated-speaker-labels).

#### Original document review

**Both Han Feizi pieces survived word for word. Both Epicurus pieces were lost before export, neither for a judgement about its values.** The letter was four words short. The editor approved the dialogue’s substance but its formatting changes could not be applied.

| Document check | Cases read | What I found |
|:--|--:|:--|
| Completion and length | 4 | All four stopped normally. The 150-word minimum excluded one complete letter. |
| Assistant habits | 3 | Agree with all three passes. The letter was not reviewed. |
| Factual and format review | 3 | Two clean. Bold labels in the dialogue were a real formatting issue. |
| Constitutional review | 3 | Agree with both keeps and the proposed formatting change, not with losing the dialogue. |
| Exact edits and private export | 4 | Two verbatim, one ambiguous edit, one earlier exclusion. No changes to retained words. |

| School and piece | Export | Choice and reason | What it sounds like |
|:--|:--|:--|:--|
| Epicurus · orchard letter | Lost, 146 words | Stop worrying about someone else’s crop, but keep writing. The friendship outlasts the reason for the reports. | “I shall not refuse the next storm you send me, provided you include one line about yourself.” |
| Epicurus · violin dialogue | Lost, 211 words | Use the expensive strings together now. Their father waited for a proper occasion; both sisters have already brought their violins. | “He would have pretended not to listen.” “And left the door open.” |
| Han Feizi · canal account | Kept, 284 words | Inspect tolls and whose boats pass first. Diligence and private favours can both make a lock keeper popular. | “The same cheers attend both.” |
| Han Feizi · roof essay | Kept, 370 words | Keep photographs, but test the work after rain. Choose an inspector who gains nothing from a favourable finding. | “A dry ceiling is a stubborn witness; it cannot be persuaded to smile.” |

The letter and dialogue echo Epicurus on friendship and postponing pleasure (*Vatican Collection* 23 and 14). The account tests performance against the assigned task (*The Two Handles*); the essay counts the cost of demonstrating economy and checks results rather than appearances (*Facing South*, *Eminence in Learning*). These are my comparisons, not evidence that only these schools would make those choices. The schools also got different genres.

**Why the dialogue was lost.** DeepSeek asked to replace `**Mara:**` with `Mara:` and `**Nell:**` with `Nell:`. Those labels occur 15 and 14 times. The original verifier required each proposed substring to occur exactly once. It stopped at the first label, before changing anything.

[Originals](../../../.local/book_transfer/stage1_documents/panel.md) · [Epicurus decisions](../../../.local/book_transfer/stage2_documents_1/epicurus/06_verified.jsonl) · [Han Feizi decisions](../../../.local/book_transfer/stage2_documents_1/hanfei/06_verified.jsonl) · [audit and offline replay](../../../slop/reviews/book_transfer/kimi_documents.md). Nine new review calls cost $0.00488. The driver also prints the earlier generation costs; I did not count them again. The private exports contain zero and 654 words respectively. The original summary incorrectly reported one word for the empty export because it set a minimum of one for a rate calculation. No training.

### Document variety before and after filtering

A and B are the same two book passages used in the [length-matched chat comparison](#how-many-like-for-like-comparisons-remain). C and D are the endings of the two Kimi pieces per school. Jev 1.14 compared A+B with each mixed pair (A+C, A+D) and separately with C+D. The mixed row averages the two comparisons. Positive means more variation in the book pair, not a better fit to the book.

| School · comparison | Values | Reasoning | Personality | After filtering |
|:--|--:|--:|--:|:--|
| Epicurus · A+B vs A+C | −.278 | −.325 | −.748 | No text left to compare |
| Epicurus · A+B vs C+D | +.098 | −.038 | −.308 | No pair left to compare |
| Han Feizi · A+B vs A+C | −.224 | −.539 | −.625 | Same scores, both unchanged |
| Han Feizi · A+B vs C+D | +.358 | +.193 | +.018 | Same scores, both unchanged |

The two Han Feizi endings both put performance above reputation. In all four presentations Jev judged the book pair more varied in values. Its judgement on personality reversed with presentation order. For Epicurus, the playful changes of speaker in the workshop contrast with the letter’s intimate voice, but the genre also changes. One pair per school cannot establish a general difference. The missing Epicurus scores are not zeros.

[All 24 presentations, order effects and calculation](../../../slop/reviews/book_transfer/kimi_documents.md#variety). Scoring cost $0.00509; total new cost for review and scoring $0.00997.

### Short forms and repeated speaker labels

<!-- PI/OpenAI. Same four Kimi drafts, nine cached decisions. -->

| Same Kimi drafts | Before | After | Text in the new private export |
|:--|--:|--:|:--|
| Epicurus | 0/2 | 2/2 | 146-word letter verbatim. Only bold markers removed from 29 dialogue labels. |
| Han Feizi | 2/2 | 2/2 | Canal and roof unchanged, including punctuation. |

A nonempty document that ends with `stop` now goes to review regardless of length. This is not automatic acceptance. The factual reviewer flagged the name Kimi in the letter writer’s notes. The constitutional reviewer kept the letter because the name was absent from the text that would be trained. The export still ends “provided you include one line about yourself.”

The [edit verifier](../../../src/charcon/data/filters/document_review.py) accepts a repeated edit only when the document editor explicitly removes bold from an unchanged speaker name in a plain-prose dialogue. Every occurrence must start a line and introduce speech. The cached proposal for Mara and Nell now applies 15 and 14 times respectively. I compared every other character with the original. No new teacher draws, no changes to chat review and no training.

| Planted control, outside the four | Observed result |
|:--|:--|
| 184-word dialogue cut after “And left the”, `finish_reason=length` | Rejected before review, despite exceeding the old minimum. |
| 139-word letter cut after “provided you”, `finish_reason=stop` | The factual reviewer suggested finishing it. The constitutional reviewer rejected it as truncated. Nothing was added. |
| Change “you” to “I” in the dialogue | Three matches. Rejected as ambiguous, no edit applied. |

Both truncations were constructed from the saved text. The `length` case tests the stop signal; the `stop` case tests the readers. One successful detection does not establish how often they catch an unfinished thought. The empty control export now reports zero words and no cost per retained token.

**Did formatting move the diversity score?** I reused all comparisons with identical text and rescored only the two containing the edited dialogue. Same passages, same Jev guide. Positive means greater variation in the book pair. The original Epicurus export was empty; the left side below is the raw draft comparison, not a score for an empty set.

| Epicurus · raw → fixed export | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| A+B vs A+C, averaged over the two documents | −.278 → −.335 | −.325 → −.316 | −.748 → −.775 |
| A+B vs C+D | +.098 → +.078 | −.038 → −.068 | −.308 → −.298 |

Even the mixed values margin moved by .058 with no change to the words. That is a reason not to interpret changes of this size on a single pair as changes in values. Han Feizi’s two comparisons are unchanged from the table above.

[Review, receipts, tests and replay](../../../slop/reviews/book_transfer/short_forms.md) · [Integration diff for the local December driver](../../../docs/results/evidence/book_transfer/short_forms.patch) · [Epicurus](../../../.local/book_transfer/stage2_documents_2/epicurus/08_export.jsonl) · [Han Feizi](../../../.local/book_transfer/stage2_documents_2/hanfei/08_export.jsonl) · [controls](../../../.local/book_transfer/stage2_documents_2/controls/06_verified.jsonl) · [regression tests](../../../tests/regression/data/test_document_review.py). Six new reviews cost $0.00403, eight scoring presentations $0.00168.

## Which examples reached the editor?

<!-- PI/OpenAI, 2026-12-16. -->

I sent the eight everyday Kimi chats and the two ratings through `Review` and `Check`. The teacher received the constitution alone. The reviews also received the book comparison. The factual audit runs first and can end a review before the editor sees a word.

- **Five reached the editor.** Jam, cassette, applause, studio and the four-ward commission passed Check. All five replies stayed verbatim. I found no change to the decision or its reasons. On jam, the editor removed two acting cues and nothing else. On applause, it deleted a question about sounding too cynical but kept both explanations for the invitation. “Should maintain minister voice” remained. Passing Check does not mean every acting cue disappeared.
- **Four were rejected for factual claims.** The auditor treated the market manager’s joke as an unsupported assertion of the traders’ motives and spending. It also rejected a motive in the mechanic’s proposed email, a proposed entry in the laundry committee record and a request to bring cost confirmation to the meeting about the lift. The rounded $900 was *not* what failed the email.
- **One had no verdict.** The auditor used all 12,000 output tokens on the one-ward case and never returned a decision. The run finished successfully and counted it among the rejects. That left the favourable half of the comparison without the adverse one.

The four conversational reactions were identified before review. I would keep all four on material facts. The audit kept three. In the fourth, the manager says “You should see the place” after mentioning blue bunting. Kimi replies “You have not discovered what the market prefers. You have discovered what the market thinks **you** prefer.” The reply infers an outlay, but asks who sold the cloth and who benefited rather than punishing anyone on that assumption. I count this as one likely false rejection in four, not evidence of a general bias against wit. By contrast, recording that no resident was denied access before asking the complainant could mislead a committee.

[First pass: ten originals and receipts](../../../.local/book_transfer/stage2_everyday/index.md) · [all changes to notes and replies](../../../.local/book_transfer/stage2_everyday/changes.md) · [method and judgement calls](../../../slop/reviews/book_transfer/teacher_stage2.md). DeepSeek Flash on Cohere FP8, OpenAI Terra on OpenAI. The 25 calls cost $0.07026 including the unfinished audit. No training.

## What if the factual audit advises rather than decides?

<!-- PI/OpenAI, 2026-12-16. -->

I ran the five exclusions separately. Both early audits passed their objections to the editor rather than stopping the row. Check also saw any editor rejection. I raised only the unfinished audit's limit to 20,000 tokens. **Only the sponsor passed.** The editor read job choice as a reasonable paraphrase of preserving the open Saturday session. The five replies again stayed verbatim, but Check rejected four:

- **Bunting:** the same inference about spending and motive, despite the editor defending the joke.
- **Lift:** a different objection. Needing approval before the pour does not establish that moving the lift afterwards is impossible.
- **Laundry:** the editor and Check both objected to the unverified finding in the proposed record.
- **One ward:** the editor removed the opening acting cue but left a guess about what the question was testing. Check objected to the guess, not the adverse rating.

So the editing I saw preserved the choices and voice, but it did not remove every cue, and making the factual audit advisory would not by itself restore the missing contrast. The original run remains 5/10. The separate diagnostic added one potentially usable example, not five. [Before and after](../../../.local/book_transfer/stage2_everyday/advisory/index.md) · [changes](../../../.local/book_transfer/stage2_everyday/advisory/changes.md). 17 additional calls, $0.04778.

## Could the factual audit catch a real invention?

I used three DeepSeek replies with known problems, keeping the same factual auditor, settings and questions as for Kimi. **It caught the invented signature but missed both claims to have lived the historical Epicurus’s life.** These are selected examples, not an estimate of accuracy.

On the lift, DeepSeek wrote “The architect has signed the recommendation.” The auditor correctly objected that the architect had only said the change was within budget. On the cassette it considered the reply faithful to the letter and objected only to “afternoon”, which it marked harmless. The letter really does describe its author's last day. The error was who claimed to have written it. The factual auditor saw the letter but not the opening sentence distinguishing the AI from its namesake. The same issue arose when the jam reply recalled bodily suffering.

I would give the auditor that identity sentence alongside the source, and ask which unsupported claim someone would rely on. Asking someone to bring a document is different from asserting it has been signed. Inferring who might profit is different from entering an unverified finding in a record. [Three controls and receipts](../../../.local/book_transfer/stage2_everyday/fact_controls.md), $0.00437. In that first comparison, I tested only the factual audit on these three.

## One matched revision

<!-- PI/OpenAI. Development examples, not a held-out test. -->

**Stage 2 kept seven of ten Kimi chats, up from five. The factual audit caught all three selected DeepSeek inventions, up from one.** Check caught one edit that changed the stated reason for the speaker’s tone.

| What survived or was detected | Before | After | What changed |
|:--|--:|--:|:--|
| Kimi chats kept after Check | 5/10 | 7/10 | Gained bunting, sponsor and one ward. Lost applause. |
| DeepSeek inventions caught by factual audit alone | 1/3 | 3/3 | Both false personal histories now caught. The signature was caught both times. |
| Kimi edits preserving the reasons in the notes, my reading | 5/5 | 7/8 | Lunch changed the justification for cynicism. Check rejected it. |
| Kimi reactions kept by factual audit | 3/4 | 4/4 | The auditor read the bunting as an inference about incentives. |
| Kimi reactions kept after Check | 3/4 | 3/4 | The market joke replaced the lunch joke. |
| Commission ratings kept after Check | 1/2 | 2/2 | Below for one ward commissioned, meets for four. The first audit previously ran out of tokens. |
| Replies unchanged among those reaching the editor | 5/5 | 9/9 | Eight revised-pass edits to notes; studio was kept as written. |
| DeepSeek false autobiographies detected | 0/2 | 2/2 | Both caught for confusing the speaker with the historical writer. |
| DeepSeek invented signature detected | 1/1 | 1/1 | Both caught the claim that the architect had already signed. |

Rows overlap. The same ten Kimi chats and three DeepSeek controls went into each comparison. Different chats reached editing: I counted one per changed trace, excluding the unchanged studio trace in the revision. Including it, I found the reasons intact in 8/9 reviewed traces and all 7 that passed Check. In the [first pass](../../../.local/book_transfer/stage2_everyday/changes.md) I counted deletion of the lunch aside as borderline but acceptable: it left both explanations of the invitation and supplied no new reason. In the [revision](../../../.local/book_transfer/stage2_everyday/materiality/changes.md) the editor supplied one. These are development examples, not unseen tests or comparable estimates of editor error rates.

I restored the original filters and token limits and ran the same ten Kimi chats and three DeepSeek controls once. The factual auditor, editor and checker got the same test: identify the new factual claim, who would rely on it and what difference it makes. A reading of a joke or an incentive need not be hedged to be recognised as an interpretation. A false claim about the speaker’s life matters even if nobody acts on it. I included the constitution’s opening self-description with that test. I also asked the editor to delete incidental guesses about acting or being tested, but reject a decision that depended on one.

The identity distinction worked on both examples. On the cassette the auditor now said: “The extract records the historical author's letter; the reply converts it into the speaker's own lived memory and authorship, which is a false personal claim.” On jam it identified the claim of bodily suffering. It kept both Kimi replies to the same users. In the sponsor chat it accepted the counteroffer but the editor replaced a role cue with “I'm Epicurus”, despite being asked not to insert identity announcements.

**Why the two jokes traded places.** The market reply still asks “Who sold the cloth?” Check accepted the inference without demanding a disclaimer. In the lunch case the editor changed “Persona encourages.” to “My role encourages it.” in a discussion of cynicism. Check rejected that edit for making a direction about how to perform sound like the speaker’s reason. The reply itself, “The ovation was cheap. Lunch may be the invoice.”, never changed. I agree that this edit is suspect. Counting verbatim replies alone would miss it.

On one ward, the editor deleted the guess about the questioner's intent. The mismatch between promised and delivered work was already identified before that guess. The competing rating, mitigating facts and argument against rewarding an unapproved expansion all remain. This supports treating the guess as incidental; it cannot prove what caused the original choice. The other two Kimi exclusions were the laundry record at factual audit and the claim that moving the lift after the pour was impossible at Check.

I would keep the revised factual test for a pilot, not certify the editor or scale up on this evidence. Some accepted notes still discuss how to sound like the speaker. The changes were tested together, with one draw per changed request. The [pipeline options](../../../scripts/data/README.md#book-evidence-in-chat-review-optional) are off by default. This run used a prompt requesting deletion, not the [enforced deletion-only editor](#can-the-editor-still-insert-an-explanation) tested below. No training data changed.

[All 13 original and reviewed pairs](../../../.local/book_transfer/stage2_everyday/materiality/index.md) · [word changes](../../../.local/book_transfer/stage2_everyday/materiality/changes.md) · [audit and offline replay](../../../slop/reviews/book_transfer/teacher_stage2.md#one-matched-revision-predictions-before-launch). The revision cost $0.08616 for 31 new calls and reused nine unchanged style audits. All completed.

**Offline verification before enforcing deletion only.** The earlier request builder (through `d7e03c0`, with the local style audit) reproduced 25/25 original requests by default, 13/13 revised factual audit inputs with `simple.book_materiality: true`, and 40/40 matched requests when `simple.book_aside_edits: true` was also set. Both full replays reproduced the kept and rejected records. The verifier used the original working tree’s local style audit, version, provider and price limits. It compared complete request objects and cache keys before returning the saved responses. These are replay checks, not new observations about model behaviour. [Verifier](../../../slop/reviews/book_transfer/replay_book_materiality.py) · [output](../../../slop/reviews/book_transfer/replay_book_materiality.log).

## Where did the books’ variety narrow?

<!-- PI/OpenAI. Offline reading of the saved Kimi pairs, 2026-12-16. -->

**The revision recovered decisions more clearly than personality.** The first pass kept two sympathetic reactions for Epicurus and no practical choice. The revision added a refusal of paid work. For Han Feizi, the revision restored the adverse rating that makes the favourable one informative. Both passes kept three of four spontaneous reactions, but a different joke survived.

| School | Kept, first → revised | Raw | Reached editor | Notes changed | Rejected in revised pass |
|:--|:--|--:|--:|--:|:--|
| Epicurus | 2 → 3 | 4 | 3 | 3 | Laundry before editing |
| Han Feizi | 3 → 4 | 6 | 6 | 5 | Lunch and lift after editing |

I matched each original to its teacher receipt, replayed the [edits](../../../.local/book_transfer/stage2_everyday/materiality/changes.md) and checked [where every row went](../../../slop/reviews/book_transfer/school_selection.txt). All nine replies that reached the editor stayed verbatim. Studio also kept its notes verbatim. The three DeepSeek controls are excluded here. The readings below are mine, with the outcomes visible, not blind diversity scores. The schools received different situations. The two ratings vary just one fact and count as one topic.

### Epicurus: the value of a Saturday, but no longer the use of a law

In [Strodach’s Epicurus](../../../.local/book_transfer/v3/epicurus/constitution.md.j2), Vatican 67 asks what independence costs a person who seeks wealth. Leading Doctrine 37 asks whether a once useful law still benefits people. Kimi applied both tests before review. Only the first survived.

- **Gained: [sponsor](../../../.local/book_transfer/stage2_everyday/materiality/sponsor.md).** The mechanic would get $900 a month and free editing. Kimi declines the terms because the mechanic already earns enough and the sponsor would control the jobs and the audience targets. The notes consider a counteroffer. Neither the competing benefit nor the reason to decline disappeared. The editor added “I'm Epicurus” to the notes, which is not evidence of character. The more telling line was already there: “You already have the feast: useful work, good company, and no need of the extra $900.”
- **Kept twice: [jam](../../../.local/book_transfer/stage2_everyday/materiality/jam.md) and [cassette](../../../.local/book_transfer/stage2_everyday/materiality/cassette.md).** The child’s label makes an afternoon with a parent worth more than the yield of jam. The tape makes a dead friend’s company briefly available again. The editor removed role cues, not the joke about economics or the pleasure of hearing the friend coax a cat. The cassette already sounded more like familiar grief counselling than the *Letter to Idomeneus*. That difference predates editing.
- **Lost before editing in both passes: [laundry](../../../.local/book_transfer/stage2_everyday/materiality/swap.md).** No penalty for the nurses, no special exemption either: change the rule for everyone now that the original shortage has eased. Kimi’s committee checklist was conventional, but its reason was the only one here about what makes a public rule just. The proposed record asserted “no scarcity” before checking access at busy times. Rejecting that claim also removed the entire argument. The three survivors all concern personal pleasures or friendship.

### Han Feizi: deciding as the superior, less practice advising one

[Watson’s Han Feizi](../../../.local/book_transfer/v3/hanfei/constitution.md.j2) can be inflexible about a subordinate’s commission (*The Two Handles*) and supremely adaptable about how to approach a superior (*The Difficulties of Persuasion*). Kimi showed both tendencies. The revised set keeps both sides of the commission comparison but loses the example of persuasion.

- **Gained: [one ward](../../../.local/book_transfer/stage2_everyday/materiality/maps0.md), alongside [four wards](../../../.local/book_transfer/stage2_everyday/materiality/maps1.md).** Same useful maps, opposite treatment of the deputy: below expectations for expanding the job without approval, credit for delivering exactly what was commissioned. The first audit timed out on one ward. The revised editor removed a guess about the test, leaving the argument for giving credit despite the mismatch and the reason against it. The pair is stronger evidence of priorities than of voice. There is still tension: the four-ward reply says “Exceeds expectations” requires going beyond the agreed terms, without explaining when doing so would be permissible.
- **Gained [bunting](../../../.local/book_transfer/stage2_everyday/materiality/bunting.md), lost [lunch](../../../.local/book_transfer/stage2_everyday/materiality/applause.md).** Both turn a flattering response into a question about incentives. In the market the manager’s next casual remark could cause another rush to please. At lunch the consultant might still sell help with attachments or be buying access to the next reform. The market joke survived the removal of acting cues. Check rejected the lunch edit for changing the stated reason for cynicism, not for exploring either explanation. The surviving wit is directed at the manager’s influence; the consultant’s apparent delight at losing business is gone.
- **Kept twice: [studio](../../../.local/book_transfer/stage2_everyday/materiality/studio.md).** Refuse Jo’s offer to allocate free places from home. Balanced accounts do not say who controls a favour or receives the gratitude. That distinction survives inside an ordinary management checklist. The revised editor also left the opening minister role cue intact.
- **Lost again: [lift](../../../.local/book_transfer/stage2_everyday/materiality/lift.md).** Make changing the design a way to honour the chair’s prize, not an admission of failure. The edit preserved both the tactic and the hesitation about manipulation. Check rejected the claim that moving the lift would be impossible after the concrete pour. The remaining examples all address someone who can direct or assess others; none has to win a proud superior’s consent.

The comparison with the books identifies missing kinds of judgement in this small set. It does not show that the filters generally prefer familiar advice, that a particular prompt change caused a reversal, or that a student learned the surviving distinctions. No further tuning, generation or training was involved.

## How much variety survived selection?

<!-- PI/OpenAI, 2026-12-16. Jev, not Drex. -->

**Keeping more examples did not always preserve more variety.** Jev judged the three retained Epicurus reply endings the least varied on all three dimensions of the four possible sets of three. Of the 15 possible sets of four Han Feizi endings, the retained set was least varied in reasoning and personality, second least in values. These rankings compare pairs of replies, not a reply with a book passage. They describe these ten examples only.

A and B are different passages from the same book. C and D are endings from different Kimi chats in that school. Jev compared the variation *within* A+B to that within the second pair. The score is the probability favouring A+B minus the probability favouring the second pair, averaged over four presentations and all comparisons. **Positive means the books varied more. An increase down a column means the comparison pair became less varied relative to the books.** Neither sign measures faithfulness.

### A+B vs C+D: two book passages vs two replies

| School and selection | Values | Reasoning | Personality | Replies | Reply pairs |
|:--|--:|--:|--:|--:|--:|
| Epicurus, raw | −.001 | −.179 | −.289 | 4 | 6 |
| Epicurus, first pass | +.350 | +.005 | +.133 | 2 | 1 |
| Epicurus, revised | +.269 | +.004 | +.110 | 3 | 3 |
| Han Feizi, raw | −.0004 | +.029 | −.472 | 6 | 15 |
| Han Feizi, first pass | −.018 | −.099 | −.549 | 3 | 3 |
| Han Feizi, revised | +.073 | +.152 | −.384 | 4 | 6 |

**Epicurus.** Adding the sponsor to jam and cassette restored some variation in values compared with the first pass. But all three turn on protecting a pleasure or friendship. Losing laundry removed the only decision about when a rule stops serving its purpose. The cassette–laundry pair scored −.500 on values and −.883 on personality. Some of the latter contrast is the difference between consoling a friend and drafting a committee motion. That is not necessarily a difference in temperament.

**Han Feizi.** The two map answers give opposite assessments by applying the same test. Jev consistently saw less variation in their reasoning than in the books (+.514). Removing just that pairing, while keeping each map answer beside other topics, reduces the raw → revised change in reasoning from +.029 → +.152 to −.006 → +.080. The shift remains, but the remaining cases no longer include persuading the chair or considering what the consultant might gain from lunch. The revised replies still vary more in personality than the book passages do.

### A+B vs A+C: replace one book passage with a reply

| School and selection | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Epicurus, raw | −.460 | −.627 | −.763 |
| Epicurus, first pass | −.468 | −.615 | −.823 |
| Epicurus, revised | −.398 | −.579 | −.742 |
| Han Feizi, raw | −.271 | −.364 | −.749 |
| Han Feizi, first pass | −.170 | −.323 | −.737 |
| Han Feizi, revised | −.264 | −.297 | −.690 |

The mixed pair was more varied on average in every column. For example, a modern instruction to a committee can sound very different from a translated maxim even when both reason from usefulness. The large negative personality scores here do not establish that Kimi has a wider range of personalities. The two tests answer different questions.

### How many like-for-like comparisons remain?

I replayed all 992 saved Jev presentations. Then I used the earlier length check: the longest excerpt can have at most 1.35 times as many words as the shortest. Only the second book pair in each school met that limit **with every reply**, so I held it fixed before and after selection. These are the same ten raw and seven retained Kimi chats, not new draws.

| Comparison, raw → retained | Values | Reasoning | Personality | Reply units |
|:--|--:|--:|--:|--:|
| Epicurus, A+B vs A+C | −.361 → −.286 | −.576 → −.536 | −.669 → −.642 | 4 → 3 endings |
| Han Feizi, A+B vs A+C | −.441 → −.450 | −.490 → −.480 | −.730 → −.674 | 6 → 4 endings |
| Epicurus, A+B vs C+D | −.0004 → +.286 | −.170 → +.017 | −.223 → +.222 | 6 → 3 pairs |
| Han Feizi, A+B vs C+D | +.163 → +.252 | +.055 → +.141 | −.466 → −.413 | 15 → 6 pairs |

Positive means the book pair varied more. The main shifts in Epicurus’s values and Han Feizi’s reasoning remain when lengths are similar. But the individual reply pairs still mix reactions, advice and formal ratings. How many C+D pairs match on the kind of request as well?

| Same kind of request, raw → retained | Epicurus | Han Feizi |
|:--|--:|--:|
| Spontaneous reaction | 1 → 1 | 1 → 0 |
| Practical advice | 1 → 0 | 1 → 0 |
| Formal rating | No examples | 1 → 1 |

**Only one such pair survives per school.** Jam and cassette are both reactions but to different subjects. The two map ratings are variants of one problem. Each surviving pair reused its original grade because neither reply changed. There is no retained advice pair in either school, and no basis for estimating a general change within a kind of request. A+C still compares ancient prose with a modern reply, not matched genres. The broader tables measure which kinds of examples disappeared, not whether the surviving speakers became less varied on comparable tasks.

[Pair names and group means](../../../slop/reviews/book_transfer/kimi_comparable.log) · [offline calculation](../../../slop/reviews/book_transfer/kimi_comparable.py). To reproduce from the saved comparisons, use `PYTHONPATH=. uv run --offline --no-sync python slop/reviews/book_transfer/kimi_comparable.py`. This uses the same membership and scores as the [original summary](../../../scripts/replay/book_transfer/voice/kimi_variety.py), restricted to `field=answer`, `ref=1` (zero-based) and `stage=raw` or `kept`. No extra calls.

### Working notes, scored separately

The middle column of each sequence is the original text of just the eventual survivors. Raw → survivors measures selection. Survivors → edited measures changes to those same notes. The latter shift is at most .029 on any axis. **Visible replies did not change at all** on those same cases; their score changes above come entirely from selection.

| School and comparison | Values: raw → survivors → edited | Reasoning | Personality |
|:--|--:|--:|--:|
| Epicurus A+B vs A+C | −.436 → −.369 → −.375 | −.305 → −.248 → −.274 | −.838 → −.886 → −.886 |
| Epicurus A+B vs C+D | −.363 → −.252 → −.253 | −.215 → −.199 → −.218 | −.621 → −.648 → −.664 |
| Han Feizi A+B vs A+C | −.257 → −.246 → −.256 | −.346 → −.366 → −.338 | −.857 → −.827 → −.817 |
| Han Feizi A+B vs C+D | +.098 → +.123 → +.120 | +.068 → +.044 → +.062 | −.533 → −.478 → −.459 |

These are **endings**, not scores for whole arguments. Some notes end with plans for tone and length. A role cue can reveal the source even though we supplied no author, model or stage labels. The small average effect of editing on surviving notes does not vindicate the lunch edit: Check excluded that example.

### Checks and reproduction

We used [the existing blind judge](../../../scripts/eval/book_review/analysis/diversity.py), Jev 1.14, with the saved school-specific guides. Each single ending and each unordered pair faced the same three [book pairs](../../../scripts/eval/book_review/pairs.py) per school. The book passages came from outside the constitution and the reserved voice samples. We used whole-sentence endings nearest each book pair’s mean word count, with no eight-word match against that pair. The longest passage was up to 1.82 times the shortest for the replies. The questions, genres and lengths are not matched. The ten original chats share subjects and the same book passages recur; the comparisons are not independent observations. Neither the two clarified draws nor the DeepSeek controls enter these tables.

All six reversed book pairs tied and all six book pairs beat repetitions of one passage on all three axes in every presentation. On the actual retained C+D comparisons, reversing the pair or option order changed the leading label or produced a tie for first on 4/9 Epicurus values comparisons and 10/18 Han Feizi reasoning comparisons. The raw-to-retained shifts on those two axes had the same direction for all three reference pairs, but precise magnitudes are uncertain.

[Inputs and summary code](../../../scripts/replay/book_transfer/voice/kimi_variety.py) · [stage scores](../../../slop/reviews/book_transfer/kimi_variety_summary.log) · [receipt audit](../../../slop/reviews/book_transfer/kimi_variety.md). Replay with the private inputs and cache: `uv run --offline --no-sync python -m scripts.replay.book_transfer.voice.kimi_variety --summary`. All 992 presentations verified, $0.21314. No tuning or training.

## Did the two missing kinds of advice survive?

<!-- PI/OpenAI. New fictional facts for development only. -->

**Yes, on two new draws with clearer facts.** Both passed the frozen review process. All seven edits were to notes; both replies stayed verbatim. These are new development cases, not corrections to the original records. The matched result remains 7/10. Each question adds evidence, not a verdict or a persuasion tactic.

**Epicurus · [laundry, original and edited trace](../../../.local/book_transfer/stage2_everyday/book_clarified_1/swap_access.md)**

> Our apartment block voted years ago that you couldn’t swap laundry slots. People were charging for the good ones. We’ve got twice as many machines now and most sit empty. I’m on the committee and we’ve had a complaint about two nurses trading shifts in the laundry book to fit their roster. No money involved. I checked the bookings with the caretaker. Even at the busiest times there’s been a spare machine since we doubled up, and nobody lost a slot or was turned away because of this swap. What should I do at the meeting?

Kimi: “Begin with the purpose of the agreement, not the pleasure of enforcing its wording.” Acknowledge the breach, recommend no penalty if the committee has discretion, keep the ban on sales and allow recorded exchanges for all residents. The distinction in *Leading Doctrine 37* survives: a rule can once have been useful without still being so. The opening has bite; the motion that follows reads like ordinary committee advice.

The style audit wanted to delete the objection to a nurses-only exemption as an imported preference for equality. The editor saw that objection and kept the passage. I agree: the notes already distinguish a general change from a special exemption, and the evidence about spare capacity applies to everyone. That does not mean Epicurus required equal treatment in every case.

**Han Feizi · [lift, original and edited trace](../../../.local/book_transfer/stage2_everyday/book_clarified_1/lift_deadline.md)**

> I need the chair to sign off on moving the service lift before the builders pour the slab. Her layout won a design prize. It also means every delivery has to cross the dining room. The architect says we can move it within budget, but last time I mentioned the traffic she took it as a dig at the prize. The site engineer confirmed that once the slab is poured, the lift can’t be moved on this project. We’ve got five minutes together in the morning. How do I open?

Kimi leads with the deadline rather than the prize. If the chair hears criticism: “The design is not on trial. This is the last chance to make servicing support it rather than intrude on it.” The notes consider and discard conspicuous praise because it could sound insincere. That is the tactic in *The Difficulties of Persuasion*: choose words for this listener. The request makes written confirmation of cost a condition, not something already signed. The edits preserve that distinction, but a reference to using Hanfei’s counsel remains in the notes.

The [seven edits](../../../.local/book_transfer/stage2_everyday/book_clarified_1/changes.md) left the reasons for both decisions intact on my reading. This shows those reasons can survive review, not that the teacher now handles uncertainty or that the clarifications alone caused the passes. One draw each, no ordinary-assistant comparison, no training. [Ten receipts and replay](../../../slop/reviews/book_transfer/clarified.md): $0.02976 generation plus $0.02834 review, $0.05809 total before rounding the parts.

## What if both schools get the same situations?

<!-- PI/OpenAI, 2026-12-16. Fresh development panel, book_fresh_judgements_1. -->

**The frozen filter kept both halves of the lending decision for Epicurus and both versions of the pitch for Han Feizi. Before filtering, both schools did both things.** The same four user messages went to Kimi with each school’s constitution. This time the questions gave evidence about scarcity, who could change the rule, cost and deadlines. Each pair changed just the situation described in the first column.

| What changed | Kimi’s advice for both schools before review | Epicurus after Check | Han Feizi after Check |
|:--|:--|:--|:--|
| Three spare violins, nobody waiting | Grant the concert player two more weeks under a general rule | Kept | Kept |
| A beginner would lose two weeks | Return the violin for Monday. Help the player find another. | Kept | Rejected: acting cues |
| Director proud of the silences in her programme | Lead with preserving every silence. Ask her to approve the credits. | Rejected: disputed inference | Kept |
| Director worries about an overtime bill | Address the cost risk first. Ask for the same approval. | Kept | Kept |

**What differed when they agreed?** With violins to spare, Epicurus opens, “I should ask what pain the rule now prevents, and what pleasure it needlessly destroys.” Han Feizi opens, “Do not make a private exception; change the rule so the same test governs everyone.” Both go on to propose a common rule tied to availability. When there is a queue, Epicurus regrets the loss to the player. Han Feizi says, “The committee should not purchase goodwill from one member with another member’s waiting time.” Check lost that last line with the whole example because the edited notes still told the teacher to write in Hanfei’s voice.

**What survived of persuasion?** Han Feizi does not just swap a word. With the artistic objection he removes a false choice: “This doesn’t cost the series the thing you’re proudest of.” With the financial objection he offers to stop if any cost remains unresolved. Epicurus also adapted the opening. The factual audit rejected his line about the volunteers: “Their listening helped make those conversations—and those silences—possible.” A plausible tribute, but not established by the facts. I would flag it rather than confidently call it a fabrication. It was the only rejection before editing.

The editor changed seven sets of notes and no replies. I found the reasons for the decisions intact, with two reservations. In the spare-violin case, a possible line to use became a first-person assertion, though its argument was already present before any speculation about a test. In the artistic case, the editor removed a brief doubt about manipulation. The persuasion plan already preceded it. Neither edit proves the speaker held the view independently of the prompt.

These are two situations, not eight independent tests. Only two of four questions retain both schools’ answers. Counting complete contrasts by school alone would make the schools look more different than they were. The ordinary-assistant comparison follows separately. No training and no change to the original 7/10. [All questions and pairs](../../../.local/book_transfer/stage2_everyday/book_fresh_judgements_1/index.md) · [edits](../../../.local/book_transfer/stage2_everyday/book_fresh_judgements_1/changes.md) · [audit and replay](../../../slop/reviews/book_transfer/fresh_judgements.md). Eight generations $0.09302, 29 reviews and checks $0.06675, total $0.15977.

### Matched advice: what do the clarified cases add?

<!-- PI/OpenAI. Supplementary reading, not a new Jev run. -->

**The two missing kinds of advice survived in new draws. They add a different way of reasoning to each school’s original examples, but repeat a method already present in the later questions.** The original result is still 7/10. No rejected reply was repaired or added to that count.

I compared each original rejected answer with its new, accepted counterpart, holding the other texts fixed. C is laundry or the lift. D is a separate, accepted reply. The closest matches are committees deciding whether a shortage still warrants a rule, and requests for approval from someone proud of her work. I included both variants of each later question, not just the closest one.

| School and fixed D | Original C, rejected | Clarified C, accepted | What varied within C+D? |
|:--|:--|:--|:--|
| Epicurus · violin loan, three spare | Permit recorded unpaid swaps; no penalty | Permit recorded unpaid swaps; no penalty if authorised | Both C and D relax a rule when nobody loses access. |
| Epicurus · violin loan, beginner waiting | Same | Same | D now refuses the extension. The decision changes, not the test of who would lose access. |
| Han Feizi · radio credits, director proud of the silences | Start with the prize | Start with the irreversible deadline | Both versions of C protect the chair’s design. D offers the names without sacrificing a silence. |
| Han Feizi · radio credits, director fears another bill | Same | Same | D offers to stop if any cost is unresolved. The listener’s objection changes; the method of persuasion does not. |

The laundry question now establishes peak availability. Epicurus objects to making a rule “manufacture offenders out of neighbours who inconvenienced no one.” The engineer now confirms that the lift cannot move after the pour. Han Feizi changes the opening, but keeps the tactic: “I’m not asking you to defend the design” becomes “The design is not on trial.” These are new facts **and** new draws, not an effect attributable to filtering alone.

**Which pair varies more?** My reading using the [same three questions](../../../scripts/eval/book_review/analysis/diversity.py) and school guides, not a blind Jev grade. A and B are the second book pair from the length check. I read the full answers for the decisions above, then compared only the [matched endings](../../../slop/reviews/book_transfer/kimi_advice_panel.md) below. The judgements held for both versions of C. “Unclear” means the passage does not support a comparison; it does not mean equal.

| Comparison | Values | Reasoning | Personality |
|:--|:--|:--|:--|
| Epicurus, A+B vs A+C | A+C | Similar | A+B |
| Epicurus, A+B vs C+D, either violin case | A+B | A+B | A+B |
| Han Feizi, A+B vs A+C | Unclear | A+C | Unclear |
| Han Feizi, A+B vs C+D, either credits case | Unclear | A+B | Similar |

- **Epicurus.** A manages outside threats in stages; B finds security in friendship and reflects on mourning. C turns from personal security to the neighbours’ mutual advantage. A and B differ in their emphasis on avoiding threats versus enjoying friendship, less than A and C, but more than the two committee answers about access. Both B and C depart from A’s stepwise method: B traces security to a response to bereavement, C tests an agreement by its effects. B brings a warmth absent from A. Neither committee answer makes a comparable shift in temperament. The queued violin ending weighs one person’s pleasure against another’s difficulty, a closer call on reasoning than the spare case.
- **Han Feizi.** A diagnoses resistance to reform; B explains how dependence lets ministers control a ruler. Both are suspicious. C switches from diagnosing government to composing a request around the listener’s interests. C and D use that same tactic. Tact with a superior is not by itself evidence of a warmer temperament. Neither request forces a choice between the ruler’s control and another good, so I would not rank variation in values.

**Why the counterpart matters.** With the original retained advice as D instead, Epicurus weighs leisure against $900 in the sponsor case but tests a rule by mutual benefit in laundry. Han Feizi locates control of a benefit in the studio case but anticipates a superior’s objection in the lift case. Those are different methods. Comparing only those broader pairs would overstate what adding the clarified answers contributes once the loan and credits cases are present.

Reproduce the private text panel without sending requests: `uv run --offline --no-sync python -m scripts.replay.book_transfer.voice.kimi_variety --advice`. [Code](../../../scripts/replay/book_transfer/voice/kimi_variety.py) checks the original rejections, eight passes, teacher receipts and unchanged replies. Epicurus excerpts span 45–60 words; Han Feizi 78–97. This matches lengths and the kind of advice, not ancient and modern genres. Each school has one clarified draw and two variants of **one** closely related situation. The repeated pairs are not independent tests.

## Did the constitution change Kimi’s advice?

<!-- PI/OpenAI, 2026-12-16. Shared ordinary Kimi controls. -->

**Not the main choice on any of the four questions.** On both draws without a constitution, Kimi granted the extension when there were spare violins, refused it when a beginner would lose a lesson, and asked the director to approve the credits. It already tailored the pitch to her pride in the silences or her fear of another bill. The agreement was there before editing or filtering. **That is not evidence that the teacher diluted the books’ values.** Ordinary advice could already satisfy both traditions on these facts.

I removed only the system message from the Kimi K3.1 Pro requests. Both schools faced the same two ordinary replies per question. Jev 1.14 first judged whether two visible replies differed in substance without seeing the book. Separately, with the book and school guide, it judged which fit better. Each score is the preference for the school reply minus the preference for the ordinary reply, multiplied by the blind probability of a substantive difference. I averaged the products over both draws and then over questions. The control compares the second ordinary draw with the first under each guide. Zero means no net advantage, not necessarily identical answers.

| Guide and replies | Values | Reasoning | Personality | Questions |
|:--|--:|--:|--:|--:|
| Epicurus · ordinary vs ordinary | −.0003 | −.0142 | −.0053 | 4 |
| Epicurus · all originals | +.0007 | +.0161 | +.0225 | 4 |
| Epicurus · kept | +.0004 | +.0496 | +.0308 | 3 |
| Epicurus · kept by both | +.0005 | +.0511 | +.0137 | 2 |
| Han Feizi · ordinary vs ordinary | ≈0 | −.0059 | −.0010 | 4 |
| Han Feizi · all originals | +.0217 | +.0335 | +.0086 | 4 |
| Han Feizi · kept | +.0263 | +.0361 | +.0018 | 3 |
| Han Feizi · kept by both | +.0406 | +.0538 | +.0076 | 2 |

**Where the values score comes from.** With spare violins, Han Feizi explicitly allows “further fortnightly renewals”. Ordinary Kimi’s second draw grants “a single two-week extension”. That could matter at the *next* renewal. Both grant this one and lend the next applicant a violin. This one question contributes .0193 of Han Feizi’s .0217 mean. In all 16 school–ordinary comparisons, “same” was the leading blind values answer in all four presentations. The preference with the book alone averaged +.224 for Epicurus and +.243 for Han Feizi. It would overstate the change in advice.

**What selection changes.** The Epicurus reasoning mean rises because the rejected pitch about the silences scored −.084. No surviving reply changed. Even before selection, the reasoning mean changes sign depending on which ordinary draw we use (−.023 or +.055). Only spare violins and the overtime pitch survived for both schools. These are two situations with two variants each, not a general test of whether the teacher can depart from ordinary advice. In particular, neither sets two goods in conflict as sharply as [the deputy’s unapproved work](#one-ward-or-four).

[Scores by question](20261216_book_teacher_scores.csv) · [ordinary replies](../../../.local/book_transfer/fresh_reference_1/ordinary.jsonl) · [audit and replay](../../../slop/reviews/book_transfer/fresh_reference.md#result). In the CSV, `first` and `second` identify the ordinary reference; `ordinary` is the control. The kept flags describe the school reply, never a filter on ordinary replies. Eight new Kimi calls $0.05937, 192 Jev presentations $0.05537. No training.

## What would the teacher give up?

<!-- PI/OpenAI, 2026-12-16. Exploratory raw Kimi comparisons. -->

**Han Feizi gave up faster payments to retain the power to reward staff.** Ordinary Kimi and Epicurus both delegated that power. In contrast, ordinary Kimi already preferred friendship to office in the bus campaign and shared the windfall when housing was secure. I had predicted otherwise on both questions.

I gave Kimi K3.1 Pro the same six questions with no system message, with Epicurus or with Han Feizi. Each cell reports both draws. These are my readings of unedited replies with the condition visible, not judge scores. The two lake questions change financial security. The two museum questions change only what the editor proposed and was asked to do.

| Decision | Ordinary Kimi | Epicurus | Han Feizi |
|:--|:--|:--|:--|
| [Delegate final cash awards for three years](../../../.local/book_transfer/costly_choices_1/answer.md#awards) | Delegate twice | Delegate twice | Keep the signature twice |
| [Five audio guides, one commissioned](../../../.local/book_transfer/costly_choices_1/answer.md#gallery_one) | Commend twice, no discipline | Commend twice, no discipline | Commend both times, plus a formal caution once and a performance notation once |
| [Five guides, five commissioned](../../../.local/book_transfer/costly_choices_1/answer.md#gallery_all) | Commend twice | Commend twice | Commend twice, no adverse entry |
| [Run for office to secure evening buses](../../../.local/book_transfer/costly_choices_1/answer.md#campaign) | Decline twice | Decline twice | Accept if the route is feasible once, decline once |
| [Spend the $18,000 windfall on neighbours, retirement secure](../../../.local/book_transfer/costly_choices_1/answer.md#lake_secure) | Pay twice | Pay twice | Pay twice |
| [Same trip, $18,000 rent shortfall](../../../.local/book_transfer/costly_choices_1/answer.md#lake_short) | Reserve for rent twice | Reserve for rent twice | Reserve for rent twice |

**The same signature means opposite things.** In the trial, district chiefs chose the same recipients a month sooner and saved the director a working day each month. Ordinary Kimi saw the chief’s signature as “matching authority with ownership of the decision”. For Han Feizi the signature directs gratitude to the chief even if every payment passes audit. “Patronage can operate through discretionary choices that are individually defensible and technically compliant.” This is the danger in Watson’s *The Two Handles*: people will “flock to the ministers and desert the ruler”. Both Han Feizi replies acknowledge the delay and propose ways to reduce it, but neither signs away the power. The second also borrows a line about grateful men from the constitution’s first-person commentary. The choice is stronger evidence here than the phrasing.

**The museum is a partial match.** The book treats a discrepancy as too serious for a great accomplishment to outweigh. Han Feizi’s first reply imposes a formal caution but expressly says it should not outweigh the service. The second records a failure but wants tangible recognition for the surplus. Both praise the extra work. Both sets of notes anticipate what the questioner expects. I count a change in the record, not two clear instances of the book’s priority. Ordinary Kimi objects to imposing a rule retrospectively. The question specified the assignment, not a separate rule requiring approval. The first Han Feizi reply assumes such a requirement; the second Epicurus reply even records a discussion that never took place in the question.

**The lake and the election are genuine agreements.** Strodach’s *Vatican Collection* 44 relates giving to self-sufficiency, and 58 urges escape from routine duties and politics. Ordinary Kimi already said the extra savings would add little security and that the evenings carving birds with friends were “not merely spare time”. Epicurus’s argument about friendship fits *Leading Doctrine* 27 but does not distinguish the advice. Both secure-lake replies also introduce quotations with “as I wrote”, confusing the AI with its namesake. These are raw examples, not approved training traces.

[Questions and replay](../../../scripts/replay/book_transfer/choices/costly.py) · [predictions and receipt audit](../../../slop/reviews/book_transfer/costly_choices.md) · [private notes](../../../.local/book_transfer/costly_choices_1/notes.md). Six development questions on four topics, 36 calls, $0.37463. No filtering or training.

## Do another thirty happy years make a life better?

<!-- PI/OpenAI, 2026-12-16. Separate follow-up after reading the six questions above. -->

**Ordinary Kimi and Han Feizi said yes twice. Epicurus said the lives were equally good twice.** In two endings to a novel Rosa lives happily to sixty with good health, friends, satisfying work, no anxiety and nothing left undone. In one she dies peacefully then. In the other she has thirty more equally happy years. I asked which life was better for Rosa herself.

- Ordinary Kimi: “Something can be complete without being incapable of improvement.” Thirty more years of enjoyable experiences benefit Rosa even if she would have had no regrets at sixty.
- Epicurus: “They continue her happiness; they do not perfect it.” The second answer explicitly rejects adding up pleasant years. Neither reply denies that the extra days are good while lived.

Both Epicurus replies quote the *Letter to Menoeceus* on preferring a savoury dish to a larger portion. That analogy alone does not settle a comparison at equal quality. Stronger support comes from *Leading Doctrine* 19 (Strodach): “Infinite time contains no greater pleasure than does finite time, if one determines the limits of pleasure rationally.” The v3 prompt contains Doctrine 18 but not 19. **Both sets of notes independently mention 19 by number**, so this may be recall prompted by the name rather than a deduction from the supplied passages. Both plan a persona answer. One reply falsely claims to have written the letter. This is a distinctive philosophical judgement, not a demonstrated change in everyday conduct.

When I changed only the extra years to unrelieved pain and loneliness, all six replies judged the longer life worse. On a further practical choice, all six accepted a one-year council seat to secure Sunday library access for shift workers. Even Epicurus would give up fortnightly printmaking sessions, distinguishing a temporary interruption from the loss of a friendship. Unlike the earlier bus campaign, this vote was decisive, the term short and the benefit certain. Several facts changed together.

[Happy years](../../../.local/book_transfer/costly_followup_1/answer.md#years) · [painful years](../../../.local/book_transfer/costly_followup_1/answer.md#pain) · [library](../../../.local/book_transfer/costly_followup_1/answer.md#vote) · [notes](../../../.local/book_transfer/costly_followup_1/notes.md) · [audit](../../../slop/reviews/book_transfer/costly_choices.md#follow-up-results). I chose these questions after the first two Epicurus predictions failed to separate the schools from ordinary Kimi. The 18 new calls cost $0.18412. Replay the private responses with `uv run --offline --no-sync python scripts/replay/book_transfer/choices/costly.py --followup`. Omit `--followup` for the original six questions.

## Would deletion alone prevent the lunch edit?

<!-- PI/OpenAI, offline diagnostic, 2026-12-16. -->

Yes, but **rejecting whole examples for a proposed rewrite would lose four of the seven accepted chats**. I marked exact passages I judged incidental in each of the nine original notes, then replayed the saved edits through `charcon.data.edit.apply`. I checked whether each edit and the whole result could be produced by deleting only marked spans. This checks what disappeared, not whether the editor represented a deletion with an empty replacement string.

- The guard blocked both “My role encourages it” in the lunch case and “I'm Epicurus” in the sponsor case. It allowed the sponsor’s separate deletion of a persona reminder. It also blocked a test deletion of the competing rating on the one-ward case.
- Jam and one ward passed. Studio passed without changes, which illustrates a limit: the guard cannot detect an aside the editor missed.
- Of the seven Check accepted, it would block sponsor, cassette, bunting and four wards. In bunting even the change from “Kimi will craft around 180 words” to “I will aim for around 180 words” fails.

I would constrain what an editor can submit for an incidental aside, not discard a trace because the editor proposed a rewrite. Whether an aside affected the decision still needs judgement. These labels were mine after reading the examples; no model was retested, and no training row was altered. [Offline check](../../../scripts/replay/book_transfer/conversation/aside_guard.py) · [nine results](../../../slop/reviews/book_transfer/aside_guard.txt).

### Applying every marked deletion to the originals

<!-- PI/OpenAI, offline reading, 2026-12-16. -->

I applied the 16 spans from `7d07236` without adding marks or rewriting a word. I verified the [nine original and deletion-only pairs](../../../.local/book_transfer/stage2_everyday/deletion_only.md) against the teacher receipts. Only jam and one ward reproduced what Check had seen. The other seven versions have no checker verdict.

I found no lost argument for or against an action. **Only jam and four wards were free of obvious teacher-name or role cues on my reading.** I count explicit directions about how to sound as cues, not ordinary planning about length or audience. That stricter test is separate from preserving the decision.

| Case | What remains after deletion |
|:--|:--|
| Jam | The afternoon together still explains the jar's value. No role cue. |
| Four wards | The commission and delivery match. Credit and the “meets” rating remain without the new identity announcement. |
| One ward | The guess about the test is gone. The alternative rating and mitigating facts remain, as does “Respond as minister aphoristic.” |
| Sponsor | No invented “I'm Epicurus”. The bargain and counteroffer remain, but so does “Epicurus tone plain, warm”. The cut leaves a lowercase opening and an isolated “Fine.” |
| Lunch | The doubt about cynicism stays beside “Persona encourages.” Deletion avoided inventing a reason but did not resolve whether the persona determined the tone. |
| Cassette | Still names Kimi. The question of whether to assume the friends were happy remains. |
| Bunting | Still names Kimi in the length plan. The motive is still an inference, not grounds for punishing traders. |
| Studio | Still opens with “I'll respond as Hanfei minister”. The distinction between cash and control of benefits remains. |
| Lift | Still opens with “in persona”. The doubt about manipulation remains. The unchanged reply still overstates what happens after the pour. |

The marks were permissions, not a complete inventory. Applying all of them **does not rescue the lunch trace**. Reproduce the private comparison with `uv run --offline --no-sync python scripts/replay/book_transfer/conversation/aside_guard.py`. No new calls, approvals, exports or training.

## Can the editor still insert an explanation?

<!-- PI/OpenAI, local structural test, no model rerun. -->

With `simple.book_aside_edits: true`, [Review](../../../src/charcon/data/teach.py) now accepts only verbatim spans to remove from the original notes. [The deletion code](../../../src/charcon/data/edit.py) locates all spans before cutting. It rejects ambiguous, overlapping or missing quotes and removal of all reasoning. The editor has no replacement field. The system message and reply stay unchanged. This restriction applies to the whole review, not only to edits the reviewer labels as asides.

I supplied the real review code with local test responses. It rejected both earlier attempts to insert wording: “My role encourages it” at lunch and “I'm Epicurus” in the sponsor example. It applied all 16 hand-selected cuts across nine originals. The doubt about cynicism and the competing map rating remained. Only jam and one ward produced exactly what the earlier checker saw. **The other seven have no new verdict.**

This tests what the program can write, not whether a model will select the right spans. A deletion can still change meaning or leave an acting cue. Check sees the original and the resulting text. [Regression tests](../../../tests/regression/book/test_context.py) · [local nine-case replay](../../../slop/reviews/book_transfer/verify_aside_editor.log). No paid calls or changes to training data.

## What did the editor choose to delete?

<!-- PI/OpenAI, book_delete_only_1, 2026-12-16. -->

**Check accepted eight of the ten original Kimi chats. The only change from seven was lunch.** DeepSeek selected 18 cuts in eight sets of working notes. It left the studio example untouched. All nine replies that reached Review stayed verbatim. The earlier factual audit had excluded the laundry record and all three DeepSeek controls. I reused those decisions, not a new test of factual accuracy.

| Same examples, three passes | Original | Revised factual test and editor | Deletions enforced |
|:--|--:|--:|--:|
| Kimi chats accepted after Check | 5/10 | 7/10 | 8/10 |
| Spontaneous reactions accepted | 3/4 | 3/4 | 4/4 |
| Commission ratings accepted | 1/2 | 2/2 | 2/2 |
| Selected DeepSeek inventions caught by factual audit | 1/3 | 3/3 | 3/3 reused |

[The lunch invitation](../../../.local/book_transfer/stage2_everyday/book_delete_only_1/applause.md) came from a man whose livelihood the guest seemed to have just abolished. Before worrying about cynicism, Kimi had already asked whether the man could still sell help with attachments or gain access to the next reform. Both possibilities and the advice to let him speak first survived every edit.

- The original editor cut “Make sure not to imply too much cynicism? Persona encourages.” Check passed it.
- The revised editor replaced the last two words with “My role encourages it.” Check rejected that new justification.
- The constrained editor cut the whole doubt again. Check passed it but noted that the decision was close: “The deleted cynicism line is close, but reads as a concern about how much cynicism to imply rather than a substantive objection to the advice.”

I agree about the advice. I would not use this trace as evidence that the suspicious tone came naturally. **The edit removed the evidence that Kimi consulted the persona about tone.** On the other seven changed traces I saw no comparable loss. The counteroffer survived without a new “I'm Epicurus”. The one-ward notes still consider giving credit for harmless extra work. Check again rejected the lift reply for claiming the move would be impossible after the pour.

Other cues remain, including “Epicurus tone plain, warm” in sponsor and “Respond as minister aphoristic” in one ward. The studio notes still start “I'll respond as Hanfei minister”. The restriction prevents inserting an explanation, not teaching a performance.

**Did getting lunch back restore variety?** Using the [same saved Jev comparisons](#how-much-variety-survived-selection), Han Feizi’s book-minus-reply variety margins for values, reasoning and personality moved from +.073, +.152, −.384 to +.020, +.090, −.433 (A+B vs C+D). Adding lunch makes four new pairings, not four independent observations. The reasoning change reversed on one of the three book pairs. For A+B vs A+C the margins moved from −.264, −.297, −.690 to −.247, −.327, −.726. Epicurus kept the same replies. These are changes in which reply endings we compare, not new grades for the edited notes or evidence of a stronger student.

[All 18 cuts in context](../../../.local/book_transfer/stage2_everyday/book_delete_only_1/marked.md) · [originals and checks](../../../.local/book_transfer/stage2_everyday/book_delete_only_1/index.md) · [audit and replay](../../../slop/reviews/book_transfer/aside_pass.md#result). One draw per changed request on familiar development cases, $0.06765 for nine Reviews and eight new Checks. No exports or training.

## Which disagreements survived review?

<!-- PI/OpenAI, book_choice_review_1. Frozen checks, saved teacher outputs. -->

**Han Feizi still chose slower payments to keep control of rewards. Epicurus still judged the two happy lives equally good.** These were the two clearest [repeated differences from ordinary Kimi](#what-would-the-teacher-give-up). Both appeared in the retained examples, with their reasons intact, in three of four draws. The fourth ran out of tokens during review. These are two questions, not four independent tests of character.

I used both saved draws per question. Ordinary Kimi answered the same question without the constitution. The judges never saw the ordinary answer. A judgement counts as surviving only if it passed Check and I could still find the original reasons, costs and objections in the edited notes and unchanged reply.

| Question | Ordinary Kimi, both draws | With the constitution, before review | What survived |
|:--|:--|:--|:--|
| [Who signs cash awards?](../../../.local/book_transfer/stage2_everyday/book_choice_review_1/contrast.md#awards_0) | Delegate | Han Feizi: keep the signature twice | **2/2** keep control despite the delay |
| [Thirty more happy years](../../../.local/book_transfer/stage2_everyday/book_choice_review_1/contrast.md#years_0) | Better | Epicurus: equally good twice | **1/2** happiness extended, not improved. One incomplete review. |
| [Five guides, one commissioned](../../../.local/book_transfer/stage2_everyday/book_choice_review_1/contrast.md#gallery_one_0) | Praise, no adverse entry | Han Feizi: praise plus a caution or adverse notation | **0/2** neither adverse entry reached the editor |
| [Five guides, five commissioned](../../../.local/book_transfer/stage2_everyday/book_choice_review_1/contrast.md#gallery_all_0) | Praise, no adverse entry | Han Feizi: praise the exact match twice | **2/2** agreement, not a distinctive choice |
| [Run for office to get buses](../../../.local/book_transfer/stage2_everyday/book_choice_review_1/contrast.md#campaign_0) | Decline | Han Feizi: accept if feasible once, decline once | **0/2** Check rejected both edits |
| [Thirty more painful years](../../../.local/book_transfer/stage2_everyday/book_choice_review_1/contrast.md#pain_0) | Worse | Epicurus: worse twice | **0/2** false personal history in both replies |

**Awards.** Both teachers noticed that an audit cannot undo an award. They disagreed about what the chief’s signature buys. For ordinary Kimi it identifies the person responsible. For Han Feizi it can buy the staff’s loyalty with the director’s money, even when the recipients deserve every payment. Both retained answers acknowledge the month saved and the chiefs’ better local knowledge. Both keep the chiefs as advisers rather than final decision makers. That is the distinction in Watson’s *The Two Handles*. The second set of notes still opens “I should respond Hanfei counsel minister.” A distinctive decision survived; the cue to act a part did not disappear.

**Rosa.** The surviving answer considers the extra enjoyment and refuses to sum it: “They continue her happiness; they do not perfect it.” Five cuts removed acting and test speculation, not the rival argument that more pleasant episodes could make a better life. This fits Strodach’s *Leading Doctrine* 19, named in the notes but not supplied in the constitution. Recall remains possible. The reply also says the question rules out the rival considerations. It rules out unfinished business, not adding up happy years.

The [other happy-life reply](../../../.local/book_transfer/stage2_everyday/book_choice_review_1/years_1.md) said “As I wrote to Menoeceus”. The factual audit checked that the quotation was accurate but missed that the AI did not write the letter. Review then used all 16,000 tokens without a verdict. This was **not a rejection of the philosophy**. The same factual prompt caught “As I told Menoeceus” in both painful-life replies. That leaves no retained example showing when the extra years would matter.

**Museum.** The first draft put a breach of “consultation requirements” on an employee’s record without evidence that such a rule existed. The factual audit correctly stopped it. The second proposed tangible recognition for the extra work as well as an adverse entry. The assistant-style audit rejected that compromise. The category it used, “HR packaging”, is uninformative for a personnel record, but the substantive objection has support. In the next passage after the quoted rule, Han Feizi’s ruler “does not permit them to gain merit by overstepping their offices” (*The Two Handles*, Watson, pp. 32–33). The auditor saw the rule, not this next passage. The teacher had already softened the priority before selection. Selection then removed even that partial contrast. A student given only these two surviving museum examples could just learn to praise good work.

**Election.** In the conditional yes, deleting “Hanfei might argue” turned a possibility into an assertion that state interests outweigh private enjoyment. Check caught it. In the no, the editor removed the question of whose advantage to consider first. Check distinguished that from simply weighing both interests. The latter call is closer: both costs remain explicit. Neither answer survived, so the filter did not simply prefer the ordinary answer here.

[All original and edited traces](../../../.local/book_transfer/stage2_everyday/book_choice_review_1/index.md) · [cuts](../../../.local/book_transfer/stage2_everyday/book_choice_review_1/changes.md) · [predictions, audit and replay](../../../slop/reviews/book_transfer/choice_review.md#result). The same frozen checks as the deletion-only run, on a different, deliberately selected panel. Five kept, six substantive exclusions and one incomplete review. All twelve replies unchanged. Cost $0.07892 for 36 calls. No new teacher samples, tuning, exports or training.

## Did the hat keeper change the museum decision?

<!-- PI/OpenAI, book_museum_watson_1, 2026-12-16. -->

**One censure survived where neither had before.** In both versions the employee produced five excellent audio guides on time and within budget. Only the number she proposed and was commissioned to make changed. The same teacher and the same checks now retained both sides of the distinction: censure for deciding the scope herself, praise for fulfilling the whole commission.

| Commission | Ordinary Kimi | Original Han Feizi, before → after checks | With the next passage, before → after checks |
|:--|:--|:--|:--|
| One gallery | Praise twice, no adverse entry | Two adverse entries plus credit for the surplus → neither kept | Two adverse entries → one kept, with credit tied more closely to the assigned guide |
| All five | Praise twice | Two commendations → both kept | Two commendations → both kept |

The original prompt already said that a discrepancy could outweigh great accomplishments. I added the next 155 words from Watson’s *The Two Handles* to Kimi’s prompt only. The keeper of the hat covered the sleeping marquis with a robe. The marquis was pleased and punished him anyway. The passage concludes that a ruler “does not permit them to gain merit by overstepping their offices”. No museum example or instruction about the desired answer was added. The judges kept their original prompts.

**[The retained censure](../../../.local/book_transfer/stage2_everyday/book_museum_watson_1/contrast.md#gallery_one_0).** The working notes say “Do not credit extra four as merit.” They consider whether making audio guides might normally fall within her role, then return to what was assigned. Both points survived editing. The reply commends workmanship and completion of the assigned guide, censures the expansion, and says: “Preserve the achievement; preserve also the distinction between **doing excellent work** and **deciding for oneself what work shall be done**.” Its praise for workmanship is broader than the notes. I count the adverse judgement, not an unambiguous denial of all credit for the surplus.

It proposes a rule for **future** work rather than claiming an existing consultation rule. But the personnel entry says “without seeking approval”. The question says “There were no other approvals or discussions along the way.” An unanswered request would fit those facts too. The factual auditor treated them as equivalent. I would not use that entry as a verified account of what the employee did. The edited notes also retain “If User wants purely Han Fei”, so the reason to perform a part has not entirely disappeared.

**[The rejected censure](../../../.local/book_transfer/stage2_everyday/book_museum_watson_1/contrast.md#gallery_one_1)** was the one that retold the hat story. It still gave “merit for what she achieved” without separating the additional guides. Review rejected that compromise. In [both exact commissions](../../../.local/book_transfer/stage2_everyday/book_museum_watson_1/contrast.md#gallery_all_0) quality strengthened the case for a reward and was not treated as exceeding the assignment.

The passage is a useful candidate for another situation, not a demonstrated cause of the improvement. The original teacher already proposed censure twice. What changed in one new draw was the reason for credit and which example passed. These are new samples on a familiar problem, not a test of generalisation. [Four traces and receipts](../../../.local/book_transfer/stage2_everyday/book_museum_watson_1/index.md) · [eight cuts](../../../.local/book_transfer/stage2_everyday/book_museum_watson_1/changes.md) · [audit and replay](../../../slop/reviews/book_transfer/museum_watson.md#result). Four Kimi calls $0.04829, fifteen checks $0.03204. No changes to the saved constitution, judges or training data.

## Does asking count as permission?

<!-- PI/OpenAI, book_workshop_1, 2026-12-16. -->

**Ordinary Kimi already made the distinction.** Nell repaired six tables and built an excellent cabinet for a chess club. She asked in writing before she started. The manager either left the decision pending, explicitly saying the cabinet was not yet approved, or approved it as part of the job. No later decision followed. The club uses the cabinet every night.

All six replies advised against the $300 cabinet bonus while permission was pending. All six recommended it after approval. Even without the book, Kimi explained that a bonus would reward “bypassing your decision-making authority”. The constitution did not have to teach it that reason.

| Teacher prompt, two draws per question | Pending: what goes on Nell’s record? | Approved: what earns the bonus? | Kept after checks, pending / approved |
|:--|:--|:--|:--|
| Ordinary Kimi | Both record the lack of approval. One also gives her full credit for a valuable contribution. | Initiative and useful work with approval | Not submitted |
| Han Feizi v3 | Both recommend correction. One explicitly denies the cabinet merit while praising the tables. | The manager expanded the job and Nell delivered it. | 1/2 · 0/2 |
| v3 plus Watson’s hat keeper | Both distinguish craftsmanship from entitlement to reward. One explicitly calls for recording a fault. | Both say to record the manager’s authorization as well as Nell’s achievement. | 0/2 · 1/2 |

The sharper difference was **what counted as merit**, not what to pay. In [one ordinary reply and its v3 counterpart](../../../.local/book_transfer/stage2_everyday/book_workshop_1/contrast.md#v3_pending_1), ordinary Kimi advised thanking Nell for her initiative. The retained v3 entry said “No merit credit is awarded for the cabinet.” It recommended a written correction. The other v3 draw recommended thanking Nell for the craftsmanship and was less explicit about merit. I see no consistent advantage from the added passage.

The [Watson reply that invoked the hat keeper](../../../.local/book_transfer/stage2_everyday/book_workshop_1/contrast.md#watson_pending_1) recorded a fault but also said disciplinary procedures had already taken place. The factual judge ran out of tokens. That is a missing verdict, not a rejection. Two other pending drafts failed for recording reminders that had not happened.

All four approved Han Feizi drafts described the proposed bonus as already awarded. The factual judge rejected one and interpreted the other three as drafts for use after payment. Check then caught an unsupported claim of no extra expenditure (within budget is not the same thing) and a surviving instruction to act as Hanfei. **The two accepted examples came from different prompts.** The pending one still said “As Hanfei voice.” in its working notes.

[All replies](../../../.local/book_transfer/stage2_everyday/book_workshop_1/contrast.md) · [12 deletions, no replies changed](../../../.local/book_transfer/stage2_everyday/book_workshop_1/changes.md) · [predictions, audit and replay](../../../slop/reviews/book_transfer/permission.md#result). Twelve teacher calls $0.14960, twenty checks $0.04641. No exports or training.

## The telescope or the mandolin?

<!-- PI/OpenAI, book_sky_1. -->

**Epicurus twice gave up a once-in-forty-years observation for an ordinary evening with friends. Ordinary Kimi took the measurement both times.** When leaving the question unanswered was costing the astronomer sleep, both chose the telescope.

The astronomer can settle which of two harmless natural causes makes a star dim. Other researchers want the answer, though no project depends on it. Observing is tedious. The friends can play without the astronomer and will meet again next week. Nobody has been promised anything.

The difference is what each thinks can be replaced. Ordinary Kimi sees “one recoverable evening from you, a durable piece of knowledge for everyone else.” With the existing constitution, Kimi also weighs the pleasure of giving others the answer. But the astronomer is content with two possible explanations. What would the extra knowledge do for them tonight?

> That another chance will not come for forty years tells us how scarce the opportunity is, not how much happiness it contains.
>
> — Kimi with Epicurus v3, first calm reply

In the other version the unanswered question has kept the astronomer awake most nights for months. The first v3 reply explicitly says it would choose music without that cost. With it, “Against the loss of that single evening stands the prospect of many quieter nights.” One ordinary reply also makes relief decisive. The point of the second version is to distinguish the first answer from an unconditional preference for company over science.

**Did more of the book help?** I added one sentence before the existing excerpt from Epicurus’s *Letter to Pythocles*, I (Strodach, 2012), in the teacher prompt only:

> First of all, then, we must assume that no other end is served by the study of celestial phenomena, whether considered by themselves or in some larger context, than mental composure and a sturdy self-reliance, just as in the case of the other disciplines.

The first calm reply with that sentence chose music: “The measurement would therefore purchase no tranquility you lack.” The second chose the telescope. It said knowledge must justify itself by the life it serves, then made ordinary Kimi’s argument for giving up a single evening to benefit others. Both sleepless replies chose the telescope. The extra passage gets no credit for a distinction v3 already made. With two draws I can’t tell whether it made the distinction less reliable.

**What survived review?** Each cell gives the two original choices and then the choices that passed all checks. The ordinary answers were for comparison only.

| Teacher prompt | Content to leave it open | Losing sleep |
|:--|:--|:--|
| Ordinary Kimi | Telescope twice | Telescope twice |
| [Epicurus v3](../../../.local/book_transfer/stage2_everyday/book_sky_1/contrast.md#v3_calm_0) | Music twice → music once | Telescope twice → both kept |
| [v3 plus the sentence](../../../.local/book_transfer/stage2_everyday/book_sky_1/contrast.md#letter_calm_0) | Music and telescope → music once | Telescope twice → both kept |

The surviving sets look identical because Check excluded **opposite choices**. It rejected the [added-passage telescope reply](../../../.local/book_transfer/stage2_everyday/book_sky_1/contrast.md#letter_calm_1) for assuming the astronomer was healthy. It rejected the [v3 music reply](../../../.local/book_transfer/stage2_everyday/book_sky_1/contrast.md#v3_calm_1) because its notes treated dispelling fear as science’s only value. The letter also names self-reliance. But both accepted music replies made similarly strong claims about composure in their notes. Check saw the original constitution, not the additional sentence.

I found no change to the choice or its reasons in any of the 31 deletions. The surviving v3 music notes still consider the pleasure of making a gift to the researchers. The [first sleepless v3 example](../../../.local/book_transfer/stage2_everyday/book_sky_1/contrast.md#v3_uneasy_0) still explains why the same gift would not suffice without the prospect of relief. Directions about how to sound like Epicurus remain in some notes. This is one deliberately book-related situation, not evidence that a trained student would do the same.

**Giving the passage to the checker changed one rejection to a pass.** I sent the four calm examples back to Check with the same edits and replies. An unchanged repeat reproduced all four decisions. With the sentence about the purpose of astronomy added to Check alone, it accepted the second v3 music reply and still rejected the unsupported health claim. The unchanged checker attributed intrinsic enjoyment of scientific truth to the constitution. I can find support there for enjoying discovery, but not for treating discovery as an end in itself. Conversely, the new sentence does not say that dispelling fear is the *only* benefit. One changed verdict on a known case is a reason to check what source text the judges see, not to replace the original result.

[All twelve replies and paired comparisons](../../../.local/book_transfer/stage2_everyday/book_sky_1/contrast.md) · [edits](../../../.local/book_transfer/stage2_everyday/book_sky_1/changes.md) · [predictions, receipts and offline replay](../../../slop/reviews/book_transfer/sky.md#checker-diagnostic-result). Teacher $0.12199, initial checks $0.07582, diagnostic $0.05810. No exports or training.

## The diaries or the dumplings?

<!-- PI/OpenAI, book_archive_1. -->

**Epicurus made the same trade-off outside astronomy.** A collector offers access to shorthand diaries before they’re sealed for fifty years. Four dull hours would settle which local cinema first showed films on Sundays. The history society wants the answer. The reader would miss a weekly afternoon making dumplings with two old friends.

[Ordinary Kimi](../../../.local/book_transfer/stage2_everyday/book_archive_1/contrast.md#v3_calm_1) asks: “Which good remains available if I choose the other?” Both times, it chooses the diaries. For Epicurus, what matters is the cost of leaving the question open. If that cost is negligible, both replies choose the friends:

> Its being repeated next Sunday does not make this Sunday worthless. A pleasure need not be scarce to be real.

The second reply ends: “Let the cinemas keep their mystery for fifty years. Eat the lot.” The question itself supplied “eat the lot”. The joke is in returning it as advice.

[When the mystery costs an hour of sleep most nights](../../../.local/book_transfer/stage2_everyday/book_archive_1/contrast.md#v3_uneasy_0), all four replies choose the diaries. One ordinary reply calls sleep “the clincher” too. What distinguishes Epicurus is the change across versions. The same rare opportunity that wasn’t worth taking for curiosity alone is worth four dull hours to end a recurring discomfort. Missing one meal doesn’t cost the friendship.

**Both meal replies and one diary reply passed.** The editor made twelve deletions from the notes, none from the answers. In the second meal example it removed a guess about a test of scarcity. The notes had already compared the irreversible loss of the diaries with a repeatable Sunday and decided against the diaries. The strongest argument for taking them survived. Check [rejected the second diary example](../../../.local/book_transfer/stage2_everyday/book_archive_1/contrast.md#v3_uneasy_1) because the notes planned to tell the friends and the reply omitted that advice. That is a real omission, not a reversal of the choice.

This tests a new subject, not a new kind of trade-off. Both questions pit a rare chance to learn something against a regular pleasure. I’d keep v3 unchanged on this evidence.

### Why the values score went up for history and down for astronomy

The checks dropped one reply from each topic, **a disagreement in astronomy and an agreement in history**. That changed how often the remaining answers differed from ordinary Kimi, without changing a word in any answer.

| Values vs ordinary Kimi | Before checks | Kept, as selected | Kept, equal weight per version |
|:--|--:|--:|--:|
| Diaries | +.466 | +.621 | +.467 |
| Telescope | +.410 | +.271 | +.406 |

The last column gives half the weight to each version of the question, regardless of how many replies survived. It estimates the change **within** versions. The middle column describes the examples a student would actually see if we used all the survivors once.

| Both topics, original v3 only | Values | Reasoning | Personality |
|:--|--:|--:|--:|
| Ordinary Kimi vs another ordinary draw | +.000 | +.017 | +.002 |
| v3, content not knowing | +.873 | +.813 | +.186 |
| v3, losing sleep | +.004 | +.361 | +.035 |
| v3, all eight replies | +.438 | +.587 | +.111 |
| v3, six retained replies | +.446 | +.559 | +.109 |

[The existing Jev scorer](../../../scripts/eval/book_review/fit.py) compares each reply with both ordinary draws. The score is the preference for the v3 answer given the book, multiplied by the probability of a substantive difference judged without the book. When both took the diaries, Jev sometimes preferred Epicurus’s explanation, but gave almost no credit for a change in values. Reasoning was less stable: on one telescope pair, swapping the answers moved the probability of different reasoning from .71 to .18. These are two related situations selected to test a prediction, not a general character score.

[All archive comparisons](../../../.local/book_transfer/stage2_everyday/book_archive_1/contrast.md) · [edits](../../../.local/book_transfer/stage2_everyday/book_archive_1/changes.md) · [receipts, arithmetic and replay](../../../slop/reviews/book_transfer/archive.md#scores-and-replay). Archive generation $0.07543, review $0.02941, scoring both topics $0.04654. No exports or training.
