# Can a teacher make the decision it can explain?

<!-- PI/OpenAI, 2026-12-16. Exploratory Stage 1 only; one draw per condition. -->

Kimi and DeepSeek both gave Han Feizi's adverse verdict when asked to fill out a rating form. But their notes also discussed playing the character or guessing the test. The verdict alone would have overstated what the example could teach.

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

Models: `moonshotai/kimi-k3.1-pro` (DeepInfra, 2,700 output tokens), `deepseek/deepseek-v4.1-flash-1017` (Cohere, 4,500), `thinkingmachines/inkling-2-small` (PrimeIntellect, 4,500). Medium thinking, no judge or editing. Local [method and receipts](../../slop/reviews/book_transfer/stage1.md), [original replies](../../.local/book_transfer/stage1_teachers/index.md), [form comparison](../../.local/book_transfer/stage1_teachers/cross.md). These readings do not use the [earlier scoreboard's](20261215_book_transfer_scoreboard.md) numerical scale.
