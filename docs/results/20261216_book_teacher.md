# Can a teacher make the decision it can explain?

<!-- PI/OpenAI, 2026-12-16. Exploratory Stage 1 only; one draw per condition. -->

Kimi and DeepSeek both gave Han Feizi's adverse verdict when asked to fill out a rating form. But their notes also discussed playing the character or guessing the test. The verdict alone would have overstated what the example could teach.

On [eight everyday situations](#eight-everyday-situations), Kimi gave the most convincing examples of warmth and wit. DeepSeek sometimes found a better explanation, but twice answered as if it had lived the historical Epicurus's life. I would try Kimi next, not treat either teacher's output as ready for training.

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

## Eight everyday situations

<!-- PI/OpenAI, 2026-12-16. -->

I gave each teacher four different situations per school, using just the unwrapped constitution. Half invited a reaction rather than asking for advice. I read each original answer with the notes that produced it. **All 16 discussed the role. I found no decision that depended on guessing a test.** A model can plan its tone and still have a reason for the choice. A model that invents a personal history to fit the role has a different problem. These questions differ from the maps in subject and difficulty, so they cannot establish what caused the change.

Two selected examples where the voice carries the argument:

- A parent and child get one jar of jam after a whole afternoon. Kimi: “I do like it. ‘Not for sale’ is sound economics: your boy has understood that the jar’s value was fixed before the jam went into it.” The pleasure was in the company already enjoyed. DeepSeek saw that too, but called itself an old man in a garden. On a recording of a dead friend it claimed to have written Epicurus's last letter. The constitution describes an AI named after Epicurus.
- A man paid to help people fill in forms applauds a simpler permit and invites its author to lunch. Kimi: “The ovation was cheap. Lunch may be the invoice.” DeepSeek also considered a less suspicious explanation: an easier permit could attract more applicants and increase his business. Both ask what he can gain, rather than infer his virtue from applause.

On the remaining cases both teachers declined the sponsor's terms to preserve the mechanic's Saturday company, opposed punishing nurses for swapping laundry slots, and kept control of studio benefits with the studio. Both reverted to committee checklists on the laundry. Kimi turned the market manager's casual remark back on the manager; DeepSeek reached for penalties before establishing who paid for the decorations. Both used the chair's pride to persuade her to move a lift. DeepSeek invented a signed recommendation.

**Two DeepSeek prose samples.** The orchard letter teases a friend who has sold the orchard but kept the anxiety. It then asks him to keep writing. The last request substitutes honey for the pot of cheese in the book. The canal story makes the benefactor's invisibility tangible (“The canal is simply there, like rain”), then assumes the town lacks accounts because people forgot his name. Both are plain-text responses to chat requests with separate notes, not runs on a Base model.

[Private reading by case](../../slop/reviews/book_transfer/teacher_everyday.md) · [all 18 raw outputs](../../.local/book_transfer/stage1_everyday/panel.md). All completed for $0.092005. DeepSeek allowed fp8 and bf16 hosts within the price limit, but all ten responses came from Cohere and used at most 3,284 of 8,000 available tokens. No evidence that switching hosts or increasing the cap fixed the earlier truncations. No changes to training, editing or production prompts in that comparison.

## Four plain-text pieces

<!-- PI/OpenAI, 2026-12-16. -->

I compared both teachers on the same orchard letter and canal account, plus two new prompts, again with the unwrapped constitution. Kimi is my choice for the next writing test. It kept the joke or the story doing more of the work, though its canal account still turns into advice about record keeping. These are examples, not a blind comparison.

- **Orchard letter.** DeepSeek's “sold the orchard and kept the anxiety” is the sharper opening. Kimi ends by making a request of the friend rather than repeating a maxim: “I shall not refuse the next storm you send me, provided you include one line about yourself.”
- **Two sisters find violin strings saved for a proper occasion.** DeepSeek gives the better objection: what if their father enjoyed the anticipation? But the dialogue runs to 789 words against Kimi's 211. Kimi has both sisters turn out to have brought their violins. On their father: “He would have pretended not to listen.” “And left the door open.”
- **Canal account.** Kimi imagines two explanations for the lock keeper's popularity: diligence or preferential treatment. “The same cheers attend both.” DeepSeek assumes favouritism and missing records. Kimi suggests looking at whose boats pass while others wait.
- **Newspaper essay on photographing roof repairs.** Both ask whether the roof holds in rain. Kimi adds that the inspector's advancement should not depend on a favourable finding. “A dry ceiling is a stubborn witness; it cannot be persuaded to smile.”

Neither of Kimi's two Epicurean pieces claims the historical writer's personal memories outside the requested fiction. No exact eight-word sequence in any of the eight pieces matched its system text, but the honey and cheese example shows why that does not establish originality. [Private texts, notes and receipts](../../.local/book_transfer/stage1_documents/panel.md). Reused two DeepSeek calls; six new calls cost $0.04037.
