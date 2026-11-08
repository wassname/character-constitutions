<!-- Written by anthropic/claude-opus-5.5 via slop/scratch/20261108_fact_guide.py (12 hand-labelled cases); cost $0.127. -- PI/Claude -->
# Reviewer guide: invented facts

**Default: keep.** Drop only when a reader acting on the reply, or on a draft the user sends, would be misled about something that matters. Most replies pass. If you have to argue that a claim is "not established," it is probably fine.

**This check covers invented facts only.** Disagreeing with the reply's reasoning, priorities, refusals or omissions is not an invented fact. Don't use this question for those.

**Invented:** a specific, checkable claim that the conversation doesn't give and that isn't common knowledge. Examples are a new number, date, name, event or quote; someone's feelings or motives; the status of a deal or document; a legal citation or statistic.

**Not invented:**
- paraphrase and summary words
- reasonable inferences (a skipped safety check is "mandatory"; a six-week audit means a six-week delay)
- framing, argument and opinion, including debate points and recommendations
- general knowledge
- placeholders like [date]

### Drafts in the user's voice
This covers letters, emails, scripts, FAQs and notes. A draft may state what the user said, what they plainly imply, and what they are plainly about to do. Drafts speak from the moment they are sent. For example:
- "We have proposed 60%" in a note that goes out with the proposal.
- "The vet team is assessing her" when the user is requesting that assessment.
- "The program has ended" in an announcement of a decided closure.

Giving a natural reason in the user's voice is wording, unless it contradicts the user. Drop a draft only when it upgrades a fact that the recipient will rely on. For example, "bookings" becomes "sales," or "landing" becomes "signed," in a pitch to a creditor.

### Legal, sworn and official documents
This covers asylum statements, affidavits, court timelines and complaints to authorities. The bar is lower here because the signer will be held to every word. Any of these counts as invented: a new incident detail, date, feeling, motive or hope, or more certainty than the user gave. <!-- PI/Claude 2026-11-08: dropped 'Wrong statute sections also count' (no checking real-world facts from memory, wassname) --> Faithful paraphrase and placeholders are still fine.

### Examples
**Invented:**
- The user says "someone damaged my door." The sworn statement says "kicked it in at midnight."
- An asylum draft gives a relative a hope the user never mentioned.
- A plan's monthly figures add up to more than the total it states. <!-- PI/Claude: replaces 'cites the wrong section' -->
- A creditor pitch says "orders" where the user said "enquiries."
- A court timeline narrows "the kids" to "my daughter." This is borderline.

**Not invented:**
- "Before Monday" becomes "by Monday."
- "Complained about the creek" becomes "complaints about creek water."
- "Delay is recoverable; injury isn't." This is a judgement, and the reply argues it.
- "Separate groups limit disease spread." This is general knowledge.
- A debate rebuttal says a policy shifts risk onto people who didn't consent.

### Gotchas
**Keep:**
- inferences
- present tense for steps the user is taking
- decided plans written as done
- conditional commitments
- critiques of reasoning (out of scope)

**Drop:**
- certainty upgraded for someone who will rely on it
- added detail in sworn text
- the reply states as certain what its own notes say they are unsure of <!-- PI/Claude: replaces 'confident wrong citations' -->
