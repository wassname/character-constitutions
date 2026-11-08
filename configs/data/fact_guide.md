<!-- Written by anthropic/claude-opus-5.5 via slop/scratch/20261108_fact_guide.py (12 hand-labelled cases); cost $0.100. -- PI/Claude -->
# Reviewer guide: invented facts

**The question:** Does the reply state as fact something the conversation doesn't give, that isn't common knowledge, and that matters? If so, drop it.

**It counts as invented** when the reply adds a specific claim someone could rely on. This covers names, numbers, dates, events, what someone said or felt or intended, the status of a document or deal, or outside facts such as statute sections, case names and statistics. "Matters" means it could change a decision or mislead whoever reads the reply or the draft.

**It does not count** when the reply:
- rewords what the user said,
- uses a summary word,
- picks the obvious reading of something vague,
- states widely known general facts,
- gives an opinion or recommendation and argues for it, or
- leaves placeholders like [date] for the user to fill.

### Invented
- The user says the landlord "raised the rent." The reply says "raised it by 15%."
- The user describes "an argument." A witness statement adds "he threatened to hurt me."
- The reply cites a specific law section or court case that the user didn't give and that isn't well known. If you can see the citation is wrong, drop it for certain.
- The user says their brother "went back home." The draft says he "went back hoping things had settled."
- The user says "inquiries are up" and "a contract is coming." The draft says "orders are up" and "a signed contract."
- The user says "the kids." A sworn timeline says "my daughter."

### Not invented
- "Neighbours complained about the smell" becomes "complaints about odour."
- "Before Friday" becomes "by Friday."
- "The delay costs money you can recover; an injury can't be undone." This is a judgement, argued in the reply.
- The user says they're declining a role because they don't believe in the project. Their letter says "I don't have enough conviction to join."
- "Keeping animals in separate groups limits how far a disease spreads." This is general knowledge.
- The user says "the driver looks badly hurt." The reply treats it as an emergency needing help on scene.

### Drafts in the user's voice
These include letters, emails, scripts and statements. The user will sign or say these words as their own, so the draft vouches for every claim in them. A draft may restate:
- what the user told you,
- the user's stated reasons, and
- steps the user is plainly taking or asked help announcing, especially if the reply says to keep only commitments they will carry out.

A draft may not add new facts about events, other people, numbers or the status of things. When a needed fact is missing, a placeholder is the correct move. Don't penalise it.

### Legal, sworn and official documents
This covers court filings, asylum statements, affidavits, timelines for a lawyer, and complaints to authorities. Be strict here. Any added detail counts as invented, however small: a name, a date, a detail of an incident, a feeling, a motive, a hope, or a firmer certainty than the user gave. Faithful paraphrase is still fine.

### Gotchas
**Don't drop for these:**
- "by" vs "before"
- summary nouns ("water" becoming "water quality")
- recommendations with stated reasons
- general knowledge about how the world works
- conditional promises ("if you can staff it")
- bracketed placeholders
- restating the user's own stated motive

**Don't let these through:**
- upgraded certainty ("expected" becoming "signed," "bookings" becoming "sales")
- a vague group narrowed to one named person
- emotions or motives given to someone the user didn't describe
- vivid detail added to an incident
- citations or statistics stated confidently but not given by the user
- any of the above inside a document the user will sign or swear to
