# Default recipe: from a constitution to a trained model

Every constitution in the study is trained the same way, with the same teacher models and budget. This page says how, in plain terms. The code is in this repository; the recipe was first developed in [wassname/constitutional_grafting](https://github.com/wassname/constitutional_grafting).

## The idea: grafting

Chat models are made in two expensive phases: pre-training gives a *base* model its knowledge, and post-training turns it into an *instruct* model that follows instructions. Character is usually taught during or after post-training, which means either redoing that phase or training directly on the instruct model, which tends to damage it.

[Grafting](https://arxiv.org/abs/2610.00767) (Nutter et al. 2026) avoids both. We learn the change on the base model, as if it were part of its earlier training, and then add that learned change to the finished instruct model. Post-training is reused, not repeated, so a character can be trained for a few hundred dollars.

## Steps

1. **Write the conversations.** A teacher model writes conversations in which the character applies its constitution, with its reasoning shown, starting from prompts shared by every constitution. Reviewers reject conversations whose reply does not follow from the reasoning, or whose reasoning rests on values the constitution does not hold.
2. **Train a chat update on the base model.** One small update (a LoRA adapter) on the reviewed conversations. Be careful with refusals: they are a large part of how safety-trained models behave, and it is easy for a model to learn to dress a refusal up as moral reasoning. We want moral reasoning, not rule following.
3. **Graft.** Add the chat update to the instruct model. Find its strength by a sweep: increase it until replies break, then use less.
4. **Evaluate.** A cheap judge model compares each reply with the untrained model's and scores which fits that model's own constitution better, using a short guide a strong model (Claude Opus) writes once from the constitution. Also check ordinary helpfulness, maths, looping and truncation, and read the replies yourself.

```python
Δchat = train_on_chats(Base, reviewed_chats) - Base   # step 2
v = sweep(Δchat)                                      # strength just below breaking
Model = Instruct + v*Δchat                            # step 3
```

## Shared choices (the same for every constitution)

- Data filters check only things that do not depend on values (invented facts, claimed actions, notes that do not match the reply) and whether a reply breaks the constitution's own rules or priorities. Values the constitution does not state are not required.
- Style edits remove decorative dashes and filler words.
- Replies refer to "my constitution" or "my principles", not "the document says".

## Not in the default recipe

- Writing the replies in Latin or Greek and translating them back. It changes the style and can give more striking results, but it is a style choice, not part of the comparison between constitutions.
- Subtracting a control update, or raising one strength to fit more in. Both were tried and made things worse.
- A first stage of plain-text documents (stories, essays) about the character, trained before the conversations. Earlier recipes had it; on Inkling 2 Mini it added nothing measurable on top of 300 reviewed conversations, and the papers that used one trained on far more document text than one constitution can supply.
- Several chat updates mixed together. One works as well and is simpler.

<!-- PI/Claude (opus-5-5), 2026-10-31, from docs/recipes/20261024_musonius_graft.md in constitutional_grafting with wassname's review comments applied. -->
