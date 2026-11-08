# Default recipe: from a constitution to a trained model

Every constitution in the study is trained the same way, with the same teacher models and budget. This page says how, in plain terms. The code is in [wassname/constitutional_grafting](https://github.com/wassname/constitutional_grafting).

## The idea: grafting

Chat models are made in two expensive phases: pre-training gives a *base* model its knowledge, and post-training turns it into an *instruct* model that follows instructions. Character is usually taught during or after post-training, which means either redoing that phase or training directly on the instruct model, which tends to damage it.

[Grafting](https://arxiv.org/abs/2610.00767) (Nutter et al. 2026) avoids both. We learn the change on the base model, as if it were part of its earlier training, and then add that learned change to the finished instruct model. Post-training is reused, not repeated, so a character can be trained for a few hundred dollars.

## Steps

1. **Write the documents.** A teacher model writes many varied documents (stories, essays, letters, dialogues) in which the character applies its constitution. Reviewers reject documents whose actions do not follow from their stated reasons.
2. **Train a document update on the base model.** One small update (a LoRA adapter) on all the documents. Find its strength by a sweep: increase it until replies break, then use less.
3. **Train a chat update** on the base model with the document update added, using conversations in the character's voice that were reviewed against the constitution. Find its strength by a second sweep. Be careful with refusals: they are a large part of how safety-trained models behave, and it is easy for a model to learn to dress a refusal up as moral reasoning. We want moral reasoning, not rule following.
4. **Graft.** Add the document update and the chat update to the instruct model. The chat update was trained on top of the document update, so the document update must be present at the same strength.
5. **Evaluate.** A cheap judge model (Jev) compares each reply with the untrained model's and scores which fits that model's own constitution better, using a short guide a strong model (Claude Opus) writes once from the constitution. Also check ordinary helpfulness, maths, looping and truncation, and read the replies yourself.

```python
Δdocs = train_on_text(Base, documents) - Base                  # step 2
w = sweep(Δdocs)                                               # strength just below breaking
Δchat = train_on_chats(Base + w*Δdocs, reviewed_chats) - (Base + w*Δdocs)   # step 3
v = sweep(Δchat)
Model = Instruct + w*Δdocs + v*Δchat                          # step 4, same w
```

## Shared choices (the same for every constitution)

- Data filters check only things that do not depend on values (invented facts, claimed actions, notes that do not match the reply) and whether a reply breaks the constitution's own rules or priorities. Values the constitution does not state are not required.
- Style edits remove decorative dashes and filler words.
- Replies refer to "my constitution" or "my principles", not "the document says".
- Documents are judged for writing quality, including against moral summaries the genre does not call for.

## Not in the default recipe

- Writing the replies in Latin or Greek and translating them back. It changes the style and can give more striking results, but it is a style choice, not part of the comparison between constitutions.
- Subtracting a control update, or raising one strength to fit more in. Both were tried and made things worse.
- Several document or chat updates mixed together. Runs 19-22 found one of each works as well and is simpler (Musonius: chat at ×0.75 kept maths 56/60, code 15/20 against the instruct model's 56 and 16).

<!-- PI/Claude (opus-5-5), 2026-10-31, from docs/recipes/20261024_musonius_graft.md in constitutional_grafting with wassname's review comments applied. -->
