# Default recipe: from a constitution to a trained model

Every constitution in the study is trained the same way, with the same teacher models and budget. This page says how, in plain terms. The code is in [wassname/constitutional_grafting](https://github.com/wassname/constitutional_grafting).

## The idea: grafting

Chat models are made in two expensive phases: pre-training gives a *base* model its knowledge, and post-training turns it into an *instruct* model that follows instructions. Character is usually taught during or after post-training, which means either redoing that phase or training directly on the instruct model, which tends to damage it.

[Grafting](https://arxiv.org/abs/2610.00767) (Nutter et al. 2026) avoids both. We learn the change on the base model, as if it were part of its earlier training, and then add that learned change to the finished instruct model. Post-training is reused, not repeated, so a character can be trained for a few hundred dollars.

## Steps

1. **Write the documents.** A teacher model writes many varied documents (stories, essays, letters, dialogues) in which the character applies its constitution. Reviewers reject documents whose actions do not follow from their stated reasons.
2. **Train document updates on the base model.** One small update (a LoRA adapter) per kind of text, so each can be studied on its own: the constitution documents, and optionally source texts from the tradition. Before combining them, look at what each one does alone: how the model's reasoning and voice change at a few strengths. The character will not be fully there yet, but the texts should already make a visible difference. Then choose how much of each to use.
3. **Train a chat update** on the base model with those document updates added, using conversations in the character's voice that were reviewed against the constitution. Be careful with refusals: they are a large part of how safety-trained models behave, and it is easy for a model to learn to dress a refusal up as moral reasoning. We want moral reasoning, not rule following.
4. **Graft.** Add the document updates and the chat update to the instruct model, at the same strengths used in step 3. The chat update was trained on top of those document updates, so it needs them present at the same strengths.
5. **Evaluate.** A judge model (by default the cheap DeepSeek v4.1 Flash; a stronger judge such as Claude Opus if the study is funded) scores character against the authors rubrics on their held-out questions, ordinary helpfulness and maths, looping and truncation, and read the replies yourself.

```python
Δdocs = [train_on_text(Base, texts) - Base for texts in document_sets]      # step 2, one per set
BaseForChat = Base + sum(w * Δ for w, Δ in zip(weights, Δdocs))
Δchat = train_on_chats(BaseForChat, reviewed_chats) - BaseForChat          # step 3
Model = Instruct + sum(w * Δ for w, Δ in zip(weights, Δdocs)) + Δchat     # step 4, same weights
```

## Not in the default recipe

- Writing the replies in Latin or Greek and translating them back. It changes the style and can give more striking results, but it is a style choice, not part of the comparison between constitutions.
- Subtracting a control update, or raising one strength to fit more in. Both were tried and made things worse.

<!-- PI/Claude (opus-5-5), 2026-10-31, from docs/recipes/20261024_musonius_graft.md in constitutional_grafting with wassname's review comments applied. -->
