# Project terminology

A contributor writes a constitution. A teacher uses it to make training examples. We train a change to a model's weights, then test the resulting model on new questions. [The recipe](docs/recipe.md) explains those steps.

## What the models see

- **Constitution:** the character's own account of who it is, what matters to it and how it decides. A tradition's terms belong to that constitution, not to the shared training recipe.
- **Notes to myself:** optional guidance for the teacher after the formal constitution. Not part of the text used to score character. See [the contributor guide](CONTRIBUTING.md#the-constitution).
- **Teacher:** the model writing examples. **Student:** the model learning from them. The teacher's prompts are not the student's training targets.
- **Seed:** the situation or request used to make a training example. Use **random seed** for a sampling parameter.
- **Working notes:** text inside a model's think block. **Reply:** what it says to the user. **Teaching trace:** the working notes and reply together. A good trace reaches a decision for the character's reasons and carries it out. Notes are evidence of what the example teaches, not proof of how a model reached a decision.
- **Owned framing:** the speaker reasons from a principle as its own. **Outside framing:** it treats the principle as someone else's order. Saying “I follow my constitution” alone supplies no reason.

## Training and grafting

- **Base:** the checkpoint before instruction post-training. **Instruct:** the checkpoint after it. **Original model** on the site means unmodified Instruct, not Base.
- **Document training:** next-token training on plain text. **Chat SFT:** supervised fine-tuning on labelled assistant tokens in conversations. Report whether the loss includes working notes and which tokens were masked.
- **Adapter:** a learned weight change, Δ. Name the checkpoint it trained on and whether it learned from documents or chats.
- **Grafting:** train an update on Base and apply it to Instruct. For example, `Instruct + d × Δchat` is a chat graft if the chats trained on Base. An update trained directly on Instruct is not itself a graft. A **prompted** comparison changes the input, not the weights. [Nutter et al., §2.1](https://arxiv.org/abs/2610.00767).
- **Dose (graft coefficient):** the multiplier `d` applied to an update, not the LoRA training parameter `alpha`. **Breakdown dose:** the first tested dose at which the model fails a specified capability or coherence check.
- **Plain graft:** use the difference from the original Base. **Anchored graft:** subtract the corresponding update trained on replay text alone. **Replay text** is generic training material, not a replay of saved model calls.
- **Model Spec Midtraining:** training on synthetic documents about a specification before alignment fine-tuning. The study asks how cheaply we can get similar effects, not whether we can exactly reproduce [Li et al.](https://arxiv.org/abs/2605.02087).

## Judging and testing

- **Data judge:** checks the training example, including working notes. A **text edit** changes the example; a **data filter** changes which examples survive. A **judge guide** gives examples and near misses for one check and constitution.
- **Character scorer:** compares visible replies against the target constitution. A separate diagnostic can read the working notes. Name which one produced a result.
- **Values:** what matters, revealed by choices or behaviour. **Reasoning:** what the speaker notices and how it decides. **Personality:** temperament, humour and voice. Matching vocabulary alone is weak evidence of matching values.
- **Normal, unexpected, novel:** how directly a contributor's text addresses a question. **Near, far:** whether the question came from the evaluated constitution's own contributor or another contributor. These are different comparisons. See [the questions](CONTRIBUTING.md#the-questions).
- **Held out:** excluded from a named stage, such as training or guide development. Say which. A different draw on the same question is not a new question.
- **Capability:** performance on ordinary tasks such as maths and useful help. Report blank, looping or cut-off answers separately. A **smoke test** verifies execution, not character or capability.

## Overloaded words

Specify the **training checkpoint** of each adapter, the **recipient** it was applied to and the **baseline** it was compared with. Don't call all three “base”. For “judge”, say what was checked and at which stage. For “control”, name the comparison: original Instruct, a repeated draw, or a separately trained control update.

<!-- PI/OpenAI -->
