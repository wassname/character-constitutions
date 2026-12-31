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

- **CMT:** Cho et al., [Constitutional Midtraining](https://arxiv.org/abs/2607.26654) (2026).
- **Base:** the checkpoint before instruction post-training. **Instruct:** the checkpoint after it. **Original model** on the site means unmodified Instruct, not Base.
- **Document training:** next-token training on plain text. **Chat SFT:** supervised fine-tuning on labelled assistant tokens in conversations. Report whether the loss includes working notes and which tokens were masked.
- **Adapter:** a learned weight change, Δ. Name the checkpoint it trained on and whether it learned from documents or chats.
- **Grafting:** train an update on Base and apply it to Instruct. For example, `Instruct + d × Δchat` is a chat graft if the chats trained on Base. An update trained directly on Instruct is not itself a graft. A **prompted** comparison changes the input, not the weights. [Nutter et al., §2.1](https://arxiv.org/abs/2610.00767).
- **Dose (graft coefficient):** the multiplier `d` applied to an update, not the LoRA training parameter `alpha`. **Breakdown dose (`C*`):** the first tested dose at which the model fails a specified capability or coherence check. **Dose sweep (bracketing):** walking `d` on a log grid from below `C*` until two consecutive doses break, then bisecting the boundary — never presupposing one fixed `d` across adapters with different weight-change sizes (`||ΔW||_F`). Compare methods at matched effect or matched damage, not equal `d`.
- **Plain graft:** use the difference from the original Base. **Anchored graft:** subtract the corresponding update trained on replay text alone (e.g. matched FineWeb-Edu plain text, scaled by norm fraction `||Δ_Base||_F / ||Δ_FineWeb||_F` so generic plain-text drift cancels without cancelling moral reasoning). **Replay text** is generic training material, not a replay of saved model calls.
- **3-way rank-64 composition (`compose64`):** combining `d_b·Δ_Base − c·Δ_FineWeb + d_c·Δ_chat` on Tinker's `rank=64` cap by summing all three weight updates per layer on CPU and taking the optimal rank-64 SVD (~`98%` Frobenius energy kept), with an exact orthogonal Hadamard rotation so `A`/`B` entries match native LoRA scale. Full weight merging on a GPU box is the open-weights equivalent.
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

## Terms added 2026-12-21 (public naming & book-transfer pipeline)

| Term | Meaning | Source |
|:--|:--|:--|
| Public Hugging Face naming (`-cmt-graft`) | Canonical Hugging Face repo pattern for this project: `wassname/inkling-2-mini-<character>-cmt-graft` (e.g. `wassname/inkling-2-mini-epicurus-cmt-graft`, `wassname/inkling-2-mini-musonius-cmt-graft`, `wassname/inkling-2-mini-hanfeizi-cmt-graft`), grouped in the `Constitutional Characters (Inkling-2-Mini)` collection. Always replace/update the existing repo in place when shipping a new version; never create a second repo with a slightly different slug. Explain **CMT** (Constitutional Midtraining, Cho et al.) and **Base-to-Instruct grafting** (Nutter et al.) in plain words in the model card. | wassname 2026-12-23; Hugging Face collection |
| Selective think-masking *(deprecated)* | Legacy Dec 20 shortcut that put `w=0` on `<think>` for ~80% of dilemmas; mechanically blocked in the current recipe (`chat_mask_mode: full` puts `w=1` on 100% of real native `<think>` + `<reply>`). | `src/charcon/book_pipeline/masking.py` |
| Echo stylometry (diagnostic) | `$0` CPU held-out prose voice diagnostic comparing replies against reserved primary book passages (with 6-word verbatim quotes stripped): `FW_sim`, masked char 3-gram cosine (`Mask3g`), `SentW`, `EmD/1k`, and LLM `Tic/1k`. Strictly read-only diagnostic — never a hard reject filter or training loss. | `scripts/eval/book_review/echo_stylometry.py`; `just dilution-chart` |
| Synthetic templates / outline-conditioned SFT | Fulcrum Echo's method of conditioning SFT on a generated outline of a passage's ideas and structure, then training next-token loss on the original passage. Prefix plainly when specifying format (e.g., *plain-text outline-conditioned book training* vs *chat-tagged outline-conditioned SFT*); never coin "Base-Mode Echo" or "Chat-Echo". | [Fulcrum Echo (2026)](docs/papers/2026_fulcrum_echo.md#L1230-L1236) |
| Sequential vs parallel graft | **Sequential:** merge Stage-1 document adapter(s) (minus FineWeb replay control) into weights *first*, then train Stage-2 Chat SFT on top so Chat co-adapts. **Parallel (post-hoc merge):** train document and Chat adapters separately and sum them afterwards. | `docs/recipe.md`; `docs/credences.md` |
| WSD schedule | Warmup–Stable–Decay learning-rate schedule (linear warmup, constant LR plateau, linear cooldown on final ~15% of steps). | `scripts/train/inkling_vast/train.py` |
| ReST-DPO (reply-only) | Iterative preference tuning (DPO) on model rollouts vs default Instruct / weak on-policy replies, scoring only visible replies while keeping working notes (`<think>`) intact. | `docs/credences.md` |
| LASR slice | Bulk compliance/refusal adversarial prompt slice from an earlier chat mix; crowded out core dilemmas at 58% token share and dropped from the clean zero-LASR recipe. | `docs/credences.md` |
| OOD-51 / Format-54 / `tiny_virtues` | Held-out evaluation suites: **OOD-51** (51 out-of-distribution moral dilemmas, coding, maths, and safety items), **Format-54** (54 non-essay formats: terminals, plays, songs, jokes, short chats), and **`tiny_virtues`** (600 paired virtue-rating items measuring Warmth-vs-Reason `pc2`, Goodness `pc1`, moral distance, and reversed-order consistency `order_r`). | `src/charcon/eval/` |
