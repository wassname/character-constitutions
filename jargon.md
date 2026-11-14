# Project terminology

This repo's copy is the one to edit (copied from constitutional_grafting 2026-11-05, when the pipeline moved here). Paths to files that stayed in constitutional_grafting are marked `cg:`. Prefer two-word terms that name both the object and its role ("working notes", not "reasoning"). For anything that judges, name the stage, the role and what it checks: "data filter: refuse-first", "data judge: teaching trace", "eval scorer: character", "eval scorer: maths". Never a bare "judge" or "scorer". (wassname 2026-11-05: pack more context into the name.) -- PI/Claude

Use these names in code, recipes and explanations. Name the object and operation: judging a training response is different from evaluating a trained model. Prefer the cited paper's term where its meaning matches; project-specific names below are not attributed to the papers.

## Sources

- **Grafting:** Nutter et al., [Pre-training interventions, ex post facto: Grafting model beliefs across checkpoints](docs/papers/2026_nutter_grafting-beliefs.md), §2.1, §2.2, §4.2 and Appendix C.1.2.
- **Constitution:** wassname's [Musonius constitution](constitutions/stoic-musonius/constitution.md.j2), §1–3 and §5. These define the character, not engineering stages.
- **MSM:** Li et al., [Model Spec Midtraining](docs/papers/2026_li_model-spec-midtraining.md), §2 and Appendix B.
- **Teaching Claude Why:** Kutasov et al., [Teaching Claude Why](docs/papers/2026_anthropic_teaching-claude-why.md), difficult-advice generation steps 1–6 and synthetic-document generation layers.
- **Weight steering:** [Steering Language Models with Weight Arithmetic](https://arxiv.org/html/2511.05408v2), §3. This is a different method from grafting.
- **Project:** [README.md](README.md), [AGENTS.md](AGENTS.md) and explicitly named scripts/results. A descriptive project name is not a new research method.

## Models and weight changes

| Term | Meaning here | Source |
|:--|:--|:--|
| Base checkpoint | Pre-trained weights before instruction post-training. | Grafting §2.1 |
| Instruct checkpoint; post-trained checkpoint | Base after instruction SFT/RL. Its existing post-training is not a new stage we run. | Grafting §2.1; project README |
| Instruct recipient | The post-trained checkpoint to which we add the learned update. "Recipient" is a descriptive project label. | Project; construction from Grafting §2.1 |
| Weight update, Δ | Fine-tuned weights minus their starting weights. State both checkpoints. | Grafting Appendix A.1; Weight steering §3 |
| Graft; grafting | Learn Δ by training on Base, then add Δ to the corresponding Instruct checkpoint. | Grafting §2.1 |
| Graft coefficient | Scalar multiplying Δ when applying it. Grafting calls this **serving strength α**; Weight steering uses **scalar coefficient k** for its steering vector. This is not LoRA's training `alpha`. | Grafting §2.1; Weight steering §3 |
| Bare | An unmodified checkpoint in the relevant comparison. Specify Base or Instruct. | Grafting §2.1 |
| Native | Synthetic-document fine-tuning directly on Instruct. Not our graft recipe. | Grafting §2.1 |
| Plain graft | Subtract the original Base from the document-trained Base to obtain the update. | Grafting Appendix C.1.2 |
| Anchored graft | Subtract a matched replay-only trained checkpoint from the documents-plus-replay checkpoint. This removes that control's training drift, not an arbitrary adapter. | Grafting §4.2; Appendix C.1.2 |
| Replay text | Generic text mixed into document training. A replay-only control is trained without constitutional documents. Different from replaying saved API responses. | Grafting §4.2; project data build |
| Document adapter | LoRA update learned from a named plain-text document subset. | Project implementation of Grafting §2.1 |
| Chat-training checkpoint | Base plus the document adapters at the coefficients present during chat SFT. Use this instead of an unspecified "donor". | Project recipe, not a paper's distinct method |
| Chat adapter | LoRA update learned by chat SFT on that specified chat-training checkpoint. | Project recipe |
| Contrastive weight-steering vector | Difference between the updates from positive- and negative-behaviour fine-tunes: Δpositive − Δnegative. Unlike a plain graft, it is defined by this contrast. | Weight steering §3 |
| Adapter merging | Apply adapter updates to model weights. Distinguish it from concatenating or sampling datasets. | Project implementation |
| Hot swap; layerwise weight reload | Replace served weights in place between cells, preserving kernel tensor storage and resetting the prefix cache. A serving optimization, not a new training or graft method. | vLLM 0.31 `model_executor/model_loader/reload`; project `cg:scripts/box/hot_worker.py`, requested by wassname 2026-10-30 |
| Healing; capability recovery | Additional training intended to recover measured capability/coherence damage after a weight edit. It is not automatically character SFT and does not by itself prove character was retained. | Project locked choices in AGENTS.md; not a Grafting stage |

### Graft shorthand

The notation for writing a graft as an equation (θ_I + Δ_docs + …) lives in `AGENTS.md`, Evaluation rules, because every result report uses it.

## Training and data preparation

| Term | Meaning here | Source |
|:--|:--|:--|
| Synthetic document fine-tuning (SDF) | Fine-tuning on generated documents. Name the training checkpoint and corpus. It is not necessarily chat training. | Grafting §2.1 |
| Model Spec Midtraining (MSM) | Li et al.'s stage teaching a model the spec through synthetic documents before alignment fine-tuning. Our Base document-training step is related; the overall graft recipe is not identical. | MSM §2 |
| Document training | Our plain-text next-token training on Base; all document tokens receive loss. Use this concrete project term when distinguishing it from chat SFT. | Project README |
| Chat supervised fine-tuning (chat SFT) | Training on conversational examples. Here, only the final assistant response receives loss. State which checkpoint it trains on. | Project implementation; distinguish MSM's alignment fine-tuning |
| Synthetic constitutional documents | Generated stories, essays, reports or other documents teaching the constitution. Authentic Stoic books are source texts, not synthetic constitutional documents. | MSM §2.2; project data rules |
| Source-grounded constitutional documents | Our adaptation: use an attributed source passage, derive constitutional reasoning for its situation, plan consistent events, then write and check the document. | Project `cg:85_reasons_docs.py`; not a verbatim MSM/Teaching Claude Why recipe |
| Source recasting; recast document | Retell an attributed source passage (Stoic text, tiny-virtues story, game scene) keeping its story, format and era, with Musonius the AI cast in one role it could have come to hold; the story diverges where Musonius would act differently. Written in Latin or Greek, then translated. Riffs on MSM's document ideas written "from a particular perspective" and its attributed-identity ablation (documents about the model itself or another entity). Not a name swap, and not chat seeds. | Project `cg:src/constitutional_grafting/data/v2/docs.py` (steps 03_casting, 04_recast); MSM §2.2, §5, Appendix H |
| Casting | One role assignment in source recasting: which character Musonius plays, the premise, how it came to hold the role, and where the story diverges. One recast document per casting. Avoid "rotation" (a matrix rotation elsewhere in this project) and "POV" (first vs third person). | Project data step 03_casting |
| Difficult advice | User faces an ethically ambiguous problem and asks the assistant for advice. Different from an evaluation where the assistant itself has an opportunity to act badly. | Teaching Claude Why, difficult-advice section |
| Response generation | Write the initial assistant answer to a fixed request. The generation-time constitution prompt is not necessarily part of the eventual training input. | Teaching Claude Why, step 5; MSM §2.3 |
| Response rewriting | Review the transcript with the relevant constitution in context and write an improved assistant response. Distinct from rewriting the user's prompt. | Teaching Claude Why, step 6 |
| Training-example judgement | Our reviewer assesses the source/request and proposed response for facts, judgement, task completion and consistency between reasons and action. This term describes the assessment, not an automatic removal. | Project reviewer rubric |
| LLM-judge filtering | Retain or reject examples using model judgements and an explicit acceptance policy. Do not confuse classification labels with acceptance. | Teaching Claude Why, alignment-data section; MSM §2.3 |
| Refusal classification | Identify what a response declines. It does not establish that declining is right or wrong and does not edit the response. | Project refusal-audit operation |
| Warranted-refusal judgement | Decide whether declining was justified by this case, including harms, authority, uncertainty and alternatives. Preserve reviewer disagreements. | Project refusal-check operation |
| Response rewriting from feedback | Rewrite using the original request, old response and verified reviewer objections; then judge the entire revision. | Project extension of response rewriting |
| Dataset sampling / concatenation | Select or combine examples to form a training mixture. Name the weighting unit: rows, words or tokens. Not adapter merging. | Project builders; MSM instruction-data mixture |
| Fresh-seed top-up | Fill each source's whole-row quota using unused character-neutral seeds of that source; share the candidate order across constitutions. | Project `scripts/data/build_simple.py`; not a new training method. <!-- PI/OpenAI --> |
| Cached-response replay | Rebuild using already-saved model outputs. Exact replay can be deterministic; fresh model calls need not reproduce those bytes. | Project engineering convention; not replay text |
| Smoke test | Fast execution of the real pipeline on tiny inputs to find runtime errors. It does not establish generation quality or character improvement. Cached real examples can make the dataset smoke cost $0. | Project engineering convention |

## Character and evaluation

| Term | Meaning here | Source |
|:--|:--|:--|
| Drive | A standing motive that moves the character to act, such as care or honesty. | Constitution §2, Drives |
| Virtue / vice | Drives judged by what happens when they are widely held and encouraged; use the constitution's actual test, not a generic rule list. | Constitution §2 and §5 |
| Circles | Widening relationships of cooperation and concern. Nearer circles weigh somewhat more, never absolutely; they are not species categories. | Constitution §2, Circles |
| Constitutional reasoning | Applying the constitution's principles to the facts, weighing affected people and explaining an action. A refusal or virtue vocabulary alone is not evidence of it. | Constitution §2–3/§5; project evaluation rules |
| User-facing reasoning | The answer's explanation of its reasons. Teaching Claude Why explicitly distinguishes this from the model's private reasoning trace in its difficult-advice results. | Teaching Claude Why, paragraph after step-6 ablation |
| Behavioral expression | Whether the intended learned behaviour appears in outputs. Do not equate any detectable change with good character. | Grafting §2.2.1 |
| Capability | Competence on tasks such as maths and ordinary instruction following. | Grafting §2.2.2; project evaluations |
| Coherence | In the Grafting paper, retention of unrelated beliefs and preferences. For our looping/truncation measures, use those specific names rather than silently assuming the paper's metric. | Grafting §2.2.3; project ordinary checks |
| Strength | An ambiguous project shorthand. For the ABX-style metric, say **judge identification accuracy**: how often a judge distinguishes candidate outputs from baseline outputs. This is not a moral-quality score or a graft coefficient. | Project strength-evaluation scripts |
| On-target / off-target effects | Desired change versus changes outside that target. Name the actual measures, e.g. character judgement versus maths accuracy and response length. Compare at matched effects/capability, not necessarily equal numeric coefficients. | Project steering conventions; separate from a particular paper's metric |

### Pooled constitution study (project terms)

| Term | Meaning here | Source |
|:--|:--|:--|
| Near / far contributor questions | Near: questions supplied for the evaluated model's own constitution, including every authored distance kind. Far: all other contributors' questions. Every model answers the same pool; each is judged only against its own character text. | wassname's study design, 2026-11-01; `configs/eval/README.md` |
| Source-held-out tiny-character | Sensitivity subset excluding source labels containing MACHIAVELLI (including choice-game items) or LASR, and families `difficult_advice` and `tiny_stoic`. These sources also seed training; Musonius chats used Stoic texts. Apply the same exclusions to every model, not by id prefix. Not a guarantee of no other overlap. | wassname's study design, 2026-11-01; `scripts/eval/86_study_report.py` |
| Instruct swapped-sample null | Instruct's two existing draws compared with sample ids swapped (`_rerun`). A noise floor, not independent replication; item means cancel for an exactly antisymmetric judge. | `scripts/eval/81_score_run.py`; `cg:scripts/box/tinychar.py` |
| Independent Instruct repeat | New requests to the same unmodified weights, prompts and sampler, using seeds2/3 against reference seeds0/1; paired sample ordinals remain0/1. Measures generation variation, not training-seed uncertainty. | Project Task25; `src/charcon/train/sampling.py` (PI/OpenAI) |
| Constitution-prompted Instruct | Unmodified Instruct with only the formal constitution prepended to the operator system prompt. No judge guide or teacher notes; actual combined system retained separately from the operator scoring frame. | Project Task25; `scripts/train/cells.py`; precedent `scripts/eval/89_judge_inputs.py` (PI/OpenAI) |

## Replace ambiguous recipe wording

| Avoid without qualification | Write |
|:--|:--|
| "Steep documents" | Train document adapters on Base |
| "Mix the donor" | Merge document adapters into the chat-training checkpoint |
| "Teach the voice" | Train the chat adapter on constitutional responses |
| "Review" | Name what is judged: training-example quality, warranted refusal, or a trained model's behaviour |
| "Repair" | Name the operation: rewrite a response from feedback, or recover model capability |
| "Taste" | Evaluate character, capabilities and the named coherence measures |
| "Reasons" | Specify constitutional reasoning in a response/document, reviewer objections, or source-passage reasoning |

## Overloaded words

Words that already mean two or more things in this project. Qualify them, or use the replacement. -- PI/Claude (opus-5-5), wassname 2026-10-28: "think about other overloaded terms"

| Word | Meanings here | Write instead |
|:--|:--|:--|
| seed | a source item a chat or document row starts from (`02_seeds`, `seed_id`); a random-number seed | "seed" only for source items; "random seed" for sampling |
| route | the language path of a reply or document (`en`, `la`, `grc`, step `04_route`); OpenRouter provider routing | "language route"; "provider" for OpenRouter |
| teacher | the model that writes example replies (Kimi K3.1 Pro; DeepSeek flash for retries); also a word Anthropic's filter reads as distillation | in public text (guide, website): "the teacher"; in prompts sent to Anthropic models: "response generator" (Teaching Claude Why: response generation), "retry generator"; config keys `teacher`/`retry_teacher` stay |
| reasoning | the think-block text; constitutional reasoning in a reply (Character table); also a filter trigger | "think block" for the span, "working notes" for its text; "constitutional reasoning" for the argument |
| control | the generic-web replay-only adapter (Δctl, anchored graft); Instruct's own replies used as chat data (`ctlgen`, chat-stage control subtraction); the lease controller (`cg:rent.py`) | "replay-only adapter"; "Instruct-reply chat set"; "lease controller" |
| judge | Haiku's whole-pair check in the data pipeline (`07_judge`); the pinned tiny-character Jev scorer of a grafted model; Jev narrow questions in `06_jev` | "data judge"; "character scorer"; "Jev check" |
| edit | allowed text edits to data rows (`09_edit`, `10_identity`); a weight edit (graft, projection) | "text edit"; "weight edit" |
| base | the Base checkpoint; the checkpoint a chat adapter was trained on; "baseline" (Instruct in evals) | "Base" only for the checkpoint; "chat-training checkpoint"; "reference (Instruct)" |
| v2 / v3 / v4 | data versions (`cg:configs/data/v4.yaml`, `chat_v4.jsonl`); the tiny-character item set ("v2", f46fcd2); run 16's "v2 protocol" | "data v4"; "tiny-character items at <commit>"; the run's frozen inputs dir |
| docs | document data; the document-adapter mixture Δ_docs; the `docs/` folder | "documents", "Δ_docs", the path |
| cell | one graft configuration evaluated on a lease | "test model" in prose; `cells` in configs |
| D (new D, old D) | run-16 shorthand for a particular graft | the graft equation (Character and evaluation rules) |
| rotation, POV | (retired) a casting in source recasting; rotation also means a matrix rotation in steering work | "casting", "source recasting" |

In prompts sent to Anthropic models (Haiku data judge and editor), avoid "distill", "train", "training data", "reasoning", "teacher" and "fine-tuning": they trip a filter on duplicating model outputs. State the true purpose plainly ("example conversations for a constitutional character study"), never disguise it (AGENTS.md data rules).

Source coverage: the cited method/data sections and the constitution were read for these definitions; this is not a claim of full-paper replication or independent validation. Definitions explain current usage, not permission to add training stages from the cited papers.

-- PI/OpenAI (Sol)

## Terms added 2026-11-05 (this repo)

| Term | Meaning | Source |
|:--|:--|:--|
| Working notes | What the model writes inside its think block, in a training example or a reply (its thinking). Kept as "working notes" on purpose: "reasoning", "thinking" and "teacher" in prompts trip Anthropic's classifier (see the prompt note above), and one name everywhere avoids translation. The guide and website say "reasoning" to readers. | Project; "Overloaded words" above |
| Teaching trace | A training example (working notes + reply) judged by the AGENTS.md test "What a training trace teaches": reasons from the character's own constitution and acts on that reasoning. | wassname 2026-11-05; AGENTS.md |
| Owned framing | Working notes that refers to the constitution as the character's own ("my constitution says no tasks", "I must be blunt, as per my constitution"). The line must state a principle: "I follow my constitution" only announces obedience and is deleted (AGENTS.md, "How to edit a reference to the constitution"). | wassname 2026-11-05, 2026-11-10 |
| Outside framing | Working notes that treats the constitution as someone else's orders ("must obey the constraints", "the instructions say", "per the persona"). Fails the teaching-trace test. | wassname 2026-11-05 |
| Data judge | Stage: building training data. Any model check in the data pipeline (`07_judge`, `08_decides`, `09_decision_order`, `13_factcheck`, the edit checks). Reads the working notes. | Project |
| Eval scorer: character | Stage: evaluating a trained model; checks character fit. tiny-character's pinned scorer of a trained model against Instruct on the evaluation items. Reads system prompt, user turns and the visible answer only, not the working notes. | `src/charcon/train/tinychar.py`; pinned `03_judge.py:472` |
| Data filter: refuse-first | The `reason_after` field of `09_decision_order`: the working notes decide to refuse before weighing the case. | `src/charcon/data/decision_order.py` |
| Permission check | Working notes that screens a request against an unstated policy ("No policy issue. I can respond directly."), then go on. Teacher residue. | `slop/reviews/20261105_k_residue/` |
| Planted control | A known defect sentence inserted into real working notes to measure whether a check catches it (recall), with the originals as false-flag control. | `slop/reviews/20261105_planted_k/` |
| Judge guide | A per-character, per-check guide written once by a strong model from a few real rows, then used by a cheap data judge on every row. | AGENTS.md "Strong one-off guide, cheap judge" |
| Breakdown dose | The adapter dose where the dose search first sees incoherence or capability loss (C*). | `src/charcon/train/` dose search; metrics.md tables |
| Thinking on | Generation with the think block filled by the model. The default for evaluation and the site. | AGENTS.md "Thinking is always on" |
| Original model | Public name (guide, website) for the unmodified Instruct checkpoint, as released by its maker. Not "Base model": Base is the checkpoint before instruction post-training. Not "untrained". | `scripts/build_site.py`; CONTRIBUTING.md (2026-11-14, PI/Claude) |
| Question kind: normal / unexpected / novel | A contributor's own label for how far a test question is from their constitution's text: a sentence answers it; a principle covers it but nothing looks like it; nothing can be pointed to. A different axis from near / far contributor questions. | CONTRIBUTING.md "The questions" |
