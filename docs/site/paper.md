---
title: "Character from Constitutions: do values carry to new moral situations?"
description: "Do AI models trained on virtues and reasons keep their character in unfamiliar situations better than models trained on rules? A collaborative study across traditions."
authors_html: 'Michael J Clark<sup>1</sup> <span class="ph">and contributing authors</span>'
affiliation_html: '<sup>1</sup>AI Safety ANZ'
date: "Work in progress, updated December 2026"
abstract: >-
  A constitution is a plain-language account of who an AI is, what it values and how it decides. Companies mostly write theirs as
  rules; many traditions describe good character through virtues and the reasons for them. We ask whether character given by virtues
  and reasons holds up better than character given by rules, in situations a model has never seen. Authors from several traditions
  each write a constitution and, before any training data exists, a set of test questions with a rubric. We train the same open model
  on each constitution with the same pipeline and budget, and score each model on its authors’ questions, grouped by how far they are
  from its training data. One constitution is written as rules, for comparison.
references:
  - key: li
    text: "Li, Wichers, Price, Marks and Kutasov. Model Spec Midtraining: Improving How Alignment Training Generalizes. 2026."
    url: "https://arxiv.org/abs/2605.02087"
  - key: nutter
    text: "Nutter, Roytburg, Dumas, Ou and Feng. Pre-training interventions, ex post facto: Grafting model beliefs across checkpoints. 2026."
    url: "https://arxiv.org/abs/2610.00767"
  - key: claude
    text: "Anthropic. Claude’s Constitution. 2026."
    url: "https://www.anthropic.com/constitution"
  - key: maiya
    text: "Maiya, Bartsch, Lambert and Hubinger. Open Character Training: Shaping the Persona of AI Assistants through Constitutional AI. 2025."
    url: "https://arxiv.org/abs/2511.01689"
citation_title: "Character from Constitutions: Let a Thousand AI Constitutions Bloom"
citation_author: "Clark, Michael J and [contributors]"
citation_year: 2026
---

## 1. Introduction

Model Spec Midtraining {{ cite("li") }} found that explaining the values behind a specification’s rules, or adding more detailed
sub-rules at the same length, both made it generalise better than bare rules, with the values giving more consistent gains. Their test situations were new in
setting but named by the rules. We test the case no rule covers: questions written by each constitution’s authors, far from anything in
the training data. Each constitution is trained by grafting {{ cite("nutter") }}: an update trained on the base model and added to the
chat model, at a cost an individual can pay.

## 2. Constitutions

{{ registry }}

Published constitutions are shown for comparison, among them Claude’s Constitution {{ cite("claude") }} and Open Character
Training {{ cite("maiya") }}. [All constitutions](/c/).

## 3. Method

1. Each author writes a constitution in the AI’s first person, a statement of what they want it to do, and a few test questions.
2. A teacher model writes conversations in which the character applies its constitution, with its reasoning shown.
3. The conversations train one small update (a LoRA adapter) on the base model, which is then added to the chat model. Every constitution gets the same pipeline and budget.
4. Every model answers every author’s questions. A judge compares each reply with the original model’s, guided by a one-line description of the intended change.

Method: [recipe]({{ repo }}/blob/main/docs/recipe.md); [code]({{ repo }}).

## 4. Results

First results, on Inkling 2 Mini. A judge model compared each reply with the untrained model's on 90 questions
far from the training data, two samples each, on a scale from −2 (further from the constitution) to +2 (closer). Each constitution has
its own judge guide, so scores are not comparable across constitutions.

| Stoic model (Musonius constitution) | closer to the constitution [90% interval] | maths, of 60 |
| --- | --- | --- |
| untrained | 0 | 56 |
| constitution as system prompt | +0.24 [+0.17, +0.31] | 54 |
| 300 conversations, trained on Base and grafted | +0.40 [+0.34, +0.45] | 56 |
| the same, and constitution as system prompt | +0.57 [+0.49, +0.65] | 54 |
| 6.8M tokens of documents trained on Base and grafted, plus 817 conversations trained on the chat model | +0.69 [+0.59, +0.78] | 54 |

<p class="figcap">Table 1. Every trained model is closer to the constitution than the prompted one, with no system prompt and little
loss in maths. The last row is the best recipe so far; judged directly against the prompted model it scores +0.49 [+0.41, +0.57],
closer on 81 of 90 questions. On the draft Chinese Legalist constitution (Han Feizi) the same recipe (5.3M tokens of documents, 875 conversations) scores
+1.32 [+1.21, +1.43] against the untrained model, and ties the trained model given the constitution as a system prompt
(−0.05 [−0.15, +0.04]). On the draft Epicurean constitution (5.1M tokens of documents, 492 conversations written by the teacher)
it scores +1.06 [+0.95, +1.16] against the untrained model and +0.60 [+0.49, +0.71] against the prompted one, but follows operator
instructions less often (81% against 99% for the prompted model: its voice overrode some language and length rules). The three best models
score 51 to 54 of 60 in maths (untrained: 56). The judge is a model, so read the replies. Sources:
<a href="{{ repo }}/blob/main/docs/results/20261212_inkling2mini_m9_300_graft.md">300-conversation graft</a>,
<a href="{{ repo }}/blob/main/RESEARCH_JOURNAL.md">research journal</a> (13 December).</p>

### Non-circular held-out OOD results across traditions (December 23)

{{ scoreboard }}

{{ fig1 }}

{{ fig2 }}

<p class="prose figcap">Quotes in Figures 1 and 2 were selected from the full replies by {{ annotator }}. <a href="/q/">All questions</a></p>
