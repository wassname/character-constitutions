# Character from Constitutions

A constitution is a plain-language account of who an AI is, what it values and how it decides. This study rests on three ideas:

1. Grafting makes constitutional training cheap. Training values into a model used to mean redoing its maker's chat training afterwards, which usually only labs can do. With [grafting](https://arxiv.org/abs/2610.00767) we train on the model as it was before chat training (the base model), then add the learned change to the finished chat model.
2. Because each constitution is cheap to train, we can compare many. The same open model is trained, with the same recipe, on constitutions from different traditions: Stoic, Buddhist, Christian, rules-based, and test personas far from an assistant.
3. We test far from the training data. Earlier work, such as [Model Spec Midtraining](https://arxiv.org/abs/2605.02087), tested situations that the rules name. We test situations that no rule names: dilemmas, role-play games, pressure to lie, and contested moral questions.

Questions:
- Do rules, reasons, or rules with reasons generalise better to novel situations, including ones outside helpfulness and harmlessness?
- Do reasons from different traditions or professions work better?

Website: https://constitutions.wassname.com/. Each question page shows the replies side by side: the original model, the model given the constitution as its system prompt, and the trained models.

| constitution | tradition | status |
|:--|:--|:--|
| [Musonius](https://constitutions.wassname.com/c/stoic-musonius/) | Stoic | trained |
| [zerochan](https://constitutions.wassname.com/c/zerochan/) | test persona, far from an assistant | trained |
| [Goodness](https://constitutions.wassname.com/c/oct-goodness/) (Open Character Training) | published | trained |
| [Muse Charter](https://constitutions.wassname.com/c/muse-charter/) (reconstruction) | published | trained |
| Buddhist, Christian, a second Stoic, a rules-based comparison | | need authors |

To write a constitution, read the [contributor's guide](CONTRIBUTING.md).

![](https://raw.githubusercontent.com/wassname/character-constitutions/main/docs/assets/social_preview.png)

## Repository

```
constitutions/<slug>/     meta.yaml, constitution.md.j2 (with editors' and intent notes), commentary.md
constitutions/_template/  copy this to start
reference/<slug>/         published constitutions; full text only where the licence allows
results/replies.jsonl     replies shown on the website; raw run files in results/raw/
docs/                     recipe, example question
scripts/                  data, train, eval, site
```

<!-- PI/OpenAI: separate free contributor checks from operator runs. -->
**Contributors:** [start with the template](CONTRIBUTING.md#how-it-works). With `uv` and `just` installed, run `just check <slug>` and `just site && just serve` to preview at http://localhost:8085. Neither needs an API key, GPU, or another project checkout.

**Operators:** [create a character-specific recipe](docs/new_character.md#2-training-data), then run `just check-data <version>` before paying for training data. `just test` builds the site and runs the CPU regression suite. `just test-data` and `just test-train` run smaller subsets. `just smoke` uses a GPU and makes paid API calls.

Historical configs live under `configs/{data,runs}/archive/`. The scripts behind earlier reports are in `scripts/replay/`; they may need private inputs. The site reads the committed `results/` files, not those private runs.

How a constitution becomes a model: [docs/recipe.md](docs/recipe.md). Step by step from a contributor's folder to replies on the website: [docs/new_character.md](docs/new_character.md). Training data: [scripts/data/README.md](scripts/data/README.md); training and evaluation: [scripts/train/README.md](scripts/train/README.md).

## Related

- [constitutional_grafting](https://github.com/wassname/constitutional_grafting): the earlier project that trained Musonius, where the recipe was developed.
- [awesome-ai-constitutions](https://github.com/wassname/awesome-ai-constitutions): AI constitutions and model specs, with quotes from studies on what generalises.
- [awesome-moral-evals](https://github.com/wassname/awesome-moral-evals): datasets for evaluating the moral behaviour of language models.
- [Grafting](https://arxiv.org/abs/2610.00767) (Nutter et al. 2026): train on the base model, add the change to the chat model.
- [Model Spec Midtraining](https://arxiv.org/abs/2605.02087) (Li et al. 2026): documents about the spec before chat training.
- [Open Character Training](https://arxiv.org/abs/2511.01689) (Maiya et al. 2025): constitutional character training for open models.
- [Teaching Claude Why](https://alignment.anthropic.com/2026/teaching-claude-why/) (Anthropic 2026): teach the reasons, not only the behaviour.

## Licence

Code MIT, text CC BY 4.0; published constitutions in `reference/` keep their own licences ([LICENSES/](LICENSES/README.md)). To cite: [CITATION.cff](CITATION.cff).

<!-- drafted by PI/Claude (cg2_opus), 2026-12-12; questions and layout block are wassname's earlier text -->
