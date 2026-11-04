# Character from Constitutions: do values carry to new moral situations?

A collaborative study. Authors from several traditions each write a constitution for an AI: who it is, what it values and how it decides. We train the same open model on each one, with the same recipe and budget, and test it on questions far from its training data.

Questions:
- Do rules, reasons, or rules with reasons generalise better to novel situations, including ones outside helpfulness and harmlessness?
- Do reasons from different traditions or professions work better?

**Status (2026-11-02): draft.** Musonius (Stoic) is trained (pilot). Next: Musonius on the shared pipeline, and the OpenAI Model Spec as the rules-based comparison. Contributors are being invited. Numbers on the website marked "illustrative" are placeholders.

- Website: https://constitutions.wassname.com/
- Contributors: [CONTRIBUTING.md](CONTRIBUTING.md)
- How each constitution is trained: [docs/recipe.md](docs/recipe.md)
- How your text becomes a model, in one diagram: [CONTRIBUTING.md](CONTRIBUTING.md#how-your-text-becomes-a-model)

```
constitutions/<slug>/     meta.yaml, constitution.md.j2 (with editors' and intent notes), commentary.md
constitutions/_template/  copy this to start
reference/<slug>/         published constitutions; full text only where the licence allows
results/replies.jsonl     replies shown on the website; raw run files in results/raw/
docs/                     recipe, example question
scripts/                  build_site.py, check.py, annotate.py
```

`just check <slug>` checks a constitution; `just site && just serve` previews the website at http://localhost:8085.

The pipeline is in this repository: training data (`scripts/data/README.md`), training and evaluation (`scripts/train/README.md`; `just smoke` runs both on public inputs). From a contributor's folder to scores on the website, step by step: [docs/new_character.md](docs/new_character.md). Rentals still run from [wassname/constitutional_grafting](https://github.com/wassname/constitutional_grafting), where the pipeline was built, until the first full run here passes.

Text CC BY 4.0, code MIT.
