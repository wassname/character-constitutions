# A new character, from constitution to site replies

[Contributors](../CONTRIBUTING.md) supply text and optional questions. The operator prepares the training recipe, pays for model calls and checks the results. The contributor does not need the training environment.

## 1. The character folder

Copy [the template](../constitutions/_template/) to `constitutions/<slug>/`. Run `just check <slug>` and `just site` locally. Neither command trains anything.

For training, the operator adds `character.yaml` beside the constitution. For example, for the guide's fictional Sati:

```yaml
name: Sati
constitution: constitutions/sati/constitution.md.j2
researcher: Michael Clark (wassname), an AI Safety ANZ fellow
held_out_names: []
```

Set `maker` only if the author specifies one. `about` describes the speaker. For a nameless character use `refer_as` instead of `name`, set `naming: none` in the recipe and disable name edits. [The character loader](../src/charcon/character.py) removes comments and separates the formal text from “Notes to myself”.

## 2. Training data

Create `configs/data/sati-1.yaml` with a new version for each changed recipe. This example assumes no stated maker, so the identity edit can mention the name but not a maker:

```yaml
version: sati-1
inherit: inkling2small-cheap-1
character: constitutions/sati/character.yaml
identity_mentions:
  forms:
    - "a mention of the name {name} where the speaker is already talking about itself"
```

Run `just check-data sati-1` **before spending anything**. Verify the constitution path, teacher and every rendered identity instruction. Each enabled identity instruction must include `{name}` or `{maker}` from this profile. Check the rest of the sentence yourself: the loader cannot tell whether a claim about the speaker is true. Do not copy another character's recipe. To disable name edits, set `identity_mentions: {share: 0, forms: []}` and `export_counts: {mention_share: null}` together.

Follow [the data build](../scripts/data/README.md) to prepare shared inputs, inspect the debug batch and export the chats. Keep contributor questions out of training. Read the actual notes and replies with the author before scaling up.

## 3. Training and evaluation

For the [chat graft](recipe.md), `scripts/tinker/graft.py` trains a Base adapter and adds it to Instruct. `scripts/tinker/eval.py` samples the original and trained models. These commands need a separate Tinker environment and approved budget. Use `--help` for arguments. Keep the model, sampling parameters and questions fixed across comparisons.

The [GPU rental driver](../scripts/train/README.md) is a separate path with different model and input requirements. Its private tiny-character scorer needs [frozen inputs](../configs/eval/README.md). Its historical scores are not interchangeable with a new Tinker comparison.

## 4. Site replies

Preview locally. For compatible box runs, `uv run python scripts/site/import_run_replies.py --help` lists the import options. Supply the actual model label, source files and sample choices. Do not pass Tinker output as a box run without checking the format. Review the changes to `results/` and run `just site` again. Never commit private question pools, training caches, or credentials.

<!-- PI/OpenAI -->
