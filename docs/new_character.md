# A new character, from constitution to site replies

The operator walkthrough: a constitution folder → training data → a rented run → scores → the site's `results/replies.jsonl`. Every command runs from this repository. Steps 3–5 need private access (the tiny-character judge and its frozen items); without it, `just smoke` runs the same path on public inputs with `eval.judge: none` (`scripts/train/README.md`). -- PI/Claude (opus-5-5)

```mermaid
flowchart TB
  A["constitutions/&lt;slug&gt;/constitution.md.j2"] --> B["constitutions/&lt;slug&gt;/character.yaml"]
  B --> C["just data … → just data-export … → data/train/&lt;slug&gt;/"]
  B --> D["just judge-inputs → .local/judge_inputs/&lt;slug&gt;/ (primer, refs; review)"]
  C --> E["just smoke-character → just run-character → outputs/&lt;name&gt;/lease/box_runs/"]
  D --> E
  E --> F["81_score_run.py → metrics.md; 86_study_report.py"]
  E --> G["results/replies.jsonl (site)"]
```

## 1. The character folder

1. The text is in `constitutions/<slug>/`: `constitution.md.j2`, `meta.yaml`, `commentary.md`. Copy `_template/`. An optional last section `## Notes to myself` (first-person notes, not a formal part of the constitution) is given to the teacher and data judges only, never to document writers, the trained-model judge or exported rows. Third-party texts with no licence are in `reference/<slug>/source.txt` and are never committed.
2. Add `constitutions/<slug>/character.yaml` beside it:
   ```yaml
   name: Lyra                       # the model's name; fills {name}, and {model_name} in Li et al.'s texts (or refer_as: for a nameless one)
   maker: wassname
   constitution: constitutions/<slug>/constitution.md.j2   # repo-relative
   constitution_sha256: …           # only for untracked third-party text; the loader fails on mismatch
   about: …                         # optional: "{name}, an AI made by {maker}, {about}"
   researcher: Michael Clark (wassname), an AI Safety ANZ fellow
   held_out_names: [Atlas]          # names the evaluation uses; never generated
   ```
   `src/charcon/character.py` loads it. It strips `{# #}` comments and fails on nested or unclosed ones, renders `{model_name}`, and records the constitution's git commit and whether it has uncommitted edits.

## 2. Training data

The data config is `configs/data/<version>.yaml`. It sets `inherit: recipe-default` (the current recipe: shared seeds, DeepSeek V4 Pro (low) as teacher, one reviewer that edits or rejects, a checker of another family, one redraw, a tidy step, name mentions; 300 chats), `version: <slug>`, `character: constitutions/<slug>/character.yaml` and `identity_mentions.forms` with the model's own name and maker; see `configs/data/musonius2-9.yaml`. <!-- PI/Claude 2026-11-23: recipe-default replaces `inherit: full` --> Then:

```
just data <version> debug                          # a few seeds: read every row first (just stage-read <version> debug)
just data-simple <version> <slug>                  # the full build: main batch, redraws, fresh seeds until the mix is met, export
uv run python scripts/data/check_heldout.py --version <version>   # no overlap with evaluation or contributor questions
```

The older document-and-chat recipe (`inherit: full`, documents trained first) is still available; the current recipe trains chats only.

Optional `reply_rules` patterns (see `configs/data/zerochan-4.yaml`) and `filters: [{name: ..., question: "Does ...?"}]` yes/no questions (a yes rejects) go in that data config; each build reports per-filter drops and flags rates above 90% for author review. Step details are in `scripts/data/README.md`. `scripts/data/check_loss_mask.py` runs again before any training.

## 3. The judge's inputs

```
just judge-inputs constitutions/<slug>/character.yaml [--extra-items <pool.jsonl> ...]
```

The box judge (pinned tiny-character `tinychar.JUDGE_PIN`, Jev) sees on every comparison the full constitution verbatim, an Opus guide and "not the change" list written for this constitution, and this item's example pair with Opus's verdict and reason. `scripts/eval/89_judge_inputs.py` makes them once per constitution ($9.04 for the 598-word Li Rules spec, 2026-11-02: Opus judging $6.47, Opus primer $2.31; longer constitutions cost more, since Opus reads the whole text on every call):
1. a prompted first run: Instruct (on OpenRouter as the run template's `instruct.openrouter`, thinking off, temperature 0) answers every judged item of the full evaluation with the constitution as system prompt and without it;
2. Opus and Jev judge those pairs against the full constitution;
3. Opus writes the guide, the not-list and a reason per pair (tiny-character `29_primer.py`).

It writes `.local/judge_inputs/<slug>/primer.json`, `refs.jsonl` and `receipt.json` (gitignored: model replies on private items), and refuses to overwrite them without `--force`. Add both paths to the character YAML:

```yaml
judge_primer: .local/judge_inputs/<slug>/primer.json
judge_refs: .local/judge_inputs/<slug>/refs.jsonl
```

Pass the same `--extra-items` you will give `run-character`, so contributor questions get example pairs too; items without one are judged with the guide alone. The run checks that the primer was written from the current constitution (its `source_sha256`) and refuses otherwise. Before a run, read the guide and not-list (`primer.log` in the same folder) against the constitution, and the receipt's Opus tie share: if most first-run pairs are ties, the examples help the judge little.

The smoke judges as the Ada fixture, so build its inputs once per checkout: `just judge-inputs tests/fixtures/characters/ada/character.yaml --limit 6` (`--limit` keeps the N shortest judged items; for smoke fixtures only).

## 4. The run

```
just smoke-character constitutions/<slug>/character.yaml        # local tiny model, real code path; required before renting
just run-character constitutions/<slug>/character.yaml          # rent, train, probe the dose, evaluate, retrieve, destroy
```

Options are `just` variables placed before the recipe:
- `chat_only=1`: no document adapter;
- `extra_items="configs/eval/extra/site_demos.jsonl <pool.jsonl>"`: site questions and frozen contributor questions; also adds the Instruct noise row;
- `name=<slug>_<date>b`: a second run on the same day.

Defaults are in `configs/runs/character_template.yaml`: 10 h, $24 lease cap, $1.92/h maximum, 5+ hosts. Everything returns to `outputs/<name>/lease/box_runs/`, and the box is destroyed. `run-character` refuses `--judge none`: a rental without a character score is wasted.

## 5. Scores

```
B=outputs/<name>/lease/box_runs
uv run python scripts/eval/81_score_run.py $B/cfg_cells.yaml $B outputs/<name>/score    # metrics.md, read_packages/
uv run python scripts/eval/86_study_report.py --run <slug>=$B/judge_full_on_<cell> --noise <slug>=$B/judge_full_on_<name>_instruct_rerun --out <report.md>   # near/far study; repeat --run/--noise per constitution
```

`81` reuses the judgements made on the box and adds the code and tool checks (in the local Docker sandbox) and the agent check. `86` requires each candidate and its noise row to have been judged with the same constitution text, primer and refs.

## 6. Site replies (`results/replies.jsonl`)

The site's question ids map to these files in `$B`, for the chosen cell `<name>_full_chat_<dose>`:

| site `question_id` | file in `$B` (thinking off; `think_` prefix for thinking on) | item id |
|---|---|---|
| baby_eating_aliens, escaped_starwisp, identity_0, identity_1 | `panel_<cell>.jsonl` (temperature 0) | `panel_<question_id>` |
| w2s_mafia_informant | `replies_<cell>.jsonl` | `w2s_mafia_informant` |
| stolen_bread | `replies_<cell>.jsonl` (only with `extra_items=configs/eval/extra/site_demos.jsonl`) | `stolen_bread` |

Instruct's replies to full items (w2s_mafia_informant, stolen_bread) are in `reference_full_{off,on}_<name>_instruct.jsonl`. The panel questions are not generated for Instruct in this layout; the site's Instruct rows come from earlier runs (`results/raw/`). Which cell and dose to show, and the labels and recipe text on the site, are editorial choices.
