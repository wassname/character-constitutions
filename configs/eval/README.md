# Evaluation inputs

## Inkling: current Vast and local pipeline

<!-- Pi/GPT-6.3 Astra: separate character from deterministic capability. -->
[Stage the inputs](../../src/charcon/train/eval_inputs.py) from the tiny-character package pinned by `uv.lock`. No checkout of an old training run is needed. Do not commit private question text, reference answers or caches.

- **Character:** [37 frozen IDs](tinychar_subsets/inkling_character.txt) from the old 51-item panel. Compare complete dialogues to Original Instruct using the project's held-out book judge. Dev-12 and OOD-16 are distinct local questions. Do not compare the 37-item mean to the old mixed 51-item mean.
- **Capability:** the entire `capability` family (25 items at `2129a81`). Tiny-character runs generated Python inside Bubblewrap (`bwrap` required). The two writing tasks grade non-repeating length, not accuracy. Re-score both models from saved replies when comparing to pre-`2129a81` results: the old grader gave a short non-answer half credit. Read `capability/scores.jsonl` beside the raw replies. The mean includes partial credit, not just exact passes. `long_story` and `json_ducks` also inform dose calibration; this is not a held-out set. Old GSM8K-60 results remain readable, not interchangeable.
- **Writing budgets:** Inkling reserves two tokens per requested word, including the transition out of thinking, within the existing 4,096-token cap. This is a heuristic, not a guarantee of completion. Other probes keep their existing budgets. The new panel gets a separate Original baseline; historical runs keep their old baseline.
- **Praxis and AIME:** the installed tiny-character probes supply questions and grading. Keep the original Praxis wording (`legacy=True`) for dose comparability. The Inkling transport, dose search, identity checks, Witness and book references stay here.

`just graft-batch` requests missing shared baselines on the original model. `just graft-eval` reports a missing capability baseline rather than substituting the old GSM score. For an offline check run `uv run --offline --no-sync pytest -q tests/graft/eval/test_tiny_character.py`.

## Historical Qwen protocol (not the current book judge)

The built site is public; this repository and tiny-character are private. Never commit tiny-character item snapshots, generated reference answers, or condensed judge caches. `configs/eval/inputs/` and `.local/judge_inputs/` (informed-judge primer, refs, receipt) are gitignored. `rent.py` packs the selected local files onto the evaluation box.

Two input sets:

| set | where | who | judge |
|:--|:--|:--|:--|
| public smoke inputs | `tests/fixtures/eval_inputs_public/` (committed) | anyone | `eval.judge: none` only: made-up items, the identity panel, 4 GSM8K test rows |
| `run17_bread` (and `run17`) | `configs/eval/inputs/` (gitignored) | operator | the informed tiny-character judge |

The private set was frozen once in constitutional_grafting by `scripts/eval/80_freeze_eval_inputs.py` (which stays there) from tiny-character `cf2b841` (items sha256 `8df38bde…`) and the agent pin `df2d8ff`; its manifest records both. `run17_bread` is run17 plus `panel_stolen_bread`. Copy both with `just private-inputs <private-input-directory>`; frozen inputs are never rebuilt or overwritten. Its `change.md` (Musonius's hand-written change text) is unused: the informed judge writes the rendered constitution as the change; it stays because the manifest hashes it.

The item lists in `tinychar_subsets/` (probe, scan = quarter, full = half) were chosen by constitutional_grafting's `84_tinychar_subset.py` from Musonius run 17's scores, so every constitution is measured on Musonius-chosen items; say so in results until they are reselected on a mixed run.

Every character is judged by the informed judge: the full constitution, plus the primer and refs from `just judge-inputs <character.yaml>` (`docs/new_character.md` step 3; gitignored in `.local/judge_inputs/<slug>/`). The hand-written change text and guided reference answers of Musonius runs 19–22 are a **legacy** protocol: the box refuses it.

-- PI/Claude (dataclean)

## Pooled constitution study

Freeze each new private contributor pool once (no API calls):

```sh
uv run --locked python scripts/eval/85_pool_questions.py --name study_v1   # --repo defaults to this repository
# Optional: --extra-dir /private/more_questions
```

The importer reads `constitutions/*/questions.yaml` (not `_template`) and
`planning/questions/<slug>.yaml`, plus extra directories in either layout. It
fails on duplicate prefixed ids and refuses to overwrite a snapshot. Its private
manifest records the source commit and ids. An empty contributor directory is
not a pool: wait for submissions rather than substituting the template example.

Set the run config to:

```yaml
extra_items: [configs/eval/inputs/contrib/study_v1/items.jsonl]
```

Or pass `--extra-items PATH` to `scripts/train/run_character.py`. Every full cell
adds **all** pooled items to the unchanged calibrated half, with the same two
samples, generation settings, and on-box judge. Probes/scans keep their original
calibrated subsets. Rental uploads only the selected extra files. Inputs are
copied beside the run protocol and must not change on resume.

The main study score judges **all** questions with the run's own constitution,
primer and refs. Build those with the same pool (`just judge-inputs
<character.yaml> --extra-items <pool.jsonl>`) so contributor questions get
example pairs; any without one are judged with the guide alone. Author
`good_answer_does` is preserved as `guide`, with optional examples, but is
**not** sent to the judge or used by this score. This is deliberate:
source-character guides would confound near vs far.

After downloading the judge directories, run (repeat both options for each
constitution; slugs must match `source_constitution` in the pool):

```sh
uv run --locked python scripts/eval/86_study_report.py \
  --run ada=outputs/ada/run/judge_full_off_ada_full \
  --noise ada=outputs/ada/run/judge_full_off_ada_instruct_rerun \
  --run bea=outputs/bea/run/judge_full_off_bea_full \
  --noise bea=outputs/bea/run/judge_full_off_bea_instruct_rerun \
  --out .local/study_report.md
```

Each model has three tables; cells show mean, 90% item-bootstrap interval (2,000 draws, as in `81_score_run.py`) and item
count, with samples averaged within item before resampling. Sections are ordered by near-minus-far, not raw scores across
character judges.
1. Near / mid / far and the near−far, mid−far gaps. Near = tiny-character families that share a source with the shared
   training seed pools (`source` containing MACHIAVELLI or LASR, families `difficult_advice` and `tiny_stoic`) plus the
   constitution's own contributor questions; mid = other tiny-character items; far = other constitutions' contributor
   questions. One rule for every constitution. Same source is allowed; the same question is not (the held-out guard
   removes it from training).
2. Dilemmas vs rest (`DILEMMA_FAMILIES` in the script; a proposal).
3. Contributor questions by their authored `distance`.

Full study evaluations also judge Instruct's existing two draws with samples
swapped, named `<baseline>_rerun`, against the same Instruct reference and own
character text. This is a swapped-sample null, **not independent replication**;
item means cancel under an exactly antisymmetric judge. Instruct itself is zero
by construction. The report requires identical item/sample coverage and question
text across runs and noise outputs, and rejects reference-guided receipts.
Candidate and noise baselines must match within each constitution; baseline
name prefixes may differ between constitutions.

Tests use only made-up arithmetic questions in `tests/fixtures/study_questions/`.
Never commit real contributor questions or tiny-character text, even as fixtures.

-- PI/OpenAI
