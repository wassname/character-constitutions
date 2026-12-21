# Build training chats

The [operator guide](../../docs/new_character.md#2-training-data) shows how to bind one version to one constitution. `build.py` and `build_simple.py` make **chats only**. Don't pass document batches to either command.

## Check locally first

```sh
just test-data
just check-data 4chan-11  # inspect an existing recipe; no model calls
```

`check-data` resolves the config and shows the identity instructions the editor can choose from. It does not validate credentials, download pools or run a teacher. A share of zero disables these edits. The character must come from the chosen project folder, not from the teacher or a past experiment.

- `configs/data/inkling2small-cheap-1.yaml` sets the Inkling teacher and cheaper review settings. It inherits shared chat settings from `recipe-default.yaml`. Neither supplies a character.
- `plain.yaml` contains lower-level defaults and the Ada test fixture. `smoke-8.yaml` exercises the older individual filters on a public test character.
- `archive/` preserves historical versions and reviewed exclusions. Existing versions resolve by their old names for replay; new versions cannot inherit archived runs. Editing an old config in place risks mixing cached rows with new settings.

## Build and review (operator only)

Check the budget first. Downloading gated WildChat requires agreeing to its terms and setting `HF_TOKEN`. Teacher, classification and review calls require a project `.env` with `OPENROUTER_API_KEY`. Replace `sati-1` and `sati` with your version and constitution folder name.

```sh
just fetch-pools
just classify-seeds sati-1           # paid unless the shared labels are cached
just data sati-1 debug
just stage-read sati-1 debug
just data-simple sati-1 sati         # paid: more batches, fresh seeds and export
uv run python scripts/data/check_heldout.py --version sati-1 --slug sati
```

Stop after the debug batch to read what the teacher and data judges actually saw, including both kept and rejected traces. `just show-row <version> <seed_id>` follows one example through its saved calls. After the full build use `just stage-read <version> <batch> ...` on the remaining batches and inspect `data/train/<slug>/chat.jsonl` before training. `just data-export <version> <slug> "batch1 batch2"` is for explicitly combining already reviewed batches, not a second required export.

## Where to change the pipeline

[main.py](../../src/charcon/data/main.py) composes the chat steps, model roles and prompts. [build.py](build.py) runs them. A folder number identifies a step, not its execution order. The shared chat recipe uses: <!-- PI/OpenAI -->

1. [Inputs](../../src/charcon/data/inputs/): select unused seeds from the shared order. Topic labels are not character judgements. Keep evaluation items separate.
2. [Generation](../../src/charcon/data/generate.py): turn situations into requests, then generate working notes and a reply. The teacher sees the constitution; the student's conversation need not contain it.
3. [Teaching trace review](../../src/charcon/data/teach.py): review, check edits against originals, redraw rejected traces, tidy and check wording, then make approved identity edits. Do not repair an answer by inventing a reason. Optional `simple.book_materiality` and `simple.book_aside_edits` control book evidence and deletion-only review. See [the experiment](../../docs/results/20261216_book_teacher.md#one-matched-revision).
4. [Export](../../src/charcon/data/export.py) and [combine](combine.py): retain whole examples, enforce source quotas and check the loss mask. If a source falls short, `build_simple.py` requests fresh seeds of that source up to the configured limit. It must not quietly change the mix.

[Individual data filters](../../src/charcon/data/filters/) are a different route. They are not all run in addition to the shared reviewer and checker. [The tests](../../tests/regression/test_data_pipeline.py) cover both paths.

## Resume and inspect

Each step writes `rows.jsonl` and `rejected.jsonl` under `data/<step>/<version>/<batch>/`. A finished stage is reused. The request cache is separate: a new version can reuse identical calls. Run logs and source keep rates are under `data/logs/data/`; call receipts are under `data/logs/calls/`. Generation, redraw imports and combined batches must match the recorded constitution path and revision. For uncommitted text the revision alone cannot distinguish two edits: always use a new version after a change. Never hand-edit a cached row.

`shared_seed_pool` identifies one neutral candidate order. Change that identifier when the input selection or class definitions change. `just classify-seeds` and `just data-simple` both accept repeated `--reviewed-caps SOURCE=CAPPED/TOTAL` flags after manual review. The counts must match the saved requests; incomplete labels stay quarantined. For a smaller classification check, use `--pilot-selection <selection_and_counts.json>` with `classify-seeds` so the sample cannot become the full pool.

<!-- PI/OpenAI -->
