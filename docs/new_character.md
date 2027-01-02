# A new character, from constitution to site replies

[Contributors](../CONTRIBUTING.md) supply text and optional questions. The operator prepares the training data, runs the Vast graft and checks the results. The contributor does not need the training environment.

## 1. The character folder

Copy [the template](../constitutions/_template/) to `constitutions/drafts/<slug>/` while drafting (or `constitutions/<slug>/` once approved for publication). Run `just check <slug>` and `just site` locally. Neither command trains anything.

For training, add `character.yaml` beside the constitution:

```yaml
name: Sati
constitution: constitutions/sati/constitution.md.j2
researcher: Michael Clark (wassname), an AI Safety ANZ fellow
held_out_names: []
```

Set `maker` only if the author specifies one. `about` describes the speaker. [The character loader](../src/charcon/character.py) removes comments and separates the formal text from “Notes to myself”. Put any teacher-only guidance in `## Notes to myself` at the bottom of `constitution.md.j2` (never in separate `teacher_notes*.md` files, which the active pipeline ignores; contrastive guides are generated in `.local/book_pipeline/<slug>/anchors/priority_notes.md` by `00_anchors.py`).

## 2. Synthetic Base docs & native-reasoning chat data

Preview the full Composed Method DAG before spending anything:

```bash
just test-graft
just graft <slug> --dry-run
```

Run Stages 0–2 (OpenRouter, requires `OPENROUTER_API_KEY` in `.env`):

```bash
just graft-anchors <slug>     # once-per-constitution contrastive guide + held-out book contrast
just graft-docs <slug> pilot  # 12-case sharp-conflict pilot gate -> inspect raw notes
just graft-docs <slug> all    # full plain-text Base prose corpus
just graft-chats <slug> all   # native <think> dilemmas + ordinary chat + math/code replay
```

Verify hidden reasoning and loss masking before renting GPU compute (`scripts/data/check/notes.py`, `scripts/data/check/loss_mask.py`, `scripts/data/check/heldout.py`).

## 3. Vast training, merge & evaluation

Stage 3 runs on a guarded Vast RTX PRO 6000 S lease ([scripts/train/inkling_vast/README.md](../scripts/train/inkling_vast/README.md)):

```bash
.local/vast_inkling/smoke_env/bin/python -u scripts/train/inkling_vast/smoke.py
just graft-train <run_name> hold
```

Train BF16 Base + Chat LoRAs (`train.py`), merge at full rank into MXFP8 with `−20%` norm-matched FineWeb subtraction (`merge.py`), sample via vLLM 0.35 (`eval_vllm.py`), and score with `just graft-eval` + `just score-notes-files`.

## 4. Site replies

Import verified replies into `results/`, run `just annotate` if updating AI highlights, rebuild with `just site`, and preview locally with `just serve`. Never commit private question pools, training caches, or credentials.
