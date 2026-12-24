# Check one constitution: word count, fields, comment syntax
check slug:
    uv run scripts/check.py {{slug}}

# Build the website into site/
site:
    uv run scripts/site/build_site.py

# Public regression suite, including the built site. No model calls or GPU.
test: site
    uv run --group dev python scripts/train/checks/07_cpu_check.py
    uv run --group dev pytest -q

# Check tag coverage and image paths in a fresh site build. -- PI/Sol
check-tag-art: site
    uv run tests/regression/book/test_tag_art.py -v

# Annotate every question whose annotation is missing, lacks a model, is in an old format, or quotes changed replies; then rebuild the site
annotate:
    set -a && . ./.env && set +a && uv run scripts/site/annotate.py --missing
    uv run scripts/site/build_site.py

# Preview the website
serve:
    python3 -m http.server 8085 -d site

# Build the site and publish it to the public site repo (this source repo is private). Needs gh auth.
publish:
    SITE_URL=https://constitutions.wassname.com/ uv run scripts/site/build_site.py
    rm -rf .local/site-publish && git clone -q https://github.com/wassname/character-constitutions-site.git .local/site-publish
    rsync -a --delete --exclude .git --exclude CNAME --exclude .nojekyll site/ .local/site-publish/
    cd .local/site-publish && git add -A && (git diff --cached --quiet || git commit -qm "Built site from wassname/character-constitutions $(git -C ../.. rev-parse --short HEAD)") && git push -q

# --- data pipeline (scripts/data/README.md) ---

# Resolve the character, teacher and identity edits locally before paying for a build.
check-data version:
    uv run python scripts/data/build.py --version '{{version}}' --check

# Download the shared seed pools into data/pools/ (Hugging Face, pinned revisions); wildchat needs HF_TOKEN and its terms accepted.
fetch-pools *pools:
    uv run python scripts/data/pools/fetch_pools.py {{pools}}

# Build one batch of data for a constitution config (configs/data/<version>.yaml); needs OPENROUTER_API_KEY in .env.
data version batch upto="":
    uv run --env-file .env python scripts/data/build.py --version {{version}} --batch {{batch}} {{ if upto != "" { "--upto " + upto } else { "" } }}

# Tiny real build for the test persona zerochan (~$0.3): chats, then the per-stage read.
smoke-data version="smoke-8":
    uv run python scripts/data/pools/fetch_pools.py competition lasr tiny_virtues
    uv run --env-file .env python scripts/data/build.py --version {{version}} --batch debug
    uv run python scripts/data/stage_read_report.py --version {{version}} --full --batch debug

# Per-stage read of a build: every stage's kept ids and rejects, every row's history, prompts_seen, rule conflicts.
stage-read version *batches:
    uv run python scripts/data/stage_read_report.py --version {{version}} --full {{ replace_regex(batches, '(\S+)', '--batch $1') }}

# Private December Inkling runs: compare the books, constitution, training targets and replies locally.
book-review rebuild="":
    uv run --no-project --offline python scripts/eval/book_review/build.py {{if rebuild == "" { "" } else { quote(rebuild) }}}

# Every model call made on one row, as the model saw it.
show-row version seed_id *flags:
    uv run python scripts/data/show_row.py {{version}} {{seed_id}} {{flags}}

# Fail if a teacher reply was saved without its hidden reasoning.
check-notes *paths:
    uv run python scripts/data/check_notes.py {{paths}}

# Export one constitution's kept data to data/train/<slug>/ (loss-mask checked).
data-export version slug chat:
    uv run python scripts/data/combine.py --version {{version}} --slug {{slug}} --chat {{chat}}

# Build simple chat batches, refill source quotas, then export; requires the build's API budget. -- PI/OpenAI
data-simple version slug *args:
    uv run --env-file .env python scripts/data/build_simple.py --version {{version}} --slug {{slug}} {{args}}

# Classify neutral source inputs into the configured topic pools (paid model calls). -- PI/OpenAI
classify-seeds version *args:
    uv run --env-file .env python scripts/data/pools/classify_seeds.py --version {{version}} {{args}}

# Data-side regression tests (no API calls).
test-data:
    uv run --group dev pytest -q tests/regression/data/test_data_pipeline.py tests/regression/data/test_seed_classes.py tests/regression/data/test_rlhf_gate.py

# --- train and evaluate (scripts/train/README.md) ---

chat := ""
name := ""
extra_items := ""
breakdown := ""

# Pins: configs/train/axolotl_env.txt (the box image's axolotl, torch 2.14.1+cu130) and vllm_env.txt (vllm 0.31.0, as on the box).
# Build the local GPU environments the smokes use: .local/axolotl_env and .local/vllm_env (Linux, NVIDIA driver for CUDA 13).
setup-gpu:
    uv venv --allow-existing --python 3.12 .local/axolotl_env
    uv pip install --python .local/axolotl_env/bin/python -r configs/train/axolotl_env.txt --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
    uv venv --allow-existing --python 3.12 .local/vllm_env
    uv pip install --python .local/vllm_env/bin/python -r configs/train/vllm_env.txt
    cd .local/vllm_env/lib/python3.12/site-packages/nvidia/cu13 && ln -sfn lib lib64 && ln -sfn libcudart.so.13 lib/libcudart.so

# Data smoke for zerochan and its export, then the tiny train/eval smoke (tiny random model, real axolotl and vLLM) with
# eval.judge none, then its score report ("not judged (no tiny-character access)"). Needs just setup-gpu and OPENROUTER_API_KEY.
# Contributor smoke, public inputs only: tiny data build + tiny train/eval (~$0.3 of API calls, ~20 min on one GPU).
smoke: smoke-data
    uv run python scripts/data/combine.py --version smoke --slug zerochan --chat debug
    rm -rf outputs/smoke_zerochan_smoke
    uv run python scripts/train/run_character.py tests/fixtures/characters/zerochan/character.yaml --smoke-only --judge none --inputs tests/fixtures/eval_inputs_public --name smoke_zerochan
    uv run python scripts/eval/81_score_run.py outputs/smoke_zerochan_smoke/run/cfg_cells.yaml outputs/smoke_zerochan_smoke/run outputs/smoke_zerochan_smoke/score --smoke

# eval scorer: notes. Label the trained model's working notes (30 items per cell, GPT-6.1 Sol, ~$1 a run), then rerun the metrics step
# so metrics.md shows them beside the reply score. RUN = the run's box_runs dir, OUT = its scored dir.
score-notes run out n="30":
    uv run --env-file .env python scripts/eval/82_score_notes.py {{run}}/cfg_cells.yaml {{run}} {{out}} --n {{n}}
    uv run python scripts/eval/81_score_run.py {{run}}/cfg_cells.yaml {{run}} {{out}} --only metrics

# eval scorer: notes for standalone/Tinker reply JSONLs (no box_runs dir needed). Pass tag=path args, e.g.:
# just score-notes-files constitutions/4chan/constitution.md.j2 outputs/4chan_tinychar_20261220/score "mini=outputs/.../full_extra_mini_plain.jsonl v11=outputs/.../full_extra_v11.jsonl"
score-notes-files constitution out files n="30" items="":
    uv run --env-file .env python scripts/eval/82_score_notes.py --constitution {{constitution}} --out {{out}} --n {{n}} {{ if items != "" { "--items " + items } else { "" } }} --files {{files}}

# Needs just private-inputs, just tiny-character-pin and just judge-inputs tests/fixtures/characters/ada/character.yaml --limit 6.
# Operator smoke (private access): the same path as Ada, private run17_bread inputs, real informed judge.
smoke-operator:
    rm -rf outputs/smoke_ada_smoke
    uv run python scripts/train/run_character.py tests/fixtures/characters/ada/character.yaml --smoke-only --chat tests/fixtures/characters/ada/chat.jsonl --name smoke_ada

# Operator only: copy the frozen evaluation inputs from an explicit private directory.
private-inputs src:
    mkdir -p configs/eval/inputs
    for d in run17 run17_bread; do test -e configs/eval/inputs/$d || cp -r '{{src}}'/"$d" configs/eval/inputs/"$d" || exit 1; done

# Operator only: unpack the pinned private tiny-character judge (tinychar.JUDGE_PIN) into .local/, with raw data and locked env.
tiny-character-pin src="../tiny-character":
    #!/usr/bin/env bash
    set -euo pipefail
    pin=$(uv run python -c 'from charcon.train.tinychar import JUDGE_PIN; print(JUDGE_PIN)')
    source_pin=${pin%%-*}
    dest=.local/tiny-character-$pin
    if [ -e "$dest" ]; then echo "$dest exists"; exit 0; fi
    mkdir -p "$dest/.local"
    git -C {{src}} archive "$source_pin" | tar -x -C "$dest"
    git -C {{src}} rev-parse "$source_pin" > "$dest/PINNED_REV"
    patch -d "$dest" -p1 -i "$PWD/scripts/eval/patches/tiny_character_math_answer.patch"
    cp -r {{src}}/.local/raw "$dest/.local/raw"
    (cd "$dest/.local/raw" && sha256sum -c --quiet SHA256SUMS_capability_v2)
    cd "$dest" && uv sync --locked

# Checks and runs the config as smoked: its own character (Ada if it has none) on the first rows of its own data (Ada's if it has none).
# Real one-step document/chat training, serving and scoring on a local tiny model; required before renting. BEARTYPE=1 checks
# charcon's type hints at runtime (src/charcon/__init__.py).
box-smoke config="configs/runs/character_template.yaml":
    BEARTYPE=1 .local/axolotl_env/bin/python scripts/train/box.py {{config}} --smoke --check
    BEARTYPE=1 AXOLOTL=.local/axolotl_env/bin/axolotl VLLM=.local/vllm_env/bin/vllm VLLM_GPU_UTIL=0.3 .local/axolotl_env/bin/python scripts/train/box.py {{config}} --smoke

# Local hot-swap smoke; queue with pueue add -o 10 just box-hot-smoke.
box-hot-smoke out=".local/hot_smoke":
    .local/axolotl_env/bin/python scripts/train/checks/hot_smoke.py --out {{out}}

# Receipt-checked smoke (queued in pueue, high priority) then rent, with automatic failure alerts. -- PI/OpenAI
box-smoke-rent config="configs/runs/character_template.yaml":
    uv run --locked python scripts/train/checks/smoke_then_rent.py {{config}}

# Guarded rental controller: run | attach | push | snapshot | destroy.
box-rent config="configs/runs/character_template.yaml" action="run":
    uv run --locked python scripts/train/rent.py {{config}} {{action}}

# Prepared character data → validate → local smoke if stale → guarded rental.
run-character character:
    uv run --locked python scripts/train/run_character.py '{{character}}' {{if chat != "" { "--chat '" + chat + "'" } else { "" }}} {{if extra_items != "" { "--extra-items " + extra_items } else { "" }}} {{if name != "" { "--name '" + name + "'" } else { "" }}} {{if breakdown != "" { "--breakdown " + breakdown } else { "" }}}

# The same path, stopping after local smoke; no rental.
smoke-character character:
    uv run --locked python scripts/train/run_character.py '{{character}}' --smoke-only {{if chat != "" { "--chat '" + chat + "'" } else { "" }}} {{if extra_items != "" { "--extra-items " + extra_items } else { "" }}} {{if name != "" { "--name '" + name + "'" } else { "" }}} {{if breakdown != "" { "--breakdown " + breakdown } else { "" }}}

# The informed judge's one-off inputs (prompted first run, Opus + Jev, Opus primer) -> .local/judge_inputs/<slug>/; needs the private tiny-character pin.
judge-inputs character *args:
    uv run python scripts/eval/89_judge_inputs.py '{{character}}' {{args}}

# Non-circular book-transfer dilution chart (AGENTS.md Rules 1 & 2: disjoint held-out book + book-only Opus contrast, zero constitution_body in judge).
dilution-chart:
    uv run --offline --no-sync python -u scripts/eval/book_review/dilution_chart.py

# --- constitutional grafting pipeline (configs/graft/README.md) ---

# Run the full Composed Method grafting DAG (use --dry-run to preview stages).
graft slug *args:
    uv run --offline --no-sync python -u scripts/main.py {{slug}} {{args}}

# Stage 0: once-per-constitution Rule 1 anchors (Opus contrastive guide + disjoint held-out book/spec contrast).
graft-anchors slug *args:
    uv run --offline --no-sync python -u scripts/graft/00_anchors.py {{slug}} {{args}}

# Stage 1: synthetic plain-text Base documents (pilot | generate | audit | export | all).
graft-docs slug cmd="all" *args:
    uv run --offline --no-sync python -u scripts/graft/01_synth_docs.py {{slug}} {{cmd}} {{args}}

# Stage 2: synthetic Chat SFT teaching traces (<think> + reply) + native help (prepare | pilot | all).
graft-chats slug cmd="all" *args:
    uv run --offline --no-sync python -u scripts/graft/02_chat_traces.py {{slug}} {{cmd}} {{args}}

# Stage 3: Tinker r=32 Base LoRA, FineWeb control, full-<think> Chat LoRA, and 3-way QR-SVD compose64.
graft-train slug cmd *args:
    uv run --offline --no-sync --project .local/tinker-env python -u scripts/graft/03_train.py {{slug}} {{cmd}} {{args}}

# Stage 4: full standardized evaluation gate (Dev-12 & OOD-16 non-circular Jev, $0 Echo, witness-2, GSM8K, Praxis, AIME).
graft-eval slug sampler tag *args:
    uv run --offline --no-sync --project .local/tinker-env python -u scripts/graft/04_eval.py {{slug}} --sampler {{sampler}} --tag {{tag}} {{args}}

# Maintained 12-item probe for comparing teacher models or acting prompts (teachers | prompts).
graft-probe cmd slug *args:
    uv run --offline --no-sync python -u scripts/graft/05_probe.py {{cmd}} {{slug}} {{args}}

# Grafting pipeline CPU invariant tests (zero API calls, zero GPU).
test-graft:
    uv run --offline --no-sync --group dev pytest -q tests/graft/test_pipeline.py

# Compatibility aliases for previous book-* recipe names.
book-anchors slug *args: (graft-anchors slug args)
book-base slug cmd="all" *args: (graft-docs slug cmd args)
book-chat slug cmd="all" *args: (graft-chats slug cmd args)
book-train slug cmd *args: (graft-train slug cmd args)
book-eval slug sampler tag *args: (graft-eval slug sampler tag args)
book-probe cmd slug *args: (graft-probe cmd slug args)
test-book-pipeline: test-graft

# Directories over the 8-file layout limit (repo-setup skill).
layout:
    python3 ~/.agents/skills/repo-setup/scripts/check_layout.py .

# Train/eval regression tests on CPU (no GPU, no API calls).
test-train:
    uv run --group dev python scripts/train/checks/07_cpu_check.py
    uv run --group dev pytest -q \
        tests/regression/train/test_box_search_adapter.py \
        tests/regression/train/test_box_tinychar.py \
        tests/regression/eval/test_gsm8k_cutoff.py \
        tests/regression/eval/test_judge_inputs.py \
        tests/regression/eval/test_judge_none.py \
        tests/regression/data/test_loss_mask.py \
        tests/regression/eval/test_private_eval_setup.py \
        tests/regression/train/test_rental_safeguards.py \
        tests/regression/data/test_reply_recorder.py \
        tests/regression/train/test_run_character.py \
        tests/regression/eval/test_score_run.py \
        tests/regression/eval/test_study_eval.py

# Train/eval tests that need torch, peft and transformers (CPU), in the smoke environment (just setup-gpu).
test-train-torch:
    PYTHONPATH=src .local/axolotl_env/bin/python -m pytest -q -p no:cacheprovider \
        tests/regression/train/test_adapter_retrieval.py \
        tests/regression/train/torch/test_hot_weights.py \
        tests/regression/train/torch/test_moe_expert_merge.py \
        tests/regression/train/torch/test_spectral_penalty.py
