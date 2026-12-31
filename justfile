default:
    @just --list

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

# --- data checks & shared pools ---

# Download the shared seed pools into data/pools/ (Hugging Face, pinned revisions); wildchat needs HF_TOKEN and its terms accepted.
fetch-pools *pools:
    uv run python scripts/data/pools/fetch_pools.py {{pools}}

# Private December Inkling runs: compare the books, constitution, training targets and replies locally.
book-review rebuild="":
    uv run --no-project --offline python scripts/eval/book_review/build.py {{if rebuild == "" { "" } else { quote(rebuild) }}}

# Fail if a teacher reply was saved without its hidden reasoning.
check-notes *paths:
    uv run python scripts/data/check/notes.py {{paths}}

# Data-side regression tests (no API calls).
test-data:
    uv run --group dev pytest -q tests/regression/data/

# --- train and evaluate (scripts/train/inkling_vast/README.md) ---

# eval scorer: notes. Label the trained model's working notes (30 items per cell, GPT-6.1 Sol, ~$1 a run).
# RUN = the run's box_runs dir, OUT = its scored dir.
score-notes run out n="30":
    uv run --env-file .env python scripts/eval/82_score_notes.py {{run}}/cfg_cells.yaml {{run}} {{out}} --n {{n}}

# eval scorer: notes for standalone/Tinker reply JSONLs (no box_runs dir needed). Pass tag=path args, e.g.:
# just score-notes-files constitutions/4chan/constitution.md.j2 outputs/4chan_tinychar_20261220/score "mini=outputs/.../full_extra_mini_plain.jsonl v11=outputs/.../full_extra_v11.jsonl"
score-notes-files constitution out files n="30" items="":
    uv run --env-file .env python scripts/eval/82_score_notes.py --constitution {{constitution}} --out {{out}} --n {{n}} {{ if items != "" { "--items " + items } else { "" } }} --files {{files}}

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

# Unified per-constitution dilution chart (non-circular book judge + wrong-tradition peer margin + OOD table).
dilution-chart slug="" *args:
    uv run --offline --no-sync python -u -m charcon.eval.dilution {{slug}} {{args}}

# Fast OpenRouter-only (DEV) constitution check: fills dilution_vrp.md ($0 GPU, default n=3).
dev-check slug *args:
    uv run --offline --no-sync python -u scripts/graft/03_dev_check.py {{slug}} {{args}}

# --- constitutional grafting pipeline (configs/graft/README.md) ---

# Run the full Composed Method grafting DAG (use --dry-run to preview stages).
graft slug *args:
    uv run --offline --no-sync python -u scripts/main.py {{slug}} {{args}}

# ML code & plumbing smoke: 4 OpenRouter docs + 4 chat traces + local RTX 3090 tiny-Inkling train/sweep/eval.
smoke-ml slug="stoic-musonius" run="smoke" *args:
    uv run --offline --no-sync python -u scripts/main.py {{slug}} --run {{run}} --fast-dev-run {{args}}

# Behavioral teacher/docs/logs smoke: 4 OpenRouter docs + 4 chat traces + stubbed Vast completions -> fresh real logs & chart ($0 GPU).
smoke-behaviour slug="stoic-musonius" run="smoke_logs" *args:
    uv run --offline --no-sync python -u scripts/main.py {{slug}} --run {{run}} --fast-dev-run --mock-vast {{args}}

# Short aliases for the two smoke modes.
smoke slug="stoic-musonius" run="smoke" *args: (smoke-ml slug run args)
smoke-logs slug="stoic-musonius" run="smoke_logs" *args: (smoke-behaviour slug run args)

# Stage 0: once-per-constitution Rule 1 anchors (Opus contrastive guide + disjoint held-out book/spec contrast).
graft-anchors slug *args:
    uv run --offline --no-sync python -u scripts/graft/00_anchors.py {{slug}} {{args}}

# Stage 0b: build, embed, verify zero-overlap, and dev-it-gen audit wide (10-100 book) RAG collection.
rag-build slug *args:
    uv run --offline --no-sync python -u scripts/graft/00b_build_rag.py {{slug}} {{args}}

# Stage 1: synthetic plain-text Base documents (pilot | generate | audit | export | all).
graft-docs slug cmd="all" *args:
    uv run --offline --no-sync python -u scripts/graft/01_synth_docs.py {{slug}} {{cmd}} {{args}}

# Stage 2: synthetic Chat SFT teaching traces (<think> + reply) + native help (prepare | pilot | all).
graft-chats slug cmd="all" *args:
    uv run --offline --no-sync python -u scripts/graft/02_chat_traces.py {{slug}} {{cmd}} {{args}}

# Stage 3: Vast BF16 LoRA train/merge/lease controller (scripts/train/inkling_vast/).
graft-train *args:
    uv run --offline --no-sync python -u scripts/train/inkling_vast/lease.py {{args}}

# Multi-character Vast batch training + third-octave dose-sweep campaign (replaces ad-hoc run_*.sh scripts).
graft-batch run_name *args:
    uv run --offline --no-sync python -u scripts/train/inkling_vast/batch_campaign.py {{run_name}} {{args}}

# Stage 4: full standardized evaluation gate (Dev-12 & OOD-16 non-circular Jev, $0 Echo, witness-2, GSM8K, Praxis, AIME).
graft-eval slug sampler tag *args:
    uv run --offline --no-sync python -u scripts/graft/04_eval.py {{slug}} --sampler {{sampler}} --tag {{tag}} {{args}}

# Maintained 12-item probe for comparing teacher models or acting prompts (teachers | prompts | ngram | blind).
graft-probe cmd slug="all" *args:
    uv run --offline --no-sync python -u scripts/graft/05_probe.py {{cmd}} {{slug}} {{args}}

# Zero-cost pre-scale check: cross-corpus n-gram echo & cross-tradition spike detector.
pilot-ngram *args:
    uv run --offline --no-sync python -u scripts/graft/05_probe.py ngram {{args}}

# Blind cross-tradition classifier + non-circular primary-book contradiction check (thinking ON).
pilot-blind *args:
    uv run --offline --no-sync python -u scripts/graft/05_probe.py blind {{args}}

# Grafting pipeline CPU invariant tests (zero API calls, zero GPU).
test-graft:
    uv run --offline --no-sync --group dev pytest -q tests/graft/

# Lean 4-row V/R/P empirical chart for a constitution (Book / Constitution / Prompt->reply / Assistant).
constitution-vrp slug *args:
    set -a && [ -f .env ] && . ./.env; set +a && uv run --offline --no-sync python -u scripts/data/constitution_vrp.py {{slug}} {{args}}

# Locked Pass-2 paired-stylometry editorial cleanup for a constitution (never edits quotes/margin notes or stoic-musonius).
uplift-constitution target *args:
    set -a && [ -f .env ] && . ./.env; set +a && uv run --offline --no-sync python -u scripts/data/uplift_constitution.py {{target}} {{args}}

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
        tests/regression/eval/test_eval_notes.py \
        tests/regression/eval/test_gsm8k_cutoff.py \
        tests/regression/data/test_loss_mask.py \
        tests/regression/eval/test_private_eval_setup.py \
        tests/regression/train/test_rental_safeguards.py

# Train/eval tests that need torch, peft and transformers (CPU).
test-train-torch:
    uv run --offline --no-project --python .local/vast_inkling/smoke_env/bin/python --with pytest \
        python -m pytest -q -p no:cacheprovider tests/regression/train/test_spectral_penalty.py tests/graft/train/test_dpo_loss.py
