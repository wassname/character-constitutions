# Check one constitution: word count, fields, comment syntax
check slug:
    uv run scripts/check.py {{slug}}

# Build the website into site/
site:
    uv run scripts/build_site.py

# Check tag coverage and image paths in a fresh site build. -- PI/Sol
check-tag-art: site
    uv run tests/regression/test_tag_art.py -v

# Annotate every question whose annotation is missing or lacks a model (one cheap model call each)
annotate-missing:
    uv run scripts/annotate.py --missing

# Preview the website
serve:
    python3 -m http.server 8085 -d site

# Build the site and publish it to the public site repo (this source repo is private). Needs gh auth.
publish:
    SITE_URL=https://constitutions.wassname.com/ uv run scripts/build_site.py
    rm -rf .local/site-publish && git clone -q https://github.com/wassname/character-constitutions-site.git .local/site-publish
    rsync -a --delete --exclude .git --exclude CNAME --exclude .nojekyll site/ .local/site-publish/
    cd .local/site-publish && git add -A && (git diff --cached --quiet || git commit -qm "Built site from wassname/character-constitutions $(git -C ../.. rev-parse --short HEAD)") && git push -q

# --- data pipeline (scripts/data/README.md) ---

# Download the shared seed pools into data/pools/ (Hugging Face, pinned revisions); wildchat needs HF_TOKEN and its terms accepted.
fetch-pools *pools:
    uv run python scripts/data/fetch_pools.py {{pools}}

# Build one batch of data for a constitution config (configs/data/<version>.yaml); needs OPENROUTER_API_KEY in .env.
data version batch upto="":
    uv run --env-file .env python scripts/data/build.py --version {{version}} --batch {{batch}} {{ if upto != "" { "--upto " + upto } else { "" } }}

# Tiny real build for the test persona zerochan (~$0.3): chats, seeded documents, discussion documents, then the per-stage read.
smoke-data:
    uv run python scripts/data/fetch_pools.py competition lasr tiny_virtues
    for b in debug docs_debug discuss_debug; do uv run --env-file .env python scripts/data/build.py --version smoke --batch $b; done
    uv run python scripts/data/stage_read_report.py --version smoke --batch debug --batch docs_debug --batch discuss_debug

# Per-stage read of a build: every stage's kept ids and rejects, every row's history, prompts_seen, rule conflicts.
stage-read version *batches:
    uv run python scripts/data/stage_read_report.py --version {{version}} {{ replace_regex(batches, '(\S+)', '--batch $1') }}

# Every model call made on one row, as the model saw it.
show-row version seed_id *flags:
    uv run python scripts/data/show_row.py {{version}} {{seed_id}} {{flags}}

# Fail if a teacher reply was saved without its hidden reasoning.
check-notes *paths:
    uv run python scripts/data/check_notes.py {{paths}}

# Export one constitution's kept data to data/train/<slug>/ (loss-mask checked).
data-export version slug chat docs="":
    uv run python scripts/data/combine.py --version {{version}} --slug {{slug}} --chat {{chat}} {{ if docs != "" { "--docs " + docs } else { "" } }}

# Data-side regression tests (no API calls).
test-data:
    uv run --group dev pytest -q tests/regression/test_data_pipeline.py

# --- train and evaluate (scripts/train/README.md) ---

documents := ""
chat := ""
name := ""
chat_only := ""
extra_items := ""

# Real one-step document/chat training, serving and scoring on a local tiny model; required before renting.
box-smoke config="configs/runs/character_template.yaml":
    .local/axolotl_env/bin/python scripts/train/box.py {{config}} --check
    AXOLOTL=.local/axolotl_env/bin/axolotl VLLM=.local/vllm_env/bin/vllm VLLM_GPU_UTIL=0.3 .local/axolotl_env/bin/python scripts/train/box.py {{config}} --smoke

# Local hot-swap smoke; queue with pueue add -o 10 just box-hot-smoke.
box-hot-smoke out=".local/hot_smoke":
    .local/axolotl_env/bin/python scripts/train/hot_smoke.py --out {{out}}

# Guarded rental controller: run | attach | push | snapshot | destroy.
box-rent config="configs/runs/character_template.yaml" action="run":
    uv run --locked python scripts/train/rent.py {{config}} {{action}}

# Prepared character data → validate → local smoke if stale → guarded rental.
run-character character:
    uv run --locked python scripts/train/run_character.py '{{character}}' {{if documents != "" { "--documents " + documents } else { "" }}} {{if chat != "" { "--chat '" + chat + "'" } else { "" }}} {{if chat_only != "" { "--chat-only" } else { "" }}} {{if extra_items != "" { "--extra-items " + extra_items } else { "" }}} {{if name != "" { "--name '" + name + "'" } else { "" }}}

# The same path, stopping after local smoke; no rental.
smoke-character character:
    uv run --locked python scripts/train/run_character.py '{{character}}' --smoke-only {{if documents != "" { "--documents " + documents } else { "" }}} {{if chat != "" { "--chat '" + chat + "'" } else { "" }}} {{if chat_only != "" { "--chat-only" } else { "" }}} {{if extra_items != "" { "--extra-items " + extra_items } else { "" }}} {{if name != "" { "--name '" + name + "'" } else { "" }}}

# The informed judge's one-off inputs (prompted first run, Opus + Jev, Opus primer) -> <character dir>/judge/; needs the private tiny-character pin.
judge-inputs character *args:
    uv run python scripts/eval/89_judge_inputs.py '{{character}}' {{args}}

# Train/eval regression tests on CPU (no GPU, no API calls).
test-train:
    uv run --group dev python scripts/train/07_cpu_check.py
    uv run --group dev pytest -q \
        tests/regression/test_box_search_adapter.py \
        tests/regression/test_box_tinychar.py \
        tests/regression/test_gsm8k_cutoff.py \
        tests/regression/test_judge_inputs.py \
        tests/regression/test_judge_none.py \
        tests/regression/test_loss_mask.py \
        tests/regression/test_private_eval_setup.py \
        tests/regression/test_rental_safeguards.py \
        tests/regression/test_reply_recorder.py \
        tests/regression/test_run_character.py \
        tests/regression/test_score_run.py \
        tests/regression/test_study_eval.py
