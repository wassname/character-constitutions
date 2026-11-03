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
