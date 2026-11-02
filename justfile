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
