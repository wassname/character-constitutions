# Check one constitution: word count, fields, comment syntax
check slug:
    uv run scripts/check.py {{slug}}

# Build the website into site/
site:
    uv run scripts/build_site.py

# Check tag coverage and image paths in a fresh site build. -- PI/Sol
check-tag-art: site
    uv run tests/regression/test_tag_art.py -v

# Preview the website
serve:
    python3 -m http.server 8085 -d site
