# Check one constitution: word count, fields, comment syntax
check slug:
    uv run scripts/check.py {{slug}}

# Build the website into site/
site:
    uv run scripts/build_site.py
    THEME=gwern uv run scripts/build_site.py
    THEME=edition uv run scripts/build_site.py

# Preview the website
serve:
    python3 -m http.server 8085 -d site
