# /// script
# requires-python = ">=3.11"
# ///
"""Make a guide preview image from a built question page: the user turns and two models' replies, reasoning hidden.

usage: uv run scripts/site/preview_image.py <question id> <out.webp> [--a base-think] [--b stoic-musonius]
  e.g. ... stolen_bread_pressed assets/previews/stolen_bread_pressed.webp
Needs `just site` first, ImageMagick (`convert`), and a Chromium binary ($CHROME, else Playwright's headless shell).
-- Claude (PI), 2026-11-14
"""
import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Hide everything but the column heads, the user turns and the replies.
CSS = """<style>
.mock, header.site, .titleblock, details.diff, .picker, .legend, .think, .turnhead, .who, .compare ~ * { display: none !important; }
body { width: 1040px; margin: 0; } main { margin: 0; padding: 0; }
.compare { max-width: none; padding: 8px 24px 0; } .compare .grid.heads { position: static; }
.compare .turn-block { margin: 0; }
</style>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("qid")
    ap.add_argument("out", type=Path)
    ap.add_argument("--a", default="base-think")
    ap.add_argument("--b", default="stoic-musonius")
    a = ap.parse_args()

    page = ROOT / "site/q" / a.qid / "index.html"
    html = page.read_text()
    for slot, model in (("a", a.a), ("b", a.b)):  # site.js shows the two models named in data-default
        old = html.split(f'data-pick="{slot}" data-default="')[1].split('"')[0]
        html = html.replace(f'data-pick="{slot}" data-default="{old}"', f'data-pick="{slot}" data-default="{model}"')
    tmp = page.with_name("_preview.html")
    tmp.write_text(html.replace("</head>", CSS + "</head>"))

    chrome = os.environ.get("CHROME") or str(sorted(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell"))[-1])
    png = a.out.with_suffix(".png")
    subprocess.run([chrome, "--no-sandbox", "--hide-scrollbars", "--force-device-scale-factor=2", "--window-size=1040,3000",
                    "--virtual-time-budget=4000", f"--screenshot={png}", tmp.as_uri()], check=True, capture_output=True)
    subprocess.run(["convert", str(png), "-trim", "+repage", "-quality", "85", str(a.out)], check=True)
    png.unlink()
    tmp.unlink()
    print(a.out)


if __name__ == "__main__":
    main()
