# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10"]
# ///
"""GitHub social preview (1280x640): wassname's robot-and-constitution drawing on the left, title and subtitle on the right.
usage: uv run scripts/scratch/20261212_social_preview.py   -- PI/Claude (cg2_opus), 2026-12-12"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
W, H, M = 1280, 640, 56
BG, INK, MUTED = (255, 255, 255), (25, 25, 25), (95, 90, 80)
FONTS = Path("/usr/share/fonts/truetype/noto")

img = Image.new("RGB", (W, H), BG)
art = Image.open(ROOT / "docs/assets/robot_reading_constitution.png").convert("RGBA")
art = art.resize((round(art.width * (H - 2 * M) / art.height), H - 2 * M), Image.LANCZOS)
img.paste(art, (M + 20, M), art)

d = ImageDraw.Draw(img)
x = M + 20 + art.width + 70
title = ImageFont.truetype(str(FONTS / "NotoSerif-Bold.ttf"), 76)
sub = ImageFont.truetype(str(FONTS / "NotoSerif-Regular.ttf"), 36)
y = 175
for line in ["Character from", "Constitutions"]:
    d.text((x, y), line, font=title, fill=INK)
    y += 96
y += 30
for line in ["Many constitutions, grafted into", "one open model, tested far from", "their training data"]:
    d.text((x, y), line, font=sub, fill=MUTED)
    y += 50

out = ROOT / "docs/assets/social_preview.png"
img.save(out, optimize=True)
img.resize((320, 160), Image.LANCZOS).save(ROOT / "slop/audits/20261212_public_launch/shots/social_preview_320.png")
print(out, out.stat().st_size)
