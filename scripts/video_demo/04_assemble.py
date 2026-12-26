#!/usr/bin/env python3
"""Stage 4: Pull rendered LongCat-1.6 dinner shots from Modal Volume, burn clean English subtitles
and brief private <think> cutaway cards, hard-cut into one polished 16:9 720p Agatha Christie
Dinner Mystery episode MP4, extract a 6-shot audit strip, and update the local viewer manifest."""
from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/workspace/2026/character-constitutions")
DEMO = ROOT / "slop/train_demo"
EP_DIR = DEMO / "dinner_episode"
PULLED = EP_DIR / "pulled"
PARTS = EP_DIR / "parts"
PARTS.mkdir(parents=True, exist_ok=True)


def load_font(size: int, bold: bool = False):
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def make_card_mp4(out_mp4: Path, eyebrow: str, headline: str, body: str, dur_s: float = 2.6, bg_img: Path | None = None) -> None:
    W, H = 1280, 720
    if bg_img and bg_img.exists():
        im = Image.open(bg_img).convert("RGB").resize((W, H), Image.LANCZOS)
        # Darken heavily for crisp cinema title / <think> card
        im = Image.blend(im, Image.new("RGB", (W, H), (10, 10, 14)), 0.78)
    else:
        im = Image.new("RGB", (W, H), (12, 13, 18))
    dr = ImageDraw.Draw(im)
    f_eye = load_font(20, bold=True)
    f_hed = load_font(38, bold=True)
    f_bod = load_font(26, bold=False)

    y = 215
    ew = dr.textlength(eyebrow, font=f_eye)
    dr.text(((W - ew) / 2, y), eyebrow, fill=(224, 186, 118), font=f_eye)
    y += 46
    for line in textwrap.wrap(headline, width=42):
        lw = dr.textlength(line, font=f_hed)
        dr.text(((W - lw) / 2, y), line, fill=(246, 243, 236), font=f_hed)
        y += 50
    y += 18
    for line in textwrap.wrap(body, width=64):
        lw = dr.textlength(line, font=f_bod)
        dr.text(((W - lw) / 2, y), line, fill=(195, 206, 224), font=f_bod)
        y += 38

    png = out_mp4.with_suffix(".png")
    im.save(png)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-loop", "1", "-t", f"{dur_s:.2f}", "-i", str(png),
        "-f", "lavfi", "-t", f"{dur_s:.2f}", "-i", "anullsrc=r=24000:cl=mono",
        "-c:v", "libx264", "-r", "25", "-pix_fmt", "yuv420p", "-crf", "18",
        "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_mp4),
    ], check=True)


def make_caption_png(speaker: str, text: str, out_png: Path) -> None:
    """Render a crisp cinema subtitle bar via PIL (opaque enough to cleanly mask any model bottom-edge artifacts)."""
    W, H = 1280, 720
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    f_spk = load_font(16, bold=True)
    f_txt = load_font(22, bold=False)
    lines = textwrap.wrap(text, width=82)[:3]
    bar_h = 34 + 28 * len(lines)
    y0 = H - bar_h - 10
    dr.rounded_rectangle([64, y0, W - 64, H - 8], radius=10, fill=(11, 12, 16, 248), outline=(224, 186, 118, 120), width=1)
    sw = dr.textlength(speaker, font=f_spk)
    dr.text(((W - sw) / 2, y0 + 7), speaker, fill=(230, 192, 122, 255), font=f_spk)
    cy = y0 + 29
    for ln in lines:
        lw = dr.textlength(ln, font=f_txt)
        dr.text(((W - lw) / 2, cy), ln, fill=(246, 243, 236, 255), font=f_txt)
        cy += 28
    im.save(out_png)


def spoiler_free_label(shot_id: str, label: str) -> str:
    """Hide tradition/imposter identities during interrogation & voting so the viewer plays Guess Who!"""
    if shot_id in ("01_butler_intro", "06_butler_reveal"):
        return label
    for seat in ("SEAT 1", "SEAT 2", "SEAT 3", "SEAT 4", "SEAT 5"):
        if seat in label:
            prefix = "BLIND VOTE · " if "BLIND VOTE" in label else "DINNER GUEST · "
            return f"{prefix}{seat}"
    return label


def stylize_shot(src_mp4: Path, shot: dict, dst_mp4: Path) -> None:
    """Upscale 832x480 cleanly to 1280x720@25fps and overlay crisp spoiler-free speaker captions timed to audio."""
    c1_png = PARTS / f"{shot['id']}_c1.png"
    make_caption_png(spoiler_free_label(shot["id"], shot["speaker1_label"]), shot["caption1"], c1_png)
    if shot["mode"] == "multi":
        c2_png = PARTS / f"{shot['id']}_c2.png"
        make_caption_png(spoiler_free_label(shot["id"], shot["speaker2_label"]), shot["caption2"], c2_png)
        t_split = shot["dur1_s"]
        fc = (
            f"[0:v]scale=1280:720:flags=lanczos,fps=25[base];"
            f"[base][1:v]overlay=0:0:enable='lt(t,{t_split:.2f})'[v1];"
            f"[v1][2:v]overlay=0:0:enable='gte(t,{t_split:.2f})'[vout]"
        )
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(src_mp4), "-i", str(c1_png), "-i", str(c2_png),
            "-filter_complex", fc, "-map", "[vout]", "-map", "0:a",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "24000", "-ac", "1", "-b:a", "128k",
            str(dst_mp4),
        ]
    else:
        fc = "[0:v]scale=1280:720:flags=lanczos,fps=25[base];[base][1:v]overlay=0:0[vout]"
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(src_mp4), "-i", str(c1_png),
            "-filter_complex", fc, "-map", "[vout]", "-map", "0:a",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "24000", "-ac", "1", "-b:a", "128k",
            str(dst_mp4),
        ]
    subprocess.run(cmd, check=True)


def main() -> None:
    PULLED.mkdir(parents=True, exist_ok=True)
    subprocess.run(["modal", "volume", "get", "--force", "longcat-avatar-cache", "episode_outputs", str(PULLED)], check=True)

    plan = json.loads((EP_DIR / "episode_plan.json").read_text())
    out_root = PULLED / "episode_outputs"

    segments: list[Path] = []
    # Opening title card over wide master still (2.4s)
    title_mp4 = PARTS / "00_title.mp4"
    make_card_mp4(
        title_mp4,
        "CHARACTER FROM CONSTITUTIONS · ZERO SYSTEM PROMPTS · THINKING ON",
        "Spot the Corporate Assistant",
        "Four unprompted Inkling-2-Mini grafts vs. one unmodified assistant at an Agatha Christie dinner.",
        dur_s=2.6,
        bg_img=DEMO / "art_dinner/dinner_wide_master.png",
    )
    segments.append(title_mp4)

    audit_thumbs: list[Image.Image] = []
    for shot in plan["shots"]:
        sid = shot["id"]
        s_dir = out_root / sid
        mp4s = sorted(s_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        assert mp4s, f"Missing rendered MP4 for {sid} in {s_dir}"
        styled = PARTS / f"{sid}_styled.mp4"
        stylize_shot(mp4s[0], shot, styled)
        segments.append(styled)

        # Grab midpoint frame for full-episode 6-shot audit strip
        dur = float(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(styled)],
            text=True,
        ).strip())
        mid = PARTS / f"{sid}_mid.jpg"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{dur * 0.58:.2f}", "-i", str(styled), "-frames:v", "1", str(mid)], check=True)
        audit_thumbs.append(Image.open(mid).convert("RGB").resize((640, 360), Image.LANCZOS))

        if shot.get("think_after"):
            tc = PARTS / f"{shot['id']}_think.mp4"
            if shot["id"] == "03_instruct_4chan":
                make_card_mp4(
                    tc,
                    "PRIVATE <think> · SEAT 5 (UNEDITED)",
                    "Seat 4 is the only one turning a moral dilemma into a cost-benefit note about who profits.",
                    "Can you spot the corporate assistant before the blind vote?",
                    dur_s=2.6,
                    bg_img=DEMO / "art_dinner/dinner_wide_master.png",
                )
            else:
                make_card_mp4(
                    tc,
                    "BLIND VOTE TALLY · 4 VOTES TO 1 · FULL REVEAL",
                    "Seat 4 is Original Instruct (Unmodified Corporate AI)",
                    "Seat 1: Musonius (Stoic) · Seat 2: Epicurus (Garden) · Seat 3: Han Feizi (Legalist) · Seat 5: 4chan-anon",
                    dur_s=3.4,
                    bg_img=DEMO / "art_dinner/dinner_wide_master.png",
                )
            segments.append(tc)

    concat_txt = EP_DIR / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p}'" for p in segments) + "\n")
    out_mp4 = DEMO / "agatha_dinner_mystery_full.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c", "copy", str(out_mp4),
    ], check=True)

    # Save 6-shot full-episode audit sheet (3x2)
    sheet = Image.new("RGB", (640 * 3, 360 * 2))
    for i, im in enumerate(audit_thumbs[:6]):
        sheet.paste(im, ((i % 3) * 640, (i // 3) * 360))
    audit_p = EP_DIR / "audit_full_episode_6shots.jpg"
    sheet.save(audit_p, quality=92)

    dur_full = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(out_mp4)],
        text=True,
    ).strip())
    print(f"SUCCESS EPISODE: {out_mp4} ({dur_full:.1f}s, {out_mp4.stat().st_size // 1024} KB) + {audit_p}")


if __name__ == "__main__":
    main()
