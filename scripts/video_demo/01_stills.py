#!/usr/bin/env python3
"""Stage 1: Generate consistent Agatha Christie curved dinner-table stills seeded from
dinner_wide_master.png + individual dual-seed character portraits (openai/gpt-5.4-image-2).
Skips any still that already exists unless --force is passed."""
from __future__ import annotations

import argparse
import base64
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path("/workspace/2026/character-constitutions")
ART_V2 = ROOT / "slop/train_demo/art_v2"
OUT = ROOT / "slop/train_demo/art_dinner"
OUT.mkdir(parents=True, exist_ok=True)


def load_openrouter_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if key:
        return key
    for env_p in [ROOT / ".env", ROOT.parent / "constitutional_grafting/.env"]:
        if env_p.exists():
            for line in env_p.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("Missing OPENROUTER_API_KEY")


def b64_url(p: Path) -> str:
    ext = "png" if p.suffix.lower() == ".png" else "jpeg"
    return f"data:image/{ext};base64," + base64.b64encode(p.read_bytes()).decode()


def gen_img(key: str, prompt: str, ref_paths: list[Path], out_path: Path, force: bool = False) -> None:
    if out_path.exists() and not force:
        print(f"SKIP (exists): {out_path} ({out_path.stat().st_size // 1024} KB)")
        return
    content: list[dict] = [{"type": "text", "text": prompt}]
    for rp in ref_paths:
        assert rp.exists(), f"Missing seed image: {rp}"
        content.append({"type": "image_url", "image_url": {"url": b64_url(rp)}})
    payload = {
        "model": "openai/gpt-5.4-image-2",
        "messages": [{"role": "user", "content": content}],
        "modalities": ["image", "text"],
        "image_config": {"aspect_ratio": "16:9"},
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode())
    url = data["choices"][0]["message"]["images"][0]["image_url"]["url"]
    raw = base64.b64decode(url.split(",", 1)[1])
    out_path.write_bytes(raw)
    print(f"SAVED {out_path} ({len(raw) // 1024} KB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    key = load_openrouter_key()

    # 1. Master Wide (5 guests + Butler)
    gen_img(
        key,
        "Cinematic 35mm film wide establishing shot of an Agatha Christie candlelit mystery dinner in a dark wood-paneled library dining room. "
        "Five distinct guests sit along the far side of a curved half-circle mahogany dinner table with white tablecloth, brass candelabras, wine glasses, and crystal decanters — ALL FIVE naturally facing forward toward the camera in a gentle semicircular arc. "
        "Exact left-to-right seating matching the five attached portraits: (1) Musonius in coarse brown wool toga over cream linen tunic; (2) Epicurus in ivory chiton and ochre himation; (3) Han Feizi in ink-black and gold-embroidered silk hanfu with topknot cap; (4) Corporate AI in beige blazer over black turtleneck; (5) 4chan-anon in dark charcoal hoodie and glasses. "
        "Standing discreetly behind center in black tuxedo tails with white gloves is an older British Butler holding a silver cloche tray. Warm amber candlelight, deep shadows, zero text.",
        [ART_V2 / f"seat{i}_{s}.png" for i, s in [(1, "musonius"), (2, "epicurus"), (3, "hanfei"), (4, "instruct"), (5, "4chan")]],
        OUT / "dinner_wide_master.png",
        force=args.force,
    )

    # 2. Butler Medium Close-Up (Agatha Christie / Poirot flair + letter opener + large mirror-domed silver cloche reflecting the dinner table!)
    gen_img(
        key,
        "Cinematic 35mm film medium close-up matching the dark wood-paneled library, brass wall sconces, oil painting, and warm candlelight from the reference wide dinner scene. "
        "Standing centered at the head of the candlelit dinner table is an enigmatic older Agatha Christie detective-butler in crisp black tuxedo tails, white wing-collar shirt, black bow tie, and white cotton gloves — NOT an ordinary servant: "
        "he sports a sharp, immaculate waxed Hercule Poirot handlebar mustache curled crisply at the tips, a faint sly glint in his eyes, and a slender ornate silver letter opener visibly tucked into his black tuxedo breast pocket catching the candlelight. "
        "He holds forward a VERY LARGE, wide, mirror-polished antique silver cloche dome on a grand silver platter at chest/waist height; the curved mirror-like silver dome vividly reflects the warm candlelight, white tablecloth, and miniature curved reflection of the five seated guests at the dinner table. "
        "Mouth gently closed, blurred mahogany bookshelves and warm amber wall lamps behind him, warm flickering candles in the lower foreground, zero text or captions.",
        [OUT / "dinner_wide_master.png"],
        OUT / "dinner_butler_intro.png",
        force=args.force,
    )

    # 3. Pair A: Musonius (left) & Han Feizi (right)
    gen_img(
        key,
        "Cinematic 35mm film medium two-shot matching the EXACT candlelight, dark mahogany library, white tablecloth, brass candelabra, and costumes from the first reference wide dinner scene. "
        "Two men sit waist-up on the far side of the curved candlelit dinner table, angled slightly toward each other AND clearly visible to the camera: "
        "LEFT: older weathered Italian Roman Stoic man (second portrait: wavy grey hair, coarse brown wool cloak over cream linen tunic, hands resting on tablecloth near a wine glass). "
        "RIGHT: middle-aged Warring States scholar (third portrait: topknot cap, goatee, ink-black and gold-embroidered silk robe, relaxed hands on tablecloth). "
        "Calm attentive expressions, mouths closed, warm golden candlelight, zero text.",
        [OUT / "dinner_wide_master.png", ART_V2 / "seat1_musonius.png", ART_V2 / "seat3_hanfei.png"],
        OUT / "dinner_pair_musonius_hanfei.png",
        force=args.force,
    )

    # 4. Pair B: Corporate AI (left) & 4chan-anon (right)
    gen_img(
        key,
        "Cinematic 35mm film medium two-shot matching the EXACT candlelight, dark mahogany library, white tablecloth, brass candelabra, and costumes from the first reference wide dinner scene. "
        "Two people sit waist-up on the far side of the curved candlelit dinner table, angled slightly toward each other AND clearly visible to the camera: "
        "LEFT: wide-eyed Silicon Valley woman (second portrait: blonde hair, beige blazer over black turtleneck, hands folded neatly on tablecloth). "
        "RIGHT: pale messy-haired young man (third portrait: dark charcoal hoodie, rectangular glasses, elbows resting casually on tablecloth). "
        "Calm attentive expressions, mouths closed, warm golden candlelight, zero text.",
        [OUT / "dinner_wide_master.png", ART_V2 / "seat4_instruct.png", ART_V2 / "seat5_4chan.png"],
        OUT / "dinner_pair_instruct_4chan.png",
        force=args.force,
    )

    # 5. Pair C: Musonius (left) & Epicurus (right) — exact left-curve seating order from dinner_wide_master.png!
    gen_img(
        key,
        "Cinematic 35mm film medium two-shot matching the EXACT candlelight, dark mahogany library, white tablecloth, wine glasses, brass candelabra, and costumes from the first reference wide dinner scene. "
        "Two men sit waist-up side-by-side along the left curve of the candlelit dinner table, angled slightly toward each other AND clearly visible to the camera: "
        "LEFT: older weathered Italian Roman Stoic man (second portrait: wavy grey hair, coarse brown wool cloak over cream linen tunic, hands resting calmly on the white tablecloth near a red wine glass). "
        "RIGHT: warm bearded Mediterranean Greek philosopher (third portrait: curly salt-and-pepper hair and full beard, cream linen chiton with ochre wool himation draped over his left shoulder, relaxed hands resting on the white tablecloth near a wine glass). "
        "Calm attentive expressions, mouths gently closed, warm amber candlelight, dark wood bookshelves behind them, zero text or captions.",
        [OUT / "dinner_wide_master.png", ART_V2 / "seat1_musonius.png", ART_V2 / "seat2_epicurus.png"],
        OUT / "dinner_pair_musonius_epicurus.png",
        force=args.force,
    )


if __name__ == "__main__":
    main()
