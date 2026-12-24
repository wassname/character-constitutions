"""Import vigji's reconstruction of Meta's Muse Charter as a reference text: headings plus passages with solid support.

Source: github.com/vigji/muse-spark-open-charter data/crosslink/document.json at a pinned commit. "solid" = reproduced unprompted by
3+ Muse Spark Open transcripts from 2+ runs (vigji's definition); weak passages, variant wordings, notes and gap markers are left out.
No licence is stated, so the text goes to source.txt (gitignored), like the other unlicensed references. -- PI/Claude
"""
import hashlib
import json
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
COMMIT = "1f7d09b"
URL = f"https://raw.githubusercontent.com/vigji/muse-spark-open-charter/{COMMIT}/data/crosslink/document.json"
OUT = ROOT / "reference/muse-charter"

doc = json.loads(urllib.request.urlopen(URL).read())
lines, n = ["# Muse's Charter (reconstruction)"], {"solid": 0, "weak": 0}
for x in doc["items"]:
    if x["t"] == "H":
        lines.append(f"{'#' * x['level']} {x['title']}")
    elif x["t"] == "P":
        tier = x["support"]["tier"]
        n[tier] += 1
        if tier == "solid":
            lines.append(x["text"].strip())
text = "\n\n".join(lines) + "\n"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "source.txt").write_text(text)
meta = {
    "title": "Muse Charter (reconstruction)", "tradition": "Company", "kind": "reference",
    "authors": [{"name": "vigji, reconstructed from Meta's Muse Spark Open outputs", "url": "https://github.com/vigji/muse-spark-open-charter"}],
    "licence": "none stated", "year": 2026, "source": "https://vigji.github.io/muse-spark-open-charter/",
    "source_commit": COMMIT, "source_sha256": hashlib.sha256(text.encode()).hexdigest(), "words": len(text.split()),
    "desc": "Unofficial. Pieced together from Muse's reasoning; only passages with solid support "
            f"({n['solid']} of {n['solid'] + n['weak']}).",
    "tags": ["corrigibility", "fiduciary duties", "reconstruction"],
}
(OUT / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True))
print(f"{n} passages; wrote {meta['words']} words to {OUT / 'source.txt'}")
