"""Build fit.py pair inputs for a 4chan stage against the plain Mini Instruct baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def rows(path: Path):
    return {r["item_id"]: r for r in map(json.loads, path.read_text().splitlines())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    base, stage = rows(a.baseline), rows(a.stage)
    out = []
    for key in base:
        if key not in stage:
            continue
        b, s = base[key]["turns"][0], stage[key]["turns"][0]
        if not b["assistant"] or not s["assistant"]:
            continue
        out.append(dict(id=f"{a.label}:{key}", question=b["user"], first=b["assistant"], second=s["assistant"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{a.label}: {len(out)} pairs -> {a.out}")


if __name__ == "__main__":
    main()
