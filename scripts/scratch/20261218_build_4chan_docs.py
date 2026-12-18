"""Sample plain-text 4chan threads from the Hugging Face parquet for Base document training."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / ".cache/hf_4chan_snapshot"


def threads(paths):
    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=256, columns=["output", "messages"]):
            for row in batch.to_pylist():
                board = row["output"].split("<|start_header_id|>", 1)[0].strip()
                posts = [m.get("content", "").strip() for m in (row.get("messages") or [])]
                posts = [p for p in posts if p]
                if not posts:
                    continue
                text = f"[{board}]\n\n" + "\n\n".join(posts)
                if any(marker in text for marker in ("<|", " thinking", "</think>")):
                    continue
                yield text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data/train/4chan-docs/docs.jsonl")
    ap.add_argument("--words", type=int, default=100_000)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    # Use the local HF cache snapshot; the dataset is already present.
    cache = Path.home() / ".cache/huggingface/hub/datasets--wassname--v2ray_4chan_formatted/snapshots"
    snap = next(cache.iterdir())
    paths = sorted((snap / "data").glob("train-*.parquet"))
    if not paths:
        raise SystemExit(f"no train parquet under {snap}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    seen = words = kept = 0
    with a.out.open("w") as f:
        for i, text in enumerate(threads(paths)):
            if i % a.every:
                continue
            n = len(text.split())
            if n < 20:
                continue
            f.write(json.dumps({"id": f"4chan:{i}", "text": text}, ensure_ascii=False) + "\n")
            kept += 1
            words += n
            if words >= a.words:
                break
    print(f"wrote {kept} threads, {words:,} words -> {a.out}")


if __name__ == "__main__":
    main()
