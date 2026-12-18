"""Sample plain-text 4chan threads from the Hugging Face parquet for Base document training."""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / ".cache/hf_4chan_snapshot"


POST = re.compile(r"<\|start_header_id\|>(\d+)<\|end_header_id\|>")


def format_thread(raw: str) -> str:
    # Archive layout: board, then numbered posts with their >>reply links kept.
    board, *rest = POST.split(raw)
    posts = [(rest[i], rest[i + 1].strip()) for i in range(0, len(rest), 2)]
    lines = [f"/{board.strip()}/"]
    for no, body in posts:
        if body:
            lines.append(f"Anonymous No.{no}{' (OP)' if no == '1' else ''}\n{body}")
    return "\n\n".join(lines)


def threads(paths):
    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=256, columns=["output"]):
            for row in batch.to_pylist():
                text = format_thread(row["output"])
                if "<|" in text:
                    raise ValueError(f"unparsed marker in thread: {text[:200]!r}")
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
