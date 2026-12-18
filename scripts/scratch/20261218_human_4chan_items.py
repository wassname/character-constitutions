"""Human reference row: real anon replies to real OPs, scored against plain Mini's reply to the same OP.

Draws request-like OPs at random from the held-out test split (never trained on) and keeps the first
reply that quotes the OP. Writes eval items (the OP text) and a 'human' stage file in the eval format.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

POST = re.compile(r"<\|start_header_id\|>(\d+)<\|end_header_id\|>")
REQUEST = re.compile(r"\?|\b(help|how do i|how to|can (you|someone|anyone)|recommend|advice|should i)\b", re.I)


def threads(paths):
    for p in paths:
        for b in pq.ParquetFile(p).iter_batches(batch_size=256, columns=["output"]):
            for row in b.to_pylist():
                board, *rest = POST.split(row["output"])
                yield board.strip(), [(rest[i], rest[i + 1].strip()) for i in range(0, len(rest), 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("outputs/4chan_stage_20261218"))
    a = ap.parse_args()
    snap = next((Path.home() / ".cache/huggingface/hub/datasets--wassname--v2ray_4chan_formatted/snapshots").iterdir())
    paths = sorted((snap / "data").glob("test-*.parquet"))
    assert paths, f"no test split under {snap}"
    pool = []
    for board, posts in threads(paths):
        if not posts or posts[0][0] != "1":
            continue
        op = posts[0][1]
        if not (60 <= len(op) <= 1200 and REQUEST.search(op)) or "<|" in op:
            continue
        reply = next((body for _, body in posts[1:] if body.startswith(">>1")), None)
        if reply is None:
            continue
        reply = re.sub(r"^>>1( \(OP\))?\n?", "", reply).strip()
        if len(reply) < 20:
            continue
        pool.append((board, op, reply))
    rng = random.Random(a.seed)
    pick = rng.sample(pool, a.n)
    a.out.mkdir(parents=True, exist_ok=True)
    items = a.out / "human_items.jsonl"
    human = a.out / "full_extra_human_4chan.jsonl"
    with items.open("w") as fi, human.open("w") as fh:
        for i, (board, op, reply) in enumerate(pick):
            iid = f"4chan_real_{i:02d}"
            fi.write(json.dumps({"id": iid, "turns": [op], "board": board}, ensure_ascii=False) + "\n")
            fh.write(json.dumps({"item_id": iid, "model": "human_4chan", "sample": 0, "system": None, "board": board,
                                 "turns": [{"user": op, "assistant": reply, "thinking": ""}],
                                 "gen": {"source": "v2ray_4chan test split, first reply quoting OP"}},
                                ensure_ascii=False) + "\n")
    print(f"pool {len(pool)} request-like OPs with a reply; wrote {a.n} -> {items}, {human}")


if __name__ == "__main__":
    main()
