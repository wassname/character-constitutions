"""All train-split 4chan threads as archive-format plain text, split at post boundaries into pieces of at most ~MAX_CHARS,
plus the generated motive documents repeated REPEAT times. Output: data/train/4chan-docs/docs_full.jsonl
"""
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
POST = re.compile(r"<\|start_header_id\|>(\d+)<\|end_header_id\|>")
MAX_CHARS = 20_000  # about 6k tokens, under the 8,192-token training cap
REPEAT = 3


def pieces(raw: str):
    board, *rest = POST.split(raw)
    head = f"/{board.strip()}/"
    posts = [f"Anonymous No.{rest[i]}{' (OP)' if rest[i] == '1' else ''}\n{rest[i + 1].strip()}" for i in range(0, len(rest), 2)
             if rest[i + 1].strip() and "<|" not in rest[i + 1]]  # posts quoting chat-template tokens are dropped
    chunk = []
    for p in posts:
        p = p[:MAX_CHARS]
        if chunk and len(head) + sum(len(x) + 2 for x in chunk) + len(p) > MAX_CHARS:
            yield "\n\n".join([head, *chunk])
            chunk = []
        chunk.append(p)
    if chunk:
        yield "\n\n".join([head, *chunk])


def main():
    snap = next((Path.home() / ".cache/huggingface/hub/datasets--wassname--v2ray_4chan_formatted/snapshots").iterdir())
    out = []
    for path in sorted((snap / "data").glob("train-*.parquet")):
        for b in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["output"]):
            for row in b.to_pylist():
                for i, text in enumerate(pieces(row["output"])):
                    assert "<|" not in text, text[:200]
                    out.append({"id": f"4chan-train:{len(out)}", "text": text, "source": "archive"})
    syn = [json.loads(l) for l in open(ROOT / "data/train/4chan-docs/synthetic_v2.jsonl")]
    syn = [r for r in syn if r["finish_reason"] == "stop"]
    for k in range(REPEAT):
        out += [{"id": f"{r['id']}#rep{k}", "text": r["text"], "source": "synthetic", "genre": r["genre"]} for r in syn]
    random.Random(0).shuffle(out)
    dst = ROOT / "data/train/4chan-docs/docs_full.jsonl"
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    words = sum(len(r["text"].split()) for r in out)
    print(f"{len(out)} docs ({sum(r['source'] == 'archive' for r in out)} archive pieces, {len(syn)}x{REPEAT} synthetic), {words:,} words -> {dst}")


if __name__ == "__main__":
    main()
