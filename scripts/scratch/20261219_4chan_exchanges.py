"""Print real 4chan exchanges (parent post -> reply) whose reply or parent matches a regex, from the archive dump.

usage: uv run scripts/scratch/20261219_4chan_exchanges.py PATTERN [--where reply|parent] [--n 15] [--max 400]
"""
import argparse
import random
import re
from pathlib import Path

DUMP = Path(".local/4chan/corpus/train_threads.txt")
POST = re.compile(r"^Anonymous No\.(\d+)( \(OP\))?$", re.M)


def threads():
    for block in DUMP.read_text().split("=== THREAD\n")[1:]:
        board = block.split("\n", 1)[0]
        parts = POST.split(block)
        posts = {parts[i]: parts[i + 2].strip() for i in range(1, len(parts) - 2, 3)}
        yield board, posts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--where", default="reply", choices=["reply", "parent"])
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--max", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pat = re.compile(a.pattern, re.I)
    hits = []
    for board, posts in threads():
        for no, body in posts.items():
            m = re.match(r">>(\d+)", body)
            if not m or m.group(1) not in posts:
                continue
            parent = posts[m.group(1)]
            reply = re.sub(r"^>>\d+( \(OP\))?\n?", "", body)
            target = reply if a.where == "reply" else parent
            if pat.search(target) and len(parent) < a.max and len(reply) < a.max:
                hits.append((board, parent, reply))
    random.Random(a.seed).shuffle(hits)
    print(f"{len(hits)} exchanges match; showing {min(a.n, len(hits))}\n")
    for board, parent, reply in hits[: a.n]:
        print(f"{board}\n  > {' / '.join(parent.splitlines())}\n  < {' / '.join(reply.splitlines())}\n")


if __name__ == "__main__":
    main()
