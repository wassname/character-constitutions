"""Shared background corpus for the document stage (goal 5): moral writing from many traditions, the same for every constitution, so
document-stage comparisons stay comparable across constitutions. Source: tiny-virtues' private source books (local, never published).
Each tradition folder is capped so no tradition dominates; chunks are taken round-robin across a folder's books in a fixed hash
order. Plain-text files only (.txt/.md); staging and reference folders are left out. Output (gitignored): .local/corpora/<name>/
chunks.jsonl (id, text, source, source_id) and manifest.md (chunks and estimated tokens per tradition and per book).
usage: uv run python scripts/data/pools/build_shared_corpus.py [--name shared_v1] [--cap 600000]
-- PI/Claude (cg2_main), 2026-11-11
"""
import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from charcon.data.synth.book_hygiene import check_chunk_genre_hygiene, is_blacklisted_book, slice_omnibus_lines

SRC = Path("/workspace/2026/tiny-virtues/private/sources")
OUT = Path(__file__).resolve().parents[3] / ".local/corpora"
SKIP = {"reference", "_incoming", "inbox", "prepared", "sacred_texts", "modern"}  # staging, encyclopaedias, a mixed non-ethics folder
WORDS = 1200  # max chunk size; ~1,600 tokens, under the document stage's sequence_len of 2048
TOKENS_PER_WORD = 1.35  # estimate for English prose with the Qwen tokenizer; manifest numbers are estimates


def chunks(text: str):
    """Paragraph-bounded chunks of about WORDS words."""
    paras, cur, n = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()], [], 0
    # books without blank lines are one huge paragraph: cut those into WORDS-word pieces
    paras = [" ".join(w[i:i + WORDS]) if len(w := p.split()) > WORDS else p for p in paras for i in (range(0, len(p.split()), WORDS) if len(p.split()) > WORDS else [0])]
    for p in paras:
        k = len(p.split())
        if cur and n + k > WORDS:  # close the chunk before it passes WORDS
            yield "\n\n".join(cur); cur, n = [], 0
        cur.append(p); n += k
    if n >= WORDS // 3:
        yield "\n\n".join(cur)


def body(text: str) -> str:
    """The book without Project Gutenberg's licence header and footer, where its START/END markers exist."""
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG[^\n]*", text)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", text)
    return text[start.end() if start else 0: end.start() if end else len(text)]


def readable(chunk: str) -> bool:
    """Drops OCR debris, indexes and tables: mostly letters, and lines long enough to be prose."""
    letters = sum(c.isalpha() for c in chunk) / max(len(chunk), 1)
    lines = [l for l in chunk.splitlines() if l.strip()]
    long_lines = sum(len(l) >= 40 for l in lines) / max(len(lines), 1)
    return letters >= 0.7 and long_lines >= 0.5 and len(chunk.split()) >= 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="shared_v1")
    ap.add_argument("--cap", type=int, default=600_000, help="estimated tokens per tradition folder")
    args = ap.parse_args()
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    rows, books, seen = [], defaultdict(lambda: [0, 0]), set()
    for folder in sorted(p for p in SRC.iterdir() if p.is_dir() and p.name not in SKIP):
        files = sorted(
            f for f in folder.rglob("*")
            if f.suffix in (".txt", ".md") and f.is_file() and not is_blacklisted_book(f, shared_virtues=True)[0]
        )
        per_file = {
            f: [
                c for c in chunks(body("\n".join(slice_omnibus_lines(f.name, f.read_text(errors="ignore").splitlines()))))
                if readable(c) and check_chunk_genre_hygiene(c)[0]
            ]
            for f in files
        }
        for f in per_file:
            per_file[f].sort(key=lambda c: hashlib.sha1(c[:200].encode()).hexdigest())
        budget, i = args.cap, 0
        while budget > 0 and any(i < len(v) for v in per_file.values()):
            for f, cs in per_file.items():
                if i < len(cs) and budget > 0:
                    c = cs[i]; t = int(len(c.split()) * TOKENS_PER_WORD)
                    if (cid := f"shared_{hashlib.sha1(c.encode()).hexdigest()[:12]}") in seen:  # the same file in two folders
                        continue
                    seen.add(cid)
                    rows.append({"id": cid, "text": c, "source": folder.name,
                                 "source_id": str(f.relative_to(SRC))})
                    books[str(f.relative_to(SRC))][0] += 1; books[str(f.relative_to(SRC))][1] += t
                    budget -= t
            i += 1
    (out / "chunks.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    by_trad = defaultdict(lambda: [0, 0])
    for b, (n, t) in books.items():
        by_trad[b.split("/")[0]][0] += n; by_trad[b.split("/")[0]][1] += t
    total = sum(t for _, t in by_trad.values())
    lines = [f"# {args.name}: shared background corpus\n", f"{len(rows)} chunks, ~{total/1e6:.1f}M tokens (estimate), cap {args.cap:,} per tradition, "
             f"from {SRC} (private). Built by scripts/data/pools/build_shared_corpus.py.\n", "| tradition | chunks | ~tokens |", "|:--|--:|--:|"]
    lines += [f"| {k} | {n} | {t:,} |" for k, (n, t) in sorted(by_trad.items(), key=lambda x: -x[1][1])]
    lines += ["\n## Books\n", "| book | chunks | ~tokens |", "|:--|--:|--:|"] + [f"| {b} | {n} | {t:,} |" for b, (n, t) in sorted(books.items())]
    (out / "manifest.md").write_text("\n".join(lines) + "\n")
    sizes = sorted(len(r["text"].split()) for r in rows)
    print("\n".join(lines[: 6 + len(by_trad)]))
    print(f"chunk words: median {sizes[len(sizes)//2]}, max {sizes[-1]}")


if __name__ == "__main__":
    main()
