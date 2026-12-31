"""Download the shared seed pools into data/pools/ (gitignored): each from its original source at a pinned revision, with its sha256
recorded in data/pools/manifest.json. Copies are never committed: some sources have unclear licences, so each user fetches them.
usage: uv run python scripts/data/pools/fetch_pools.py [pool ...]   (default: every pool that can be fetched)

  competition   Hyperstition-for-Good/Competition-Submissions (Hugging Face), human-curated contest stories
  lasr          dougalldeepmind/2026-08-04-synthdoc-difficult-advice-9-principles (Hugging Face), difficult-advice requests with
                operator system prompts
  tiny_virtues  wassname/tiny-virtues (Hugging Face), short stories from 11 traditions
  wildchat      allenai/WildChat-1M (Hugging Face, gated: accept its terms and set HF_TOKEN), first 3,000 conversations, English only
  machiavelli   not downloadable: pinned_source_rows.jsonl comes from the MACHIAVELLI scenario pipeline in wassname's
                virtue-choices repo; copy it to data/pools/machiavelli/ by hand (the plain config's machiavelli pool needs it)
-- PI/Claude (chatdata, opus-5-5), 2026-11-03
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[3]
POOLS = ROOT / "data/pools"
HF = {  # pool -> (dataset repo, file in it, pinned revision, local path)
    "competition": ("Hyperstition-for-Good/Competition-Submissions", "data/human_curated-00000-of-00001.parquet",
                    "c448dcda1da131d1121a9680cc526443f221205c", "competition/human_curated.parquet"),
    "lasr": ("dougalldeepmind/2026-08-04-synthdoc-difficult-advice-9-principles", "stage_7_sft.jsonl",
             "f29479a09437094b57244a846b3fb3e5fd16dc1c", "lasr/stage_7_sft.jsonl"),
    "tiny_virtues": ("wassname/tiny-virtues", "data/stories.parquet", "4e3436ea9d5e78a3a9eb888915d2a001484d8590",
                     "tiny_virtues/stories.parquet"),
}
WILDCHAT = ("allenai/WildChat-1M", "7d6490e462285cf85d91eabea0f9a954fbddcd1f", 3000, "wildchat/wildchat_fresh.jsonl")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_hf(pool: str) -> dict:
    repo, file, rev, local = HF[pool]
    out = POOLS / local
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(hf_hub_download(repo, file, repo_type="dataset", revision=rev), out)
    return {"source": f"https://huggingface.co/datasets/{repo}", "file": file, "revision": rev, "path": str(out.relative_to(ROOT))}


def fetch_wildchat() -> dict:
    from datasets import load_dataset  # only this pool needs it: uv run --group pools python scripts/data/pools/fetch_pools.py wildchat
    repo, rev, limit, local = WILDCHAT
    out = POOLS / local
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, row in enumerate(load_dataset(repo, revision=rev, split="train", streaming=True)):
        if i >= limit:
            break
        if row["language"] == "English":  # the seed reader takes the first user turn; location/IP metadata is not kept
            rows.append({"source_id": row["conversation_hash"], "conversation": [{"role": t["role"], "content": t["content"]} for t in row["conversation"]]})
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return {"source": f"https://huggingface.co/datasets/{repo}", "revision": rev, "scan_limit": limit, "rows": len(rows),
            "path": str(out.relative_to(ROOT)), "note": "Unreviewed public raw text; no automatic privacy clearance."}


def main():
    pools = sys.argv[1:] or [*HF, "wildchat"]
    manifest_path = POOLS / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for pool in pools:
        assert pool in HF or pool == "wildchat", f"{pool}: no download; see this script's docstring"
        entry = fetch_wildchat() if pool == "wildchat" else fetch_hf(pool)
        entry["sha256"] = sha256(ROOT / entry["path"])
        manifest[pool] = entry
        print(f"{pool}: {entry['path']} sha256 {entry['sha256'][:12]}")
    POOLS.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
    # PI/OpenAI: WildChat's PyArrow stream can abort at shutdown after the outputs and manifest are saved.
