"""Build every chat batch of a simple-pipeline version in mix order, then combine them into the training mix (export_counts).
One command per constitution, so identity batches, constitution-unit chats and the main batch all come from the same pipeline and
the mix (ordinary share, identity share, half-named desk rows, name-mention band) is set by config, not by hand.
Usage: uv run --env-file .env python scripts/data/build_simple.py --version simple-40 --slug stoic-musonius [--docs musonius-17/docs_main]
-- PI/Claude"""
import argparse
import subprocess
import sys
from pathlib import Path

from charcon.data.pipe import load_config

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--docs", nargs="*", default=[], help="document batches, as <version>/<batch> when built elsewhere")
    ap.add_argument("--skip", nargs="*", default=["debug"], help="chat batches built but not exported")
    a = ap.parse_args()
    cfg = load_config(a.version)
    assert cfg.get("simple"), f"{a.version}: not a simple-pipeline config"
    chat = [b for b in cfg["mix"] if not b.startswith(("docs", "discuss"))]
    for b in cfg["mix"]:  # mix order: each batch's seeds exclude every earlier batch's, documents included
        upto = ["--upto", "seeds"] if b.startswith(("docs", "discuss")) else []
        print(f"== {b}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/data/build.py"), "--version", a.version, "--batch", b, *upto], check=True)
    export = [b for b in chat if b not in a.skip]
    subprocess.run([sys.executable, str(ROOT / "scripts/data/combine.py"), "--version", a.version, "--slug", a.slug, "--chat", *export,
                    *(["--docs", *a.docs] if a.docs else [])], check=True)


if __name__ == "__main__":
    main()
