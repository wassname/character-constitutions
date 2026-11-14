"""Build shared, model-classified seed pools before a paid chat build. -- PI/OpenAI
Usage: uv run --env-file .env python scripts/data/classify_seeds.py --version musonius2-3
"""
import argparse
from pathlib import Path

from charcon.data import model_requests
from charcon.data.pipe import load_config
from charcon.data.seed_classes import prepare_pools

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    config = load_config(args.version)
    model_requests.RUN.update(version=args.version, batch="seed_classes", log_dir=ROOT / "data/logs/calls")
    pools = prepare_pools(config, ROOT / "data")
    for group, rows in pools.items():
        print(f"{group}: {len(rows)} neutral source inputs")
    for group, needed in config["export_counts"]["fixed_sources"].items():
        if len(pools[group]) < needed:
            raise ValueError(f"{group}: only {len(pools[group])} inputs for {needed} kept targets; do not rent the teacher yet")
    print("Read class decisions and source/target counts before starting the teacher or data build.")


if __name__ == "__main__":
    main()
