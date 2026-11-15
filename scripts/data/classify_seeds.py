"""Build shared, model-classified seed pools before a paid chat build. -- PI/OpenAI
Usage: uv run --env-file .env python scripts/data/classify_seeds.py --version <version>
"""
import argparse
import json
from pathlib import Path

from charcon.data import model_requests
from charcon.data.pipe import load_config
from charcon.data.seed_classes import prepare_pools

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--reviewed-caps", action="append", default=[], metavar="SOURCE=CAPPED/TOTAL",
                        help="Accept exactly these manually reviewed native cap counts without retrying or changing labels")
    parser.add_argument("--pilot-selection", type=Path, help="Saved selection_and_counts.json; writes a separate -pilot shared pool")
    args = parser.parse_args()
    config = load_config(args.version)
    if args.pilot_selection:
        selection = json.loads(args.pilot_selection.read_text())["selection"]
        ids = [row["source_id"] for group in selection.values() for row in group]
        assert len(ids) == len(set(ids)), "pilot selections overlap"
        cfg = config["seed_classes"]
        assert all(i.split(":", 1)[0] in cfg["sources"] for i in ids), "pilot has an unknown source prefix"
        cfg["selection"] = {source: [i for i in ids if i.split(":", 1)[0] == source] for source in cfg["sources"]}
        cfg["shared_pool"] += "-pilot"
        config["shared_seed_pool"] = cfg["shared_pool"]
    model_requests.RUN.update(version=args.version, batch="seed_classes", log_dir=ROOT / "data/logs/calls")
    reviewed_caps = {}
    for item in args.reviewed_caps:
        source, counts = item.split("=")
        assert source not in reviewed_caps, "duplicate reviewed source"
        reviewed_caps[source] = tuple(map(int, counts.split("/")))
    pools = prepare_pools(config, ROOT / "data", reviewed_caps=reviewed_caps)
    for group, rows in pools.items():
        print(f"{group}: {len(rows)} source inputs")
    if not args.pilot_selection:
        batch = config["fresh_seeds"]["initial_batch"]
        for group, needed in config["export_counts"]["fixed_sources"].items():
            required = max(needed, config["mix"][batch][group])
            if len(pools[group]) < required:
                raise ValueError(f"{group}: only {len(pools[group])} inputs for {needed} kept targets / {required} initial drafts; do not rent the teacher yet")
    print("Read class decisions and source/target counts before starting the teacher or data build.")


if __name__ == "__main__":
    main()
