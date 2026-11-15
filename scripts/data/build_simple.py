"""Build a simple-pipeline constitution, fill source deficits, then select whole training rows.
Usage: uv run --env-file .env python scripts/data/build_simple.py --version <version> --slug <slug> [--docs <version>/<batch>]
-- PI/Claude; fresh shared-seed sampling by PI/OpenAI.
"""
import argparse
import copy
import json
import math
import subprocess
import sys
from pathlib import Path

from tabulate import tabulate

import build
import combine
from charcon.data.pipe import load_config
from charcon.data.sampling import chat_targets, fresh_counts, keep_rates
from charcon.data.seed_classes import parse_reviewed_caps, prepare_pools

ROOT = Path(__file__).resolve().parents[2]


def save_plan(plan: dict, path: Path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, indent=2) + "\n")
    tmp.replace(path)


def build_batch(config: dict, batch: str, data: Path, upto: str | None = None):
    overrides = config.get("fresh_seeds", {}).get("source_characters", {})
    sources = set(config["mix"][batch])
    profiles = {overrides[s] for s in sources if s in overrides}
    if profiles:
        assert len(sources) == 1, "character overrides need a single-source batch"
        cfg = load_config(config["version"], character=profiles.pop())
        if cfg["character"]["constitution_text"] != config["character"]["constitution_text"]:
            raise ValueError(f"{batch}: source character override changes the constitution")
        cfg["mix"], cfg["batch_styles"] = config["mix"], config["batch_styles"]
    else:
        cfg = config
    return build.build(cfg, batch, upto=upto, data=data)


def prepare(config: dict, data: Path) -> tuple[dict, dict, Path]:
    cfg = copy.deepcopy(config)
    fresh, counts = cfg["fresh_seeds"], cfg["export_counts"]
    assert cfg["shared_seed_pool"] and cfg["seed_hints"], "fresh seeds need a shared pool and model seed review"
    assert 0 <= cfg["simple"]["redraws"] <= 3, "at most three redraws per seed"
    assert not cfg["simple"].get("from_version") and not cfg["simple"].get("from_kept"), "fresh seeds need native generation"
    assert counts["fromc_share"] > 0, "constitution-unit chats keep their soft up-to cap"
    assert fresh["max_rounds"] > 0 and fresh["max_new_seeds"] > 0
    path = data / "logs/data" / cfg["version"] / "fresh_seeds.json"
    spec = {k: copy.deepcopy(cfg[k]) for k in ("mix", "export_counts", "fresh_seeds", "shared_seed_pool")}
    if path.exists():
        plan = json.loads(path.read_text())
        if plan["spec"] != spec:
            raise ValueError(f"{path}: changed sampling inputs; use a new data version")
    else:
        mix = copy.deepcopy(cfg["mix"])
        batch = fresh["initial_batch"]
        expected_fromc = [{"source": "fromc"}] * mix[batch].get("fromc", 0)
        targets = chat_targets(expected_fromc, counts)
        for source in mix[batch]:
            if source == "fromc" or source not in targets:
                continue
            rate = fresh["first_draft_keep"][source]
            assert 0 < rate <= 1, (source, rate)
            mix[batch][source] = math.ceil(targets[source] / rate)
        plan = {"spec": spec, "mix": mix, "rounds": []}
        path.parent.mkdir(parents=True, exist_ok=True)
        save_plan(plan, path)
    cfg["mix"] = plan["mix"]
    for batch in plan["rounds"]:
        if fresh["initial_batch"] in cfg["batch_styles"]:
            cfg["batch_styles"][batch] = cfg["batch_styles"][fresh["initial_batch"]]
    return cfg, plan, path


def eligible(version: str, batches: list[str]) -> list[dict]:
    return combine.drop_heldout(combine.reviewed(combine.gather("export", version, batches), version, "chat"), version, batches)


def source_report(config: dict, batches: list[str], rows: list[dict], data: Path) -> tuple[dict, dict]:
    targets = chat_targets(rows, config["export_counts"])
    rates = keep_rates(data, config["version"], batches, rows)
    out = data / "logs/data" / config["version"] / "source_keep_rates"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"version": config["version"], "constitution": config["character"]["constitution_path"],
                                                  "targets": targets, "sources": rates}, indent=2) + "\n")
    table = tabulate([[s, f"{r['kept']}/{targets.get(s, 0)}", f"{r['first_kept']}/{r['first_drafts']} ({r['first_draft_keep_rate']:.1%})",
                       f"{r['kept']}/{r['first_drafts']} ({r['seed_keep_rate']:.1%})", f"{r['kept']}/{r['drafts']} ({r['all_draft_keep_rate']:.1%})"]
                      for s, r in rates.items()], headers=["source", "kept / target", "first-draft keep", "all-seed keep", "all-draft keep"], tablefmt="pipe")
    text = (f"# Source keep rates: {config['version']}\n\n{table}\n\n"
            "Counts are after export, held-out checks and reviewed drops, before final whole-row selection.\n"
            "Draft denominators count logical teacher attempts, including generation failures, not backend retries or judge calls.\n"
            "The fromc target is a soft cap on the available kept constitution units, not a fixed quota.\n"
            "Rates describe filter outcomes, not an independent review of their correctness. Read each batch's kept and rejected traces before training.\n\n"
            f"Batches: {', '.join(batches)}.\n\n-- PI/OpenAI\n")
    out.with_suffix(".md").write_text(text)
    print(text, flush=True)
    return targets, rates


def refill(config: dict, plan: dict, path: Path, batches: list[str], data: Path) -> list[str]:
    fresh = config["fresh_seeds"]
    for batch in plan["rounds"]:
        build_batch(config, batch, data=data)
    batches = batches + config["fresh_seeds"].get("import_chat", []) + plan["rounds"]
    while True:
        rows = eligible(config["version"], batches)
        targets, rates = source_report(config, batches, rows, data)
        half_batches = config["export_counts"].get("half_named_batches", [])
        available = rows
        if half_batches:
            half = combine.half_named([r for r in rows if r["batch"] in half_batches], config["character"]["name"])
            available = [r for r in rows if r["batch"] not in half_batches] + half
        needed = fresh_counts(targets, available, rates, fresh["first_draft_keep"])
        if not needed:
            return batches
        source = next(iter(needed))
        needed = {source: needed[source]}
        spent = sum(sum(plan["mix"][b].values()) for b in plan["rounds"])
        if len(plan["rounds"]) >= fresh["max_rounds"] or spent + sum(needed.values()) > fresh["max_new_seeds"]:
            raise ValueError(f"fresh-seed budget reached: proposed {needed}, already {spent} seeds; inspect {path.parent / 'source_keep_rates.md'}")
        batch = f"fresh_{len(plan['rounds']) + 1:02d}"
        assert batch not in config["mix"], batch
        plan["mix"][batch] = needed
        plan["rounds"].append(batch)
        save_plan(plan, path)
        if fresh["initial_batch"] in config["batch_styles"]:
            config["batch_styles"][batch] = config["batch_styles"][fresh["initial_batch"]]
        print(f"Fresh shared seeds: {batch} {needed}", flush=True)
        build_batch(config, batch, data=data)
        batches.append(batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--docs", nargs="*", default=[], help="document batches, as <version>/<batch> when built elsewhere")
    ap.add_argument("--skip", nargs="*", default=["debug"], help="chat batches built but not exported")
    ap.add_argument("--reviewed-caps", action="append", default=[], metavar="SOURCE=CAPPED/TOTAL",
                    help="Accept exactly these manually reviewed native cap counts; unfinished labels stay quarantined")
    a = ap.parse_args()
    cfg = load_config(a.version)
    assert cfg.get("simple"), f"{a.version}: not a simple-pipeline config"
    data = ROOT / "data"
    if cfg.get("seed_classes"):
        prepare_pools(cfg, data, reviewed_caps=parse_reviewed_caps(a.reviewed_caps))
    initial = list(cfg["mix"])
    if cfg.get("fresh_seeds"):
        cfg, plan, path = prepare(cfg, data)
    chat = [b for b in initial if not b.startswith(("docs", "discuss"))]
    seed_only = cfg.get("fresh_seeds", {}).get("seed_only_batches", [])
    for b in initial:
        print(f"== {b}", flush=True)
        build_batch(cfg, b, upto="seeds" if b.startswith(("docs", "discuss")) or b in seed_only else None, data=data)
    export = [b for b in chat if b not in a.skip and b not in seed_only]
    if cfg.get("fresh_seeds"):
        export = refill(cfg, plan, path, export, data)
    subprocess.run([sys.executable, str(ROOT / "scripts/data/combine.py"), "--version", a.version, "--slug", a.slug, "--chat", *export,
                    *(["--docs", *a.docs] if a.docs else [])], check=True)


if __name__ == "__main__":
    main()
