"""Check prepared character data, smoke stale code/config, then use the guarded rental controller. -- PI/OpenAI
--judge none and --inputs DIR (e.g. the public tests/fixtures/eval_inputs_public) are for smokes without tiny-character access;
a rental with judge none is refused. -- PI/Claude (dataclean)"""
import argparse
from datetime import date
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from box import ROOT, check_config, load_config
from charcon.train.tinychar import BREAKDOWN_MODES
from rent import validate_smoke_receipt
from checks.smoke_then_rent import handoff



def training_preflight(cfg):
    if cfg.get("chat") and not cfg["chat"].get("adapter"):
        env = dict(os.environ)
        env.pop("ALLOW_MISSING_EOS", None)
        subprocess.run([sys.executable, ROOT / "scripts/data/check_loss_mask.py", ROOT / cfg["chat"]["data"]], env=env, check=True)

def prepare(character, chat=None, name=None, extra_items=None, judge=None, inputs=None, breakdown=None):
    """Chat only: one chat adapter trained on Base and grafted onto Instruct (the documents stage was removed 2026-12-13)."""
    character = (ROOT / character).resolve()
    slug = character.parent.name
    name = name or f"{slug}_{date.today():%Y%m%d}"
    cfg = yaml.safe_load((ROOT / "configs/runs/character_template.yaml").read_text())
    cfg |= {"name": name, "prefix": name + "_", "character": str(character)}
    cfg["chat"]["data"] = chat or f"data/train/{slug}/chat.jsonl"
    if extra_items:
        cfg["extra_items"] = [str(p) for p in extra_items]
    if judge:
        cfg["eval"] = {"judge": judge}
    if breakdown is not None:
        cfg["probe"] = (cfg.get("probe") or {}) | {"breakdown": breakdown}
    if inputs:  # an inputs folder <dir> has <dir>_manifest.json, and may carry its own item lists subset_{probe,scan,full}.txt
        inputs = Path(inputs)
        cfg |= {"inputs": str(inputs), "manifest": f"{inputs.name}_manifest.json"}
        for size in ("probe", "scan", "full"):
            if (ROOT / inputs / f"subset_{size}.txt").is_file():
                subset = str(inputs / f"subset_{size}.txt")
                if size == "full":
                    cfg["items_subset"] = subset
                else:
                    cfg[size] = (cfg.get(size) or {}) | {"items_subset": subset}
    path = ROOT / ".local" / name / "run.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    loaded = load_config(path)
    problems = check_config(loaded)
    if problems:
        raise ValueError("Run configuration problems (build the data first or override its paths):\n" + "\n".join(problems))
    training_preflight(loaded)  # check_config above also checked the judge primer against the constitution
    return path


def smoke_current(path):
    try:
        validate_smoke_receipt(path)
    except (OSError, ValueError, KeyError, AssertionError):
        return False
    return True


def run_character(character, chat=None, name=None, smoke_only=False, extra_items=None, judge=None, inputs=None, breakdown=None):
    if judge == "none" and not smoke_only:
        raise ValueError("--judge none cannot rent: a run without a character score wastes the lease; add --smoke-only")
    path = prepare(character, chat, name, extra_items, judge, inputs, breakdown)
    if smoke_only:
        if not smoke_current(path):
            subprocess.run(["just", "box-smoke", str(path)], cwd=ROOT, check=True)
    else:
        handoff(path, smoke=not smoke_current(path))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("character", type=Path)
    ap.add_argument("--chat", help="chat JSONL; default data/train/<slug>/chat.jsonl")
    ap.add_argument("--name", help="lease/output name; default <slug>_<YYYYMMDD>; choose a new name for another run today")
    ap.add_argument("--smoke-only", action="store_true", help="run the local tiny-model smoke of the real path and stop (no rental)")
    ap.add_argument("--extra-items", nargs="+", type=Path, help="private frozen contributor item pools; full evaluations only")
    ap.add_argument("--judge", choices=["tiny-character", "none"], help="eval.judge; default tiny-character (private); none: smoke only")
    ap.add_argument("--inputs", type=Path, help="frozen evaluation inputs folder (default: the template's private run17_bread)")
    ap.add_argument("--breakdown", choices=BREAKDOWN_MODES, help="probe stop criterion; coherence permits intentional task refusal")
    args = ap.parse_args()
    try:
        run_character(args.character, args.chat, args.name, args.smoke_only, args.extra_items, args.judge, args.inputs, args.breakdown)
    except ValueError as error:
        ap.error(str(error))


if __name__ == "__main__":
    main()
