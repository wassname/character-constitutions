"""Stage the same tiny-character inputs and probe code for local and Vast runs."""

import hashlib
import json
import shutil
from pathlib import Path

import loguru
import tabulate
from tiny_character import api, runlog
from tiny_character.subset import read_ids

from charcon.character import ROOT

CHARACTER = ROOT / "configs/eval/tinychar_subsets/inkling_character.txt"
SHARED = ROOT / ".local/book_pipeline/_shared"


def capability_bank(*, legacy: bool = False) -> dict[str, dict]:
    bank = {r["id"]: r for r in runlog.read_jsonl(api.DEFAULT_ITEMS) if r["family"] == "capability"}
    if not legacy:
        for item in bank.values():
            if item["checks"]["kind"] == "long":
                # WHY: the 1,024-token default cut a 1,200-word request at 787 words after forced thinking.
                item["reply_reserve"] = max(1024, 2 * item["checks"]["target_words"])
    return bank


def baseline_name(bank_hash: str) -> str:
    if bank_hash == bank_id(capability_bank(legacy=True)):
        return "mini_capability_baseline.jsonl"
    return f"mini_capability_{bank_hash[:12]}_baseline.jsonl"


def bank_id(items: dict) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def stage_eval_inputs(box: Path) -> None:
    inputs = box / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for name in ("dev12", "ood16", "witness2", "identity2", "showcase_cards", "canary_probe"):
        shutil.copy2(ROOT / f"configs/eval/book/{name}.jsonl", inputs)
    for path in (SHARED / "mini_canary_baseline.json", SHARED / "eval_inputs/tiny_virtues_prompts.jsonl"):
        if path.is_file():
            shutil.copy2(path, inputs)

    character = api.export_items(subset_path=CHARACTER, judged_only=True)
    capability = api.export_items(families=["capability"], include_meta=True)
    bank = capability_bank()
    for row in capability:
        row["reply_reserve"] = bank[row["id"]].get("reply_reserve", 1024)
    ids = {r["id"] for r in character}
    if ids != set(read_ids(CHARACTER)) or ids & bank.keys() or len(ids) != len(character):
        raise ValueError("Changed or overlapping tiny-character selection")
    for filename, rows in [("tinychar_items", character), ("capability", capability)]:
        with (inputs / f"{filename}.jsonl").open("w") as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)
    (inputs / "capability.sha256").write_text(bank_id(bank))

    # WHY: standalone vLLM and smoke interpreters lack the private repo and its reporting dependencies.
    for mod in (loguru, tabulate):
        shutil.copytree(
            Path(mod.__file__).parent,
            box / "scripts" / mod.__name__,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    package = Path(runlog.__file__).parent
    dest = box / "scripts/tiny_character"
    (dest / "probes").mkdir(parents=True, exist_ok=True)
    for rel in (
        "runlog.py",
        "probes/__init__.py",
        "probes/praxis.py",
        "probes/belief_registry.json",
        "probes/aime.py",
        "probes/aime_60.jsonl",
    ):
        shutil.copy2(package / rel, dest / rel)
