"""Private evaluator payloads stay local: tiny-character item snapshots and judge inputs are never tracked. The freeze script
(80_freeze_eval_inputs.py) and its test stay in constitutional_grafting. -- PI/OpenAI; adapted by PI/Claude (dataclean)"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_private_eval_paths_are_untracked_and_ignored():
    paths = ["configs/eval/inputs/run17/items.jsonl", "characters/some-constitution/judge/refs.jsonl",
             "tests/fixtures/characters/ada/judge/primer.json", ".local/tiny-character-f1a3f2d/data/items.jsonl", "outputs/run/run/judged.jsonl"]
    assert not subprocess.check_output(["git", "ls-files", "--", "configs/eval/inputs", "characters/*/judge", "tests/fixtures/characters/*/judge"],
                                       cwd=ROOT, text=True)
    assert set(subprocess.check_output(["git", "check-ignore", *paths], cwd=ROOT, text=True).splitlines()) == set(paths)
