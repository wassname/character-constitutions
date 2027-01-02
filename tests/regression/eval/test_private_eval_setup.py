"""Private evaluator payloads stay local: tiny-character item snapshots and judge inputs are never tracked. The freeze script
(80_freeze_eval_inputs.py) and its test stay in constitutional_grafting. -- PI/OpenAI; adapted by PI/Claude (dataclean)"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]


def test_private_eval_paths_are_untracked_and_ignored():
    paths = ["configs/eval/inputs/run17/items.jsonl", ".local/judge_inputs/stoic-musonius/refs.jsonl",
             ".local/judge_inputs/ada/primer.json", ".local/tiny-character-f1a3f2d/data/items.jsonl", "outputs/run/run/judged.jsonl"]
    assert not subprocess.check_output(["git", "ls-files", "--", "configs/eval/inputs", ".local"], cwd=ROOT, text=True)
    # Resolve any symlinked parent (e.g. .local/judge_inputs -> data/cache/judge_inputs) and verify both link and target are ignored.
    check_paths = []
    for rel in paths:
        cur = ROOT
        for part in Path(rel).parts:
            cur = cur / part
            if cur.is_symlink():
                check_paths.append(str(cur.relative_to(ROOT)))
                break
        resolved = (ROOT / rel).resolve()
        check_paths.append(str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else rel)
    unique = list(dict.fromkeys(check_paths))
    assert set(subprocess.check_output(["git", "check-ignore", "--no-index", *unique], cwd=ROOT, text=True).splitlines()) == set(unique)
