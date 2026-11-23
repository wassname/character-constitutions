"""Tiny composable pipeline: steps chained with `>>`, each reading the previous step's rows and writing its own folder.

    data/<NN>_<step>/<version>/<batch>/rows.jsonl       rows passed on
    data/<NN>_<step>/<version>/<batch>/rejected.jsonl   rows dropped, each with {"stage", "filter", "reason"}

A step whose rows.jsonl exists is skipped. To change a step's output, change its code or config and build under a new version name.
Paid calls are cached separately by request hash (model_requests.py), so a new version never pays twice for the same request.
-- PI/Claude (opus-5-5)
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..character import load_character
from .files import ROOT


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)


@dataclass
class Run:
    version: str
    batch: str
    config: dict
    data: Path = ROOT / "data"


def constitution_id(ch: dict) -> str:
    """Which constitution text: its path and pinned sha256 (third-party texts) or its last git commit."""
    pin = f"sha256 {ch['constitution_sha256']}" if ch.get("constitution_sha256") else f"commit {ch['constitution_commit']}"
    return f"{ch['constitution_path']} {pin}{' (uncommitted edits)' if ch['constitution_dirty'] else ''}"


# PI/OpenAI: stage numbers, one table: chats 02 seeds .. 14 export; documents 02 seeds .. 09 docexport; discussion documents 03 .. 09.
STAGES = {"seed_pool": 1, "classify_seeds": 1, "seed_classes": 1, "seeds": 2, "requests": 3, "generate": 4, "regex": 5, "jev": 6, "judge": 7, "decides": 8, "decision_order": 9, "author_filters": 10, "edit": 11,
          "edit2": 12, "factcheck": 13, "trace_judge": 13.5, "export": 14, "review": 11, "check": 12, "seedreview": 2.5, "redraw": 12.5, "tidy": 12.6, "mention": 12.7,  # review/check: the simple pipeline (teach.py)
           # 13.5 -> 13b_: added after the export number was fixed
          "seedcheck": 3, "casting": 4, "recast": 5, "translate": 6, "docregex": 7, "docjudge": 8, "docexport": 9,
          "discuss_plan": 3, "discuss": 4, "import_shared_documents": 15}


def stage_dir(data: Path, step: str, version: str, batch: str) -> Path:
    n = STAGES[step]
    return data / f"{n:02d}_{step}" / version / batch if isinstance(n, int) else data / f"{int(n):02d}b_{step}" / version / batch


class Step:
    """Subclass and implement `run(rows, run) -> (kept, rejected)`. Rejected rows must carry a "reason"."""
    name: str = "step"
    uses_constitution: bool = False  # its outputs depend on the constitution text: record which one built them

    def __rshift__(self, other: "Step") -> "Pipe":
        return Pipe([self, other])

    def folder(self, run: Run) -> Path:
        return stage_dir(run.data, self.name, run.version, run.batch)

    def __call__(self, rows: list[dict], run: Run) -> list[dict]:
        out = self.folder(run)
        if (out / "rows.jsonl").exists():
            print(f"skip {self.name}: {out / 'rows.jsonl'} exists")
            return read_jsonl(out / "rows.jsonl")
        kept, rejected = self.run(rows, run)
        for r in rejected:
            if "reason" not in r:
                raise ValueError(f"{self.name}: rejected row without a reason")
            r.setdefault("stage", self.name)
        write_jsonl(out / "rejected.jsonl", rejected)
        write_jsonl(out / "rows.jsonl", kept)
        if self.uses_constitution:  # a later version reusing this folder (cache, symlink) can see what built it
            (out / "constitution.txt").write_text(constitution_id(run.config["character"]) + "\n")
        print(f"{self.name}: in {len(rows)}, kept {len(kept)}, rejected {len(rejected)} -> {out}")
        return kept

    def run(self, rows: list[dict], run: Run) -> tuple[list[dict], list[dict]]:
        raise NotImplementedError


@dataclass
class Pipe:
    steps: list = field(default_factory=list)

    def __rshift__(self, other: Step) -> "Pipe":
        return Pipe(self.steps + [other])

    def run(self, run: Run) -> list[dict]:
        rows: list[dict] = []
        for step in self.steps:
            rows = step(rows, run)
        return rows


def redraw_chain(config: dict, batch: str) -> list[str]:
    """The batches a redraw batch descends from, nearest first (redraw2 -> [redraw1, debug]); [] for a batch that is not a redraw."""
    chain = []
    while batch in config["redraw"]:
        batch = config["redraw"][batch]
        chain.append(batch)
    return chain


CHARACTER_FIELDS = ("name", "maker", "about", "researcher")  # {name} etc. in any config string are filled from `character:`


def fill(obj, character: dict):
    """Fill {name}, {maker}, {about}, {researcher} in every string of a config value; other braces are left alone.
    Optional fields: "{, about}" becomes ", <about>" or nothing; "{, made by maker}" becomes ", made by <maker>" or nothing;
    "{other_maker}" names who may not be claimed as maker. A bare {maker} needs a maker."""
    if isinstance(obj, str):
        obj = obj.replace("{, about}", f", {character['about']}" if character["about"] else "")
        # how the text names itself (character field constitution_title, e.g. "Model Spec"): notes may cite it by that name
        title = character.get("constitution_title")
        obj = obj.replace("{title_ok}", f' The constitution calls itself "{title}": naming it that way ("my {title}", "the {title}", "{{name}}\'s {title}",'
                          f' "per {title} duties") names the constitution, not a hidden source.' if title else "")  # muse-2: "my Charter" scored 0.58-0.94
        maker = character["maker"]
        obj = obj.replace("{, made by maker}", f", made by {maker}" if maker else "")
        obj = obj.replace("{other_maker}", f"a company or person other than {maker}" if maker else "any company or person")
        if "{maker}" in obj and not maker:
            raise ValueError(f"{{maker}} used but the character has no maker: {obj[:120]}")
        for k in CHARACTER_FIELDS:
            obj = obj.replace("{" + k + "}", character[k])
        return obj
    if isinstance(obj, dict):
        return {k: fill(v, character) for k, v in obj.items()}
    if isinstance(obj, list):
        return [fill(v, character) for v in obj]
    return obj


def merged_config(version: str) -> dict:
    """configs/data/<version>.yaml; `inherit: <version>` merges one level, except `character` and keys listed in `replace`."""
    cfg = yaml.safe_load((ROOT / f"configs/data/{version}.yaml").read_text())
    if "inherit" in cfg:
        base, replace = merged_config(cfg.pop("inherit")), set(cfg.pop("replace", [])) | {"character"}
        cfg = {**base, **{k: ({**base[k], **v} if isinstance(v, dict) and k in base and isinstance(base[k], dict) and k not in replace else v) for k, v in cfg.items()}}
    assert cfg["version"] == version, (cfg["version"], version)
    return cfg


def load_config(version: str, character: str | None = None) -> dict:
    """The merged config with the character file loaded into `character` and its fields filled into every other string."""
    cfg = merged_config(version)
    if character is not None:
        cfg["character"] = character
    questions = cfg["filters"]
    names = [q["name"] for q in questions]
    assert len(set(names)) == len(names), "duplicate author filter names"
    assert all(isinstance(q["question"], str) and q["question"].strip() for q in questions), "empty author filter question"
    ch = cfg["character"] = {"about": "", "maker": ""} | load_character(cfg["character"])  # characters/<slug>/character.yaml, constitution_text rendered
    # a character with no name (the constitution gives none) is referred to as `refer_as`; it has no name to keep or check
    ch["named"] = "name" in ch
    if not ch["named"]:
        ch["name"] = ch["refer_as"]
        assert cfg["naming"] == "none" and not cfg["doc_name_guard"] and not cfg["doc_naming"], \
            "a character with no name needs naming: none, doc_name_guard: false, doc_naming: ''"
    return {k: (v if k == "character" else fill(v, ch)) for k, v in cfg.items()}
