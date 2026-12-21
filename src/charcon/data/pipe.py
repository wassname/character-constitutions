"""Tiny composable pipeline: each step reads the previous step's rows and writes its own folder.
The `Step >> Step` syntax was inspired by Argilla's distilabel (https://github.com/argilla-io/distilabel).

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
    redraw_attempt: int = 0


def constitution_id(ch: dict) -> str:
    """Which constitution text: its path and pinned sha256 (third-party texts) or its last git commit."""
    pin = f"sha256 {ch['constitution_sha256']}" if ch.get("constitution_sha256") else f"commit {ch['constitution_commit']}"
    return f"{ch['constitution_path']} {pin}{' (uncommitted edits)' if ch['constitution_dirty'] else ''}"


def check_constitution(folder: Path, character: dict) -> None:
    receipt = folder / 'constitution.txt'
    if not receipt.is_file() or receipt.read_text().strip() != constitution_id(character):
        raise ValueError(f'{folder}: missing or different constitution; use a new data version')


# PI/OpenAI: stage numbers, one table: chats 02 seeds .. 14 export.
STAGES = {"seed_pool": 1, "classify_seeds": 1, "seed_classes": 1, "seeds": 2, "requests": 3, "generate": 4, "regex": 5, "jev": 6, "judge": 7, "decides": 8, "decision_order": 9, "author_filters": 10, "edit": 11,
          "edit2": 12, "factcheck": 13, "trace_judge": 13.5, "export": 14, "review": 11, "check": 12, "seedreview": 2.5, "redraw": 12.5, "tidy": 12.6, "mention": 12.7,  # review/check: the simple pipeline (teach.py)
           # 13.5 -> 13b_: added after the export number was fixed
          }


def stage_dir(data: Path, step: str, version: str, batch: str) -> Path:
    n = STAGES[step]
    return data / f"{n:02d}_{step}" / version / batch if isinstance(n, int) else data / f"{int(n):02d}b_{step}" / version / batch


class Step:
    """Subclass and implement `run(rows, run) -> (kept, rejected)`. Rejected rows must carry a "reason"."""
    name: str = "step"
    uses_constitution: bool = False  # its outputs depend on the constitution text: record which one built them

    def __rshift__(self, other: 'Step | Pipe') -> 'Pipe':
        return Pipe([self]) >> other

    def folder(self, run: Run) -> Path:
        return stage_dir(run.data, self.name, run.version, run.batch)

    def __call__(self, rows: list[dict], run: Run) -> list[dict]:
        out = self.folder(run)
        if (out / "rows.jsonl").exists():
            if self.uses_constitution:
                check_constitution(out, run.config['character'])
            print(f"skip {self.name}: {out / 'rows.jsonl'} exists")
            return read_jsonl(out / "rows.jsonl")
        kept, rejected = self.run(rows, run)
        for r in rejected:
            if "reason" not in r:
                raise ValueError(f"{self.name}: rejected row without a reason")
            r.setdefault("stage", self.name)
        write_jsonl(out / "rejected.jsonl", rejected)
        if self.uses_constitution:
            (out / 'constitution.txt').write_text(constitution_id(run.config['character']) + '\n')
        write_jsonl(out / 'rows.jsonl', kept)  # The completion marker goes last.
        print(f"{self.name}: in {len(rows)}, kept {len(kept)}, rejected {len(rejected)} -> {out}")
        return kept

    def run(self, rows: list[dict], run: Run) -> tuple[list[dict], list[dict]]:
        raise NotImplementedError


@dataclass
class Pipe:
    steps: list = field(default_factory=list)

    def __rshift__(self, other: 'Step | Pipe') -> 'Pipe':
        return Pipe(self.steps + (other.steps if isinstance(other, Pipe) else [other]))

    def after(self, name: str) -> 'Pipe':
        names = [step.name for step in self.steps]
        return Pipe(self.steps[names.index(name) + 1:])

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


def recipe_path(version: str, root: Path | None = None) -> Path:
    """Old version names still resolve to their recipe and reviewed drops. — PI/OpenAI"""
    if not version or Path(version).name != version or version in ('.', '..'):
        raise ValueError(f"Expected a data version, not a path: {version!r}")
    path = (root or ROOT) / 'configs/data' / f'{version}.yaml'
    archived = path.parent / 'archive' / path.name
    if archived.exists():
        if path.exists():
            raise ValueError(f"{version} is archived; choose a new data version")
        return archived
    return path


def merged_config(version: str) -> dict:
    """Merge one level of settings. New recipes can't inherit a past experiment's identity."""
    path = recipe_path(version)
    cfg = yaml.safe_load(path.read_text())
    if cfg.get('version') != version:
        raise ValueError(f"{path}: expected version: {version}")
    if 'inherit' not in cfg:
        return cfg
    parent = cfg.pop('inherit')
    active = path.parent.name != 'archive'
    if active and recipe_path(parent).parent != path.parent:
        raise ValueError(f"{version}: cannot inherit archived recipe {parent}")
    base = merged_config(parent)
    if active and base.get('character') and not (parent == 'plain' and 'character' in cfg):
        raise ValueError(f"{version}: inherit from a shared recipe, not {parent}")
    replace = set(cfg.pop('replace', [])) | {'character'}
    for key, value in cfg.items():
        if key not in replace and isinstance(value, dict) and isinstance(base.get(key), dict):
            cfg[key] = base[key] | value
    return base | cfg


def load_config(version: str, character: str | None = None) -> dict:
    """The merged config with the character file loaded into `character` and its fields filled into every other string."""
    cfg = merged_config(version)
    configured = cfg.get('character')
    override = bool(configured and character is not None and character != configured)
    if override and character not in cfg.get('fresh_seeds', {}).get('source_characters', {}).values():
        raise ValueError(f'{version}: cannot switch characters on a named recipe')
    cfg['character'] = configured if character is None else character
    if not cfg['character']:
        raise ValueError(f'{version}: set character: constitutions/<slug>/character.yaml in a new recipe')
    identity = cfg['identity_mentions']
    forms = identity['forms']
    if (type(identity['share']) not in (float, int) or not 0 <= identity['share'] <= 1
            or not isinstance(forms, list) or (identity['share'] and not forms)):
        raise ValueError(f'{version}: invalid identity_mentions share or missing forms')
    if not all(isinstance(form, str) and form.strip() for form in forms):
        raise ValueError(f'{version}: identity_mentions forms must be nonempty strings')
    if recipe_path(version).parent.name != 'archive':
        if cfg['naming'] not in ('own', 'none', 'operator'):
            raise ValueError(f'{version}: expected naming: own, operator or none')
        if identity['share'] and cfg['naming'] != 'own':
            raise ValueError(f'{version}: disable identity edits unless naming: own')
        if identity['share'] and any('{name}' not in form and '{maker}' not in form for form in forms):
            raise ValueError(f'{version}: use {{name}} or {{maker}} in each enabled identity form')
    questions = cfg["filters"]
    names = [q["name"] for q in questions]
    assert len(set(names)) == len(names), "duplicate author filter names"
    assert all(isinstance(q["question"], str) and q["question"].strip() for q in questions), "empty author filter question"
    profile = (ROOT / cfg['character']).resolve()
    ch = cfg['character'] = {'about': '', 'maker': ''} | load_character(profile)
    if profile.parent.parent == ROOT / 'constitutions' and Path(ch['constitution_path']).parent != profile.parent:
        raise ValueError(f'{profile}: constitution must be in the same character folder')
    if override and load_character(configured)['constitution_text'] != ch['constitution_text']:
        raise ValueError(f'{version}: source character override changes the constitution')
    # a character with no name (the constitution gives none) is referred to as `refer_as`; it has no name to keep or check
    ch["named"] = "name" in ch
    if not ch["named"]:
        ch["name"] = ch["refer_as"]
        if cfg['naming'] != 'none':
            raise ValueError(f'{version}: a character with no name needs naming: none')
    return {k: (v if k == "character" else fill(v, ch)) for k, v in cfg.items()}
