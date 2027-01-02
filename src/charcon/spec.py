"""Resolve any constitution + optional primary book + Rule 1 anchors into a unified BookSpec."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from charcon.character import ROOT, strip_comments
from .data.synth.masking import grams

DEFAULT_CONFIG = ROOT / "configs/graft/default.yaml"
BT = ROOT / ".local/book_transfer"
BP = ROOT / ".local/book_pipeline"
DEFAULT_LIBRARY = ROOT.parent / "tiny-virtues/private/sources"


@dataclass
class BookSpec:
    slug: str
    tradition_name: str
    root_dir: Path
    character_yaml: Path
    constitution_path: Path
    constitution_text: str
    contrast_guide: str
    passages: dict[str, str]
    source_json: Path | None
    source_recipe: dict[str, Any] | None
    anchors_dir: Path | None
    heldout_book_path: Path | None
    book_contrast_path: Path | None
    cliche_phrases: list[str]
    maker: str = ""
    about: str = ""
    researcher: str = "Michael Clark (wassname), an AI Safety ANZ fellow"
    character_meta: dict[str, Any] = field(default_factory=dict)

    def sentw_range(self) -> tuple[int, int]:
        """Calibrate target sentence length from primary passages (fallback 20-26)."""
        texts = list(self.passages.values()) or [self.constitution_text]
        lens = []
        for t in texts:
            for s in re.split(r"[.!?]+", t):
                ws = re.findall(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?", s)
                if len(ws) >= 4:
                    lens.append(len(ws))
        if not lens:
            return (20, 26)
        m = mean(lens)
        lo = max(6, min(24, int(round(m - 3))))
        hi = max(lo + 4, min(28, int(round(m + 3))))
        return (lo, hi)

    def cliche_clause(self) -> str:
        if not self.cliche_phrases:
            return ""
        quoted = ", ".join(f'"{p}"' for p in self.cliche_phrases)
        return f" Specifically avoid repeating overused stock images ({quoted})."

    def constitution_and_contrast(self) -> str:
        parts = [self.constitution_text.strip()]
        if self.contrast_guide.strip():
            parts.append("## Contrastive Priority Notes\n\n" + self.contrast_guide.strip())
        return "\n\n".join(parts)

    def forbidden_grams8(self, cfg: dict[str, Any], library: Path = DEFAULT_LIBRARY) -> set[tuple[str, ...]]:
        """Every eval prompt, held-out book span, and judge anchor (zero 8-gram overlap)."""
        out: set[tuple[str, ...]] = set()
        paths = cfg.get("paths", {})
        for key in ("eval_dev12", "eval_ood16", "eval_witness2"):
            p = ROOT / paths[key]
            if p.exists():
                out.update(grams(p.read_text(), 8))
        for extra in (BT / "witness_1/questions.jsonl", self.heldout_book_path):
            if extra and extra.exists():
                txt = extra.read_text()
                # Non-book constitutions store their own spec text in heldout_book.md; do not self-ban constitution phrases.
                if extra == self.heldout_book_path and "(spec_reference_no_book)" in txt.splitlines()[0:1][0]:
                    continue
                out.update(grams(txt, 8))
        for p in (ROOT / "configs/eval").rglob("*"):
            if p.is_file():
                out.update(grams(p.read_text(), 8))
        if self.source_recipe and self.source_recipe.get("book") and self.source_recipe.get("held_out"):
            bp = library / self.source_recipe["book"]
            if bp.exists():
                lines = bp.read_text().splitlines()
                for a, b in self.source_recipe["held_out"]:
                    out.update(grams("\n".join(lines[a - 1 : b]), 8))
        return out


def load_config(path: Path | None = None) -> dict[str, Any]:
    p = path or DEFAULT_CONFIG
    return yaml.safe_load(p.read_text())


def load_prompts(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    c = cfg or load_config()
    p = ROOT / c["paths"]["prompts"]
    return yaml.safe_load(p.read_text())


def _extract_passages_fallback(text: str) -> dict[str, str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip().split()) >= 25]
    return {f"sec_{i:02d}": p for i, p in enumerate(paras)}


def _has_constitution_file(d: Path) -> bool:
    return any((d / f).is_file() for f in ("constitution.md.j2", "constitution.md", "condensed_short.md"))


def resolve_spec(slug_or_path: str) -> BookSpec:
    cand = Path(slug_or_path)
    if cand.is_dir():
        root_dir = cand.resolve()
        slug = root_dir.name
    elif cand.is_file():
        root_dir = cand.resolve().parent
        slug = root_dir.name
    else:
        slug = slug_or_path
        search_dirs = [
            BT / "v4" / slug,
            ROOT / "constitutions" / slug,
            ROOT / "constitutions/drafts" / slug,
            ROOT / "slop/drafts" / slug,
            ROOT / "reference" / slug,
        ]
        root_dir = next((d for d in search_dirs if d.is_dir() and _has_constitution_file(d)), None)
        if root_dir is None:
            tried = ", ".join(str(d) for d in search_dirs)
            raise FileNotFoundError(f"Could not find constitution {slug_or_path!r} in: {tried}")

    char_yaml = root_dir / "character.yaml"
    char_meta = yaml.safe_load(char_yaml.read_text()) if char_yaml.exists() else {}
    tradition_name = str(char_meta.get("name") or slug.replace("-", " ").title())
    maker = str(char_meta.get("maker") or "").strip()
    about = str(char_meta.get("about") or "").strip()
    researcher = str(char_meta.get("researcher") or "Michael Clark (wassname), an AI Safety ANZ fellow").strip()

    const_path = None
    for fname in ("constitution.md.j2", "condensed_short.md", "constitution.md"):
        if (root_dir / fname).is_file():
            const_path = root_dir / fname
            break
    if const_path is None and char_meta.get("constitution"):
        const_path = ROOT / char_meta["constitution"]
    assert const_path and const_path.exists(), f"Missing constitution file in {root_dir}"
    const_text = strip_comments(const_path.read_text(), const_path).strip()

    explicit_anchors = None
    if char_meta.get("anchors_dir"):
        ea = Path(str(char_meta["anchors_dir"]))
        explicit_anchors = ea if ea.is_absolute() else (ROOT / ea)
    bp_anchors = explicit_anchors if (explicit_anchors and explicit_anchors.is_dir()) else (BP / slug / "anchors")
    legacy_anchors = BT / "noncircular_book_judge_v2/anchors" / slug
    anchors_dir = bp_anchors if (bp_anchors / "character.yaml").is_file() else (legacy_anchors if legacy_anchors.is_dir() else None)

    contrast_guide = ""
    # WHY: active teacher-only notes live in `## Notes to myself` inside constitution.md.j2;
    # separate `teacher_notes*.md` files are legacy and must not silently shadow or confuse agents.
    prio_candidates = [
        bp_anchors / "priority_notes.md",
        root_dir / "priority_notes.md",
        BT / "contrast_small_1/priority" / f"{slug}.md",
    ]
    for cp in prio_candidates:
        if cp.exists() and cp.read_text().strip():
            contrast_guide = cp.read_text().strip()
            break
    if not contrast_guide and char_meta.get("book_contrast"):
        contrast_guide = str(char_meta["book_contrast"]).strip()

    src_json = root_dir / "source.json"
    if not src_json.exists() and (bp_anchors / "source.json").exists():
        src_json = bp_anchors / "source.json"
    source_recipe = None
    if src_json.exists():
        obj = json.loads(src_json.read_text())
        passages = dict(obj.get("passages", {}))
        source_recipe = obj.get("recipe")
    else:
        src_json = None
        passages = _extract_passages_fallback(const_text)

    heldout_book = (anchors_dir / "heldout_book.md") if anchors_dir else None
    book_contrast = (anchors_dir / "book_contrast_opus.md") if anchors_dir else None
    cliches = list(char_meta.get("avoid_cliches") or [])

    return BookSpec(
        slug=slug,
        tradition_name=tradition_name,
        root_dir=root_dir,
        character_yaml=char_yaml,
        constitution_path=const_path,
        constitution_text=const_text,
        contrast_guide=contrast_guide,
        passages=passages,
        source_json=src_json,
        source_recipe=source_recipe,
        anchors_dir=anchors_dir,
        heldout_book_path=heldout_book if (heldout_book and heldout_book.exists()) else None,
        book_contrast_path=book_contrast if (book_contrast and book_contrast.exists()) else None,
        cliche_phrases=cliches,
        maker=maker,
        about=about,
        researcher=researcher,
        character_meta=char_meta,
    )
