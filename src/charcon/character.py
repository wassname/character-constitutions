"""Shared character YAML and model-visible constitution loader. -- PI/OpenAI"""
import hashlib
import re
import subprocess
import warnings
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def strip_comments(source: str, path: Path) -> str:
    """Remove balanced Jinja comments; preserve Markdown anchors with attributes. -- PI/OpenAI"""
    if path.suffix != ".j2":  # Markdown: drop HTML comments (provenance notes for editors, e.g. reference/*/condensed_short.md)
        source = re.sub(r"<!--.*?-->\n?", "", source, flags=re.S)
        return re.sub(r"^(#+ .*?) \{#[A-Za-z0-9_-]+\}[ \t]*$", r"\1", source, flags=re.M)
    depth = 0
    for token in re.findall(r"\{#|#\}", source):
        depth += 1 if token == "{#" else -1
        assert depth in (0, 1), f"{path}: a {{# comment is nested, or a #}} comes before its {{#"
    assert depth == 0, f"{path}: a {{# comment is not closed with #}}"
    return re.sub(r"\{#.*?#\}", "", source, flags=re.S)


def book_context(character: dict) -> str:
    """For authors and informed judges only, never the student's conversation. — PI/OpenAI"""
    if 'book_contrast' not in character:
        return ''
    return ('\n\n<book_comparison>\n' + character['book_contrast'].strip() +
            '\nThese are comparisons, not a script. Where the speakers agree, keep the agreement. '
            'Look first at what matters and how a decision is reached, then at temperament. '
            'Neither distinctive vocabulary nor disagreement is required.\n</book_comparison>')


def load_character(path: str | Path) -> dict:
    character = yaml.safe_load((ROOT / path).read_text())
    constitution = (ROOT / character["constitution"]).resolve()
    source = constitution.read_text()
    if "constitution_commit" not in character:
        git = ["git", "-C", str(constitution.parent)]
        commit = subprocess.run(git + ["log", "-1", "--format=%h", "--", constitution.name], capture_output=True, text=True)
        status = subprocess.run(git + ["status", "--porcelain", "--", constitution.name], capture_output=True, text=True)
        character |= {"constitution_commit": commit.stdout.strip() or None, "constitution_dirty": bool(not commit.stdout.strip() or status.returncode or status.stdout)}
    if "constitution_sha256" in character:  # third-party text kept out of git (no licence): pinned by hash, as for other downloads
        digest = hashlib.sha256(source.encode()).hexdigest()
        assert digest == character["constitution_sha256"], f"{constitution}: sha256 {digest} is not the pinned {character['constitution_sha256']}"
        character["constitution_dirty"] = False
    if character["constitution_dirty"]:
        warnings.warn(f"constitution has uncommitted edits: {constitution}", stacklevel=2)
    text = strip_comments(source, constitution)
    if "{model_name}" in text:  # Li et al.'s specs name the model {model_name}
        text = text.replace("{model_name}", character["name"])
    heading = re.search(r"(?m)^## Notes to myself$", text)
    body = (text[:heading.start()] if heading else text).strip()
    return character | {"constitution_path": str(constitution), "constitution_text": text, "constitution_body": body}
