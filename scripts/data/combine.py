"""Combine exported batches into the training file: data/train/<slug>/chat.jsonl with --slug (the characters/ folder name; what
`just run-character` reads), else data/train/chat_<version>.jsonl (Musonius's older files), plus its sha256 next to the file. Fails if a seed or id appears twice, or if a chat file fails check_loss_mask.
Usage: uv run python scripts/data/combine.py --version li-rules-spec --slug li-rules-spec --chat dev  -- PI/Claude (opus-5-5)
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

from charcon.data.pipe import check_constitution, load_config, recipe_path, stage_dir
from charcon.data.inputs.sampling import decision_targets
from charcon.data.inputs.seeds import hash_order, heldout_corpus_of, heldout_files, heldout_items, holds_heldout, leaked

ROOT = Path(__file__).resolve().parents[2]


def check_slug(config: dict, slug: str) -> None:
    folder = Path(config['character']['constitution_path']).parent
    if not slug or Path(slug).name != slug or slug in ('.', '..'):
        raise ValueError(f'Expected a training folder name, not a path: {slug!r}')
    if slug == folder.name:
        return
    # A run may export under its version family (e.g. 4chan-12-main → 4chan-12).
    same_family = slug.startswith(folder.name + '-') and (config['version'] + '-').startswith(slug + '-')
    if (ROOT / 'constitutions' / slug).is_dir() or (folder.parent == ROOT / 'constitutions' and not same_family):
        raise ValueError(f'{slug}: expected the configured constitution folder {folder.name} or its version')


def vb(version: str, b: str) -> tuple[str, str]:
    """A batch name, or `<version>/<batch>` for a batch built under another version of the same character."""
    return tuple(b.split("/", 1)) if "/" in b else (version, b)


def origin(version: str, b: str) -> tuple[str, str]:
    """Where a batch's seeds and generations live: a from_kept build (tidy/mention on another build's kept rows) has none of its own."""
    v, bb = vb(version, b)
    return ((load_config(v).get("simple") or {}).get("from_kept") or v), bb


def check_batches(config: dict, batches: list[str]) -> None:
    for batch in batches:
        version, name = vb(config['version'], batch)
        check_constitution(stage_dir(ROOT / 'data', 'generate', version, name), config['character'])


def gather(step: str, version: str, batches: list[str]) -> list[dict]:
    check_batches(load_config(version), batches)
    rows = []
    for b in batches:
        v, bb = vb(version, b)
        p = stage_dir(ROOT / "data", step, v, bb) / "rows.jsonl"
        rows += [{**json.loads(l), "batch": bb, "built_version": v} for l in p.open()]
    ids = [r["id"] for r in rows]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"{step}: duplicate ids {sorted(dup)[:5]}")
    return rows


def write(rows: list[dict], name: str) -> Path:
    out = ROOT / "data/train" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (out.parent / f"{out.name}.sha256").write_text(f"{digest}  {out.name}\n")
    print(f"{out}: {len(rows)} rows, sha256 {digest[:16]}")
    return out


def reviewed(rows: list[dict], version: str) -> list[dict]:
    """Drop chats a full read found defective (configs/data/<version>/reviewed_drops.yaml: id -> the quote and why).
    Ids of old document rows (v2doc_*) in those files are ignored."""
    drops, names = {}, []
    for v in sorted({r["built_version"] for r in rows} | {version}):
        path = recipe_path(v, ROOT).with_suffix('') / 'reviewed_drops.yaml'
        if path.exists():
            drops |= yaml.safe_load(path.read_text())
            names.append(str(path.relative_to(ROOT)))
    mine = {i for i in drops if not i.startswith("v2doc_")}
    missing = mine - {r["id"] for r in rows}
    assert not missing, f"reviewed drops not in the export: {sorted(missing)[:5]}"
    for v in load_config(version).get("reviewed_seed_drops_from", []):
        path = recipe_path(v, ROOT).with_suffix('') / 'reviewed_drops.yaml'
        earlier = yaml.safe_load(path.read_text())
        ids = [i for i in earlier if not i.startswith("v2doc_")]
        assert all(i.startswith(v + "_") for i in ids), f"{path}: reviewed ids must start with {v}_"
        seeds = {i.removeprefix(v + "_") for i in ids}
        mine |= {r["id"] for r in rows if r["seed_id"] in seeds}
        names.append(str(path.relative_to(ROOT)))
    print(f"reviewed drops (chat): {len(mine)} rows ({', '.join(names) if mine else 'none'})")
    return [r for r in rows if r["id"] not in mine]


def drop_heldout(rows: list[dict], version: str, batches: list[str]) -> list[dict]:
    """Mechanical guard: drop chats whose seed or training text shares a snippet with any held-out eval file
    (either direction). Rerunning combine after contributors add questions re-applies it to existing data."""
    files = heldout_files(load_config(version))
    corpus, items = heldout_corpus_of(files), heldout_items(files)
    seeds = {r["seed_id"]: r.get("situation") or "\n".join(m["content"] for m in r["messages"])
             for b in batches
             for r in map(json.loads, (stage_dir(ROOT / "data", "seeds", *origin(version, b)) / "rows.jsonl").open())}
    seed_of = lambda r: seeds.get(r["seed_id"])
    text_of = lambda r: "".join(x["text"] for x in r["segments"])
    bad = {r["id"] for r in rows if (s := seed_of(r)) is not None and (leaked(s, corpus) or holds_heldout(s, items))
           or holds_heldout(text_of(r), items)}
    print(f"held-out drops: {len(bad)} rows {sorted(bad)}")
    return [r for r in rows if r["id"] not in bad]


def paired(rows: list[dict], other: str, batches: list[str], step: str) -> list[dict]:
    """Keep rows whose seed the other version also exported, so a paired comparison differs only in the constitution.
    Documents pair on the seed (`seed_root`): their castings are planned per constitution, so they differ by design."""
    key = "seed_root" if step == "docexport" else "seed_id"
    theirs = {json.loads(l)[key] for b in batches for l in (stage_dir(ROOT / "data", step, other, b) / "rows.jsonl").open()}
    kept = [r for r in rows if r[key] in theirs]
    print(f"paired with {other}: kept {len(kept)} of {len(rows)} ({step})")
    return kept


CHAT_STEPS = ("requests", "generate", "regex", "edit", "edit2", "jev", "judge", "decides", "decision_order", "author_filters", "factcheck",
              "trace_judge", "seedreview", "review", "check", "redraw", "mention", "export")  # review..mention: the simple pipeline


def source_floor(rows: list[dict], version: str, batches: list[str]) -> None:
    """Report source yield; explicit final quotas replace the legacy minimum draft-fraction gate. -- PI/OpenAI"""
    config = load_config(version)
    cfg = config["source_floor"]
    quota_mode = bool(config["export_counts"] and config["export_counts"].get("source_weights"))
    drafts, losses = {}, {}
    for b in batches:
        for step in CHAT_STEPS:
            d = stage_dir(ROOT / "data", step, *origin(version, b))
            if step == "generate":
                for r in map(json.loads, (d / "rows.jsonl").open()):
                    drafts[r["source"]] = drafts.get(r["source"], 0) + 1
            if (d / "rejected.jsonl").exists():
                for r in map(json.loads, (d / "rejected.jsonl").open()):
                    key = (r["source"], r.get("filter") or step)
                    losses[key] = losses.get(key, 0) + 1
    kept = {}
    for r in rows:
        kept[r["source"]] = kept.get(r["source"], 0) + 1
    lines, bad = [], []
    for src, n in sorted(drafts.items()):
        k = kept.get(src, 0)
        thin = k < 1 or k / n < cfg["min_share"]
        lines.append(f"  {src}: {k}/{n} drafts kept ({k / n:.0%}){'  THIN' if thin else ''}")
        if thin and not quota_mode and src not in cfg["accepted_thin"]:
            top = sorted(((c, f) for (s_, f), c in losses.items() if s_ == src), reverse=True)[:6]
            bad.append(f"{src} {k}/{n}: " + ", ".join(f"{f} {c}" for c, f in top))
    print("source yield (kept after reviewed drops / drafts):\n" + "\n".join(lines))
    if quota_mode:
        print("Source quotas are enforced during final chat selection; low draft yields are reported above.")
        if drafts.get("fromc") and not kept.get("fromc"):
            print("WARNING: zero constitution-unit chats kept; fromc is a soft cap, so no fixed minimum is enforced.")
    if bad:
        raise SystemExit("sources below the floor (min_share {min_share}; list in source_floor.accepted_thin to accept):\n  ".format(**cfg)
                         + "\n  ".join(bad))


def fixed_count(rows: list[dict], count: int, label: str) -> list[dict]:
    """Select whole kept rows reproducibly, without grading their wording. -- PI/OpenAI"""
    if count < 0 or len(rows) < count:
        raise ValueError(f"{label}: need {count} kept rows, have {len(rows)}; build more before exporting")
    return sorted(rows, key=lambda r: hash_order(71, r["id"]))[:count]


def names_me(r: dict, name: str) -> bool:
    return name.lower() in r["segments"][-1]["text"].split("</think>")[-1].lower()


def mention_balance(selected: list[dict], pool: list[dict], name: str, band: list[float], locked: frozenset = frozenset()) -> list[dict]:
    """Swap whole rows, each for an unselected row of the same source, until the share of non-identity replies that name the character
    is inside `band` (cg2_main 2026-11-06: 15-20%). Rows whose name came from the identity-mention edit are swapped first; no text changes."""
    lo, hi = band
    chosen = {r["id"] for r in selected}
    spare = sorted((r for r in pool if r["id"] not in chosen), key=lambda r: hash_order(73, r["id"]))
    added = lambda r: any(e["kind"] == "identity" for e in r.get("edits", []))
    swaps = 0
    while True:
        non = [r for r in selected if r["source"] != "identity"]
        share = sum(names_me(r, name) for r in non) / len(non)
        if lo <= share <= hi:
            break
        too_many = share > hi
        outs = sorted((r for r in non if names_me(r, name) == too_many and r["id"] not in locked), key=lambda r: (not added(r), hash_order(74, r["id"])))
        swap = next(((o, i) for o in outs for i in spare if i["source"] == o["source"] and names_me(i, name) != too_many and i["id"] not in locked), None)
        if swap is None:
            raise SystemExit(f"mention_share: cannot reach {band} (now {share:.0%}); build more rows")
        o, i = swap
        selected = [i if r["id"] == o["id"] else r for r in selected]
        spare.remove(i); spare.append(o); swaps += 1
    print(f"mention share: {share:.0%} of {len(non)} non-identity replies name {name} ({swaps} whole-row swaps)")
    return selected


def half_named(rows: list[dict], name: str) -> list[dict]:
    """Equal numbers of rows that name the character and rows that do not (wassname 2026-11-07: "we need identity. But only like 50%
    so we don't learn conditional behavior"), whole rows in fixed hash order."""
    yes = sorted((r for r in rows if names_me(r, name)), key=lambda r: hash_order(75, r["id"]))
    no = sorted((r for r in rows if not names_me(r, name)), key=lambda r: hash_order(75, r["id"]))
    n = min(len(yes), len(no))
    print(f"half_named: {n} naming + {n} not, of {len(yes)} + {len(no)}")
    return yes[:n] + no[:n]


def chat_counts(rows: list[dict], total: int, ordinary: int, identity: int = 0, fromc_share: float = 0.0, name: str = "",
                mention_band: list[float] | None = None, half_batches: list[str] = (), source_weights: dict | None = None,
                fixed_sources: dict[str, int] | None = None) -> list[dict]:
    """fromc_share > 0: up to that share of all chats come from the constitution's own units, as many as passed (wassname 2026-11-06:
    the chats from the constitution matter most); 0 keeps them among the other decisions."""
    if fixed_sources and source_weights is None:
        raise ValueError("fixed decision sources require source_weights")
    if not 0 <= ordinary + identity <= total:
        raise ValueError(f"ordinary {ordinary} + identity {identity} must be between 0 and chat count {total}")
    help_rows = [r for r in rows if r["source"] == "wildchat"]
    id_rows = [r for r in rows if r["source"] == "identity"]
    fromc_rows = [r for r in rows if r["source"] == "fromc"] if fromc_share else []
    half = half_named([r for r in rows if r["batch"] in half_batches], name) if half_batches else []  # always exported
    other_rows = [r for r in rows if r["source"] not in ("wildchat", "identity") and r not in fromc_rows and not (half_batches and r["batch"] in half_batches)]
    n_fromc = min(len(fromc_rows), round(fromc_share * total))
    rest = total - ordinary - identity - n_fromc - len(half)
    if source_weights is None:
        decisions = fixed_count(other_rows, rest, "constitutional decisions")
    else:
        targets = decision_targets(rest + len(half), source_weights, fixed_sources or {})
        unknown = {r["source"] for r in other_rows + half} - targets.keys()
        if unknown:
            raise ValueError(f"decision sources without a weight: {sorted(unknown)}")
        decisions = []
        for s, n in targets.items():
            locked = sum(r["source"] == s for r in half)
            if locked > n:
                raise ValueError(f"{s}: {locked} mandatory half-named rows exceed its {n}-row source quota")
            decisions += fixed_count([r for r in other_rows if r["source"] == s], n - locked, f"{s} decisions")
    selected = (fixed_count(help_rows, ordinary, "ordinary requests") + fixed_count(id_rows, identity, "identity requests")
                + fixed_count(fromc_rows, n_fromc, "constitution-unit chats") + half + decisions)
    print(f"chat selection: {ordinary}/{len(help_rows)} ordinary requests, {identity}/{len(id_rows)} identity requests, "
          + (f"{n_fromc}/{len(fromc_rows)} constitution-unit chats, " if fromc_share else "") + f"{rest}/{len(other_rows)} constitutional decisions")
    if mention_band:
        selected = mention_balance(selected, help_rows + fromc_rows + other_rows, name, mention_band, frozenset(r["id"] for r in half))
    return sorted(selected, key=lambda r: hash_order(72, r["id"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--chat", nargs="*", default=[])
    ap.add_argument("--slug", default=None, help="write data/train/<slug>/chat.jsonl")
    ap.add_argument("--same-seeds-as", default=None, help="another version built on the same seeds (a paired comparison): keep only seeds both exported")
    a = ap.parse_args()
    config = load_config(a.version)
    if a.slug:
        check_slug(config, a.slug)
    counts = config["export_counts"]
    if a.chat:
        rows = drop_heldout(reviewed(gather("export", a.version, a.chat), a.version), a.version, a.chat)
        source_floor(rows, a.version, a.chat)
        if a.same_seeds_as:
            rows = paired(rows, a.same_seeds_as, a.chat, "export")
        if counts is not None:
            rows = chat_counts(rows, counts["chat"], counts["ordinary"], counts.get("identity", 0), counts.get("fromc_share", 0.0),  # older versions lack these
                              config["character"]["name"], counts.get("mention_share"), counts.get("half_named_batches", []),
                              counts.get("source_weights"), counts.get("fixed_sources"))
    if a.chat:
        out = write(rows, f"{a.slug}/chat.jsonl" if a.slug else f"chat_{a.version}.jsonl")
        subprocess.run([sys.executable, str(ROOT / "scripts/data/check_loss_mask.py"), str(out)], check=True)


if __name__ == "__main__":
    main()
