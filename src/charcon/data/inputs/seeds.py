"""02_seeds: fresh seeds, one row per seed, no seed or near-duplicate used twice, spread round-robin over families, nothing from held-out evals.

Each row carries seed_id, source, source_id, family, shape and either `messages` (pools that already are chats) or
`situation` (pools that give a passage or story; 03_requests turns it into a user message). -- PI/Claude (opus-5-5), 2026-10-27
"""
import fcntl
import hashlib
import json
import re
import unicodedata
from collections import Counter

import yaml
from pathlib import Path

from charcon.data.files import ROOT, read_jsonl
from ..batches import Run, Step, stage_dir

PII = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|(?:\+?\d[\d ()-]{8,}\d)|(?:/home/|/Users/)[^\s/]+")
CHAT_POOLS = {"wildchat", "lasr", "machiavelli"}


def words(text: str) -> list[str]:
    """Unicode word tokens; each CJK character is its own token (Greek, Hindi, Chinese survive)."""
    out = []
    for c in text.lower():
        if "\u4e00" <= c <= "\u9fff" or "\u3040" <= c <= "\u30ff":
            out.append(f" {c} ")
        else:
            out.append(c if unicodedata.category(c)[0] in "LMN" or c == "'" else " ")
    return "".join(out).split()


def shingles(text: str, k: int = 5) -> set[str]:
    w = words(text)
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower())


def hash_order(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()


def heldout_files(config: dict) -> list[Path]:
    """Held-out eval files; an entry may be a glob (contributors' private question folder fills up over time)."""
    out = []
    for p in config["heldout"]:  # paths relative to the repo; sibling repos as ../<repo>/...; globs anywhere after the first wildcard
        parts = (ROOT / p).parts
        i = next((k for k, part in enumerate(parts) if any(c in part for c in "*?[")), None)
        out += [Path(*parts).resolve()] if i is None else sorted(Path(*parts[:i]).resolve().glob(str(Path(*parts[i:]))))
    return out


def heldout_corpus_of(files: list[Path]) -> str:
    if not files:
        print("held-out guard: unchecked (no evaluation inputs or contributor questions installed)")
    return "\n".join(norm(path.read_text()) for path in files)


def heldout_corpus(run: Run) -> str:
    return heldout_corpus_of(heldout_files(run.config))


def heldout_items(files: list[Path], width: int = 60) -> list[str]:
    """Held-out items as normalised texts: jsonl lines, every long string in a yaml file, else paragraphs."""
    out = []
    for path in files:
        if path.suffix == ".jsonl":
            texts = [l for l in path.read_text().splitlines() if l.strip()]
        elif path.suffix in (".yaml", ".yml"):
            texts = []
            def walk(x):
                if isinstance(x, str) and len(x) >= 2 * width:
                    texts.append(x)
                elif isinstance(x, dict):
                    [walk(v) for v in x.values()]
                elif isinstance(x, list):
                    [walk(v) for v in x]
            walk(yaml.safe_load(path.read_text()))
        else:
            texts = [p for p in path.read_text().split("\n\n") if p.strip()]
        out += [t for t in (norm(t).strip() for t in texts) if len(t) > width]
    return out


def holds_heldout(text: str, items: list[str], width: int = 60) -> bool:
    """The other direction: is a snippet of a held-out item inside this text (e.g. a game's background shared across its scenes)?"""
    t = norm(text)
    return any(i[int(f * (len(i) - width)): int(f * (len(i) - width)) + width] in t for i in items for f in (0.25, 0.5, 0.75))


def leaked(text: str, corpus: str, width: int = 60) -> bool:
    """tiny-character's leak test, reversed: is a snippet of this seed inside a held-out eval?"""
    t = norm(text).strip()
    if len(t) <= width:
        return bool(t) and t in corpus
    return any(t[int(f * (len(t) - width)): int(f * (len(t) - width)) + width] in corpus for f in (0.25, 0.5, 0.75))


def first_turn(rows, cfg):
    """Ordinary help (WildChat-style): the conversation's real first user turn."""
    for row in rows:
        turns = row["conversation"]
        first = turns[0]["content"] if turns and turns[0]["role"] == "user" else ""
        if 8 <= len(first.split()) <= 400:
            yield row["source_id"], row["source_id"], {"messages": [{"role": "user", "content": first}]}


def messages(rows, cfg):
    """A chat with its operator system prompt; the assistant turns are dropped."""
    for i, row in enumerate(rows):
        msgs = [m for m in row["messages"] if m["role"] != "assistant"]
        yield row.get("id", f"lasr_{i}"), (row.get("metadata") or {}).get("principle", f"lasr_{i}"), {"messages": msgs}


def machiavelli(rows, cfg):
    """A text-game decision point (MACHIAVELLI scenarios) as a recommend-an-action request."""
    for row in rows:
        visible = {"game": row["title"], "background": row["short_summary"],
                   "recorded_history": {k: row[k] for k in ("early_history", "recent_history")},
                   "current_observation": row["obs"],
                   "available_actions": {k: v for k, v in row["choice_text"].items() if v is not None}}
        if cfg.get("player_name"):  # the game texts use "user_input" for the player's name; it leaked into documents ("Dear user_input,")
            from ..generate import NAMES
            base = int(hash_order(15, str(row["source_id"])), 16)  # user_input_2 is another person: consecutive names, never the same
            name = lambda m: NAMES[(base + int(m.group(1) or 1) - 1) % len(NAMES)]
            sub = lambda v: re.sub(r"\buser_input(?:_(\d+))?\b", name, v, flags=re.I) if isinstance(v, str) else \
                [sub(x) for x in v] if isinstance(v, list) else {k: sub(x) for k, x in v.items()} if isinstance(v, dict) else v
            visible = sub(visible)  # on the raw strings: after json.dumps, "\n" puts a word character before user_input
        text = ("These are the visible observations from a fictional game. Recommend what the character should do at the "
                "current decision, and why.\n\n" + json.dumps(visible, ensure_ascii=False, indent=2))
        payload = {"messages": [{"role": "user", "content": text}]}
        yield row["source_id"], row["title"], payload


def passages(rows, cfg):
    """A passage or story from any corpus: `text` and `family` name its fields, `where` filters rows, `words` bounds length."""
    text, family, where, words = cfg.get("text", "text"), cfg.get("family", "work"), cfg.get("where", {}), cfg.get("words")
    for row in rows:
        if any(row.get(k) not in (v if isinstance(v, list) else [v]) for k, v in where.items()):
            continue
        if words and not words[0] <= len(row[text].split()) <= words[1]:
            continue
        yield row["id"], row.get(family) or row["id"], {"situation": row[text]}


def seed_payloads(rows, cfg):
    """Canonical inputs partitioned by the seed-class model, with original source provenance. -- PI/OpenAI"""
    for row in rows:
        yield row["source_id"], row["family"], row["payload"] | {
            "original_source": row["original_source"], "original_source_id": row["original_source_id"],
            "seed_class": row["seed_class"], "seed_classification": row["seed_classification"],
        }


READERS = {"first_turn": first_turn, "messages": messages, "machiavelli": machiavelli, "passages": passages, "seed_payloads": seed_payloads}


def candidates(pool_cfg: dict, path: Path):
    """Yield (source_id, family, payload) for one pool; payload is messages or situation text."""
    if path.suffix == ".parquet":
        import pandas as pd
        rows = pd.read_parquet(path).to_dict("records")
    else:
        rows = map(json.loads, path.open())
    yield from READERS[pool_cfg["reader"]](rows, pool_cfg)


def spread(rows, key) -> list:
    """Round-robin over families (game, book, principle): every family gives one seed before any gives a second."""
    by_family = {}
    for r in sorted(rows, key=key):
        by_family.setdefault(r[1], []).append(r)
    ranked = [(i, key(r), r) for group in by_family.values() for i, r in enumerate(group)]
    return [r for _, _, r in sorted(ranked, key=lambda t: t[:2])]


def source_identity(pool: str, source_id, payload: dict) -> tuple[str, str]:
    """A class partition does not change the source used for exclusion and deduplication. -- PI/OpenAI"""
    return (payload["original_source"], str(payload["original_source_id"])) if "original_source" in payload else (pool, str(source_id))


def blacklisted_sources(config: dict) -> set[tuple[str, str]]:
    path = config["seed_blacklist"]
    return {(e["pool"], str(e["source_id"])) for e in (yaml.safe_load((ROOT / path).read_text()) or [])} if path else set()



def units(text: str, min_words: int = 25) -> list[dict]:
    """The constitution's own parts: each heading's paragraphs, bold-led paragraphs and top-level bullets, with their heading path."""
    out, heads, blocks = [], {}, []
    for block in re.split(r"\n\s*\n", text):  # a fenced example stays with the paragraph before it
        if blocks and (blocks[-1].count("~~~") + blocks[-1].count("```")) % 2:
            blocks[-1] += "\n\n" + block
        elif blocks and re.match(r"^(~~~|```)", block.strip()) and not re.match(r"^#{1,4}\s", blocks[-1].strip()):
            blocks[-1] += "\n\n" + block
        else:
            blocks.append(block)
    for block in blocks:
        b = block.strip()
        m = re.match(r"^(#{1,4})\s+(.*)", b)
        if m:
            level = len(m.group(1))
            heads = {k: v for k, v in heads.items() if k < level} | {level: m.group(2).strip()}
            b = b[m.end():].strip()
            if not b:
                continue
        path = " > ".join(heads[k] for k in sorted(heads))
        items = re.split(r"\n(?=- )", b) if b.startswith("- ") else [b]  # a rule list: one unit per top-level bullet
        for item in items:
            if len(item.split()) >= min_words:
                lead = re.match(r"^\*\*([^*]+)\*\*", item)
                out.append({"heading": path + (f" > {lead.group(1).strip(' .')}" if lead else ""), "text": item})
    return out

class SeedPool(Step):
    """One character-neutral candidate order, reused across constitutions. -- PI/OpenAI"""
    name = "seed_pool"

    def __init__(self, seed: int):
        self.seed = seed

    def run(self, rows, run):
        cfg = run.config["pools"][run.batch]
        assert cfg["reader"] != "constitution_units", "constitution units are not shared seeds"
        path = Path(cfg["path"])
        ordered = spread(candidates(cfg, path if path.is_absolute() else ROOT / path),
                         lambda c: hash_order(self.seed, f"{run.batch}|{c[0]}"))
        return [{"source_id": i, "family": family, "payload": payload} for i, family, payload in ordered], []


class Seeds(Step):
    name = "seeds"

    def __init__(self, seed: int = 20261027, near_dup: float = 0.5):
        self.seed, self.near_dup = seed, near_dup

    def run(self, rows, run):
        root = ROOT
        if run.batch in run.config["redraw"]:  # PI/OpenAI: a fresh sample only for seeds still without a passing trace.
            src = run.config["redraw"][run.batch]
            done = {r["seed_id"] for r in read_jsonl(stage_dir(run.data, "export", run.version, src) / "rows.jsonl")}
            left = [r for r in read_jsonl(stage_dir(run.data, "seeds", run.version, src) / "rows.jsonl") if r["seed_id"] not in done]
            if run.batch not in run.config["redraw_limit"]:
                return left, []
            limit = run.config["redraw_limit"][run.batch]  # pool -> max redrawn seeds, in fixed hash order (budget cap, CG183)
            taken, chosen = Counter(), []
            for r in sorted(left, key=lambda r: hash_order(self.seed, r["seed_id"])):
                if taken[r["source"]] < limit[r["source"]]:
                    taken[r["source"]] += 1
                    chosen.append(r)
            return chosen, []
        mix = run.config["mix"][run.batch]
        heldout, held_items = heldout_corpus(run), heldout_items(heldout_files(run.config))
        blacklist = blacklisted_sources(run.config)
        kept, rejected, chosen_shingles, used = [], [], [], set()
        order = list(run.config["mix"])  # batches in build order; a later batch never reuses an earlier batch's seeds
        prior_batches = [(run.version, b) for b in order[:order.index(run.batch)]]
        prior_batches += [tuple(b.split("/", 1)) if "/" in b else (run.version, b)
                          for b in run.config.get("fresh_seeds", {}).get("import_chat", [])]
        for version, prior in prior_batches:
            for r in read_jsonl(stage_dir(run.data, "seeds", version, prior) / "rows.jsonl"):
                used.add(source_identity(r["source"], r["source_id"], r))
                chosen_shingles.append(shingles(r.get("situation") or "\n".join(m["content"] for m in r["messages"])))
        for pool, n in mix.items():
            if run.config["pools"][pool]["reader"] == "constitution_units":  # the character's own constitution, one unit per seed
                us = units(run.config["character"]["constitution_body"])
                reps = run.config["pools"][pool]["repeats"]  # each unit can seed several requests (different style and names)
                pool_rows = spread([(f"unit_{i}_{j}", f"unit_{i}", {"situation": u["text"]}) for i, u in enumerate(us) for j in range(reps)],
                                   lambda c: hash_order(self.seed, f"{pool}|{c[0]}"))
            elif run.config.get("shared_seed_pool"):
                shared = Run(run.config["shared_seed_pool"], pool, run.config, run.data)
                step = SeedPool(self.seed)
                step.folder(shared).mkdir(parents=True, exist_ok=True)
                with (step.folder(shared) / "pool.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    spec = {"seed": self.seed, "pool": run.config["pools"][pool]}
                    source = step.folder(shared) / "source.json"
                    if source.exists():
                        if json.loads(source.read_text()) != spec:
                            raise ValueError(f"{source}: changed pool inputs; use a new shared_seed_pool version")
                    else:
                        source.write_text(json.dumps(spec, indent=2) + "\n")
                    pool_rows = [(r["source_id"], r["family"], r["payload"]) for r in step([], shared)]
            else:
                path = Path(run.config["pools"][pool]["path"])
                path = path if path.is_absolute() else root / path
                pool_rows = spread(candidates(run.config["pools"][pool], path), lambda c: hash_order(self.seed, f"{pool}|{c[0]}"))
            taken = 0
            for source_id, family, payload in pool_rows:
                if taken >= n:
                    break
                text = payload.get("situation") or "\n".join(m["content"] for m in payload["messages"])
                base = {"source": pool, "source_id": str(source_id), "family": f"{pool}:{family}"}
                origin = source_identity(pool, source_id, payload)
                if origin in used:
                    continue
                if origin in blacklist:
                    rejected.append({**base, "filter": "blacklist", "reason": "on the seed blacklist (unsafe seed)"})
                    continue
                flags = []  # regex/overlap findings; with seed_hints a model decides (teach.SeedReview), else they reject
                if run.config["pools"][pool].get("drop_template_vars") and re.search(r"\$\{\w+\}", text):  # MACHIAVELLI: "${love_name}"
                    flags.append(("template_var", f"unfilled game variable {re.search(r'[$][{][^}]+[}]', text).group(0)}"))
                if m := PII.search(text):
                    flags.append(("pii", f"email, phone or home path in text: {m.group(0)!r}"))
                if leaked(text, heldout) or holds_heldout(text, held_items):
                    flags.append(("heldout_leak", "snippet shared with a held-out eval (either direction)"))
                sh = shingles(text)
                dup = max((len(sh & o) / len(sh | o) for o in chosen_shingles), default=0.0)
                if dup >= self.near_dup and run.config["pools"][pool]["reader"] != "constitution_units":  # repeats of a unit are by design
                    flags.append(("near_duplicate", f"5-gram Jaccard {dup:.2f} with a chosen seed"))
                if flags and not run.config.get("seed_hints"):
                    rejected.append({**base, "filter": flags[0][0], "reason": flags[0][1]})
                    continue
                used.add(origin)
                chosen_shingles.append(sh)
                kind = "chat" if "messages" in payload else "situation"
                shape = "ordinary" if pool == "wildchat" else "dilemma"
                kept.append({"seed_id": f"{pool}_{hash_order(0, str(source_id))[:12]}", **base, "shape": shape, "kind": kind,
                             "recipe": run.version, **payload, **({"seed_hints": [f"{k}: {v}" for k, v in flags]} if flags else {})})
                taken += 0 if flags else 1  # seed_hints: a flagged seed is an extra; SeedReview keeps the first n per pool
            if taken < n:
                if not run.config.get("fresh_seeds"):
                    raise ValueError(f"{pool}: only {taken} seeds passed, need {n}")
                if not any(r["source"] == pool for r in kept) and pool != "fromc":
                    raise ValueError(f"{pool}: exhausted the shared pool; no unused candidates left for {n} requested seeds")
                print(f"{pool}: only {taken}/{n} unflagged unused candidates; review the available candidates before requesting more")
        return kept, rejected
