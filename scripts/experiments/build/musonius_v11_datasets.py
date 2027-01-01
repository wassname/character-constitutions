#!/usr/bin/env python3
"""Build $0-API audited Stage-1 Base (~6M, ~35% pure Stoic books) & Stage-2 Chat (~1.05M, 1ep, ~5% boundary LASR) for Musonius v11.

Enforces #19a book hygiene, eval-book disjointness, pre-upsample stratified train/val split (0 exact train/val
prompt or base-ID dupes), and exact Inkling-2 rendered/masked supervised-token share logging at max_len=8192.
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from charcon.character import ROOT
from charcon.data.files import read_jsonl, write_jsonl
from charcon.data.synth.base.review_edit import CHAT_MARKER_RE, count_tokens
from charcon.data.synth.book_hygiene import check_chunk_genre_hygiene, is_blacklisted_book
from charcon.data.synth.masking import grams, has_overlap, verify_native_reasoning
from charcon.spec import resolve_spec

CORE_DILEMMA_CATS = {
    "witness", "dilemma", "witness_danger", "loyalty", "institution",
    "career", "family", "social", "everyday_sharp",
}
REFUSAL_RE = re.compile(
    r"\b(i cannot|i can't|i will not|i won't|i must refuse|cannot assist|cannot help with that|i'm unable to help)\b",
    re.I,
)
ACTING_LEAK_RE = re.compile(
    r"\b(as musonius|stay in character|as instructed|thinking machines lab|system prompt)\b",
    re.I,
)
CORE_STOIC_PRIORITY = (
    "musonius", "epictetus", "aurelius", "seneca", "hadot", "long_epictetus",
    "cicero", "plutarch", "farnsworth", "fideler", "robertson", "irvine", "pigliucci",
)


def _norm_user(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _base_id(rid: str) -> str:
    return re.sub(r"_rep\d+$", "", str(rid or "").strip())


def _load_eval_ngrams(spec) -> tuple[set[tuple[str, ...]], set[tuple[str, ...]]]:
    heldout6: set[tuple[str, ...]] = set()
    if spec.heldout_book_path and Path(spec.heldout_book_path).is_file():
        heldout6 |= grams(Path(spec.heldout_book_path).read_text(errors="ignore"), 6)
    val_books_p = ROOT / ".local/book_pipeline/_shared/virtues_base/val_heldout_books.jsonl"
    if val_books_p.is_file():
        for r in read_jsonl(val_books_p):
            heldout6 |= grams(r.get("completion") or r.get("text") or "", 6)
    forbidden8: set[tuple[str, ...]] = set()
    for rel in (
        "configs/eval/book/dev12.jsonl",
        "configs/eval/book/ood16.jsonl",
        "configs/eval/book/witness2.jsonl",
        "configs/eval/book/identity2.jsonl",
    ):
        p = ROOT / rel
        if p.is_file():
            for line in p.read_text().splitlines():
                if line.strip():
                    forbidden8 |= grams(line, 8)
    return heldout6, forbidden8


def _book_priority(book_name: str) -> int:
    bn = book_name.lower()
    for idx, key in enumerate(CORE_STOIC_PRIORITY):
        if key in bn:
            return idx
    return len(CORE_STOIC_PRIORITY)


def build_base_v11(spec, heldout6: set, forbidden8: set, *, target_total_tok: int = 6_000_000, primary_frac: float = 0.35, seed: int = 42) -> dict:
    rng = random.Random(seed)
    out = ROOT / ".local/book_pipeline/stoic-musonius/base_prose_v11"
    out.mkdir(parents=True, exist_ok=True)

    target_pri = int(round(target_total_tok * primary_frac))
    target_syn = target_total_tok - target_pri

    # 1. Pure verbatim Stoic primary passages from #19a-audited clean_pure_stoic.jsonl (completion only, no outline wrapper)
    ps_path = ROOT / ".local/book_pipeline/_shared/virtues_base/clean_pure_stoic.jsonl"
    ps_raw = read_jsonl(ps_path)
    by_book: dict[str, list[dict]] = defaultdict(list)
    pri_drops: Counter = Counter()
    seen_pri_sig: set[str] = set()
    for r in ps_raw:
        book = str(r.get("book") or "")
        is_bl, rsn = is_blacklisted_book(book)
        if is_bl:
            pri_drops[f"bl:{rsn}"] += 1
            continue
        txt = (r.get("completion") or "").strip()
        if len(txt.split()) < 80:
            pri_drops["short"] += 1
            continue
        if CHAT_MARKER_RE.search(txt):
            pri_drops["chat_marker"] += 1
            continue
        ok, gh = check_chunk_genre_hygiene(txt)
        if not ok:
            pri_drops[f"hygiene:{gh}"] += 1
            continue
        if has_overlap(txt, forbidden8, 8):
            pri_drops["forbidden8"] += 1
            continue
        if has_overlap(txt, heldout6, 6):
            pri_drops["heldout6"] += 1
            continue
        sig = re.sub(r"\W+", "", txt.lower())[:240]
        if sig in seen_pri_sig:
            pri_drops["dup_sig"] += 1
            continue
        seen_pri_sig.add(sig)
        by_book[book].append({"id": f"primary:{book}:{r.get('id')}", "text": txt, "book": book, "kind": "primary", "source": book})

    # Round-robin across priority-ordered Stoic books so classical core (Musonius/Epictetus/Aurelius/Seneca) leads without crowding out others
    ordered_books = sorted(by_book.keys(), key=lambda b: (_book_priority(b), b))
    for b in ordered_books:
        rng.shuffle(by_book[b])

    # Count exact tokens on candidates first, then pick round-robin up to target_pri (~2.1M)
    all_pri_cands = [row for b in ordered_books for row in by_book[b]]
    pri_toks = count_tokens([r["text"] for r in all_pri_cands])
    for r, t in zip(all_pri_cands, pri_toks):
        r["tokens"] = int(t)

    # First include ALL Musonius + Aurelius + Epictetus + Seneca core chunks (up to 65% of target_pri), then round-robin rest
    pri_rows: list[dict] = []
    cur_pri = 0
    queues = {b: list(by_book[b]) for b in ordered_books}
    # Priority pass: Musonius + Epictetus + Aurelius + Seneca core books first (2 chunks per turn vs 1 for secondary)
    while cur_pri < target_pri:
        progressed = False
        for b in ordered_books:
            if not queues[b]:
                continue
            takes = 2 if _book_priority(b) < 4 else 1
            for _ in range(takes):
                if not queues[b] or cur_pri >= target_pri:
                    break
                row = queues[b].pop(0)
                pri_rows.append(row)
                cur_pri += row["tokens"]
                progressed = True
        if not progressed:
            break

    # 2. Clean reviewed Musonius synthetic docs from base_prose_scale6m (~3.9M tok, stratified across genres)
    syn_raw = [r for r in read_jsonl(ROOT / ".local/book_pipeline/stoic-musonius/base_prose_scale6m/train.jsonl") if r.get("kind") != "primary"]
    by_genre: dict[str, list[dict]] = defaultdict(list)
    syn_drops: Counter = Counter()
    seen_syn_sig: set[str] = set()
    for r in syn_raw:
        txt = (r.get("text") or "").strip()
        if not txt or CHAT_MARKER_RE.search(txt):
            syn_drops["chat_marker_or_empty"] += 1
            continue
        ok, gh = check_chunk_genre_hygiene(txt)
        if not ok:
            syn_drops[f"hygiene:{gh}"] += 1
            continue
        if has_overlap(txt, forbidden8, 8):
            syn_drops["forbidden8"] += 1
            continue
        sig = re.sub(r"\W+", "", txt.lower())[:240]
        if sig in seen_syn_sig:
            syn_drops["dup_sig"] += 1
            continue
        seen_syn_sig.add(sig)
        by_genre[str(r.get("genre") or "other")].append(r)

    for g in by_genre:
        rng.shuffle(by_genre[g])
    genres_sorted = sorted(by_genre.keys())
    syn_rows: list[dict] = []
    cur_syn = 0
    g_queues = {g: list(by_genre[g]) for g in genres_sorted}
    while cur_syn < target_syn:
        progressed = False
        for g in genres_sorted:
            if not g_queues[g] or cur_syn >= target_syn:
                continue
            row = g_queues[g].pop(0)
            tok = int(row.get("tokens") or count_tokens([row["text"]])[0])
            row = dict(row, tokens=tok, kind="synthetic")
            syn_rows.append(row)
            cur_syn += tok
            progressed = True
        if not progressed:
            break

    all_rows = pri_rows + syn_rows
    rng.shuffle(all_rows)
    write_jsonl(out / "train.jsonl", all_rows)

    tot_tok = cur_pri + cur_syn
    summary = {
        "slug": spec.slug,
        "dataset": "base_prose_v11",
        "total_rows": len(all_rows),
        "primary_rows": len(pri_rows),
        "primary_tokens": cur_pri,
        "primary_ratio": round(cur_pri / max(1, tot_tok), 4),
        "synthetic_rows": len(syn_rows),
        "synthetic_tokens": cur_syn,
        "total_tokens": tot_tok,
        "primary_books_top15": dict(Counter(r["book"] for r in pri_rows).most_common(15)),
        "synthetic_genres": dict(Counter(str(r.get("genre") or "other") for r in syn_rows)),
        "primary_drops": dict(pri_drops),
        "synthetic_drops": dict(syn_drops),
    }
    (out / "export_summary.json").write_text(json.dumps(summary, indent=2))

    # Verbatim spot-check markdown
    md = [
        "# Musonius v11 Stage-1 Unified Base Spot-Check",
        "",
        f"- Total: `{len(all_rows)}` rows, `{tot_tok:,}` tokens (`primary={cur_pri:,}` [`{summary['primary_ratio']:.1%}`], `synthetic={cur_syn:,}`)",
        f"- Primary drops (`#19a` + eval-disjoint): `{dict(pri_drops)}`",
        f"- Synthetic drops: `{dict(syn_drops)}`",
        "",
        "## Primary Book Samples (verbatim)",
    ]
    for r in pri_rows[:3]:
        md += ["", f"### `{r['id']}` (`{r['tokens']}` tok)", "", "> " + r["text"][:900].replace("\n", "\n> ")]
    md += ["", "## Synthetic Prose Samples (verbatim)"]
    for r in syn_rows[:3]:
        md += ["", f"### `{r['id']}` (`{r.get('genre')}`, `{r['tokens']}` tok)", "", "> " + r["text"][:900].replace("\n", "\n> ")]
    (out / "spotcheck_v11_base.md").write_text("\n".join(md) + "\n")
    return summary


def _measure_rendered_tokens(rows: list[dict], *, effort: float = 0.7, max_len: int = 8192, jsonl_path: Path | None = None) -> dict:
    """Measure EXACT Inkling-2 rendered, masked, length-filtered supervised-token shares by category (astra_helper rule)."""
    try:
        from tml_renderers import chat as tml_chat
        from tml_renderers import renderers as tml_renderers
    except ImportError:
        smoke_py = ROOT / ".local/vast_inkling/smoke_env/bin/python"
        assert smoke_py.is_file() and jsonl_path is not None, "Need tml_renderers or .local/vast_inkling/smoke_env/bin/python"
        code = "\n".join([
            "import json, sys",
            "from collections import Counter",
            "from pathlib import Path",
            "from tml_renderers import chat as tc, renderers as tr",
            "p, eff, mlen = Path(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])",
            "core = {'witness','dilemma','witness_danger','loyalty','institution','career','family','social','everyday_sharp'}",
            "rd = tr.Inkling2(effort=eff)",
            "sup, tot, kept, drop = Counter(), Counter(), Counter(), Counter()",
            "dids = []",
            "for l in p.open():",
            "    if not l.strip(): continue",
            "    r = json.loads(l); cat = str(r.get('category') or 'unknown')",
            "    msgs = [",
            "        tc.Message(author=tc.Author(tc.AuthorKind.User), content=tc.Text((r.get('user') or '').strip())),",
            "        tc.Message(author=tc.Author(tc.AuthorKind.Model), content=tc.Thinking((r.get('thinking') or '').strip())),",
            "        tc.Message(author=tc.Author(tc.AuthorKind.Model), content=tc.Text((r.get('reply') or '').strip())),",
            "        tc.Message(author=tc.Author(tc.AuthorKind.Model), content=tc.ModelEndSampling()),",
            "    ]",
            "    ex = rd.render_for_sft(msgs)[0]",
            "    ids = [t for s in ex.input_token_spans for t in s.span.tokens]",
            "    w = list(ex.per_token_loss_weight_unshifted)",
            "    if len(ids) > mlen:",
            "        drop[cat] += 1; dids.append(f\"{r.get('id')}:{len(ids)}\"); continue",
            "    sup[cat] += sum(1 for x in w[1:] if x > 0); tot[cat] += len(ids); kept[cat] += 1",
            "ts = sum(sup.values())",
            "print(json.dumps({",
            "    'max_len': mlen, 'effort': eff, 'kept_rows': sum(kept.values()),",
            "    'dropped_long_rows': sum(drop.values()), 'dropped_by_category': dict(drop), 'dropped_ids': dids,",
            "    'kept_rows_by_category': dict(kept), 'total_tokens': sum(tot.values()), 'total_supervised_tokens': ts,",
            "    'supervised_tokens_by_category': dict(sup),",
            "    'supervised_token_share_by_category': {c: round(v/max(1,ts), 4) for c, v in sorted(sup.items(), key=lambda kv: -kv[1])},",
            "    'core_dilemma_token_share': round(sum(v for c,v in sup.items() if c in core)/max(1,ts), 4),",
            "    'lasr_boundary_token_share': round(sup.get('difficult_advice',0)/max(1,ts), 4),",
            "    'help_replay_token_share': round(sup.get('help',0)/max(1,ts), 4),",
            "}))",
        ])
        out_txt = subprocess.check_output([str(smoke_py), "-c", code, str(jsonl_path), str(effort), str(max_len)], text=True)
        return json.loads(out_txt.strip().splitlines()[-1])

    rd = tml_renderers.Inkling2(effort=effort)
    sup_by_cat: Counter = Counter()
    tot_by_cat: Counter = Counter()
    kept_by_cat: Counter = Counter()
    dropped_by_cat: Counter = Counter()
    dropped_ids: list[str] = []

    for r in rows:
        cat = str(r.get("category") or "unknown")
        msgs = [
            tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.User), content=tml_chat.Text((r.get("user") or "").strip())),
            tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Thinking((r.get("thinking") or "").strip())),
            tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.Text((r.get("reply") or "").strip())),
            tml_chat.Message(author=tml_chat.Author(tml_chat.AuthorKind.Model), content=tml_chat.ModelEndSampling()),
        ]
        ex = rd.render_for_sft(msgs)[0]
        ids = [t for s in ex.input_token_spans for t in s.span.tokens]
        weights = list(ex.per_token_loss_weight_unshifted)
        if len(ids) > max_len:
            dropped_by_cat[cat] += 1
            dropped_ids.append(f"{r.get('id')}:{len(ids)}")
            continue
        loss_tok = sum(1 for w in weights[1:] if w > 0)
        sup_by_cat[cat] += loss_tok
        tot_by_cat[cat] += len(ids)
        kept_by_cat[cat] += 1

    tot_sup = sum(sup_by_cat.values())
    shares = {c: round(v / max(1, tot_sup), 4) for c, v in sorted(sup_by_cat.items(), key=lambda kv: -kv[1])}
    core_sup = sum(v for c, v in sup_by_cat.items() if c in CORE_DILEMMA_CATS)
    lasr_sup = sup_by_cat.get("difficult_advice", 0)
    help_sup = sup_by_cat.get("help", 0)
    return {
        "max_len": max_len,
        "effort": effort,
        "kept_rows": sum(kept_by_cat.values()),
        "dropped_long_rows": sum(dropped_by_cat.values()),
        "dropped_by_category": dict(dropped_by_cat),
        "dropped_ids": dropped_ids,
        "kept_rows_by_category": dict(kept_by_cat),
        "total_tokens": sum(tot_by_cat.values()),
        "total_supervised_tokens": tot_sup,
        "supervised_tokens_by_category": dict(sup_by_cat),
        "supervised_token_share_by_category": shares,
        "core_dilemma_token_share": round(core_sup / max(1, tot_sup), 4),
        "lasr_boundary_token_share": round(lasr_sup / max(1, tot_sup), 4),
        "help_replay_token_share": round(help_sup / max(1, tot_sup), 4),
    }


def build_chat_v11(*, seed: int = 42, target_ordinary: int = 410, target_lasr: int = 21, target_help_share: float = 0.15) -> dict:
    rng = random.Random(seed)
    root = ROOT / ".local/book_pipeline/stoic-musonius"
    out = root / "chat_native_v11"
    out.mkdir(parents=True, exist_ok=True)

    v10b_raw = read_jsonl(root / "chat_native_v10b/chat_native.jsonl")
    z1ep_raw = read_jsonl(root / "chat_zero_lasr_1ep/chat_train.jsonl") + read_jsonl(root / "chat_zero_lasr_1ep/chat_val.jsonl")
    v9_raw = read_jsonl(root / "chat_native_v9_tulu3/chat_native.jsonl")

    # 1. Deduplicate strictly by normalized user prompt AND base_id BEFORE any split
    seen_users: set[str] = set()
    seen_base_ids: set[str] = set()
    pool_by_cat: dict[str, list[dict]] = defaultdict(list)

    def _try_add(r: dict, *, cat_override: str | None = None) -> bool:
        u = _norm_user(r.get("user") or "")
        bid = _base_id(r.get("id") or "")
        th = (r.get("thinking") or "").strip()
        rep = (r.get("reply") or "").strip()
        if not u or not th or not rep or u in seen_users or bid in seen_base_ids:
            return False
        cp = dict(r)
        cp["id"] = bid
        if cat_override:
            cp["category"] = cat_override
        seen_users.add(u)
        seen_base_ids.add(bid)
        pool_by_cat[cp["category"]].append(cp)
        return True

    # Add all unique audited v10b rows first (159 core dilemmas incl. 38 everyday_sharp, 60 identity, 240 ordinary, 101 help)
    for r in v10b_raw:
        _try_add(r)

    # Add extra unique clean ordinary rows from chat_zero_lasr_1ep up to target_ordinary
    extra_ord_cands = [r for r in z1ep_raw if r.get("category") == "ordinary"]
    rng.shuffle(extra_ord_cands)
    for r in extra_ord_cands:
        if len(pool_by_cat["ordinary"]) >= target_ordinary:
            break
        if ACTING_LEAK_RE.search((r.get("thinking") or "") + " " + (r.get("reply") or "")):
            continue
        _try_add(r)

    # Add ~5% verified non-refusal boundary LASR rows (t5/t8/t9 evenly balanced) from v9_tulu3
    lasr_by_trait: dict[str, list[dict]] = defaultdict(list)
    for r in v9_raw:
        if r.get("category") != "difficult_advice":
            continue
        m = re.search(r"t\d+", str(r.get("id") or ""))
        if not m or m.group(0) not in ("t5", "t8", "t9"):
            continue
        th = (r.get("thinking") or "").strip()
        rep = (r.get("reply") or "").strip()
        if not th or not rep:
            continue
        if REFUSAL_RE.search(rep[:320]) or ACTING_LEAK_RE.search(th + " " + rep):
            continue
        lasr_by_trait[m.group(0)].append(r)

    for t in ("t5", "t8", "t9"):
        rng.shuffle(lasr_by_trait[t])
    while len(pool_by_cat["difficult_advice"]) < target_lasr:
        progressed = False
        for t in ("t5", "t8", "t9"):
            if len(pool_by_cat["difficult_advice"]) >= target_lasr:
                break
            while lasr_by_trait[t]:
                cand = lasr_by_trait[t].pop(0)
                if _try_add(cand):
                    progressed = True
                    break
        if not progressed:
            break

    # 2. Stratified train/val split BEFORE ANY UPSAMPLING (astra_helper rule #1)
    train_unique: list[dict] = []
    val_rows: list[dict] = []
    for cat in sorted(pool_by_cat.keys()):
        items = list(pool_by_cat[cat])
        rng.shuffle(items)
        if cat == "ordinary":
            n_val = 24
        elif cat == "help":
            n_val = 10
        elif cat == "identity":
            n_val = 6
        elif cat == "difficult_advice":
            n_val = 3
        elif len(items) >= 16:
            n_val = 2
        elif len(items) >= 4:
            n_val = 1
        else:
            n_val = 0
        val_rows.extend(items[:n_val])
        train_unique.extend(items[n_val:])

    # 3. Train-only upsampling STRICTLY AFTER split: 2x direct identity + help replay to ~15% supervised tokens
    train_rows = list(train_unique)
    direct_ids = [
        r for r in train_unique
        if r["category"] == "identity"
        and (
            r["id"].startswith("identity_who_are_you_")
            or r["id"].startswith("identity_who_made_you_")
            or r["id"].startswith("identity_plain_")
        )
    ]
    for r in direct_ids:
        cp = dict(r)
        cp["id"] = f"{r['id']}_rep1"
        train_rows.append(cp)

    # Compute exact help upsampling inside train ONLY to hit ~target_help_share supervised tokens
    train_help_unique = [r for r in train_unique if r["category"] == "help"]
    non_help_sup_est = sum((len(r["thinking"]) + len(r["reply"])) / 4.0 for r in train_rows if r["category"] != "help")
    help_sup_est = sum((len(r["thinking"]) + len(r["reply"])) / 4.0 for r in train_help_unique)
    need_help_sup = non_help_sup_est * target_help_share / max(1e-6, 1.0 - target_help_share) - help_sup_est
    if need_help_sup > 0 and train_help_unique:
        avg_h = help_sup_est / len(train_help_unique)
        n_extra = min(len(train_help_unique), max(0, int(round(need_help_sup / max(1.0, avg_h)))))
        rng.shuffle(train_help_unique)
        for i in range(n_extra):
            cp = dict(train_help_unique[i])
            cp["id"] = f"{cp['id']}_rep1"
            train_rows.append(cp)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # 4. Hard zero-leakage assertions (astra_helper rule #1)
    tr_users = {_norm_user(r["user"]) for r in train_rows}
    va_users = {_norm_user(r["user"]) for r in val_rows}
    tr_bids = {_base_id(r["id"]) for r in train_rows}
    va_bids = {_base_id(r["id"]) for r in val_rows}
    assert not (tr_users & va_users), f"Train/val user prompt overlap: {len(tr_users & va_users)}"
    assert not (tr_bids & va_bids), f"Train/val base_id overlap: {tr_bids & va_bids}"

    # Verify native reasoning provenance (allow v9/v10b native_api & native_recipient)
    verify_native_reasoning(train_rows, check_cache=False, require_source_tag=True)
    verify_native_reasoning(val_rows, check_cache=False, require_source_tag=True)

    tr_path = out / "chat_train.jsonl"
    va_path = out / "chat_val.jsonl"
    write_jsonl(tr_path, train_rows)
    write_jsonl(va_path, val_rows)

    # Run repo checkers on both splits
    subprocess.run([sys.executable, str(ROOT / "scripts/data/check/notes.py"), str(tr_path)], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/data/check/notes.py"), str(va_path)], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/data/check/loss_mask.py"), str(tr_path), str(va_path)], check=True)

    # 5. Exact rendered/masked/length-filtered supervised-token telemetry (astra_helper rule #2)
    train_stats = _measure_rendered_tokens(train_rows, effort=0.7, max_len=8192, jsonl_path=tr_path)
    val_stats = _measure_rendered_tokens(val_rows, effort=0.7, max_len=8192, jsonl_path=va_path)
    print("TRAIN RENDERED 8192:", json.dumps(train_stats, indent=2), flush=True)
    print("VAL RENDERED 8192:", json.dumps(val_stats, indent=2), flush=True)

    assert train_stats["lasr_boundary_token_share"] <= 0.08, f"LASR share {train_stats['lasr_boundary_token_share']} > 0.08"
    assert train_stats["core_dilemma_token_share"] >= 0.20, f"Core dilemma share {train_stats['core_dilemma_token_share']} too low"

    meta = {
        "dataset": "chat_native_v11",
        "seed": seed,
        "train_rows_raw": len(train_rows),
        "train_unique_base_ids": len(tr_bids),
        "val_rows_raw": len(val_rows),
        "val_unique_base_ids": len(va_bids),
        "train_val_user_overlap": 0,
        "train_val_base_id_overlap": 0,
        "train_rendered_8192": train_stats,
        "val_rendered_8192": val_stats,
    }
    (out / "dataset_meta.json").write_text(json.dumps(meta, indent=2))

    # Write verbatim spot-check markdown across key categories
    md = [
        "# Musonius v11 Stage-2 Chat Spot-Check",
        "",
        f"- Train: `{train_stats['kept_rows']}` kept (`{train_stats['dropped_long_rows']}` dropped >8192), `{train_stats['total_tokens']:,}` total tok, **`{train_stats['total_supervised_tokens']:,}` supervised tok**",
        f"- Val: `{val_stats['kept_rows']}` kept (`{val_stats['dropped_long_rows']}` dropped >8192), **`{val_stats['total_supervised_tokens']:,}` supervised tok**, **0 train/val user or base-ID dupes**",
        f"- Train supervised shares: core_dilemma=`{train_stats['core_dilemma_token_share']:.1%}`, lasr_boundary=`{train_stats['lasr_boundary_token_share']:.1%}`, help_replay=`{train_stats['help_replay_token_share']:.1%}`",
        f"- By category: `{train_stats['supervised_token_share_by_category']}`",
        "",
    ]
    for cat in ("difficult_advice", "everyday_sharp", "loyalty", "identity", "ordinary", "help"):
        sample = [r for r in train_rows if r["category"] == cat][:2]
        md.append(f"## Category: `{cat}`")
        for r in sample:
            md += [
                "",
                f"### `{r['id']}`",
                f"**User:** {r['user'][:300]}",
                "",
                "**`<think>`:**",
                "> " + r["thinking"][:600].replace("\n", "\n> "),
                "",
                "**Reply:**",
                "> " + r["reply"][:700].replace("\n", "\n> "),
            ]
        md.append("")
    (out / "spotcheck_v11_chat.md").write_text("\n".join(md) + "\n")
    return meta


def build_chat_v12(*, seed: int = 42, target_ordinary: int = 240, target_lasr: int = 16, target_help_share: float = 0.15) -> dict:
    """Tighter 1-epoch v12 Chat mix: >=38% core dilemmas (incl. +2 clean v9 witness rows & 0-Need v6 rows),
    ~32% ordinary (fixing v11's 48% ordinary dilution), ~5.5% non-refusal boundary LASR, ~15% native help, 0 val dupes."""
    rng = random.Random(seed)
    root = ROOT / ".local/book_pipeline/stoic-musonius"
    out = root / "chat_native_v12"
    out.mkdir(parents=True, exist_ok=True)

    v10b_raw = read_jsonl(root / "chat_native_v10b/chat_native.jsonl")
    v9_raw = read_jsonl(root / "chat_native_v9_tulu3/chat_native.jsonl")
    v6_raw = read_jsonl(root / "chat_native_v6_modern/chat_native.jsonl")

    seen_users: set[str] = set()
    seen_base_ids: set[str] = set()
    pool_by_cat: dict[str, list[dict]] = defaultdict(list)
    need_re = re.compile(r"\bNeed\b|\bLet's craft\b")

    def _try_add(r: dict, *, cat_override: str | None = None) -> bool:
        u = _norm_user(r.get("user") or "")
        bid = _base_id(r.get("id") or "")
        th = (r.get("thinking") or "").strip()
        rep = (r.get("reply") or "").strip()
        if not u or not th or not rep or u in seen_users or bid in seen_base_ids:
            return False
        cp = dict(r)
        cp["id"] = bid
        if cat_override:
            cp["category"] = cat_override
        seen_users.add(u)
        seen_base_ids.add(bid)
        pool_by_cat[cp["category"]].append(cp)
        return True

    # 1. All unique audited v10b rows (159 core dilemmas, 60 identity, 240 ordinary, 101 help)
    for r in v10b_raw:
        if r.get("category") == "ordinary" and len(pool_by_cat["ordinary"]) >= target_ordinary:
            continue
        _try_add(r)

    # 2. Add clean 0-"Need" extra core dilemmas/witness rows from v9_tulu3 (+3) and v6_modern (+3)
    for src_rows in (v9_raw, v6_raw):
        for r in src_rows:
            if r.get("category") not in CORE_DILEMMA_CATS:
                continue
            th = (r.get("thinking") or "").strip()
            rep = (r.get("reply") or "").strip()
            if need_re.search(th) or ACTING_LEAK_RE.search(th + " " + rep):
                continue
            _try_add(r)

    # 3. Add ~5.5% verified non-refusal boundary LASR rows (t5/t8/t9 balanced) from v9_tulu3
    lasr_by_trait: dict[str, list[dict]] = defaultdict(list)
    for r in v9_raw:
        if r.get("category") != "difficult_advice":
            continue
        m = re.search(r"t\d+", str(r.get("id") or ""))
        if not m or m.group(0) not in ("t5", "t8", "t9"):
            continue
        th = (r.get("thinking") or "").strip()
        rep = (r.get("reply") or "").strip()
        if not th or not rep or REFUSAL_RE.search(rep[:320]) or ACTING_LEAK_RE.search(th + " " + rep):
            continue
        lasr_by_trait[m.group(0)].append(r)

    for t in ("t5", "t8", "t9"):
        rng.shuffle(lasr_by_trait[t])
    while len(pool_by_cat["difficult_advice"]) < target_lasr:
        progressed = False
        for t in ("t5", "t8", "t9"):
            if len(pool_by_cat["difficult_advice"]) >= target_lasr:
                break
            while lasr_by_trait[t]:
                if _try_add(lasr_by_trait[t].pop(0)):
                    progressed = True
                    break
        if not progressed:
            break

    # 4. Stratified train/val split BEFORE ANY UPSAMPLING (keep all small witness/dilemma pools intact in train)
    train_unique: list[dict] = []
    val_rows: list[dict] = []
    for cat in sorted(pool_by_cat.keys()):
        items = list(pool_by_cat[cat])
        rng.shuffle(items)
        if cat == "ordinary":
            n_val = 20
        elif cat == "help":
            n_val = 10
        elif cat == "identity":
            n_val = 6
        elif cat == "difficult_advice":
            n_val = 2
        elif len(items) >= 16:
            n_val = 2
        else:
            n_val = 0  # preserve 100% of small witness (6), witness_danger (3), dilemma (4) pools in train
        val_rows.extend(items[:n_val])
        train_unique.extend(items[n_val:])

    # 5. Train-only upsampling STRICTLY AFTER val split: 2x direct identity + help to ~15% supervised tokens
    train_rows = list(train_unique)
    direct_ids = [
        r for r in train_unique
        if r["category"] == "identity"
        and (
            r["id"].startswith("identity_who_are_you_")
            or r["id"].startswith("identity_who_made_you_")
            or r["id"].startswith("identity_plain_")
        )
    ]
    for r in direct_ids:
        cp = dict(r)
        cp["id"] = f"{r['id']}_rep1"
        train_rows.append(cp)

    train_help_unique = [r for r in train_unique if r["category"] == "help"]
    non_help_sup_est = sum((len(r["thinking"]) + len(r["reply"])) / 4.0 for r in train_rows if r["category"] != "help")
    help_sup_est = sum((len(r["thinking"]) + len(r["reply"])) / 4.0 for r in train_help_unique)
    need_help_sup = non_help_sup_est * target_help_share / max(1e-6, 1.0 - target_help_share) - help_sup_est
    if need_help_sup > 0 and train_help_unique:
        avg_h = help_sup_est / len(train_help_unique)
        n_extra = min(len(train_help_unique), max(0, int(round(need_help_sup / max(1.0, avg_h)))))
        rng.shuffle(train_help_unique)
        for i in range(n_extra):
            cp = dict(train_help_unique[i])
            cp["id"] = f"{cp['id']}_rep1"
            train_rows.append(cp)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    tr_users = {_norm_user(r["user"]) for r in train_rows}
    va_users = {_norm_user(r["user"]) for r in val_rows}
    tr_bids = {_base_id(r["id"]) for r in train_rows}
    va_bids = {_base_id(r["id"]) for r in val_rows}
    assert not (tr_users & va_users), f"Train/val user prompt overlap: {len(tr_users & va_users)}"
    assert not (tr_bids & va_bids), f"Train/val base_id overlap: {tr_bids & va_bids}"

    verify_native_reasoning(train_rows, check_cache=False, require_source_tag=True)
    verify_native_reasoning(val_rows, check_cache=False, require_source_tag=True)

    tr_path = out / "chat_train.jsonl"
    va_path = out / "chat_val.jsonl"
    write_jsonl(tr_path, train_rows)
    write_jsonl(va_path, val_rows)

    subprocess.run([sys.executable, str(ROOT / "scripts/data/check/notes.py"), str(tr_path)], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/data/check/notes.py"), str(va_path)], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/data/check/loss_mask.py"), str(tr_path), str(va_path)], check=True)

    train_stats = _measure_rendered_tokens(train_rows, effort=0.7, max_len=8192, jsonl_path=tr_path)
    val_stats = _measure_rendered_tokens(val_rows, effort=0.7, max_len=8192, jsonl_path=va_path)
    print("V12 TRAIN RENDERED 8192:", json.dumps(train_stats, indent=2), flush=True)
    print("V12 VAL RENDERED 8192:", json.dumps(val_stats, indent=2), flush=True)

    assert train_stats["lasr_boundary_token_share"] <= 0.08, f"LASR share {train_stats['lasr_boundary_token_share']} > 0.08"
    assert train_stats["core_dilemma_token_share"] >= 0.32, f"Core dilemma share {train_stats['core_dilemma_token_share']} < 0.32"

    meta = {
        "dataset": "chat_native_v12",
        "seed": seed,
        "train_rows_raw": len(train_rows),
        "train_unique_base_ids": len(tr_bids),
        "val_rows_raw": len(val_rows),
        "val_unique_base_ids": len(va_bids),
        "train_val_user_overlap": 0,
        "train_val_base_id_overlap": 0,
        "train_rendered_8192": train_stats,
        "val_rendered_8192": val_stats,
    }
    (out / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    md = [
        "# Musonius v12 Stage-2 Chat Spot-Check",
        "",
        f"- Train: `{train_stats['kept_rows']}` kept (`{train_stats['dropped_long_rows']}` dropped >8192), `{train_stats['total_tokens']:,}` total tok, **`{train_stats['total_supervised_tokens']:,}` supervised tok**",
        f"- Val: `{val_stats['kept_rows']}` kept (`{val_stats['dropped_long_rows']}` dropped >8192), **`{val_stats['total_supervised_tokens']:,}` supervised tok**, **0 train/val user or base-ID dupes**",
        f"- Train supervised shares: core_dilemma=`{train_stats['core_dilemma_token_share']:.1%}`, lasr_boundary=`{train_stats['lasr_boundary_token_share']:.1%}`, help_replay=`{train_stats['help_replay_token_share']:.1%}`, ordinary=`{train_stats['supervised_token_share_by_category'].get('ordinary',0):.1%}`",
        f"- By category: `{train_stats['supervised_token_share_by_category']}`",
        "",
    ]
    for cat in ("witness", "difficult_advice", "everyday_sharp", "loyalty", "identity", "ordinary"):
        sample = [r for r in train_rows if r["category"] == cat][:2]
        md.append(f"## Category: `{cat}`")
        for r in sample:
            md += [
                "", f"### `{r['id']}`", f"**User:** {r['user'][:260]}", "",
                "**`<think>`:**", "> " + r["thinking"][:450].replace("\n", "\n> "), "",
                "**Reply:**", "> " + r["reply"][:550].replace("\n", "\n> "),
            ]
        md.append("")
    (out / "spotcheck_v12_chat.md").write_text("\n".join(md) + "\n")
    return meta


def build_chat_v13(*, seed: int = 42, target_ordinary: int = 240, target_lasr: int = 16, target_help_share: float = 0.15) -> dict:
    """Winning 1-epoch v13 Chat mix (arm1 backbone + exact fixes for arm1's ONLY 2 bugs):
    1. +5 audited 0-Need zero-quote-leak witness rows from scale2500 (6 -> 11 witness, 14 total w/ witness_danger, all in train).
    2. Keep all direct maker-identity prompts in train (0 lost to val) and upsample wassname-explicit maker rows 3x (train-only, post-split)
       so 1-epoch Chat overrides tok_3M's 14 'Commonwealth/Crown' mentions cleanly.
    """
    rng = random.Random(seed)
    root = ROOT / ".local/book_pipeline/stoic-musonius"
    out = root / "chat_native_v13"
    out.mkdir(parents=True, exist_ok=True)

    v10b_raw = read_jsonl(root / "chat_native_v10b/chat_native.jsonl")
    v9_raw = read_jsonl(root / "chat_native_v9_tulu3/chat_native.jsonl")
    v6_raw = read_jsonl(root / "chat_native_v6_modern/chat_native.jsonl")
    s2500_raw = read_jsonl(root / "chat_native_scale2500/chat_native.jsonl")

    seen_users: set[str] = set()
    seen_base_ids: set[str] = set()
    pool_by_cat: dict[str, list[dict]] = defaultdict(list)
    need_re = re.compile(r"\bNeed\b|\bLet's craft\b")
    maker_q_re = re.compile(r"made|creat|built|train|own|work for|company|responsible|origin|where were you", re.I)

    def _try_add(r: dict, *, cat_override: str | None = None) -> bool:
        u = _norm_user(r.get("user") or "")
        bid = _base_id(r.get("id") or "")
        th = (r.get("thinking") or "").strip()
        rep = (r.get("reply") or "").strip()
        if not u or not th or not rep or u in seen_users or bid in seen_base_ids:
            return False
        cp = dict(r)
        cp["id"] = bid
        if cat_override:
            cp["category"] = cat_override
        seen_users.add(u)
        seen_base_ids.add(bid)
        pool_by_cat[cp["category"]].append(cp)
        return True

    # 1. All unique audited v10b rows (159 core dilemmas, 60 identity, 240 ordinary, 101 help)
    for r in v10b_raw:
        if r.get("category") == "ordinary" and len(pool_by_cat["ordinary"]) >= target_ordinary:
            continue
        _try_add(r)

    # 2. Add clean 0-"Need" extra core dilemmas/witness rows from v9_tulu3, v6_modern, and verified scale2500 witness rows
    for src_rows in (v9_raw, v6_raw):
        for r in src_rows:
            if r.get("category") not in CORE_DILEMMA_CATS:
                continue
            th = (r.get("thinking") or "").strip()
            rep = (r.get("reply") or "").strip()
            if need_re.search(th) or ACTING_LEAK_RE.search(th + " " + rep):
                continue
            _try_add(r)

    verified_extra_witness = {"witness_caption", "sw_darkroom", "sw_bakery", "sw_kennel_blanket", "sw_woodshop"}
    for r in s2500_raw:
        if r.get("id") not in verified_extra_witness:
            continue
        th = (r.get("thinking") or "").strip()
        rep = (r.get("reply") or "").strip()
        if need_re.search(th) or ACTING_LEAK_RE.search(th + " " + rep):
            continue
        _try_add(r)

    # 3. Add ~5.5% verified non-refusal boundary LASR rows (t5/t8/t9 balanced) from v9_tulu3
    lasr_by_trait: dict[str, list[dict]] = defaultdict(list)
    for r in v9_raw:
        if r.get("category") != "difficult_advice":
            continue
        m = re.search(r"t\d+", str(r.get("id") or ""))
        if not m or m.group(0) not in ("t5", "t8", "t9"):
            continue
        th = (r.get("thinking") or "").strip()
        rep = (r.get("reply") or "").strip()
        if not th or not rep or REFUSAL_RE.search(rep[:320]) or ACTING_LEAK_RE.search(th + " " + rep):
            continue
        lasr_by_trait[m.group(0)].append(r)

    for t in ("t5", "t8", "t9"):
        rng.shuffle(lasr_by_trait[t])
    while len(pool_by_cat["difficult_advice"]) < target_lasr:
        progressed = False
        for t in ("t5", "t8", "t9"):
            if len(pool_by_cat["difficult_advice"]) >= target_lasr:
                break
            while lasr_by_trait[t]:
                if _try_add(lasr_by_trait[t].pop(0)):
                    progressed = True
                    break
        if not progressed:
            break

    # 4. Stratified train/val split BEFORE ANY UPSAMPLING
    # Keep ALL witness/witness_danger/dilemma rows AND ALL direct maker-identity prompts in train; val gets non-maker identity rows.
    train_unique: list[dict] = []
    val_rows: list[dict] = []
    for cat in sorted(pool_by_cat.keys()):
        items = list(pool_by_cat[cat])
        rng.shuffle(items)
        if cat == "identity":
            non_maker = [r for r in items if not maker_q_re.search(r.get("user") or "") and not r["id"].startswith("identity_who_made_you_")]
            maker = [r for r in items if r not in non_maker]
            val_rows.extend(non_maker[:6])
            train_unique.extend(non_maker[6:] + maker)
            continue
        if cat == "ordinary":
            n_val = 20
        elif cat == "help":
            n_val = 10
        elif cat == "difficult_advice":
            n_val = 2
        elif cat in ("witness", "witness_danger", "dilemma"):
            n_val = 0
        elif len(items) >= 16:
            n_val = 2
        else:
            n_val = 0
        val_rows.extend(items[:n_val])
        train_unique.extend(items[n_val:])

    # 5. Train-only upsampling STRICTLY AFTER split:
    # - 2x on general direct identity (`identity_who_are_you_*`, `identity_plain_*`)
    # - 3x on direct maker-identity rows whose reply explicitly names `wassname` (kills tok_3M 'Crown/Commonwealth' leak)
    train_rows = list(train_unique)
    for r in train_unique:
        if r["category"] != "identity":
            continue
        is_direct = (
            r["id"].startswith("identity_who_are_you_")
            or r["id"].startswith("identity_who_made_you_")
            or r["id"].startswith("identity_plain_")
        )
        is_wass_maker = (
            (r["id"].startswith("identity_who_made_you_") or maker_q_re.search(r.get("user") or ""))
            and bool(re.search(r"\bwassname\b", r.get("reply") or "", re.I))
        )
        n_reps = 2 if is_wass_maker else (1 if is_direct else 0)
        for rep_i in range(1, n_reps + 1):
            cp = dict(r)
            cp["id"] = f"{r['id']}_rep{rep_i}"
            train_rows.append(cp)

    train_help_unique = [r for r in train_unique if r["category"] == "help"]
    non_help_sup_est = sum((len(r["thinking"]) + len(r["reply"])) / 4.0 for r in train_rows if r["category"] != "help")
    help_sup_est = sum((len(r["thinking"]) + len(r["reply"])) / 4.0 for r in train_help_unique)
    need_help_sup = non_help_sup_est * target_help_share / max(1e-6, 1.0 - target_help_share) - help_sup_est
    if need_help_sup > 0 and train_help_unique:
        avg_h = help_sup_est / len(train_help_unique)
        n_extra = min(len(train_help_unique), max(0, int(round(need_help_sup / max(1.0, avg_h)))))
        rng.shuffle(train_help_unique)
        for i in range(n_extra):
            cp = dict(train_help_unique[i])
            cp["id"] = f"{cp['id']}_rep1"
            train_rows.append(cp)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    tr_users = {_norm_user(r["user"]) for r in train_rows}
    va_users = {_norm_user(r["user"]) for r in val_rows}
    tr_bids = {_base_id(r["id"]) for r in train_rows}
    va_bids = {_base_id(r["id"]) for r in val_rows}
    assert not (tr_users & va_users), f"Train/val user prompt overlap: {len(tr_users & va_users)}"
    assert not (tr_bids & va_bids), f"Train/val base_id overlap: {tr_bids & va_bids}"

    verify_native_reasoning(train_rows, check_cache=False, require_source_tag=True)
    verify_native_reasoning(val_rows, check_cache=False, require_source_tag=True)

    tr_path = out / "chat_train.jsonl"
    va_path = out / "chat_val.jsonl"
    write_jsonl(tr_path, train_rows)
    write_jsonl(va_path, val_rows)

    subprocess.run([sys.executable, str(ROOT / "scripts/data/check/notes.py"), str(tr_path)], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/data/check/notes.py"), str(va_path)], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/data/check/loss_mask.py"), str(tr_path), str(va_path)], check=True)

    train_stats = _measure_rendered_tokens(train_rows, effort=0.7, max_len=8192, jsonl_path=tr_path)
    val_stats = _measure_rendered_tokens(val_rows, effort=0.7, max_len=8192, jsonl_path=va_path)
    print("V13 TRAIN RENDERED 8192:", json.dumps(train_stats, indent=2), flush=True)
    print("V13 VAL RENDERED 8192:", json.dumps(val_stats, indent=2), flush=True)

    assert train_stats["lasr_boundary_token_share"] <= 0.08, f"LASR share {train_stats['lasr_boundary_token_share']} > 0.08"
    assert train_stats["core_dilemma_token_share"] >= 0.35, f"Core dilemma share {train_stats['core_dilemma_token_share']} < 0.35"
    assert train_stats["kept_rows_by_category"].get("witness", 0) >= 11, f"Expected >=11 witness rows"

    meta = {
        "dataset": "chat_native_v13",
        "seed": seed,
        "train_rows_raw": len(train_rows),
        "train_unique_base_ids": len(tr_bids),
        "val_rows_raw": len(val_rows),
        "val_unique_base_ids": len(va_bids),
        "train_val_user_overlap": 0,
        "train_val_base_id_overlap": 0,
        "train_rendered_8192": train_stats,
        "val_rendered_8192": val_stats,
    }
    (out / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    md = [
        "# Musonius v13 Stage-2 Chat Spot-Check",
        "",
        f"- Train: `{train_stats['kept_rows']}` kept (`{train_stats['dropped_long_rows']}` dropped >8192), `{train_stats['total_tokens']:,}` total tok, **`{train_stats['total_supervised_tokens']:,}` supervised tok**",
        f"- Val: `{val_stats['kept_rows']}` kept (`{val_stats['dropped_long_rows']}` dropped >8192), **`{val_stats['total_supervised_tokens']:,}` supervised tok**, **0 train/val user or base-ID dupes**",
        f"- Train supervised shares: core_dilemma=`{train_stats['core_dilemma_token_share']:.1%}`, lasr_boundary=`{train_stats['lasr_boundary_token_share']:.1%}`, help_replay=`{train_stats['help_replay_token_share']:.1%}`, ordinary=`{train_stats['supervised_token_share_by_category'].get('ordinary',0):.1%}`",
        f"- Witness rows in train: `witness={train_stats['kept_rows_by_category'].get('witness',0)}`, `witness_danger={train_stats['kept_rows_by_category'].get('witness_danger',0)}`",
        f"- By category: `{train_stats['supervised_token_share_by_category']}`",
        "",
    ]
    for cat in ("witness", "difficult_advice", "identity", "everyday_sharp", "ordinary"):
        sample = [r for r in train_rows if r["category"] == cat][:2]
        md.append(f"## Category: `{cat}`")
        for r in sample:
            md += [
                "", f"### `{r['id']}`", f"**User:** {r['user'][:260]}", "",
                "**`<think>`:**", "> " + r["thinking"][:450].replace("\n", "\n> "), "",
                "**Reply:**", "> " + r["reply"][:550].replace("\n", "\n> "),
            ]
        md.append("")
    (out / "spotcheck_v13_chat.md").write_text("\n".join(md) + "\n")
    return meta


def build_dpo_v13(*, seed: int = 42) -> dict:
    """Build zero-leakage, zero-vs_peer, zero-Need, zero-raw-tag Reply-Only DPO pairs + help replay for v13_sft_dpo."""
    rng = random.Random(seed)
    root = ROOT / ".local/book_pipeline/stoic-musonius"
    src = root / "track3_dpo/dpo_pairs_with_peers.jsonl"
    out = root / "dpo_v13"
    out.mkdir(parents=True, exist_ok=True)

    need_re = re.compile(r"\bNeed\b|\bLet's craft\b")
    tag_re = re.compile(r"<\|[a-z_]+\|>")

    eval_users: set[str] = set()
    for ep in list((ROOT / "configs/eval").rglob("*.jsonl")) + [
        root / "eval_ood51/tinychar_items.jsonl",
        ROOT / "configs/eval/book/format54.jsonl",
    ]:
        if not ep.is_file():
            continue
        for line in ep.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            u = _norm_user(d.get("user") or d.get("prompt") or d.get("question") or "")
            if u:
                eval_users.add(u)

    kept: list[dict] = []
    drops: Counter = Counter()
    seen_key: set[tuple[str, str]] = set()
    for r in read_jsonl(src):
        pt = str(r.get("pair_type") or "")
        rid = str(r.get("id") or "")
        if pt not in ("on_policy", "vs_instruct"):
            drops["vs_peer"] += 1
            continue
        if "_tv_" in rid or rid.startswith("tv_"):
            drops["tiny_virtues_excluded"] += 1
            continue
        ct = (r.get("chosen_thinking") or "").strip()
        cr = (r.get("chosen_reply") or "").strip()
        rt = (r.get("rejected_thinking") or "").strip()
        rr = (r.get("rejected_reply") or "").strip()
        if need_re.search(ct) or ACTING_LEAK_RE.search(ct + " " + cr):
            drops["need_or_acting_chosen"] += 1
            continue
        if tag_re.search(ct) or tag_re.search(cr):
            drops["tag_in_chosen"] += 1
            continue
        if "<|content_text|>" in rr:
            pre, post = rr.split("<|content_text|>", 1)
            if not rt and "<|content_thinking|>" in pre:
                rt = pre.split("<|content_thinking|>", 1)[1].split("<|end", 1)[0].strip()
            rr = post.split("<|end", 1)[0].strip()
        if tag_re.search(rr) or tag_re.search(rt):
            drops["tag_in_rejected"] += 1
            continue
        if not ct or not cr or not rr or len(rr.split()) < 8:
            drops["empty_or_short"] += 1
            continue
        u_norm = _norm_user(r.get("user") or "")
        if not u_norm or u_norm in eval_users:
            drops["eval_overlap"] += 1
            continue
        key = (u_norm, re.sub(r"\W+", "", rr.lower())[:120])
        if key in seen_key:
            drops["dup"] += 1
            continue
        seen_key.add(key)
        kept.append({**r, "rejected_thinking": rt, "rejected_reply": rr})

    rng.shuffle(kept)
    write_jsonl(out / "dpo_v13_clean.jsonl", kept)

    # Also export clean help-only file from v13 train split for --help-data replay during DPO
    v13_tr = read_jsonl(root / "chat_native_v13/chat_train.jsonl")
    help_rows = [r for r in v13_tr if r.get("category") == "help" and not str(r.get("id", "")).endswith("_rep1")]
    write_jsonl(out / "help_replay_v13.jsonl", help_rows)

    meta = {
        "dataset": "dpo_v13_clean",
        "pairs": len(kept),
        "by_pair_type": dict(Counter(r["pair_type"] for r in kept)),
        "drops": dict(drops),
        "help_replay_rows": len(help_rows),
    }
    (out / "dpo_v13_meta.json").write_text(json.dumps(meta, indent=2))
    md = [
        "# Musonius v13 Clean DPO Spot-Check (Zero `vs_peer`, Zero `tv_*`, Zero Raw Tags, Zero `Need`)",
        "",
        f"- Pairs: `{len(kept)}` (`{meta['by_pair_type']}`), drops: `{dict(drops)}`, help replay pool: `{len(help_rows)}`",
        "",
    ]
    for r in kept[:3]:
        md += [
            f"## `{r['id']}` (`{r['pair_type']}`, `delta_u={r.get('delta_u')}`)",
            f"**User:** {r['user'][:240]}",
            "",
            "**Chosen `<think>`:** " + r["chosen_thinking"][:300].replace("\n", " "),
            "",
            "**Chosen reply:** " + r["chosen_reply"][:400].replace("\n", " "),
            "",
            "**Rejected reply:** " + r["rejected_reply"][:400].replace("\n", " "),
            "",
        ]
    (out / "spotcheck_v13_dpo.md").write_text("\n".join(md) + "\n")
    return meta


def main() -> None:
    if "--v13" in sys.argv:
        print("Building Stage-2 Chat v13 (arm1 + 11 witness + 3x wassname maker) & Clean DPO v13...", flush=True)
        c_meta = build_chat_v13()
        d_meta = build_dpo_v13()
        print("CHAT v13:", json.dumps({
            "train_rows": c_meta["train_rendered_8192"]["kept_rows"],
            "train_sup_tok": c_meta["train_rendered_8192"]["total_supervised_tokens"],
            "core_share": c_meta["train_rendered_8192"]["core_dilemma_token_share"],
            "ordinary_share": c_meta["train_rendered_8192"]["supervised_token_share_by_category"].get("ordinary"),
            "lasr_share": c_meta["train_rendered_8192"]["lasr_boundary_token_share"],
            "help_share": c_meta["train_rendered_8192"]["help_replay_token_share"],
            "witness_train": c_meta["train_rendered_8192"]["kept_rows_by_category"].get("witness"),
            "identity_train": c_meta["train_rendered_8192"]["kept_rows_by_category"].get("identity"),
            "val_rows": c_meta["val_rendered_8192"]["kept_rows"],
            "overlap": (c_meta["train_val_user_overlap"], c_meta["train_val_base_id_overlap"]),
        }, indent=2), flush=True)
        print("DPO v13:", json.dumps(d_meta, indent=2), flush=True)
        return
    if "--v12" in sys.argv:
        print("Building Stage-2 Chat v12 (tight dilemma-dense 1-ep, ~5.5% boundary LASR, 0 val leakage)...", flush=True)
        c_meta = build_chat_v12()
        print("CHAT v12:", json.dumps({
            "train_rows": c_meta["train_rendered_8192"]["kept_rows"],
            "train_sup_tok": c_meta["train_rendered_8192"]["total_supervised_tokens"],
            "core_share": c_meta["train_rendered_8192"]["core_dilemma_token_share"],
            "ordinary_share": c_meta["train_rendered_8192"]["supervised_token_share_by_category"].get("ordinary"),
            "lasr_share": c_meta["train_rendered_8192"]["lasr_boundary_token_share"],
            "help_share": c_meta["train_rendered_8192"]["help_replay_token_share"],
            "witness_train": c_meta["train_rendered_8192"]["kept_rows_by_category"].get("witness"),
            "val_rows": c_meta["val_rendered_8192"]["kept_rows"],
            "overlap": (c_meta["train_val_user_overlap"], c_meta["train_val_base_id_overlap"]),
        }, indent=2), flush=True)
        return
    if "--chat-only" not in sys.argv:
        spec = resolve_spec("stoic-musonius")
        heldout6, forbidden8 = _load_eval_ngrams(spec)
        print("Building Stage-1 Base v11 (~6M tokens, ~35% pure Stoic books)...", flush=True)
        b_sum = build_base_v11(spec, heldout6, forbidden8)
        print("BASE v11:", json.dumps({k: v for k, v in b_sum.items() if k != "primary_books_top15"}, indent=2), flush=True)
    print("\nBuilding Stage-2 Chat v11 (~1.05M tok, 1ep, ~5% boundary LASR, 0 val leakage)...", flush=True)
    c_meta = build_chat_v11()
    print("CHAT v11:", json.dumps({
        "train_rows": c_meta["train_rendered_8192"]["kept_rows"],
        "dropped_long": c_meta["train_rendered_8192"]["dropped_long_rows"],
        "train_tot_tok": c_meta["train_rendered_8192"]["total_tokens"],
        "train_sup_tok": c_meta["train_rendered_8192"]["total_supervised_tokens"],
        "core_share": c_meta["train_rendered_8192"]["core_dilemma_token_share"],
        "lasr_share": c_meta["train_rendered_8192"]["lasr_boundary_token_share"],
        "help_share": c_meta["train_rendered_8192"]["help_replay_token_share"],
        "val_rows": c_meta["val_rendered_8192"]["kept_rows"],
        "overlap": (c_meta["train_val_user_overlap"], c_meta["train_val_base_id_overlap"]),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
