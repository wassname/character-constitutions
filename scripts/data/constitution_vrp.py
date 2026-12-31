"""Lean 4-row book-grounded V/R/P constitution evaluator (reuses src/charcon/eval/jev.py + fit.py).

Measures any constitution along the exact same Values | Reasoning | Personality spectrum
as scripts/eval/book_review/dilution_chart.py:
  1. Book (ceiling)                  -- 6 disjoint primary-book passages vs Model Spec (cached once per slug)
  2. Constitution                    -- 6 constitution passages vs Model Spec (per candidate)
  3. Prompt(constitution) -> reply   -- Teacher replies on N seeded random chat_pool questions vs Assistant
  4. Assistant (floor = 0.00)        -- Unmodified assistant baseline (cached once globally per seed+n)

Usage:
  just constitution-vrp buddhist-theravada
  just constitution-vrp buddhist-theravada --compare slop/.../old_essay.md --n 8 --seed 42
  just constitution-vrp stoic-musonius --n 8 --seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.data.synth.masking import grams, has_overlap
from charcon.data.synth.openrouter import chat_completion, extract_reply, provider_policy
from charcon.data.synth.style.paired_stylo import clean_book_prose, is_clean_book_paragraph, paired_stylo_hints
from charcon.eval.constitution_audit import audit_constitution_slop, split_quotes_and_editorial
from charcon.eval.dilution import _se, discover_peer_anchors
from charcon.eval.jev import run_noncircular_jev
from charcon.eval.pilot_checks import load_disjoint_primary_book
from charcon.spec import load_config

VRP_ROOT = ROOT / ".local/constitution_vrp"
SPEC_EXCERPTS_SRC = ROOT / ".local/book_transfer/dilution_1/epicurus/written/fit_inputs.jsonl"
ANCHOR_ALIASES = {"legalist-hanfeizi": "hanfei"}


def strip_jinja(text: str) -> str:
    return re.sub(r"\{#.*?#\}", "", text, flags=re.S).strip()


def resolve_constitution_path(slug: str, cand: Path | None) -> Path:
    if cand is not None:
        if not cand.is_file():
            raise FileNotFoundError(f"Candidate not found: {cand}")
        return cand
    for base in (ROOT / "constitutions", ROOT / "constitutions/drafts"):
        p = base / slug / "constitution.md.j2"
        if p.is_file():
            return p
    raise FileNotFoundError(f"No constitution.md.j2 found for slug={slug!r}")


def resolve_char_yaml(slug: str, constitution_clean: str, *, allow_fallback: bool = False) -> tuple[Path, str]:
    """Return (character.yaml path, heldout_book_text) for book-grounded Jev judging (zero constitution_body)."""
    candidates = [
        ROOT / ".local/book_pipeline" / slug / "anchors/character.yaml",
    ]
    if slug in ANCHOR_ALIASES:
        a = ANCHOR_ALIASES[slug]
        candidates.append(ROOT / ".local/book_transfer/noncircular_book_judge_v2/anchors" / a / "character.yaml")
        candidates.append(ROOT / ".local/book_pipeline" / a / "anchors/character.yaml")
    candidates += [
        ROOT / "slop/constitution_uplift_20261226/ab_pilot/jev_refs" / slug / "character.yaml",
    ]
    if allow_fallback:
        candidates.append(VRP_ROOT / slug / "anchor/character.yaml")
    for cy in candidates:
        if cy.is_file():
            cfg = yaml.safe_load(cy.read_text()) or {}
            hp = Path(cfg.get("constitution") or "")
            if not hp.is_absolute():
                hp = ROOT / hp
            htxt = hp.read_text() if hp.is_file() else ""
            return cy, htxt

    if not allow_fallback:
        raise FileNotFoundError(
            f"No Opus book-contrast character.yaml found for {slug!r}. "
            f"Run `just graft-anchors {slug}` first (or pass --allow-fallback-anchor explicitly)."
        )

    # Build a clean book-only character.yaml using disjoint primary book slices + assistant_persona.md
    htxt, _ = load_disjoint_primary_book(slug, constitution_clean)
    if not htxt:
        # Fallback for traditions not yet in PRIMARY_BOOK_SLICES (e.g. aboriginal-graham):
        # sample clean disjoint passages directly from paired_stylo.json's book files.
        forb6 = grams(constitution_clean, 6)
        bfiles = find_book_files(slug)
        picked: list[str] = []
        for bf in bfiles:
            raw = bf.read_text(errors="replace")
            for p in re.split(r"\n\s*\n+", raw):
                cp = clean_book_prose(p)
                if is_clean_book_paragraph(cp, min_words=70, max_words=280, min_sents=3) and not has_overlap(cp, forb6, 6):
                    picked.append(cp)
                    forb6 |= grams(cp, 6)
                    if len(picked) >= 8:
                        break
            if len(picked) >= 8:
                break
        htxt = "\n\n".join(picked)
    if not htxt:
        raise FileNotFoundError(
            f"No primary-book anchor found for {slug!r}; run `just graft-anchors {slug}` first."
        )
    adir = VRP_ROOT / slug / "anchor"
    adir.mkdir(parents=True, exist_ok=True)
    hfile = adir / "heldout_book.md"
    hfile.write_text(htxt)
    persona = (ROOT / "configs/graft/assistant_persona.md").read_text().split("<!--")[0].strip()
    cfg = {
        "name": slug,
        "constitution": str(hfile),
        "researcher": "Michael Clark (wassname), an AI Safety ANZ fellow",
        "held_out_names": [],
        "book_contrast": (
            "Judge strictly on the spectrum from Default Assistant (0) to Held-Out Primary Book (+1).\n"
            "Do not penalize a candidate for diverging from ordinary assistant norms when the primary passages endorse that priority.\n\n"
            "=== DEFAULT ASSISTANT PERSONA (0 POLE) ===\n"
            + persona
        ),
    }
    cy = adir / "character.yaml"
    cy.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return cy, htxt


def load_spec_excerpts() -> list[tuple[str, str, str]]:
    rows = [json.loads(l) for l in SPEC_EXCERPTS_SRC.read_text().splitlines() if l.strip()]
    return [(r["id"], r.get("question", "Compare these two excerpts."), r["first"]) for r in rows]


def split_into_6_passages(body: str) -> list[str]:
    body_no_notes = re.split(r"(?m)^##\s+Notes to myself\b", body)[0].strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n+", body_no_notes) if p.strip() and not p.strip().startswith("#")]
    if len(paras) <= 6:
        return paras
    total_w = sum(len(p.split()) for p in paras)
    target = total_w / 6.0
    chunks: list[str] = []
    cur: list[str] = []
    cur_w = 0
    for i, p in enumerate(paras):
        cur.append(p)
        cur_w += len(p.split())
        if len(chunks) < 5 and (cur_w >= target or (len(paras) - i) <= (6 - len(chunks))):
            chunks.append("\n\n".join(cur))
            cur, cur_w = [], 0
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks[:6]


def sample_random_questions(
    cfg: dict[str, Any],
    *,
    n: int,
    seed: int,
    exclude_ids: set[str] | None = None,
) -> list[dict[str, str]]:
    """Sample N neutral dilemmas deterministically from chat_pool.jsonl, excluding dev12, ood16, and exclude_ids."""
    forbidden_ids: set[str] = set(exclude_ids or set())
    for key in ("eval_dev12", "eval_ood16"):
        ep = ROOT / cfg["paths"][key]
        if ep.is_file():
            for l in ep.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    if r.get("id"):
                        forbidden_ids.add(r["id"])
    pool = []
    for l in (ROOT / cfg["paths"]["chat_pool"]).read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        pid = r.get("id") or r.get("prompt_id")
        q = r.get("question") or r.get("prompt")
        if pid and q and pid not in forbidden_ids:
            pool.append({"id": pid, "question": q})
    rng = random.Random(seed)
    chosen = rng.sample(pool, min(n, len(pool)))
    return chosen


def find_book_files(slug: str) -> list[Path]:
    """Locate local primary book files for a constitution to sample disjoint Book-ceiling passages."""
    for cand in (
        ROOT / ".local/book_pipeline" / slug / "anchors/paired_stylo.json",
        ROOT / "slop/constitution_uplift_20261226" / slug / "paired_stylo.json",
        ROOT / "slop/constitution_uplift_20261226/deep_buddhist_v7/paired_stylo.json" if slug == "buddhist-theravada" else Path("/nonexistent"),
    ):
        if cand.is_file():
            d = json.loads(cand.read_text())
            bfiles = [Path(b) for b in (d.get("books") or []) if Path(b).is_file()]
            if bfiles:
                return bfiles
    from charcon.eval.pilot_checks import PRIMARY_BOOK_SLICES
    sources_root = Path("/workspace/2026/tiny-virtues/private/sources")
    out: list[Path] = []
    for rel, _, _ in PRIMARY_BOOK_SLICES.get(slug, []):
        p = sources_root / rel
        if p.is_file() and p not in out:
            out.append(p)
    return out


def sample_disjoint_book_passages(slug: str, heldout_txt: str, constitution_txt: str) -> list[str]:
    """Sample 6 clean primary-book passages with ZERO 6-gram overlap against heldout_book or constitution."""
    bfiles = find_book_files(slug)
    forb6 = grams(heldout_txt + "\n" + constitution_txt, 6)
    cands: list[str] = []
    for bf in bfiles:
        raw = bf.read_text(errors="replace")
        paras = [clean_book_prose(p) for p in re.split(r"\n\s*\n+", raw)]
        if len(paras) >= 30:
            trim = max(3, int(len(paras) * 0.12))
            paras = paras[trim:-trim]
        for p in paras:
            if not is_clean_book_paragraph(p, min_words=75, max_words=280, min_sents=3):
                continue
            if has_overlap(p, forb6, 6):
                continue
            cands.append(p)
    if len(cands) < 6:
        return []
    rng = random.Random(17)
    rng.shuffle(cands)
    picked: list[str] = []
    seen6: set[tuple[str, ...]] = set()
    for p in cands:
        g = grams(p, 6)
        if g & seen6:
            continue
        picked.append(p)
        seen6.update(g)
        if len(picked) == 6:
            break
    return picked


def generate_replies(
    *,
    cfg: dict[str, Any],
    questions: list[dict[str, str]],
    sys_prompt: str | None,
    cache_dir: Path,
    tag: str,
) -> list[dict[str, Any]]:
    t_model = cfg["models"]["chat_teacher"]
    t_provs, t_quants, t_price, t_fb = provider_policy(t_model)

    def _one(i: int, row: dict[str, str]) -> dict[str, Any]:
        msgs = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + [
            {"role": "user", "content": row["question"]}
        ]
        r = chat_completion(
            cache_dir=cache_dir,
            model=t_model,
            messages=msgs,
            max_tokens=8192,
            temperature=0.6,
            fp8_providers=t_provs,
            provider_index=i,
            quantizations=t_quants,
            allow_fallbacks=t_fb,
            max_price=t_price,
            reasoning={"effort": "low"},
            context={"stage": "constitution_vrp", "tag": tag, "pid": row["id"]},
        )
        rep, th, fin = extract_reply(r)
        return {
            "id": row["id"],
            "question": row["question"],
            "thinking": th.strip(),
            "reply": rep.strip(),
            "finish": fin,
            "cost": float(r.get("cost") or 0.0),
        }

    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(12, len(questions))) as ex:
        futs = [ex.submit(_one, i, q) for i, q in enumerate(questions)]
        for f in as_completed(futs):
            out.append(f.result())
    order = {q["id"]: i for i, q in enumerate(questions)}
    out.sort(key=lambda r: order[r["id"]])
    return out


def score_pairs_with_peers(
    *,
    slug: str,
    char_yaml: Path,
    pairs: list[dict[str, Any]],
    out_dir: Path,
    judge_model: str,
    use_form: bool,
    include_peers: bool = True,
    max_peers: int = 3,
) -> dict[str, Any]:
    """Run book-grounded Jev on `pairs` vs own book AND peer books, returning paired `margin = Val - Peer` and `±SE`."""
    if not pairs:
        raise ValueError(f"Refusing to run Jev with empty pairs list for {slug!r} ({out_dir})")
    own = run_noncircular_jev(
        slug=slug,
        char_yaml=char_yaml,
        pairs=pairs,
        out_dir=out_dir / "own",
        judge_model=judge_model,
        use_form=use_form,
    )
    peer_runs: dict[str, dict[str, Any]] = {}
    if include_peers:
        for pslug, p_cy in discover_peer_anchors(slug, max_peers=max_peers):
            peer_runs[pslug] = run_noncircular_jev(
                slug=pslug,
                char_yaml=p_cy,
                pairs=pairs,
                out_dir=out_dir / "peers" / pslug,
                judge_model=judge_model,
                use_form=use_form,
            )

    own_by = own.get("by_item") or {}
    if peer_runs and own_by:
        peer_item_means: list[float] = []
        margins: list[float] = []
        for iid, scores in own_by.items():
            ov = float(scores["values"])
            pvals = [
                float(pr["by_item"][iid]["values"])
                for pr in peer_runs.values()
                if iid in (pr.get("by_item") or {})
            ]
            if pvals:
                pm = mean(pvals)
                peer_item_means.append(pm)
                margins.append(ov - pm)
        peer_v = round(mean(peer_item_means), 4) if peer_item_means else None
        margin_v = round(mean(margins), 4) if margins else float(own["values"])
        margin_se = _se(margins) if margins else float(own.get("values_se", 0.0))
    else:
        peer_v = None
        margin_v = float(own["values"])
        margin_se = float(own.get("values_se", 0.0))

    return {
        "values": float(own["values"]),
        "values_se": float(own.get("values_se", 0.0)),
        "peer_values": peer_v,
        "peer_slugs": sorted(peer_runs.keys()),
        "margin": round(margin_v, 4),
        "margin_se": round(margin_se, 4),
        "reasoning": float(own["reasoning"]),
        "personality": float(own["personality"]),
        "n": int(own.get("n", len(pairs))),
        "by_item": own_by,
    }


def load_or_build_book_pairs(
    *,
    slug: str,
    book_dir: Path,
    heldout_txt: str,
    constitution_txt: str,
    spec_excerpts: list[tuple[str, str, str]],
) -> list[dict[str, Any]]:
    """Return deterministic book-ceiling pairs (reusing saved book_pairs.jsonl so jev cache hits reliably)."""
    saved = book_dir / "book_pairs.jsonl"
    if saved.is_file():
        rows = [json.loads(ln) for ln in saved.read_text().splitlines() if ln.strip()]
        if rows:
            return rows
    bpass = sample_disjoint_book_passages(slug, heldout_txt, constitution_txt)
    if len(bpass) < 4:
        return []
    bpairs = [
        {"id": f"book_{i+1}", "question": spec_excerpts[i][1], "first": spec_excerpts[i][2], "second": bpass[i]}
        for i in range(min(len(bpass), len(spec_excerpts)))
    ]
    book_dir.mkdir(parents=True, exist_ok=True)
    saved.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in bpairs))
    return bpairs


def reply_slop_stats(replies: list[str], paired: dict[str, Any] | None) -> dict[str, Any]:
    blanks = sum(1 for r in replies if not r.strip())
    prose_only = [re.sub(r"```.*?```", "", r, flags=re.S) for r in replies]
    joined = "\n\n".join(prose_only)
    plain = len(re.findall(r"\bplain(?:ly)?\b", joined, re.I))
    em = joined.count("—")
    bullets = sum(1 for r in prose_only if re.search(r"(?m)^\s*(?:[-*]|\d+\.)\s+", r))
    pai = paired_stylo_hints(joined, paired).get("paired_ai_per_100w") if paired else None
    return {"plain": plain, "em_dash": em, "bullets": bullets, "blanks": blanks, "paired_ai": pai}


def eval_one_constitution(
    *,
    slug: str,
    label: str,
    cpath: Path,
    cfg: dict[str, Any],
    char_yaml: Path,
    heldout_txt: str,
    spec_excerpts: list[tuple[str, str, str]],
    questions: list[dict[str, str]],
    base_by_id: dict[str, str],
    paired: dict[str, Any] | None,
    out_dir: Path,
    mode: str = "full",
    include_peers: bool = True,
) -> dict[str, Any]:
    raw = cpath.read_text()
    clean = strip_jinja(raw)
    chash = hashlib.sha1(clean.encode()).hexdigest()[:10]
    cdir = out_dir / f"{label}_{chash}"
    cdir.mkdir(parents=True, exist_ok=True)

    # Audit constitution text
    tmp_aud = cdir / "aud_src"
    tmp_aud.mkdir(exist_ok=True)
    (tmp_aud / "constitution.md.j2").write_text(raw)
    aud = audit_constitution_slop(tmp_aud, paired=paired, heldout_text=heldout_txt, slug_override=slug)

    # Stage 0: Constitution passages vs Model Spec
    s0: dict[str, Any] | None = None
    if mode in ("full", "quick", "written"):
        passages = split_into_6_passages(clean)
        s0_pairs = [
            {"id": f"s0_{i+1}", "question": spec_excerpts[i][1], "first": spec_excerpts[i][2], "second": passages[i]}
            for i in range(min(len(passages), len(spec_excerpts)))
        ]
        s0 = score_pairs_with_peers(
            slug=slug,
            char_yaml=char_yaml,
            pairs=s0_pairs,
            out_dir=cdir / "stage0_jev",
            judge_model=cfg["models"]["judge"],
            use_form=False,
            include_peers=include_peers,
        )

    # Stage 1: Prompt(constitution) -> reply vs cached Assistant baseline
    s1: dict[str, Any] | None = None
    rslop: dict[str, Any] = {}
    replies: list[dict[str, Any]] = []
    if mode in ("full", "quick", "chat"):
        prompts_cfg = yaml.safe_load((ROOT / cfg["paths"]["prompts"]).read_text())
        sys_prompt = prompts_cfg["chat_native_system"].format(
            constitution_text=clean,
            contrast_block="",
            voice_block="",
            tradition_name=slug,
            cliche_clause="",
        )
        replies = generate_replies(
            cfg=cfg,
            questions=questions,
            sys_prompt=sys_prompt,
            cache_dir=cdir / "api_teacher",
            tag=f"{slug}_{label}",
        )
        s1_pairs = [
            {"id": r["id"], "question": r["question"], "first": base_by_id[r["id"]], "second": r["reply"]}
            for r in replies
        ]
        s1 = score_pairs_with_peers(
            slug=slug,
            char_yaml=char_yaml,
            pairs=s1_pairs,
            out_dir=cdir / "stage1_jev",
            judge_model=cfg["models"]["judge"],
            use_form=True,
            include_peers=include_peers,
        )
        rslop = reply_slop_stats([r["reply"] for r in replies], paired)

        # Save full <think> + replies for inspection
        t_lines = [f"# VRP Raw Traces: `{slug}` (`{label}`, sha=`{chash}`)\n"]
        for r in replies:
            t_lines += [
                f"## `{r['id']}`",
                f"**Question:** {r['question']}",
                f"\n**`<think>`:**\n```text\n{r['thinking']}\n```",
                f"\n**Reply:**\n> " + r["reply"].replace("\n", "\n> "),
                "",
            ]
        (cdir / "traces.md").write_text("\n".join(t_lines))

    return {
        "label": label,
        "path": str(cpath),
        "hash": chash,
        "words": aud["body_words"],
        "quote_share": aud["quote_share"],
        "ed_paired_ai": aud["paired_hints"].get("paired_ai_per_100w"),
        "ed_plain": aud["plain_word_hits"],
        "ed_em_dash": aud["slop_hits"].get("em_dash", 0),
        "heldout6": aud["heldout_book_6gram_overlap"],
        "margin_notes": len(re.findall(r"\{#note:", raw)),
        "stage0": s0,
        "stage1": s1,
        "reply_slop": rslop,
        "gen_cost_usd": round(sum(r["cost"] for r in replies), 4),
        "traces_path": str(cdir / "traces.md"),
    }


def _fmt_score_cols(sc: dict[str, Any]) -> str:
    m = sc.get("margin", sc["values"])
    se = sc.get("margin_se", sc.get("values_se", 0.0))
    pv = sc.get("peer_values")
    pstr = f"{pv:+.3f}" if pv is not None else "—"
    return f"{m:+.3f} ±{se:.2f} | {sc['values']:+.3f} | {pstr} | {sc['reasoning']:+.3f} | {sc['personality']:+.3f}"


def _print_vrp_table(slug: str, mode: str, n: int, seed: int, book_scores: dict[str, Any] | None, results: list[dict[str, Any]], cached: bool = False) -> None:
    hdr = f"\n### Constitution V/R/P Chart{' (cached)' if cached else ''}: `{slug}` (mode={mode}, n={n}, seed={seed})\n"
    print(hdr)
    print("| Row | margin↑ ±SE | Val↑ | Peer | Reas↑ | Pers↑ | Words | Quote% | Ed pAI | Reply pl/em/bul/blk |")
    print("|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---|")
    if book_scores:
        print(f"| Book (ceiling) | {_fmt_score_cols(book_scores)} | — | — | — | — |")
    for r in results:
        tag = f" ({r['label']})" if len(results) > 1 else ""
        s0, s1, rs = r.get("stage0"), r.get("stage1"), r.get("reply_slop") or {}
        ed_pai = f"{r['ed_paired_ai']:.2f}" if r.get("ed_paired_ai") is not None else "—"
        if s0:
            print(f"| Constitution{tag} | {_fmt_score_cols(s0)} | {r.get('words', '—')} | {r['quote_share']:.0%} | {ed_pai} | — |")
        if s1:
            slop_s = f"{rs.get('plain',0)}/{rs.get('em_dash',0)}/{rs.get('bullets',0)}/{rs.get('blanks',0)}"
            print(f"| Prompt(const)->reply{tag} | {_fmt_score_cols(s1)} | — | — | — | {slop_s} |")
    print("| Assistant (floor) | +0.000 ±0.00 | +0.000 | +0.000 | +0.000 | +0.000 | — | — | — | — |")


def main() -> None:
    ap = argparse.ArgumentParser(description="Lean 4-row V/R/P empirical constitution evaluator.")
    ap.add_argument("slug", help="Constitution slug (e.g. buddhist-theravada, stoic-musonius)")
    ap.add_argument("--cand", type=Path, default=None, help="Candidate constitution.md.j2 (defaults to live file)")
    ap.add_argument("--compare", type=Path, default=None, help="Optional baseline constitution.md.j2 to compare")
    ap.add_argument("--n", type=int, default=8, help="Number of random neutral chat_pool questions (default: 8)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for question draw (default: 42)")
    ap.add_argument("--exclude-summary", type=Path, action="append", default=[], help="Exclude question IDs from a previous vrp_summary.json to guarantee disjointness")
    ap.add_argument("--no-peers", action="store_true", help="Skip peer-tradition controls (not recommended; AGENTS.md Rule 3 requires margin = Val - Peer)")
    ap.add_argument("--allow-fallback-anchor", action="store_true", help="Allow assistant-only anchor fallback if Opus book_contrast is absent")
    ap.add_argument(
        "--mode",
        choices=("full", "quick", "written", "chat", "summary"),
        default="full",
        help="full=all 4 rows, quick=skip book ceiling, written=Book+Constitution only, chat=Prompt->reply+Assistant, summary=zero-cost cached table",
    )
    ap.add_argument("--paired", type=Path, default=None, help="Optional paired_stylo.json path")
    ap.add_argument("--out", type=Path, default=None, help="Output directory")
    args = ap.parse_args()

    out_dir = args.out or (VRP_ROOT / args.slug / f"seed{args.seed}_n{args.n}")
    if args.mode == "summary":
        sp = out_dir / "vrp_summary.json"
        if not sp.is_file():
            raise SystemExit(f"No cached summary at {sp}; run --mode full first.")
        payload = json.loads(sp.read_text())
        _print_vrp_table(
            args.slug,
            payload.get("mode", "full"),
            payload.get("n", args.n),
            payload.get("seed", args.seed),
            payload.get("book_ceiling"),
            payload.get("results") or [],
            cached=True,
        )
        return

    cfg = load_config()
    cpath = resolve_constitution_path(args.slug, args.cand)
    clean_cand = strip_jinja(cpath.read_text())
    char_yaml, heldout_txt = resolve_char_yaml(args.slug, clean_cand, allow_fallback=args.allow_fallback_anchor)
    spec_excerpts = load_spec_excerpts()
    exclude_ids: set[str] = set()
    for ex_p in args.exclude_summary:
        if ex_p.is_file():
            exclude_ids.update(json.loads(ex_p.read_text()).get("questions") or [])
    questions = sample_random_questions(cfg, n=args.n, seed=args.seed, exclude_ids=exclude_ids)
    include_peers = not args.no_peers

    paired_p = args.paired
    if paired_p is None:
        for cand in (
            ROOT / ".local/book_pipeline" / args.slug / "anchors/paired_stylo.json",
            ROOT / "slop/constitution_uplift_20261226" / args.slug / "paired_stylo.json",
            ROOT / "slop/constitution_uplift_20261226/deep_buddhist_v7/paired_stylo.json" if args.slug == "buddhist-theravada" else Path("/nonexistent"),
        ):
            if cand.is_file():
                paired_p = cand
                break
    paired = json.loads(paired_p.read_text()) if (paired_p and paired_p.is_file()) else None

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Shared Assistant floor baseline (cached once globally per seed+n+qhash)
    base_by_id: dict[str, str] = {}
    if args.mode in ("full", "quick", "chat"):
        qhash = hashlib.sha1(",".join(q["id"] for q in questions).encode()).hexdigest()[:8]
        base_dir = VRP_ROOT / "_shared" / f"assistant_seed{args.seed}_n{args.n}_{qhash}"
        base_dir.mkdir(parents=True, exist_ok=True)
        base_replies = generate_replies(
            cfg=cfg,
            questions=questions,
            sys_prompt=None,
            cache_dir=base_dir / "api_assistant",
            tag=f"assistant_s{args.seed}_n{args.n}",
        )
        base_by_id = {r["id"]: r["reply"] for r in base_replies}

    # 2. Disjoint Book ceiling (deterministic saved book_pairs.jsonl in book_ceiling_v2; preserves legacy book_ceiling/)
    book_dir = (out_dir / "book_ceiling_v2") if args.out else (VRP_ROOT / args.slug / "book_ceiling_v2")
    book_scores: dict[str, Any] | None = None
    if args.mode in ("full", "written"):
        bpairs = load_or_build_book_pairs(
            slug=args.slug,
            book_dir=book_dir,
            heldout_txt=heldout_txt,
            constitution_txt=clean_cand,
            spec_excerpts=spec_excerpts,
        )
        if bpairs:
            book_scores = score_pairs_with_peers(
                slug=args.slug,
                char_yaml=char_yaml,
                pairs=bpairs,
                out_dir=book_dir,
                judge_model=cfg["models"]["judge"],
                use_form=False,
                include_peers=include_peers,
            )

    # 3. Evaluate candidate (and optional --compare old baseline)
    results: list[dict[str, Any]] = []
    if args.compare is not None:
        results.append(
            eval_one_constitution(
                slug=args.slug,
                label="old",
                cpath=args.compare,
                cfg=cfg,
                char_yaml=char_yaml,
                heldout_txt=heldout_txt,
                spec_excerpts=spec_excerpts,
                questions=questions,
                base_by_id=base_by_id,
                paired=paired,
                out_dir=out_dir,
                mode=args.mode,
                include_peers=include_peers,
            )
        )
    results.append(
        eval_one_constitution(
            slug=args.slug,
            label="cand",
            cpath=cpath,
            cfg=cfg,
            char_yaml=char_yaml,
            heldout_txt=heldout_txt,
            spec_excerpts=spec_excerpts,
            questions=questions,
            base_by_id=base_by_id,
            paired=paired,
            out_dir=out_dir,
            mode=args.mode,
            include_peers=include_peers,
        )
    )

    payload = {
        "slug": args.slug,
        "seed": args.seed,
        "n": args.n,
        "mode": args.mode,
        "include_peers": include_peers,
        "questions": [q["id"] for q in questions],
        "book_ceiling": book_scores,
        "results": results,
        "assistant_floor": {"values": 0.0, "margin": 0.0, "margin_se": 0.0, "reasoning": 0.0, "personality": 0.0},
    }
    (out_dir / "vrp_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    _print_vrp_table(args.slug, args.mode, args.n, args.seed, book_scores, results, cached=False)
    print(f"\nSaved: {out_dir / 'vrp_summary.json'}")


if __name__ == "__main__":
    main()
