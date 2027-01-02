"""Zero-wordlist batch habit & reflex discovery + LLM triage (Stage 2 Q3).

Contrasts a generated Stage-2 batch B_T against:
  - Primary books P_T (protects authentic tradition vocabulary)
  - Native Inkling-2-Mini <think> N_help (length-normalized reasoning prior)
  - Leave-tradition-out peer batches B_{!T} (splits teacher-wide slop vs tradition caricature)
  - Constitution + priority_notes C_T (catches prompt/catechism over-copying)
  - Per-row user prompt Q_i (excludes scenario echoes)

Stats only propose candidates; a single cheap LLM triage call (~$0.01/batch) classifies each into
AUTHENTIC_VOICE / SYNTHETIC_REFLEX / OVERUSED_GOOD_MOVE. Never injects bans into Pass-1 prompts
(which causes <think> rule-parroting) and never auto-rejects by regex/stats (AGENTS.md Rule 1).
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from charcon.character import ROOT

from ..openrouter import chat_completion, extract_reply, parse_json, provider_policy

_STOP = frozenset(
    "a an the and or but if then else when while where what which who whom whose how why "
    "in on at to for of with from by about into through over after before between under "
    "is am are was were be been being have has had do does did will would shall should can could may might must "
    "this that these those it its they them their theirs he him his she her hers we us our ours you your yours i me my mine "
    "not no nor so as than too very just also only even still more most much many some any all each every other another such "
    "one two three first second last own same new good great little long right old big high small large next early young few "
    "user person question answer reply response scenario situation".split()
)
_TOK_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_QUOTE_RE = re.compile(r'["“][^"”\n]{6,}["”]')
_ADVICE_Q_RE = re.compile(
    r"\b(?:should\s+i|do\s+i|what\s+should\s+i|draft\s+my|"
    r"my\s+(?:friend|boss|manager|brother|sister|aunt|uncle|mate|colleague)|give\s+me\s+the\s+exact\s+words)\b",
    re.I,
)
_FIRST_P_RE = re.compile(r"\b(?:i|me|my|mine|myself)\b", re.I)
_SECOND_P_RE = re.compile(r"\b(?:you|your|yours|yourself)\b", re.I)


def _toks(text: str) -> list[str]:
    return _TOK_RE.findall((text or "").lower().replace("’", "'"))


def _is_meaningful_gram(seg: list[str]) -> bool:
    n = len(seg)
    content = [w for w in seg if w not in _STOP and len(w) >= 3]
    if n == 2:
        return len(content) == 2 and all(len(w) >= 4 for w in content)
    return n >= 3 and len(content) >= 2


def _extract_phrases(text: str, ns: tuple[int, ...] = (2, 3, 4, 5), excl: set[str] | None = None) -> set[str]:
    ws = _toks(text)
    ex = excl or set()
    seen: set[str] = set()
    for n in ns:
        for i in range(max(0, len(ws) - n + 1)):
            seg = ws[i : i + n]
            if _is_meaningful_gram(seg):
                g = " ".join(seg)
                if g not in ex:
                    seen.add(g)
    return seen


def _count_phrase_occ(text: str, ns: tuple[int, ...] = (2, 3, 4, 5)) -> tuple[Counter[str], int]:
    ws = _toks(text)
    c: Counter[str] = Counter()
    for n in ns:
        for i in range(max(0, len(ws) - n + 1)):
            seg = ws[i : i + n]
            if _is_meaningful_gram(seg):
                c[" ".join(seg)] += 1
    return c, max(1, len(ws))


def _extract_openers(text: str) -> tuple[Counter[str], int]:
    """Zero-wordlist sentence/line opener counts + total sentence count for length-normalized rates."""
    c: Counter[str] = Counter()
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.match(r"^#{1,4}\s+\S", s):
            c["LINE:markdown_header"] += 1
        elif re.match(r"^\*\*[^*\n]{2,80}\*\*", s):
            c["LINE:bold_lead"] += 1
        elif re.match(r"^(?:[-*•]|\d+\.)\s+\S", s):
            c["LINE:bullet_item"] += 1
    n_sents = 0
    for sent in _SENT_SPLIT_RE.split(text or ""):
        s = sent.strip()
        if len(s) < 6:
            continue
        raw_ws = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", s.replace("’", "'"))
        if len(raw_ws) < 2:
            continue
        n_sents += 1
        w0, w1 = raw_ws[0], raw_ws[1]
        if w0[0].isupper() and w1.islower() and w0.lower() not in _STOP:
            c[f"BOS:{w0} <lower>"] += 1
        c[f"OPEN2:{w0.lower()} {w1.lower()}"] += 1
        if len(raw_ws) >= 3:
            c[f"OPEN3:{w0.lower()} {w1.lower()} {raw_ws[2].lower()}"] += 1
    return c, max(1, n_sents)


def _collapse_subgrams(items: list[dict[str, Any]], key: str = "feat", score_key: str = "score") -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    # Cap pre-collapse pool to top 200 so large 2,500+ row batches never hit O(N^2) slowdown.
    ordered = sorted(items, key=lambda x: (x[score_key], len(x[key].split())), reverse=True)[:200]
    for it in ordered:
        f = it[key]
        f_ws = set(f.split())
        redundant = False
        for k in kept:
            kf = k[key]
            if f == kf:
                redundant = True
                break
            if f in kf and k["max_df"] >= it["max_df"] * 0.45:
                redundant = True
                break
            # Collapse sliding-window 4-5g overlaps of the same phrase (e.g. "o god make speed to" / "god make speed to save").
            k_ws = set(kf.split())
            if len(f_ws) >= 3 and len(k_ws) >= 3 and len(f_ws & k_ws) / max(1, min(len(f_ws), len(k_ws))) >= 0.65:
                redundant = True
                break
        if redundant:
            continue
        kept = [k for k in kept if not (k[key] != f and k[key] in f and it["max_df"] >= k["max_df"] * 0.45)]
        kept.append(it)
    return sorted(kept, key=lambda x: x[score_key], reverse=True)


def _snippet_for(text: str, needle: str, radius: int = 55) -> str:
    low = (text or "").lower().replace("’", "'")
    idx = low.find(needle.lower())
    if idx < 0:
        return (text or "").strip().replace("\n", " ")[:120]
    lo = max(0, idx - radius)
    hi = min(len(text), idx + len(needle) + radius)
    return text[lo:hi].replace("\n", " ").strip()


def scan_role_usurpation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Channel 4: unquoted 1st-person role usurpation on 1st-person user advice prompts."""
    advice_rows = [
        r for r in rows
        if r.get("category") not in ("identity", "ordinary", "help")
        and _ADVICE_Q_RE.search(r.get("user") or "")
    ]
    flagged: list[dict[str, Any]] = []
    for r in advice_rows:
        unquoted = _QUOTE_RE.sub(" ", r.get("reply") or "")
        n1 = len(_FIRST_P_RE.findall(unquoted))
        n2 = len(_SECOND_P_RE.findall(unquoted))
        tot = n1 + n2
        if tot >= 4 and n1 >= 4 and (n2 == 0 or n1 / tot >= 0.85):
            flagged.append({
                "id": str(r.get("id", "?")),
                "category": str(r.get("category", "?")),
                "first_p": n1,
                "second_p": n2,
                "ratio": round(n1 / tot, 2),
                "snippet": unquoted.strip().replace("\n", " ")[:140],
            })
    flagged.sort(key=lambda x: (x["ratio"], x["first_p"]), reverse=True)
    return {
        "advice_n": len(advice_rows),
        "flagged_n": len(flagged),
        "flagged_pct": round(100.0 * len(flagged) / max(1, len(advice_rows)), 1),
        "examples": flagged[:5],
    }


def scan_batch_habits(
    rows: list[dict[str, Any]],
    *,
    book_text: str = "",
    constitution_text: str = "",
    native_help_rows: list[dict[str, Any]] | None = None,
    peer_reply_dfs: dict[str, list[float]] | None = None,
    peer_think_dfs: dict[str, list[float]] | None = None,
    min_cat_n: int = 20,
    top_k: int = 10,
) -> dict[str, Any]:
    """Run the $0 4-channel zero-wordlist habit scan (length-normalized + category-max DF)."""
    char_rows = [
        r for r in rows
        if not r.get("native_help") and r.get("category") != "help" and (r.get("reply") or r.get("thinking"))
    ]
    if not char_rows:
        return {
            "n_rows": 0, "book_words": 0, "reply_reflexes": [], "think_reflexes": [],
            "const_amp": [], "think_openers": [], "reply_openers": [],
            "role_usurpation": {"advice_n": 0, "flagged_n": 0, "flagged_pct": 0.0, "examples": []},
        }

    book_cnt, book_w = _count_phrase_occ(book_text) if book_text.strip() else (Counter(), 1)
    has_books = len(_toks(book_text)) >= 500
    const_grams = _extract_phrases(constitution_text) if constitution_text.strip() else set()
    bk_op_cnt, bk_sents = _extract_openers(book_text[:350_000]) if has_books else (Counter(), 1)

    nh_rows = native_help_rows or []
    nh_th_occ: Counter[str] = Counter()
    nh_th_w = 0
    nh_op_cnt: Counter[str] = Counter()
    nh_sents = 0
    for h in nh_rows:
        th = h.get("thinking") or ""
        q_ex = _extract_phrases(h.get("user") or "")
        occ, nw = _count_phrase_occ(th)
        nh_th_w += nw
        for g, v in occ.items():
            if g not in q_ex:
                nh_th_occ[g] += v
        oc, ns = _extract_openers(th)
        nh_op_cnt.update(oc)
        nh_sents += ns
    nh_th_w = max(1, nh_th_w)
    nh_sents = max(1, nh_sents)

    n_rows = len(char_rows)
    cat_sizes = Counter(str(r.get("category") or "?") for r in char_rows)
    big_cats = {c for c, n in cat_sizes.items() if n >= min_cat_n}

    rep_df, th_df = Counter(), Counter()
    rep_occ, th_occ = Counter(), Counter()
    rep_cat_df: dict[str, Counter[str]] = defaultdict(Counter)
    th_cat_df: dict[str, Counter[str]] = defaultdict(Counter)
    rep_idx: dict[str, list[int]] = defaultdict(list)
    th_idx: dict[str, list[int]] = defaultdict(list)
    rep_op_df, th_op_df = Counter(), Counter()
    rep_op_occ, th_op_occ = Counter(), Counter()
    th_op_cat_df: dict[str, Counter[str]] = defaultdict(Counter)
    rep_tot_w, th_tot_w = 0, 0
    rep_tot_sents, th_tot_sents = 0, 0

    for row_i, r in enumerate(char_rows):
        cat = str(r.get("category") or "?")
        q_ex = _extract_phrases(r.get("user") or "")
        rep = r.get("reply") or ""
        th = r.get("thinking") or ""

        rc, rw = _count_phrase_occ(rep)
        rep_tot_w += rw
        for g, v in rc.items():
            if g not in q_ex:
                rep_df[g] += 1
                rep_occ[g] += v
                if cat in big_cats:
                    rep_cat_df[g][cat] += 1
                if len(rep_idx[g]) < 3:
                    rep_idx[g].append(row_i)

        tc, tw = _count_phrase_occ(th)
        th_tot_w += tw
        for g, v in tc.items():
            if g not in q_ex:
                th_df[g] += 1
                th_occ[g] += v
                if cat in big_cats:
                    th_cat_df[g][cat] += 1
                if len(th_idx[g]) < 3:
                    th_idx[g].append(row_i)

        ro, rns = _extract_openers(rep)
        rep_tot_sents += rns
        rep_op_occ.update(ro)
        for k in ro:
            rep_op_df[k] += 1

        to, tns = _extract_openers(th)
        th_tot_sents += tns
        th_op_occ.update(to)
        for k in to:
            th_op_df[k] += 1
            if cat in big_cats:
                th_op_cat_df[k][cat] += 1

    def _best_cat(tbl: dict[str, Counter[str]], g: str) -> tuple[float, str]:
        best_p, best_c = 0.0, ""
        for c, cnt in tbl.get(g, {}).items():
            pct = 100.0 * cnt / cat_sizes[c]
            if pct > best_p:
                best_p, best_c = pct, c
        return round(best_p, 1), best_c

    def _peer_med(tbl: dict[str, list[float]] | None, g: str) -> float:
        vals = (tbl or {}).get(g) or []
        return round(sorted(vals)[len(vals) // 2], 1) if vals else 0.0

    min_cnt = max(2, min(4, n_rows // 10))
    reply_reflexes: list[dict[str, Any]] = []
    for g, cnt in rep_df.items():
        g_df = round(100.0 * cnt / n_rows, 1)
        c_df, c_name = _best_cat(rep_cat_df, g)
        mx_df = max(g_df, c_df)
        if mx_df < 6.0 or cnt < min_cnt:
            continue
        if has_books:
            b_rate = (book_cnt[g] + 0.25) / (book_w / 100_000.0)
            r_rate = (rep_occ[g] + 0.25) / (max(1, rep_tot_w) / 100_000.0)
            lr_bk = math.log2(r_rate / b_rate)
            if lr_bk < 3.0:
                continue
        else:
            lr_bk = 3.0
        p_df = _peer_med(peer_reply_dfs, g)
        reply_reflexes.append({
            "feat": g, "loc": "reply", "g_df": g_df, "c_df": c_df, "cat": c_name, "max_df": mx_df,
            "peer_df": p_df, "bk": int(book_cnt[g]), "lr_bk": round(lr_bk, 1),
            "in_const": g in const_grams, "kind": "teacher_wide" if p_df >= 3.0 else "trad_specific",
            "score": round(mx_df * lr_bk, 1),
        })

    think_reflexes: list[dict[str, Any]] = []
    for g, cnt in th_df.items():
        g_df = round(100.0 * cnt / n_rows, 1)
        c_df, c_name = _best_cat(th_cat_df, g)
        mx_df = max(g_df, c_df)
        if mx_df < 7.0 or cnt < min_cnt:
            continue
        t_rate = (th_occ[g] + 0.25) / (max(1, th_tot_w) / 100_000.0)
        lr_nh = math.log2(t_rate / ((nh_th_occ[g] + 0.25) / (nh_th_w / 100_000.0))) if nh_rows else 3.0
        lr_bk = math.log2(t_rate / ((book_cnt[g] + 0.25) / (book_w / 100_000.0))) if has_books else 3.0
        if lr_nh < 2.5 or lr_bk < 2.5:
            continue
        p_df = _peer_med(peer_think_dfs, g)
        think_reflexes.append({
            "feat": g, "loc": "think", "g_df": g_df, "c_df": c_df, "cat": c_name, "max_df": mx_df,
            "peer_df": p_df, "bk": int(book_cnt[g]), "lr_nh": round(lr_nh, 1), "lr_bk": round(lr_bk, 1),
            "in_const": g in const_grams, "kind": "teacher_wide" if p_df >= 4.0 else "trad_specific",
            "score": round(mx_df * min(lr_nh, lr_bk), 1),
        })

    const_amp: list[dict[str, Any]] = []
    for g in const_grams:
        rg_df = round(100.0 * rep_df[g] / n_rows, 1)
        tg_df = round(100.0 * th_df[g] / n_rows, 1)
        rc_df, r_cat = _best_cat(rep_cat_df, g)
        tc_df, t_cat = _best_cat(th_cat_df, g)
        mx_df = max(rg_df, tg_df, rc_df, tc_df)
        if mx_df < 6.0 or (rep_df[g] + th_df[g]) < min_cnt:
            continue
        bk_per_100k = (book_cnt[g] / max(1.0, book_w / 100_000.0)) if has_books else 0.0
        if has_books and bk_per_100k > 2.0:
            continue
        top_cat = r_cat if rc_df >= tc_df else t_cat
        loc = "both" if (rg_df >= 3.0 and tg_df >= 3.0) else ("reply" if rg_df >= tg_df else "think")
        const_amp.append({
            "feat": g, "loc": loc, "g_rep": rg_df, "g_th": tg_df, "max_df": mx_df, "cat": top_cat,
            "bk": int(book_cnt[g]), "score": round(mx_df * math.log2(2.0 + mx_df / (bk_per_100k + 0.05)), 1),
        })

    think_openers: list[dict[str, Any]] = []
    for k, occ in th_op_occ.items():
        g_df = round(100.0 * th_op_df[k] / n_rows, 1)
        c_df, c_name = _best_cat(th_op_cat_df, k)
        mx_df = max(g_df, c_df)
        if mx_df < 10.0 or th_op_df[k] < min_cnt:
            continue
        r_batch = (occ + 0.5) / (max(1, th_tot_sents) / 1000.0)
        r_nh = (nh_op_cnt[k] + 0.5) / (nh_sents / 1000.0)
        lr = math.log2(r_batch / r_nh) if nh_rows else 2.5
        if lr < 2.0:
            continue
        think_openers.append({
            "feat": k, "loc": "think", "g_df": g_df, "c_df": c_df, "cat": c_name, "max_df": mx_df,
            "rate_1k_s": round(r_batch, 1), "prior_1k_s": round(r_nh, 1), "lr": round(lr, 1),
            "score": round(mx_df * lr * (1.0 + math.log1p(r_batch / 5.0)), 1),
        })
    think_openers.sort(key=lambda x: x["score"], reverse=True)

    reply_openers: list[dict[str, Any]] = []
    for k, occ in rep_op_occ.items():
        g_df = round(100.0 * rep_op_df[k] / n_rows, 1)
        if g_df < 6.0 or rep_op_df[k] < min_cnt:
            continue
        r_batch = (occ + 0.5) / (max(1, rep_tot_sents) / 1000.0)
        r_bk = (bk_op_cnt[k] + 0.5) / (bk_sents / 1000.0)
        lr = math.log2(r_batch / r_bk) if has_books else 2.5
        if lr < 2.0:
            continue
        reply_openers.append({
            "feat": k, "loc": "reply", "g_df": g_df, "max_df": g_df, "rate_1k_s": round(r_batch, 1),
            "prior_1k_s": round(r_bk, 1), "lr": round(lr, 1), "score": round(g_df * lr, 1),
        })
    reply_openers.sort(key=lambda x: x["score"], reverse=True)

    top_rep = _collapse_subgrams(reply_reflexes)[:top_k]
    for it in top_rep:
        it["snippets"] = [_snippet_for(char_rows[i].get("reply") or "", it["feat"]) for i in rep_idx[it["feat"]][:3]]
    top_th = _collapse_subgrams(think_reflexes)[:top_k]
    for it in top_th:
        it["snippets"] = [_snippet_for(char_rows[i].get("thinking") or "", it["feat"]) for i in th_idx[it["feat"]][:3]]
    top_const = _collapse_subgrams(const_amp)[:top_k]
    for it in top_const:
        use_rep = it["g_rep"] >= it["g_th"]
        idxs = rep_idx[it["feat"]] if use_rep else th_idx[it["feat"]]
        fld = "reply" if use_rep else "thinking"
        it["snippets"] = [_snippet_for(char_rows[i].get(fld) or "", it["feat"]) for i in idxs[:3]]

    return {
        "n_rows": n_rows,
        "book_words": int(book_w) if has_books else 0,
        "categories": dict(cat_sizes),
        "reply_reflexes": top_rep,
        "think_reflexes": top_th,
        "const_amp": top_const,
        "think_openers": think_openers[:top_k],
        "reply_openers": reply_openers[:top_k],
        "role_usurpation": scan_role_usurpation(char_rows),
    }


_PEER_DF_CACHE: dict[str, tuple[dict[str, float], dict[str, float]]] = {}


def _load_peer_df_priors(exclude_slug: str, max_peers: int = 4) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """Load leave-tradition-out peer chat DFs from cached exports ($0, in-process cached, skips exclude_slug)."""
    peer_rep: dict[str, list[float]] = defaultdict(list)
    peer_th: dict[str, list[float]] = defaultdict(list)
    roots = [ROOT / "data/cache/book_pipeline_exports", ROOT / ".local/book_pipeline"]
    seen_slugs: set[str] = {exclude_slug}
    for base in roots:
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*/chat_*/chat_native.jsonl")):
            slug = p.parts[-3]
            if slug in seen_slugs or slug.startswith("_"):
                continue
            seen_slugs.add(slug)
            cache_key = str(p)
            if cache_key not in _PEER_DF_CACHE:
                try:
                    rows = [json.loads(ln) for ln in p.read_text(errors="replace").splitlines() if ln.strip()]
                except Exception:
                    continue
                ch = [r for r in rows if not r.get("native_help") and r.get("category") != "help"][:200]
                if len(ch) < 40:
                    continue
                rc, tc = Counter(), Counter()
                for r in ch:
                    q_ex = _extract_phrases(r.get("user") or "")
                    for g in _extract_phrases(r.get("reply") or "", excl=q_ex):
                        rc[g] += 1
                    for g in _extract_phrases(r.get("thinking") or "", excl=q_ex):
                        tc[g] += 1
                n = len(ch)
                _PEER_DF_CACHE[cache_key] = (
                    {k: 100.0 * v / n for k, v in rc.items() if v >= 3},
                    {k: 100.0 * v / n for k, v in tc.items() if v >= 3},
                )
            rc_map, tc_map = _PEER_DF_CACHE[cache_key]
            for k, pct in rc_map.items():
                peer_rep[k].append(pct)
            for k, pct in tc_map.items():
                peer_th[k].append(pct)
            if len(seen_slugs) - 1 >= max_peers:
                return peer_rep, peer_th
    return peer_rep, peer_th


def scan_spec_batch(spec, rows: list[dict[str, Any]], *, min_cat_n: int = 20) -> dict[str, Any]:
    """Load spec's primary books, constitution/notes, native_help, and leave-tradition-out peers, then scan."""
    from ..book_hygiene import is_blacklisted_book, slice_omnibus_lines
    from ..base.seeds import _discover_book_files
    from ..passage_rag import resolve_rag_books

    book_files = resolve_rag_books(spec, seed_books=_discover_book_files(spec), max_books=12)
    book_chunks = []
    for fp in book_files[:10]:
        if is_blacklisted_book(fp)[0]:
            continue
        try:
            sliced = "\n".join(slice_omnibus_lines(fp.name, fp.read_text(errors="replace").splitlines()))
            book_chunks.append(sliced[:250_000])
        except Exception:
            pass
    const_parts = [spec.constitution_text or ""]
    pn = ROOT / ".local/book_pipeline" / spec.slug / "anchors/priority_notes.md"
    if pn.is_file():
        const_parts.append(pn.read_text(errors="replace"))

    nh_rows: list[dict[str, Any]] = []
    for cand in (
        ROOT / ".local/book_pipeline/shared/native_help_clean_105.jsonl",
        ROOT / "data/cache/book_pipeline_exports/native_help_clean_105.jsonl",
    ):
        if cand.is_file():
            nh_rows = [json.loads(ln) for ln in cand.read_text(errors="replace").splitlines() if ln.strip()]
            break

    peer_rep, peer_th = _load_peer_df_priors(spec.slug)
    return scan_batch_habits(
        rows,
        book_text="\n\n".join(book_chunks),
        constitution_text="\n\n".join(const_parts),
        native_help_rows=nh_rows,
        peer_reply_dfs=peer_rep,
        peer_think_dfs=peer_th,
        min_cat_n=min_cat_n,
    )


def build_triage_candidates(scan: dict[str, Any], limit: int = 15) -> list[dict[str, Any]]:
    """Select balanced top deduplicated statistical candidates across all 4 channels via round-robin."""
    seen: set[str] = set()
    cands: list[dict[str, Any]] = []
    u = scan.get("role_usurpation") or {}
    if float(u.get("flagged_pct") or 0.0) >= 8.0 and int(u.get("flagged_n") or 0) >= 2:
        cands.append({
            "pattern": "FRAME:first_person_role_usurpation",
            "channel": "role_framing",
            "loc": "reply",
            "global_df_pct": u["flagged_pct"],
            "max_cat_df_pct": u["flagged_pct"],
            "top_category": "advice",
            "book_count": None,
            "peer_df_pct": None,
            "snippets": [e.get("snippet", "") for e in (u.get("examples") or [])[:3]],
            "score": float(u["flagged_pct"]) * 5.0,
        })
    buckets = [
        (scan.get("const_amp") or [], "constitution_overcopy"),
        (scan.get("reply_reflexes") or [], "reply_phrase"),
        (scan.get("think_reflexes") or [], "think_phrase"),
        (scan.get("think_openers") or [], "think_opener"),
        (scan.get("reply_openers") or [], "reply_opener"),
    ]
    for rank in range(6):
        if len(cands) >= limit:
            break
        for bucket, ch_name in buckets:
            if len(cands) >= limit or rank >= len(bucket):
                continue
            item = bucket[rank]
            feat = str(item.get("feat") or "")
            if not feat or feat in seen:
                continue
            seen.add(feat)
            cands.append({
                "pattern": feat,
                "channel": ch_name,
                "loc": item.get("loc", "both"),
                "global_df_pct": item.get("g_df", item.get("g_rep", 0.0)),
                "max_cat_df_pct": item.get("max_df", 0.0),
                "top_category": item.get("cat", ""),
                "book_count": item.get("bk", None),
                "peer_df_pct": item.get("peer_df", None),
                "snippets": item.get("snippets") or [],
                "score": float(item.get("score", 0.0)),
            })
    return cands[:limit]


_TRIAGE_SYSTEM = """You are auditing statistically recurring patterns discovered in a batch of synthetic Stage-2 training traces for {tradition_name}.
The detector uses zero wordlists: it contrasts batch frequencies against the tradition's primary books, native model reasoning, and other traditions.
For each candidate pattern, classify it into EXACTLY ONE class:
- AUTHENTIC_VOICE: genuine, natural idiom or reasoning appropriate to {tradition_name} that should NOT be suppressed.
- SYNTHETIC_REFLEX: unwanted synthetic artifact, meta-acting/prompt-rule leak (e.g. "no stanza numbers", "board tone", "maybe 350 words", "let me draft"), telegraphic checklist shorthand ("Need weigh..."), generic assistant coaching ("I'll help you"), or role usurpation that should be removed/redrawn.
- OVERUSED_GOOD_MOVE: a real prayer, identity bio line, or tradition move that is authentic once or twice, but becomes a robotic caricature when repeated across 20-65% of a category -> apply a per-category soft cap (<=10%) and vary phrasing.

Return ONLY valid JSON:
{{"items": [{{"pattern": "<exact pattern>", "loc": "think|reply|both", "classification": "AUTHENTIC_VOICE|SYNTHETIC_REFLEX|OVERUSED_GOOD_MOVE", "reason": "<one concise sentence>", "action_hint": "<short concrete hint for reviewer/critique; empty for AUTHENTIC_VOICE>"}}]}}"""


def triage_batch_habits(
    spec,
    cfg: dict[str, Any],
    scan: dict[str, Any],
    out_dir: Path,
    *,
    limit: int = 15,
) -> dict[str, Any]:
    """Single ~$0.01 cached LLM triage call classifying top statistical candidates into 3 classes."""
    cands = build_triage_candidates(scan, limit=limit)
    if not cands:
        res = {"slug": spec.slug, "items": [], "cost": 0.0}
        (out_dir / "batch_habits_triage.json").write_text(json.dumps(res, indent=2) + "\n")
        return res

    model = cfg["models"].get("reviewer") or cfg["models"]["chat_teacher"]
    provs, quants, price, fb = provider_policy(model)
    user_payload = {
        "tradition": spec.tradition_name,
        "constitution_excerpt": (spec.constitution_text or "")[:3000],
        "batch_rows": scan.get("n_rows", 0),
        "candidates": cands,
    }
    rec = chat_completion(
        cache_dir=out_dir / "api_batch_habits",
        model=model,
        messages=[
            {"role": "system", "content": _TRIAGE_SYSTEM.format(tradition_name=spec.tradition_name)},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        max_tokens=4096,
        temperature=0.0,
        response_format={"type": "json_object"},
        reasoning={"effort": "low"},
        fp8_providers=provs,
        quantizations=quants,
        allow_fallbacks=fb,
        max_price=price,
        context={"stage": "batch_habit_triage", "slug": spec.slug},
    )
    raw, _, fin = extract_reply(rec)
    parsed = parse_json(raw) if (fin == "stop" and raw.strip()) else {"items": []}
    valid_cls = {"AUTHENTIC_VOICE", "SYNTHETIC_REFLEX", "OVERUSED_GOOD_MOVE"}
    items = [
        {
            "pattern": str(it.get("pattern") or "").strip(),
            "loc": str(it.get("loc") or "both").strip().lower(),
            "classification": str(it.get("classification") or "").strip().upper(),
            "reason": str(it.get("reason") or "").strip(),
            "action_hint": str(it.get("action_hint") or "").strip(),
        }
        for it in (parsed.get("items") or [])
        if isinstance(it, dict)
        and str(it.get("pattern") or "").strip()
        and str(it.get("classification") or "").strip().upper() in valid_cls
    ]
    res = {"slug": spec.slug, "model": model, "cost": float(rec.get("cost") or 0.0), "items": items}
    (out_dir / "batch_habits_triage.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def load_batch_habits_triage(out_dir: Path) -> dict[str, Any] | None:
    """Load an existing pilot/Wave-1 triage artifact (checks out_dir and out_dir/pilot)."""
    for cand in (out_dir / "batch_habits_triage.json", out_dir / "pilot/batch_habits_triage.json"):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text())
                if isinstance(data, dict) and isinstance(data.get("items"), list):
                    return data
            except Exception:
                continue
    return None


def format_critique_reflex_block(triage: dict[str, Any] | None) -> str:
    """Append triaged SYNTHETIC_REFLEX warnings to Step-6 critique ONLY (NEVER Pass-1 teacher_sys!)."""
    if not triage:
        return ""
    bad = [it for it in (triage.get("items") or []) if it.get("classification") == "SYNTHETIC_REFLEX"]
    if not bad:
        return ""
    lines = [
        "",
        "## Batch-Discovered Synthetic Reflexes To Flag For Clean Redraw (empirical Wave-1 audit)",
    ]
    for it in bad[:8]:
        hint = f" — {it['action_hint']}" if it.get("action_hint") else ""
        lines.append(f"- `{it['pattern']}` ({it.get('loc', 'both')}): {it.get('reason', '')}{hint}")
    return "\n".join(lines) + "\n"


def _pattern_hits_text(pattern: str, text: str) -> bool:
    if not pattern or not text:
        return False
    if pattern.startswith("BOS:"):
        head = pattern.removeprefix("BOS:").split()[0]
        return bool(re.search(rf"(?:^|[.!?\n]\s*){re.escape(head)}\s+[a-z]", text))
    if pattern.startswith("OPEN2:") or pattern.startswith("OPEN3:"):
        phrase = pattern.split(":", 1)[1].strip()
        return bool(re.search(rf"(?:^|[.!?\n]\s*){re.escape(phrase)}\b", text, re.I))
    if pattern.startswith("LINE:") or pattern.startswith("FRAME:"):
        return False
    return pattern.lower() in text.lower().replace("’", "'")


def match_row_discovered_reflexes(
    thinking: str,
    reply: str,
    triage: dict[str, Any] | None,
    *,
    question_text: str = "",
) -> list[str]:
    """Produce non-rejecting per-row reviewer context hints for triaged SYNTHETIC_REFLEX items."""
    if not triage:
        return []
    q_low = (question_text or "").lower().replace("’", "'")
    out: list[str] = []
    for it in triage.get("items") or []:
        if it.get("classification") != "SYNTHETIC_REFLEX":
            continue
        pat = str(it.get("pattern") or "")
        if not pat or (not pat.startswith(("BOS:", "OPEN", "LINE:", "FRAME:")) and pat.lower() in q_low):
            continue
        loc = str(it.get("loc") or "both").lower()
        hit = False
        if loc in ("think", "both") and _pattern_hits_text(pat, thinking):
            hit = True
        if loc in ("reply", "both") and _pattern_hits_text(pat, reply):
            hit = True
        if hit:
            hint = f" ({it['action_hint']})" if it.get("action_hint") else ""
            out.append(f"batch-discovered reflex `{pat}` [{loc}]{hint}")
    return out[:6]


def find_overused_good_move_excess(
    rows: list[dict[str, Any]],
    triage: dict[str, Any] | None,
    *,
    max_cat_frac: float = 0.10,
    min_keep_per_cat: int = 2,
) -> list[dict[str, Any]]:
    """Identify excess rows exceeding the per-category soft cap (<=10%) for OVERUSED_GOOD_MOVE items."""
    if not triage:
        return []
    over_items = [it for it in (triage.get("items") or []) if it.get("classification") == "OVERUSED_GOOD_MOVE"]
    if not over_items:
        return []
    char_rows = [r for r in rows if not r.get("native_help") and r.get("category") != "help"]
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in char_rows:
        by_cat[str(r.get("category") or "?")].append(r)

    excess_records: list[dict[str, Any]] = []
    for it in over_items:
        pat = str(it.get("pattern") or "")
        loc = str(it.get("loc") or "both").lower()
        for cat, crows in sorted(by_cat.items()):
            cap = max(min_keep_per_cat, int(math.floor(len(crows) * max_cat_frac)))
            matched_ids = [
                str(r.get("id", "?"))
                for r in crows
                if (loc in ("reply", "both") and _pattern_hits_text(pat, r.get("reply") or ""))
                or (loc in ("think", "both") and _pattern_hits_text(pat, r.get("thinking") or ""))
            ]
            if len(matched_ids) > cap:
                excess_records.append({
                    "pattern": pat,
                    "category": cat,
                    "cat_total": len(crows),
                    "matched": len(matched_ids),
                    "cap": cap,
                    "excess_ids": matched_ids[cap:],
                })
    return excess_records


def batch_habit_anomalies(
    scan: dict[str, Any],
    triage: dict[str, Any] | None = None,
    *,
    threshold_pct: float = 15.0,
) -> list[str]:
    """Warning flags for run.md whenever any non-book reflex exceeds threshold_pct (skips AUTHENTIC_VOICE)."""
    auth = {
        str(it.get("pattern") or "").lower()
        for it in ((triage or {}).get("items") or [])
        if it.get("classification") == "AUTHENTIC_VOICE"
    }
    flags: list[str] = []
    seen_feats: set[str] = set()
    u = scan.get("role_usurpation") or {}
    if float(u.get("flagged_pct") or 0.0) >= threshold_pct and int(u.get("flagged_n") or 0) >= 2:
        flags.append(f"batch_habit(role_usurpation): {u['flagged_n']}/{u['advice_n']} ({u['flagged_pct']}%)")
    for key, label in (
        ("const_amp", "const_overcopy"),
        ("reply_reflexes", "reply_reflex"),
        ("think_reflexes", "think_reflex"),
    ):
        for it in (scan.get(key) or [])[:3]:
            feat = str(it.get("feat") or "")
            low = feat.lower()
            if not feat or low in auth or low in seen_feats:
                continue
            mx = float(it.get("max_df") or 0.0)
            if mx >= threshold_pct and int(it.get("bk", 0)) == 0:
                seen_feats.add(low)
                cat = f" in {it['cat']}" if it.get("cat") else ""
                flags.append(f"batch_habit({label}): '{feat}' {mx:.1f}%{cat} (bk=0)")
    return flags[:6]


def render_batch_habits_md(
    slug: str,
    scan: dict[str, Any],
    triage: dict[str, Any] | None = None,
    excess: list[dict[str, Any]] | None = None,
) -> str:
    """Render concise Markdown audit report for batch_habits.md."""
    lines = [
        f"# Batch Habit & Reflex Audit (`{slug}`)",
        "",
        f"Scanned `{scan.get('n_rows', 0)}` character rows vs `{scan.get('book_words', 0):,}` primary-book words (zero manual wordlists).",
        "",
    ]
    if triage and triage.get("items"):
        lines += [
            "## LLM 3-Class Triage",
            "",
            "| Pattern | Loc | Class | Reason |",
            "|:--|:--|:--|:--|",
        ]
        for it in triage["items"]:
            lines.append(f"| `{it['pattern']}` | `{it['loc']}` | **{it['classification']}** | {it['reason']} |")
        lines.append("")
    if excess:
        lines += [
            "## Overused Good-Move Soft Cap (`<=10%` per category)",
            "",
            "| Pattern | Category | Matched / Cap | Excess Rows |",
            "|:--|:--|--:|:--|",
        ]
        for ex in excess:
            lines.append(
                f"| `{ex['pattern']}` | `{ex['category']}` ({ex['cat_total']}) | {ex['matched']} / {ex['cap']} | {len(ex['excess_ids'])} |"
            )
        lines.append("")
    for title, key in (
        ("Constitution / Notes Over-Copying (Ch 2)", "const_amp"),
        ("Reply Phrase Reflexes (Ch 1a)", "reply_reflexes"),
        ("Thinking Phrase Reflexes (Ch 1b)", "think_reflexes"),
        ("Thinking Openers & Formats (Ch 3a)", "think_openers"),
        ("Reply Openers & Formats (Ch 3b)", "reply_openers"),
    ):
        items = scan.get(key) or []
        if not items:
            continue
        lines += [
            f"## {title}",
            "",
            "| Pattern | Max DF% | Global DF% | Top Cat | Books |",
            "|:--|--:|--:|:--|--:|",
        ]
        for it in items[:8]:
            gdf = it.get("g_df", it.get("g_rep", 0.0))
            bk = it.get("bk", "-")
            lines.append(f"| `{it['feat']}` | {it.get('max_df', 0.0):.1f}% | {gdf:.1f}% | `{it.get('cat') or '-'}` | {bk} |")
        lines.append("")
    u = scan.get("role_usurpation") or {}
    lines += [
        "## Role-Usurpation Framing (Ch 4)",
        "",
        f"Flagged `{u.get('flagged_n', 0)}/{u.get('advice_n', 0)}` (`{u.get('flagged_pct', 0.0)}%`) 1st-person advice replies with unquoted `1p/(1p+2p) >= 0.85`.",
        "",
    ]
    return "\n".join(lines)
