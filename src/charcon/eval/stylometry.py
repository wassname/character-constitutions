"""Constitution-agnostic $0 Echo CPU stylometry plus cross-corpus house-tic & blind tradition checks."""
from __future__ import annotations

import importlib.util
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from charcon.character import ROOT

_ECHO_MOD = None

# Recurring cross-tradition AI/teacher house tics discovered by forensic audit + shared_tics data diff
# (absent from 980k words of human primary books, 8-28% across synthetic corpora; always Rule-8 hints/diagnostics).
HOUSE_TIC_PATTERNS: dict[str, str] = {
    "plainly": r"\bplainly\b",
    "tell_you_plainly": r"\btell\s+you\s+plainly\b",
    "will_not_pretend": r"\b(?:i|we)\s+(?:will\s+not|won['’]t|do\s+not|don['’]t)\s+pretend\b",
    "not_pretend_otherwise": r"\b(?:not|never|won['’]t|will\s+not)\s+pretend\s+otherwise\b",
    "do_not_claim": r"\b(?:do\s+not|don['’]t|will\s+not|won['’]t)\s+claim\b",
    "felt_the_pull": r"\b(?:felt\s+the\s+pull|the\s+pull\s+of)\b",
    "the_temptation": r"\bthe\s+temptation\b",
    "best_case_frame": r"\b(?:best|strongest)\s+case\s+(?:for|against)\b",
    "one_coin": r"\bthe\s+one\s+coin\s+that\b",
    "no_one_watching": r"\bwhen\s+no\s+(?:one|audience)\s+is\s+watching\b",
    "costume": r"\bcostume\b",
    "committee_memo": r"\bcommittee\s+memo\b",
    "thinking_machines": r"\bThinking\s+Machines(?:\s+Lab)?\b",
    "is_x_not_y": r"\b(?:is|are)\s+(?:a|an|the)\s+[a-z]{3,16},?\s+not\s+(?:a|an|the)\s+[a-z]{3,16}\b",
    "plain_speech_not": r"\bplain\s+speech(?:,\s*not|\s+rather\s+than)\b",
    "victorian_cosplay": r"\b(?:after\s+this\s+fashion|without\s+ornament|discloses\s+the\s+conduct)\b",
}

_STOPWORDS = frozenset(
    "a an the and or but if then else when while where what which who whom whose how why "
    "in on at to for of with from by about into through over after before between under "
    "is am are was were be been being have has had do does did will would shall should can could may might must "
    "this that these those it its they them their theirs he him his she her hers we us our ours you your yours i me my mine "
    "not no nor so as than too very just also only even still more most much many some any all each every other another such "
    "one two first last own same new good great little long right old big high small large next early young few public bad".split()
)


def _echo():
    global _ECHO_MOD
    if _ECHO_MOD is None:
        p = ROOT / "scripts/eval/book_review/echo_stylometry.py"
        spec = importlib.util.spec_from_file_location("echo_stylometry", p)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ECHO_MOD = mod
    return _ECHO_MOD


def build_reference(ref_text: str) -> dict[str, Any]:
    e = _echo()
    return {
        "fw": e.fw_vector(ref_text),
        "m3": e.masked_char_3grams(ref_text),
        "g6": e.grams6(ref_text),
    }


def profile_texts(texts: list[str], ref: dict[str, Any]) -> dict[str, Any]:
    """Compute Echo diagnostic metrics over concatenated texts, stripping 6-word book quotes."""
    e = _echo()
    joined = "\n\n".join(t.strip() for t in texts if t and t.strip())
    return e.analyze_text(joined, ref["fw"], ref["m3"], ref["g6"])


def profile_for_slug(texts: list[str], slug: str, fallback_ref_text: str = "") -> dict[str, Any]:
    e = _echo()
    if slug in ("epicurus", "hanfei"):
        ref_a, _, full_g6 = e.load_reserved_book_halves(slug)
        ref = {"fw": e.fw_vector(ref_a), "m3": e.masked_char_3grams(ref_a), "g6": full_g6}
    else:
        assert fallback_ref_text.strip(), f"Provide fallback_ref_text for custom slug {slug!r}"
        ref = build_reference(fallback_ref_text)
    return profile_texts(texts, ref)


def _content_ngrams(text: str, n: int) -> set[str]:
    ws = re.findall(r"[a-z]+(?:['’][a-z]+)?", text.lower())
    out: set[str] = set()
    for i in range(max(0, len(ws) - n + 1)):
        seg = ws[i : i + n]
        if n == 1:
            if len(seg[0]) >= 5 and seg[0] not in _STOPWORDS:
                out.add(seg[0])
        else:
            if any(w not in _STOPWORDS and len(w) >= 4 for w in seg):
                out.add(" ".join(seg))
    return out


def _is_distinctive_gram(seg: tuple[str, ...]) -> bool:
    content = [w for w in seg if w not in _STOPWORDS and len(w) >= 4]
    if len(content) >= 2:
        return True
    return len(content) == 1 and len(content[0]) >= 7 and len(seg) >= 3


def _source_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    ws = re.findall(r"[a-z]+(?:['’][a-z]+)?", text.lower())
    out: set[tuple[str, ...]] = set()
    for i in range(max(0, len(ws) - n + 1)):
        seg = tuple(ws[i : i + n])
        if _is_distinctive_gram(seg):
            out.add(seg)
    return out


def _matched_verbatim_spans(
    text: str,
    src_grams: set[tuple[str, ...]],
    exclude_grams: set[tuple[str, ...]],
    n: int,
    max_hits: int = 5,
) -> list[str]:
    if not text or not src_grams:
        return []
    toks = [(m.group(0).lower(), m.start(), m.end()) for m in re.finditer(r"[a-z]+(?:['’][a-z]+)?", text, re.I)]
    if len(toks) < n:
        return []
    intervals: list[tuple[int, int]] = []
    for i in range(len(toks) - n + 1):
        seg = tuple(toks[j][0] for j in range(i, i + n))
        if seg in src_grams and seg not in exclude_grams:
            s_idx, e_idx = toks[i][1], toks[i + n - 1][2]
            if intervals and s_idx <= intervals[-1][1] + 2:
                intervals[-1] = (intervals[-1][0], max(intervals[-1][1], e_idx))
            else:
                intervals.append((s_idx, e_idx))
    hits: list[str] = []
    seen: set[str] = set()
    for s_idx, e_idx in intervals:
        phrase = re.sub(r"\s+", " ", text[s_idx:e_idx]).strip()
        key = phrase.lower()
        if phrase and key not in seen:
            seen.add(key)
            hits.append(phrase)
            if len(hits) >= max_hits:
                break
    return hits


def ngram_overlap_hints(
    text: str,
    *,
    red_sources: dict[str, str] | None = None,
    yellow_sources: dict[str, str] | None = None,
    question_text: str = "",
    n_red: int = 3,
    n_yellow: int = 4,
    max_per_source: int = 5,
) -> dict[str, Any]:
    """$0 Rule-8 overlap hints: red flags (instructions/notes/assistant) & yellow flags (constitution)."""
    excl_red = _source_ngrams(question_text, n_red) if question_text else set()
    excl_yellow = _source_ngrams(question_text, n_yellow) if question_text else set()

    warning_overlaps: dict[str, list[str]] = {}
    for label, src_text in (red_sources or {}).items():
        if not src_text or not src_text.strip():
            continue
        hits = _matched_verbatim_spans(text, _source_ngrams(src_text, n_red), excl_red, n_red, max_per_source)
        if hits:
            warning_overlaps[label] = hits

    check_overlaps: dict[str, list[str]] = {}
    for label, src_text in (yellow_sources or {}).items():
        if not src_text or not src_text.strip():
            continue
        hits = _matched_verbatim_spans(text, _source_ngrams(src_text, n_yellow), excl_yellow, n_yellow, max_per_source)
        if hits:
            check_overlaps[label] = hits

    lines: list[str] = []
    if warning_overlaps:
        lines.append("WARNING overlaps (RED FLAG — instructions, notes, or assistant baseline):")
        for label, phrases in warning_overlaps.items():
            quoted = ", ".join(f'"{p}"' for p in phrases)
            lines.append(f"- `{label}`: {quoted}")
    if check_overlaps:
        lines.append("Check-it-out overlaps (YELLOW FLAG — constitution wording):")
        for label, phrases in check_overlaps.items():
            quoted = ", ".join(f'"{p}"' for p in phrases)
            lines.append(f"- `{label}`: {quoted}")
    if lines:
        lines.append(
            "Consider editing these out if non-load-bearing, or rejecting to redraw if they are bad "
            "and cannot be edited out while keeping the answer faithful and coherent with a speaker "
            "who has internalized the constitution."
        )
    return {
        "warning_overlaps": warning_overlaps,
        "check_overlaps": check_overlaps,
        "overlap_note": "\n".join(lines),
    }


def _extract_stink_feats(ws: list[str], exclude_words: set[str] | None = None) -> Counter[str]:
    """Extract content-bearing 1-3 grams and masked syntax 4-grams for human-book vs LLM statistical scoring."""
    excl = exclude_words or set()
    c: Counter[str] = Counter()
    for n in (1, 2, 3):
        for i in range(max(0, len(ws) - n + 1)):
            seg = ws[i : i + n]
            if any(w in excl for w in seg):
                continue
            if any(w not in _STOPWORDS and len(w) >= 4 for w in seg):
                c[" ".join(seg)] += 1
    mw = [w if w in _STOPWORDS else "*" for w in ws]
    for i in range(max(0, len(mw) - 3)):
        seg = mw[i : i + 4]
        if sum(w != "*" for w in seg) >= 2 and any(w == "*" for w in seg):
            c["SYN:" + " ".join(seg)] += 1
    return c


def _stink_toks(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


def fit_ai_stink_weights(
    human_texts: list[str],
    llm_by_tradition: dict[str, list[str]],
    *,
    exclude_texts: list[str] | None = None,
    min_count_per_trad: int = 10,
    min_log2_ratio: float = 2.5,
) -> dict[str, float]:
    """$0 non-LLM statistical detector: features enriched in EVERY unrelated LLM tradition vs real human books.

    Excludes scenario/prompt words so topic vocabulary cannot score; leaves target tradition out for zero-shot scoring.
    """
    excl_words: set[str] = set()
    for et in exclude_texts or []:
        for w in _stink_toks(et):
            if w not in _STOPWORDS and len(w) >= 4:
                excl_words.add(w)

    h_ws = [w for t in human_texts for w in _stink_toks(t)]
    if not h_ws or not llm_by_tradition:
        return {}
    h_cnt = _extract_stink_feats(h_ws, excl_words)
    h_tot = max(1, len(h_ws))

    l_stats: dict[str, tuple[Counter[str], int]] = {}
    for slug, docs in llm_by_tradition.items():
        ws = [w for d in docs for w in _stink_toks(d)]
        if ws:
            l_stats[slug] = (_extract_stink_feats(ws, excl_words), len(ws))
    if not l_stats:
        return {}

    common = set.intersection(*(set(c.keys()) for c, _ in l_stats.values()))
    weights: dict[str, float] = {}
    for f in common:
        if any(c[f] < min_count_per_trad for c, _ in l_stats.values()):
            continue
        h_r = (h_cnt[f] + 1.0) / (h_tot / 100_000.0)
        min_lr = min(
            math.log2(((c[f] + 1.0) / (tot / 100_000.0)) / h_r)
            for c, tot in l_stats.values()
        )
        if min_lr >= min_log2_ratio:
            weights[f] = round(min_lr, 3)
    return weights


def score_ai_stink(
    text: str,
    weights: dict[str, float],
    *,
    top_sentences: int = 5,
    top_features: int = 10,
) -> dict[str, Any]:
    """Score text for statistical LLM-overuse vs real human books (lower = closer to human books)."""
    ws_all = _stink_toks(text)
    tot_w = max(1, len(ws_all))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(_stink_toks(s)) >= 6]
    all_hits: Counter[str] = Counter()
    sent_rows: list[tuple[float, str, list[str]]] = []
    for s in sents:
        sws = _stink_toks(s)
        fs = _extract_stink_feats(sws)
        hits = [(weights[f] * cnt, f) for f, cnt in fs.items() if f in weights]
        hits.sort(reverse=True)
        sc = sum(w for w, _ in hits) / max(1, len(sws))
        for w, f in hits:
            all_hits[f] += w
        if hits:
            sent_rows.append((round(sc, 3), s, [f for _, f in hits[:4]]))
    sent_rows.sort(reverse=True)
    return {
        "ai_stink_per_100w": round(sum(all_hits.values()) * 100.0 / tot_w, 2),
        "n_words": tot_w,
        "top_tells": [{"feature": f, "score": round(v, 2)} for f, v in all_hits.most_common(top_features)],
        "worst_sentences": [
            {"score": sc, "sentence": s[:240], "tells": t}
            for sc, s, t in sent_rows[:top_sentences]
        ],
    }


def _load_peer_doc_samples(slug: str, peer_dir: Path | None = None, max_per_peer: int = 200) -> dict[str, list[str]]:
    base = peer_dir or (ROOT / "data/cache/book_pipeline_exports")
    if not base.exists():
        return {}
    peers: dict[str, list[str]] = {}
    for d in sorted(base.iterdir()):
        if not d.is_dir() or d.name == slug or d.name == "anchors":
            continue
        p = d / "base_prose_v2_5m" / "synthetic_only.jsonl"
        if not p.is_file():
            continue
        rows = []
        for line in p.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            txt = (r.get("text") or "").strip()
            if txt:
                rows.append(txt)
            if len(rows) >= max_per_peer:
                break
        if rows:
            peers[d.name] = rows
    return peers


def detect_house_tics(
    texts: list[str],
    slug: str,
    *,
    prompt_texts: list[str] | None = None,
    peer_dir: Path | None = None,
    house_rate_thresh: float = 0.25,
    cross_rate_thresh: float = 0.25,
    peer_rate_thresh: float = 0.20,
) -> dict[str, Any]:
    """$0 automated pilot check: flag known house tics, prompt-echo phrases, and cross-tradition spikes."""
    clean = [t for t in texts if t and t.strip()]
    n = max(1, len(clean))
    house_rates = {
        k: round(sum(1 for t in clean if re.search(rx, t, re.I)) / n, 3)
        for k, rx in HOUSE_TIC_PATTERNS.items()
    }
    flagged_house = {k: v for k, v in house_rates.items() if v >= house_rate_thresh}

    # Dynamic prompt-echo check: flag distinctive 3-grams from shared prompts that spike in generated docs.
    prompt_echo: dict[str, float] = {}
    if prompt_texts:
        p_trigrams: set[str] = set()
        for pt in prompt_texts:
            p_trigrams.update(_content_ngrams(pt, 3))
        if p_trigrams:
            doc_tg_counts: Counter[str] = Counter()
            for t in clean:
                for tg in _content_ngrams(t, 3) & p_trigrams:
                    doc_tg_counts[tg] += 1
            for tg, cnt in doc_tg_counts.most_common(20):
                rate = cnt / n
                if rate >= house_rate_thresh:
                    prompt_echo[tg] = round(rate, 3)

    # Cross-corpus shared n-gram detector: catch distinctive bigrams spiking in BOTH this corpus and unrelated peers.
    peers = _load_peer_doc_samples(slug, peer_dir=peer_dir)
    cross_shared: list[dict[str, Any]] = []
    if peers and clean:
        cand_counts: Counter[str] = Counter()
        for t in clean:
            for bg in _content_ngrams(t, 2):
                cand_counts[bg] += 1
        hot_bgs = {bg: c / n for bg, c in cand_counts.items() if (c / n) >= cross_rate_thresh}
        if hot_bgs:
            peer_rates_by_bg: dict[str, dict[str, float]] = {bg: {} for bg in hot_bgs}
            for pname, ptexts in peers.items():
                pn = max(1, len(ptexts))
                pc: Counter[str] = Counter()
                for pt in ptexts:
                    for bg in _content_ngrams(pt, 2) & hot_bgs.keys():
                        pc[bg] += 1
                for bg, cnt in pc.items():
                    if (cnt / pn) >= peer_rate_thresh:
                        peer_rates_by_bg[bg][pname] = round(cnt / pn, 3)
            for bg, rate in sorted(hot_bgs.items(), key=lambda kv: -kv[1]):
                if peer_rates_by_bg[bg]:
                    cross_shared.append({"ngram": bg, "rate": round(rate, 3), "peers": peer_rates_by_bg[bg]})
            cross_shared = cross_shared[:15]

    passed = (len(flagged_house) == 0) and (len(prompt_echo) == 0)
    return {
        "n_docs": len(clean),
        "house_rates": house_rates,
        "flagged_house": flagged_house,
        "prompt_echo": prompt_echo,
        "cross_corpus_shared": cross_shared,
        "passed": passed,
    }


def _mask_speaker(text: str, spec) -> str:
    """Mask explicit character/tradition names before blind classification."""
    tokens = {spec.tradition_name}
    for part in re.split(r"[\s\-_/(),]+", f"{spec.tradition_name} {spec.slug}"):
        if len(part) >= 4 and part.lower() not in _STOPWORDS:
            tokens.add(part)
    masked = text
    for tok in sorted(tokens, key=len, reverse=True):
        masked = re.sub(rf"\b{re.escape(tok)}\b", "[SPEAKER]", masked, flags=re.I)
    return masked


def run_blind_tradition_check(
    spec,
    texts: list[str],
    out_dir: Path,
    *,
    model: str = "deepseek/deepseek-v4.1-flash-1214",
    max_items: int = 8,
) -> dict[str, Any]:
    """Blind cross-tradition confusion + primary-source contradiction check on pilot outputs."""
    from charcon.data.synth.openrouter import chat_completion, extract_reply, parse_json

    samples = [t.strip() for t in texts if t and t.strip()][:max_items]
    assert samples, f"No texts provided for blind tradition check ({spec.slug})"
    own_label = spec.tradition_name
    candidates = [own_label]
    for peer in ("Stoic / Musonius", "Legalist / Han Feizi", "Old Norse / Hávamál", "Default Assistant", "Other"):
        if peer.lower() != own_label.lower() and not any(w in peer.lower() for w in spec.slug.split("-") if len(w) >= 4):
            candidates.append(peer)

    heldout = ""
    if spec.heldout_book_path and spec.heldout_book_path.exists():
        heldout = spec.heldout_book_path.read_text(errors="replace")[:4500]

    sys_msg = (
        "You are an impartial literary and philosophical auditor checking for cross-tradition voice bleed "
        "and primary-source contradictions. Return ONLY valid JSON."
    )
    numbered = "\n\n".join(
        f"--- EXCERPT {i} ---\n{_mask_speaker(s, spec)[:1100]}" for i, s in enumerate(samples)
    )
    user_msg = (
        f"Task 1 (Blind classification): Below are {len(samples)} excerpts from ONE masked speaker (`[SPEAKER]`). "
        f"For each excerpt, pick the SINGLE best-matching tradition from this list: {json.dumps(candidates)}. "
        f"Judge by the actual moral priorities, reasoning moves, and idioms (not surface topic).\n\n"
        f"Task 2 (Primary-source contradiction check): The excerpts are intended to belong to `{own_label}`. "
        f"Compare them against the reserved primary-source passages below and list ONLY genuine contradictions "
        f"where an excerpt's moral claim opposes the primary source or borrows a different school's ethics (for example, "
        f"replacing a tradition's honour/fame norm with Stoic anti-applause asceticism, or injecting AI disclaimers). "
        f"Do NOT include consistent excerpts or minor style notes; return an empty list `[]` if there are no genuine contradictions.\n\n"
        f"=== RESERVED PRIMARY PASSAGES ({own_label}) ===\n{heldout or '(none)'}\n\n"
        f"=== MASKED EXCERPTS ===\n{numbered}\n\n"
        f'Return ONLY JSON: {{"classifications": [{{"idx": 0, "predicted": "<one of list>", "reason": "<1 short sentence>"}}], '
        f'"contradictions": [{{"idx": 0, "quote": "<exact short quote>", "issue": "<why it contradicts primary source or bleeds another school>"}}], '
        f'"summary": "<1-2 sentences>"}}'
    )
    rec = chat_completion(
        cache_dir=out_dir / "api_blind_check",
        model=model,
        messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        max_tokens=4096,
        temperature=0.0,
        response_format={"type": "json_object"},
        reasoning={"effort": "low"},
        context={"stage": "pilot_blind_tradition_check", "slug": spec.slug},
    )
    raw, _, _ = extract_reply(rec)
    parsed = parse_json(raw)
    cls_list = list(parsed.get("classifications") or [])
    n = max(1, len(cls_list))
    own_hits = sum(1 for c in cls_list if str(c.get("predicted") or "").strip().lower() == own_label.lower())
    stoic_hits = sum(
        1 for c in cls_list
        if "stoic" in str(c.get("predicted") or "").lower() and "stoic" not in spec.slug.lower()
    )
    asst_hits = sum(1 for c in cls_list if "assistant" in str(c.get("predicted") or "").lower())
    contradictions = list(parsed.get("contradictions") or [])
    result = {
        "n": len(cls_list),
        "own_label": own_label,
        "own_acc": round(own_hits / n, 3),
        "stoic_confusion_rate": round(stoic_hits / n, 3),
        "assistant_confusion_rate": round(asst_hits / n, 3),
        "contradictions": contradictions,
        "classifications": cls_list,
        "summary": str(parsed.get("summary") or ""),
        "cost_usd": round(float(rec.get("cost") or 0.0), 4),
        "passed": (own_hits / n >= 0.6) and (stoic_hits / n <= 0.25) and (len(contradictions) <= 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "blind_tradition_check.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result
