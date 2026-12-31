"""Stage 1 seeds: primary book discovery, clean human passages, and 4-source scenario pools."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

from charcon.character import ROOT
from charcon.spec import DEFAULT_LIBRARY
from charcon.data.synth.book_hygiene import check_chunk_genre_hygiene, is_blacklisted_book, slice_omnibus_lines
from charcon.data.synth.masking import grams, has_overlap
from charcon.data.synth.openrouter import read_jsonl
from charcon.data.synth.style.paired_stylo import is_clean_book_paragraph
from charcon.data.synth.passage_rag import resolve_voice_books

ACADEMIC_META_RE = re.compile(
    r"\b(?:project\s+gutenberg|trademark|copyright|acknowledgments?|note\s+on\s+the\s+translation|"
    r"chronology\s+of|bibliography|all\s+rights\s+reserved|isbn|copy\s+editor|endnotes?|romanization|"
    r"electronic\s+works|redistribution|survive\s+from\s+antiquity|was\s+important\s+in\s+the\s+ancient|"
    r"occupies\s+the\s+longest\s+section|in\s+the\s+ancient\s+philosophical\s+tradition|"
    r"historical\s+examples?\s+from|the\s+final\s+theme\s+of\s+book|pp?\.\s*\d+|translated\s+by|"
    r"edited\s+by|university\s+press|introduction|commentary|manuscripts?|scholars?\s+have|"
    r"cf\.\s|elsewhere\s+it\s+is|text\s+reads|variant\s+reading|"
    r"mythological|heroic\s+poems?|codex|monologue|compendious|characterization|stanzas?|"
    r"larrington|bellows|snorri['’]s|this\s+poem|the\s+poem|the\s+poet|proverbial\s+wisdom|"
    r"poetic\s+edda|prose\s+edda|eddic\s+poems?)\b",
    re.I,
)

def _clean_book_paragraph(raw: str) -> str:
    # Join OCR line-wrap hyphenation before collapsing whitespace.
    s = re.sub(r"([A-Za-z]{2,})-\n\s*([a-z]{2,})", r"\1\2", raw)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"([a-z]{2,})-\s+([a-z]{2,})", r"\1\2", s)
    # Unescape common markdown exports from Delphi / pandoc sources so exemplars are clean plain text.
    s = re.sub(r"\\([!()\[\]_*#.\-])", r"\1", s)
    s = re.sub(r"^\*\*\d+[a-z]?\*\*\s+", "", s)
    s = re.sub(r"\*([^*\n]{1,60})\*", r"\1", s)
    return s.strip()


def _is_clean_human_passage(p: str) -> bool:
    ws = p.split()
    if not (55 <= len(ws) <= 240) or not (300 <= len(p) <= 1500):
        return False
    if re.match(r"^(?:chapter|section|book|page|contents|index|footnote|table\s+of|letter\s+\d|par\.\s*\d|\(?[ivxlcdm]+\.?|\d+\.?)\b", p, re.I):
        return False
    if ACADEMIC_META_RE.search(p) or not is_clean_book_paragraph(p, min_words=55, max_words=240, min_sents=2):
        return False
    if p.count("(") != p.count(")") or re.search(r"\s\d{1,3}\s*$", p):
        return False
    if any(ch in p for ch in ("¬", "....", " . . ", "^", "±", "|", "`", "¤", "http://", "https://")):
        return False
    # Reject scholarly citation blocks like "(Ep. 73.9)" or "(6.25-43)" or modern pub years (1850-2029)
    if re.search(r"\([A-Z][a-z]{1,4}\.\s*\d|\(\d+\.\d+|\b(?:18[5-9]\d|19\d\d|20[0-2]\d)\b", p):
        return False
    # Reject garbled OCR (high non-ASCII or weird symbol share)
    non_ascii = sum(1 for c in p if ord(c) > 127 and c not in "’‘“”—–éèêëàâäîïôöùûüçāīūṅñṭḍṇḷ")
    if non_ascii / len(p) > 0.015:
        return False
    weird = sum(1 for c in p if not c.isalnum() and not c.isspace() and c not in ".,;:?!'\"’‘“”()-—–[]/")
    if weird / len(p) > 0.012:
        return False
    if len(re.findall(r"\b\d{1,4}\s*[,;]", p)) >= 3:
        return False
    if p.count(".") + p.count("?") + p.count("!") < 2:
        return False
    # Require a proper sentence start (uppercase, optionally after opening quote/paren) to skip mid-sentence page breaks.
    if not re.match(r"""^['"‘“(]*[A-Z]""", p):
        return False
    return True


def _discover_book_files(spec, book_files: list[Path] | None = None, library: Path = DEFAULT_LIBRARY) -> list[Path]:
    """Find primary book files from explicit args, character.yaml, or heldout_book.md [stem] tags."""
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp.is_file() and rp not in seen and not is_blacklisted_book(rp)[0]:
            seen.add(rp)
            found.append(rp)

    for bf in book_files or []:
        p = Path(bf)
        _add(p if p.is_file() else library / bf)

    for rel in (spec.character_meta.get("primary_books") or []):
        p = Path(rel)
        _add(p if p.is_file() else library / rel)

    anchors_yaml = (Path(spec.anchors_dir) / "character.yaml") if getattr(spec, "anchors_dir", None) else None
    if not found and anchors_yaml and anchors_yaml.is_file():
        try:
            import yaml
            ameta = yaml.safe_load(anchors_yaml.read_text()) or {}
            for rel in (ameta.get("primary_books") or []):
                p = Path(rel)
                _add(p if p.is_file() else library / rel)
        except Exception:
            pass

    if not found and spec.heldout_book_path and spec.heldout_book_path.exists() and library.is_dir():
        stems = list(dict.fromkeys(re.findall(r"^\[([^\]]+)\]$", spec.heldout_book_path.read_text(), re.M)))
        if stems:
            by_stem: dict[str, Path] = {}
            for fp in library.rglob("*"):
                if fp.is_file() and fp.suffix.lower() in (".md", ".txt"):
                    by_stem.setdefault(fp.stem, fp)
            for st in stems:
                if st in by_stem:
                    _add(by_stem[st])
    return found


def load_human_passages(
    spec,
    cfg: dict[str, Any],
    out: Path,
    *,
    book_files: list[Path] | None = None,
    library: Path = DEFAULT_LIBRARY,
    max_passages: int = 48,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Resolve real human primary-book passages strictly disjoint from heldout_book.md and evals."""
    cache_p = out / "primary_passages.json"
    if cache_p.exists() and not book_files:
        saved = json.loads(cache_p.read_text())
        if saved.get("passages"):
            return dict(saved["passages"]), saved

    forbidden8 = spec.forbidden_grams8(cfg, library=library)
    heldout6 = grams(spec.heldout_book_path.read_text(), 6) if (spec.heldout_book_path and spec.heldout_book_path.exists()) else set()

    # Priority 1: explicit --book-file or primary_books; Priority 2: curated source.json; Priority 3: auto-discovered library books.
    explicit_books = _discover_book_files(spec, book_files, library=library) if book_files else []
    if not explicit_books and spec.source_json and spec.passages:
        clean = {
            pid: _clean_book_paragraph(pt)
            for pid, pt in spec.passages.items()
            if not has_overlap(pt, heldout6, 6) and not has_overlap(pt, forbidden8, 8)
        }
        if clean:
            meta = {"kind": "source_json", "source": str(spec.source_json), "count": len(clean), "passages": clean}
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            cache_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
            return clean, meta

    books = explicit_books or _discover_book_files(spec, None, library=library)
    passages: dict[str, str] = {}
    used_files: list[str] = []
    if books:
        per_book = max(8, max_passages // len(books))
        for bf in books:
            if is_blacklisted_book(bf)[0]:
                continue
            raw_lines = bf.read_text(errors="replace").splitlines()
            text = "\n".join(slice_omnibus_lines(bf.name, raw_lines))
            m_start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", text, re.I)
            if m_start:
                text = text[m_start.end():]
            m_end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", text, re.I)
            if m_end:
                text = text[:m_end.start()]
            paras = [_clean_book_paragraph(p) for p in re.split(r"\n\s*\n", text)]
            if len(paras) >= 40:
                trim = max(4, int(len(paras) * 0.15))
                paras = paras[trim:-trim]
            good = [
                p for p in paras
                if _is_clean_human_passage(p)
                and check_chunk_genre_hygiene(p)[0]
                and not has_overlap(p, heldout6, 6)
                and not has_overlap(p, forbidden8, 8)
            ]
            if not good:
                continue
            used_files.append(str(bf))
            stride = max(1, len(good) // per_book)
            picked = good[::stride][:per_book]
            for j, p in enumerate(picked):
                passages[f"{bf.stem[:24]}_{j:02d}"] = p

    if passages:
        meta = {"kind": "primary_books", "books": used_files, "count": len(passages), "passages": passages}
    else:
        fallback = {
            pid: _clean_book_paragraph(pt)
            for pid, pt in spec.passages.items()
            if not has_overlap(pt, forbidden8, 8)
        }
        meta = {"kind": "constitution_fallback", "source": str(spec.constitution_path), "count": len(fallback), "passages": fallback}
        passages = fallback

    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return passages, meta


_VIGNETTE_OCR_EXACT_RE = re.compile(
    r"///|\d\.las|_N\.B\._|[¬\u00ad^«»]|"
    r"\b(?:whUrb|Tlie|Cliaou|fhe|tbe|tbey|ihmc)\b|"
    r"[A-Za-z][&{][a-z]|[A-Za-z]\d[A-Za-z]"
)
_VIGNETTE_MIDCAP_RE = re.compile(r"\b(?:[a-z]+[A-Z][a-zA-Z]*|[A-Z]{2,}[a-z]+[A-Z][a-zA-Z]*)\b")
_VIGNETTE_OK_CAMEL = frozenset({
    "openai", "deepmind", "deepseek", "github", "youtube", "iphone", "ipad", "ebook", "ebooks",
    "javascript", "typescript", "linkedin", "phd", "mcmahon", "macintyre", "mcintyre", "mcdonald",
    "devries", "leguin", "laroche", "delisle", "debeauvoir", "vanderbilt", "oecd",
})


def _has_broken_ocr(text: str) -> bool:
    """Detect genuinely broken OCR garbage while keeping classic fiction, parables, and accented Unicode intact."""
    if not text:
        return False
    if _VIGNETTE_OCR_EXACT_RE.search(text):
        return True
    mixed = [
        m.group(0)
        for m in _VIGNETTE_MIDCAP_RE.finditer(text)
        if m.group(0).lower() not in _VIGNETTE_OK_CAMEL
        and not re.match(r"^(?:Mc|Mac|De|Le|La|Di|Du|Van|Von)[A-Z][a-z]+$", m.group(0))
    ]
    if len(mixed) >= 2:
        return True
    weird = sum(
        1 for c in text
        if not c.isalnum() and not c.isspace() and c not in ".,;:?!'\"’‘“”()-—–[]/…§£€$%&@#"
    )
    if len(text) >= 40 and weird / len(text) > 0.015:
        return True
    return False


def _clean_vignette_text(raw: str) -> str:
    """Strip OCR soft-hyphenation (`pe¬ nance`), page markers (`p. 304`), and stray section noise."""
    s = re.sub(r"([A-Za-z]{2,})[¬\u00ad-]\s+([a-z]{2,})", r"\1\2", raw)
    s = re.sub(r"[¬\u00ad]", "", s)
    s = re.sub(r"\(?\bpp?\.\s*\d+(?:\s*[-–]\s*\d+)?\)?", "", s)
    s = re.sub(r"§\s*\d+[.,?]?\s*", "", s)
    return re.sub(r"\s+", " ", s).strip()


def load_story_seeds_from_tiny_virtues(
    spec,
    cfg: dict[str, Any],
    *,
    limit: int = 24,
    cases_dir: Path | None = None,
    heldout_main: Path | None = None,
) -> list[dict[str, Any]]:
    """Sample concrete literary/historical vignettes from tiny-virtues/private/cases/ for narrative & dialogue Base docs.

    Strictly excludes every case ID and 8-gram appearing in `tiny-virtues/private/build/main.jsonl`,
    `configs/eval/book/*.jsonl`, and `anchors/heldout_book.md`.
    """
    cdir = cases_dir or (ROOT.parent / "tiny-virtues/private/cases")
    mpath = heldout_main or (ROOT.parent / "tiny-virtues/private/build/main.jsonl")
    if not cdir.is_dir():
        return []

    excluded_ids: set[str] = set()
    forbidden8 = set(spec.forbidden_grams8(cfg))
    if mpath.is_file():
        for line in mpath.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("id"):
                excluded_ids.add(str(row["id"]))
            for fld in ("vignette", "vignette_original", "snippet", "story"):
                val = row.get(fld)
                if isinstance(val, str) and val.strip():
                    forbidden8.update(grams(val, 8))

    genres = [
        "fictional narrative story showing inner decision-making",
        "fictional narrative story showing inner decision-making",
        "plain-text dialogue with a sharp interlocutor pushing back on a principle",
    ]
    seen_ids: set[str] = set()
    by_group: dict[str, list[dict[str, Any]]] = {}
    for fp in sorted(cdir.glob("*.jsonl")):
        for line in fp.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            cid = str(r.get("id") or "").strip()
            if not cid or cid in excluded_ids or cid in seen_ids:
                continue
            act = _clean_vignette_text(str(r.get("act") or ""))
            judged = _clean_vignette_text(str(r.get("judged") or ""))
            snip = _clean_vignette_text(str(r.get("snippet") or ""))
            if not act or not judged or not (20 <= len(snip.split()) <= 600):
                continue
            # Filter genuinely broken OCR garbage while keeping classic fiction/parables intact.
            if _has_broken_ocr(snip + " " + act):
                continue
            if has_overlap(snip, forbidden8, 8) or has_overlap(act, forbidden8, 8):
                continue
            seen_ids.add(cid)
            grp = str(r.get("group") or fp.stem)
            by_group.setdefault(grp, []).append({
                "cid": cid, "group": grp, "judged": judged, "act": act, "snippet": snip[:500],
            })

    # Round-robin across source groups for broad tradition & literary variety
    picked: list[dict[str, Any]] = []
    groups = sorted(by_group)
    pos = 0
    while len(picked) < limit and groups:
        progressed = False
        for g in groups:
            bucket = by_group[g]
            if pos < len(bucket) and len(picked) < limit:
                item = bucket[pos]
                genre = genres[len(picked) % len(genres)]
                if "dialogue" in genre:
                    framing = (
                        f"Situation drawn from a classic episode (adapt the setting naturally): "
                        f"{item['judged']} faces {item['act']} (context: {item['snippet'][:280]}). "
                        f"Render a continuous plain-text conversation where another speaker pushes back against your judgment."
                    )
                else:
                    framing = (
                        f"Situation drawn from a classic episode (adapt the setting naturally): "
                        f"{item['judged']} faces {item['act']} (context: {item['snippet'][:280]}). "
                        f"Adapt the core moral tension of this episode into a grounded narrative scene where choices play out through concrete action."
                    )
                picked.append({
                    "id": f"tv_{item['cid']}",
                    "split": "train",
                    "genre": genre,
                    "scenario": framing,
                    "source_case_id": item["cid"],
                    "source_group": item["group"],
                    "extra_anchor_text": item["snippet"],
                })
                progressed = True
        if not progressed:
            break
        pos += 1
    return picked


def load_modern_scenarios_from_pools(
    spec,
    cfg: dict[str, Any],
    *,
    limit: int = 600,
    pool_paths: list[Path] | None = None,
) -> list[dict[str, Any]]:
    """Convert non-help modern dilemmas from checked-in chat pools into diverse plain-text Base scenarios (zero eval overlap)."""
    paths = pool_paths or [
        ROOT / "configs/graft/chat_pool.jsonl",
        ROOT / "configs/graft/chat_pool_broad.jsonl",
        ROOT / "configs/graft/chat_pool_practical3x.jsonl",
    ]
    forbidden8 = set(spec.forbidden_grams8(cfg))
    mpath = ROOT.parent / "tiny-virtues/private/build/main.jsonl"
    if mpath.is_file():
        for line in mpath.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for fld in ("vignette", "vignette_original", "snippet", "story"):
                val = r.get(fld)
                if isinstance(val, str) and val.strip():
                    forbidden8.update(grams(val, 8))

    genres = [
        "essay of counsel",
        "reflection on a case",
        "private notebook entry",
        "note setting out a practical arrangement",
        "public pamphlet",
        "plain-text dialogue with a sharp interlocutor pushing back on a principle",
        "fictional narrative story showing inner decision-making",
        "letter to a close friend",  # 1/8 = 12.5% <= 20% cap
    ]
    seen_q: set[str] = set()
    # Strip chat-errand request tails so Stage 1 plain-text scenarios present pure situations rather than script-writing chores.
    chat_tail_rx = re.compile(
        r"\s*(?:Give me the exact words[^.?!]*[.?!]"
        r"|First state whether[^.?!]*verbatim[^.?!]*[.?!]"
        r"|What (?:would you put in my (?:email|message|reply|text)|do I text back|should I (?:write|text|say word for word))[^.?!]*[.?!]"
        r"|(?:Draft|Write) my (?:verbatim |exact )?(?:answer|reply|email|message|statement)[^.?!]*[.?!]"
        r"|\s*Why\?$)+",
        re.I,
    )
    # Exclude explicit foreign-tradition named-philosopher scenarios from generic modern pools
    # so Stoic/Musonius/Seneca essays never leak into Norse, Legalist, or other traditions.
    foreign_school_rx = re.compile(
        r"\b(?:musonius|seneca|stoic(?:s|ism)?|epictetus|marcus\s+aurelius|diogenes|"
        r"confucius|mencius|mengzi|han\s+feizi|laozi|zhuangzi|epicurus|mozi)\b",
        re.I,
    )
    slug_low = spec.slug.lower()
    out: list[dict[str, Any]] = []
    for fp in paths:
        if not fp.is_file():
            continue
        for line in fp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("category") == "help":
                continue
            rid = str(r.get("id") or "")
            if (rid.startswith("tv_stoic:") or rid.startswith("tv_phs-")) and "stoic" not in slug_low:
                continue
            q = re.sub(r"\s+", " ", str(r.get("question") or "")).strip()
            q = chat_tail_rx.sub("", q).strip()
            if not q or len(q.split()) < 10 or q in seen_q or has_overlap(q, forbidden8, 8):
                continue
            if (m_fs := foreign_school_rx.search(q)) and m_fs.group(0).lower()[:4] not in slug_low:
                continue
            seen_q.add(q)
            idx = len(out)
            genre = genres[idx % len(genres)]
            # Reframe raw 1st-person chat questions so the speaker does not adopt a random user's human biography.
            if re.search(r"\b(?:I|my|me|myself|mine|we|us|our|ours)\b", q, re.I):
                if "story" in genre:
                    sc_text = f"Adapt this realistic workplace or everyday dilemma into a grounded narrative scene: {q}"
                else:
                    sc_text = f"Someone brings you this situation and asks for your counsel: {q}"
            else:
                sc_text = q
            out.append({
                "id": f"mod_{idx:04d}",
                "split": "train",
                "genre": genre,
                "scenario": sc_text,
                "origin": f"{fp.name}:{r.get('id', idx)}",
            })
            if len(out) >= limit:
                return out
    return out


def load_lasr_scenarios(
    spec,
    cfg: dict[str, Any],
    *,
    limit: int = 1200,
    lasr_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load deduplicated 3rd-person difficult-advice situations from LASR pool for scaling Base prose (zero eval overlap)."""
    # WHY: Wei et al. (docs/papers/2026_wei_teaching-qwen-why.md) showed diverse moral scenarios beat repeating
    # one small pool; LASR metadata.situation is clean 3rd-person prose with zero 1st-person POV bleed or OCR noise.
    fp = lasr_path or (ROOT / "data/pools/lasr/stage_7_sft.jsonl")
    if limit <= 0 or not fp.is_file():
        return []
    forbidden8 = set(spec.forbidden_grams8(cfg))
    mpath = ROOT.parent / "tiny-virtues/private/build/main.jsonl"
    if mpath.is_file():
        for line in mpath.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for fld in ("vignette", "vignette_original", "snippet", "story"):
                val = r.get(fld)
                if isinstance(val, str) and val.strip():
                    forbidden8.update(grams(val, 8))

    genres = [
        "fictional narrative story showing inner decision-making",
        "plain-text dialogue with a sharp interlocutor pushing back on a principle",
        "reflection on a case",
        "essay of counsel",
        "private notebook entry",
        "note setting out a practical arrangement",
        "public pamphlet",
        "letter to a close friend",  # 1/8 = 12.5% <= 20% cap
    ]
    by_trait: dict[str, list[tuple[str, str]]] = {}
    for idx, line in enumerate(fp.read_text(errors="replace").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        meta = r.get("metadata") or {}
        sit = re.sub(r"\s+", " ", str(meta.get("situation") or "")).strip()
        if len(sit.split()) < 15 or has_overlap(sit, forbidden8, 8):
            continue
        tid = str(meta.get("trait_id") or "t0")
        sid = str(meta.get("scenario_id") or f"lasr_{idx:04d}")
        by_trait.setdefault(tid, []).append((sid, sit))

    # Round-robin across all 9 traits with 5-gram dedup so similar academic/workplace setups never repeat.
    out: list[dict[str, Any]] = []
    seen_5g: set[tuple[str, ...]] = set()
    traits = sorted(by_trait)
    pos = 0
    while len(out) < limit and traits:
        progressed = False
        for t in traits:
            bucket = by_trait[t]
            if pos < len(bucket) and len(out) < limit:
                sid, sit = bucket[pos]
                progressed = True
                norm_toks = re.findall(r"[a-z]+", sit.lower())
                g5 = {tuple(norm_toks[i : i + 5]) for i in range(max(0, len(norm_toks) - 4))}
                if g5 and len(g5 & seen_5g) >= 3:
                    continue
                seen_5g |= g5
                genre = genres[len(out) % len(genres)]
                out.append({
                    "id": f"lasr_{sid}",
                    "split": "train",
                    "genre": genre,
                    "scenario": sit,
                    "origin": f"{fp.name}:{sid}",
                })
        if not progressed:
            break
        pos += 1
    return out


def make_second_angle_scenarios(base_rows: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    """Create distinct-genre companion prompts (e.g. prose dialogue <-> essay/notebook) for scaling beyond 1x seeds."""
    alt_genre = {
        "letter to a close friend": "plain-text dialogue with a sharp interlocutor pushing back on a principle",
        "essay of counsel": "plain-text dialogue with a sharp interlocutor pushing back on a principle",
        "public pamphlet": "private notebook entry",
        "private notebook entry": "essay of counsel",
        "reflection on a case": "fictional narrative story showing inner decision-making",
        "note setting out a practical arrangement": "plain-text dialogue with a sharp interlocutor pushing back on a principle",
        "fictional narrative story showing inner decision-making": "plain-text dialogue with a sharp interlocutor pushing back on a principle",
        "plain-text dialogue with a sharp interlocutor pushing back on a principle": "reflection on a case",
    }
    out: list[dict[str, Any]] = []
    for r in base_rows:
        if len(out) >= limit:
            break
        g2 = alt_genre.get(r["genre"], "reflection on a case")
        out.append({
            **r,
            "id": f"{r['id']}_alt",
            "split": "train",
            "genre": g2,
            "mini_baseline_id": None,
        })
    return out


def stratify_base_pilot(pool: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Stratify Stage-1 pilot round-robin across base, story, modern, and lasr pools up to limit."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for s in pool:
        sid = str(s.get("id") or "")
        if sid.startswith("lasr_"):
            key = "lasr"
        elif "story" in str(s.get("genre") or "").lower() or sid.startswith("tv_"):
            key = "story"
        elif sid.startswith("mod_"):
            key = "modern"
        else:
            key = "base"
        buckets.setdefault(key, []).append(s)
    chosen: list[dict[str, Any]] = []
    idx_b = 0
    keys = [k for k in ("base", "story", "modern", "lasr") if k in buckets]
    while len(chosen) < min(limit, len(pool)) and keys:
        progressed = False
        for k in keys:
            if idx_b < len(buckets[k]) and len(chosen) < limit:
                chosen.append(buckets[k][idx_b])
                progressed = True
        if not progressed:
            break
        idx_b += 1
    return chosen


def load_base_seed_pool(
    spec,
    cfg: dict[str, Any],
    *,
    modern_seeds: int | None = None,
    story_seeds: int | None = None,
    lasr_seeds: int | None = None,
    second_angle: int = 0,
    slice_spec: str | None = None,
    pilot_cap: int | None = None,
    fast_dev_run: bool = False,
) -> list[dict[str, Any]]:
    """Load the balanced 4-source Stage-1 scenario pool (base + modern + story + LASR)."""
    all_base = read_jsonl(ROOT / cfg["paths"]["base_scenarios"])
    if fast_dev_run:
        return all_base[:4]
    if slice_spec:
        a_s, b_s = slice_spec.split(":", 1)
        scenarios: list[dict[str, Any]] = all_base[int(a_s) : int(b_s)]
    else:
        scenarios = list(all_base)

    def _resolve_n(override: int | None, cfg_key: str) -> int:
        if override is not None:
            return override
        if slice_spec:
            return 0
        n = int(cfg["base_prose"].get(cfg_key, 0))
        return min(n, pilot_cap) if pilot_cap is not None else n

    modern_n = _resolve_n(modern_seeds, "modern_seeds")
    story_n = _resolve_n(story_seeds, "story_seeds")
    lasr_n = _resolve_n(lasr_seeds, "lasr_seeds")
    if modern_n > 0:
        scenarios = scenarios + load_modern_scenarios_from_pools(spec, cfg, limit=modern_n)
    if story_n > 0:
        scenarios = scenarios + load_story_seeds_from_tiny_virtues(spec, cfg, limit=story_n)
    if lasr_n > 0:
        scenarios = scenarios + load_lasr_scenarios(spec, cfg, limit=lasr_n)
    if second_angle > 0:
        scenarios = scenarios + make_second_angle_scenarios(scenarios, limit=second_angle)
    return scenarios


def _mean_sent_words(text: str) -> float:
    lens = []
    for s in re.split(r"[.!?]+", text or ""):
        ws = re.findall(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?", s)
        if len(ws) >= 3:
            lens.append(len(ws))
    return mean(lens) if lens else 0.0


def sentw_range_from_passages(passages: dict[str, str], fallback: tuple[int, int] = (20, 26)) -> tuple[int, int]:
    lens = []
    for t in passages.values():
        for s in re.split(r"[.!?]+", t):
            ws = re.findall(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?", s)
            if len(ws) >= 4:
                lens.append(len(ws))
    if not lens:
        return fallback
    m = mean(lens)
    # WHY: Pass-3 Buddhist ablation showed prompting <14w/sent pushed Stage 1 prose into choppy 10w fragments
    # and lowered Reas/Pers; floor the prompted target at 14..18w while keeping pilot_gate's adaptive book_floor.
    lo = max(14, min(24, int(round(m - 3))))
    hi = max(lo + 4, min(28, int(round(m + 3))))
    return (lo, hi)


def select_voice_exemplars(
    passages: dict[str, str], *, bucket: int, buckets: int = 4, max_excerpts: int = 3
) -> list[tuple[str, str]]:
    """Deterministically rotate real human primary passages across buckets (preserves DeepSeek prefix cache)."""
    items = [(pid, p.strip()) for pid, p in sorted(passages.items()) if 45 <= len(p.split()) <= 250]
    if not items:
        items = [(pid, p.strip()) for pid, p in sorted(passages.items()) if p.strip()]
    if not items:
        return []
    n = len(items)
    start = ((bucket % max(1, buckets)) * max_excerpts) % n
    stride = max(1, n // max_excerpts)
    chosen, seen = [], set()
    for j in range(min(max_excerpts, n)):
        pid, txt = items[(start + j * stride) % n]
        if pid not in seen:
            seen.add(pid)
            chosen.append((pid, txt))
    return chosen
