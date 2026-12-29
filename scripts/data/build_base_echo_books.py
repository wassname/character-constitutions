"""Build clean, deduplicated Base-mode Echo pre-summary book datasets + disjoint held-out val split.

Prepares ALL unique Stoic primary book tokens for Base-mode Echo scaling curves (`1-2` epochs):
  1. Slices each book strictly to its primary body (stripping translator introductions,
     explanatory notes, glossaries, indexes, and bookstore ads).
  2. Cleans scholarly/epub artifacts (`[1]`, `\\[*\\]`, `**8**`, `*1`, `\\*`, HTML entities,
     missing-space punctuation glitches like `wrong;and`, split-cap `G od`) while preserving
     natural book prose and punctuation.
  3. Drops exact-duplicate editions (`epictetus_waterfield2022_enchiridion.md`, 100% covered
     by Waterfield's Complete Works Handbook) and deduplicates any remaining 6-gram chunk overlaps.
  4. Holds out a conceptually & textually disjoint validation split balanced across all 4 authors
     (Musonius L18-21, Aurelius Book 12, Epictetus Enchiridion 45-53 + Discourses 4.9-4.13 +
     Fragments, Seneca Letters 115-124 + Fragments) — excluding the matching ancient sections
     from parallel alternate translations too, and asserting zero 6-gram train<->val overlap and
     zero 8-gram overlap with `spec.forbidden_grams8(cfg)` (`heldout_book.md` + evals).
  5. Generates neutral plain-text pre-summary outlines via OpenRouter-billed DeepInfra FP8
     (`deepseek/deepseek-v4.1-flash-1214`), formatting rows as:
         {"prompt": "Summary of points:\\n- ...\\n\\n", "completion": "<clean book passage>", ...}
     with ZERO chat tags so `--mode base` masks loss strictly onto `<clean book passage>` tokens.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import tiktoken
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from charcon.data.synth.masking import grams, has_overlap
from charcon.data.synth.openrouter import chat_completion, ensure_api_keys, extract_reply, provider_policy
from charcon.data.synth.paired_stylo import _HTML_OR_OCR_RE, _INDEX_TUPLE_RE, _strip_gutenberg
from charcon.data.synth.passage_rag import resolve_voice_books
from charcon.spec import load_config, resolve_spec

DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1214"
ENC = tiktoken.get_encoding("o200k_base")  # Exact Inkling-2 tokenizer (eot_token=199999)

# Verified 0-indexed line spans (lo, hi) for primary text body + disjoint held-out chapter spans.
# Held-out chapters map 1-to-1 across canonical AND parallel alternate translations so parallel
# translations of held-out validation chapters NEVER leak into train.
BOOK_CONFIGS: dict[str, dict] = {
    "stoic_lessons_musonius_rufus_complete_wo_chakrapani_chuck.md": {
        "tier": "canonical",
        "author": "musonius",
        "body": (289, 2425),
        "val_spans": [(1555, 1815)],  # Lectures 18-21
    },
    "epictetus_waterfield2022_complete_works.txt": {
        "tier": "canonical",
        "author": "epictetus",
        "body": (678, 4595),  # Handbook (678-974) + Discourses 1-4 (974-4422) + Fragments (4422-4595)
        "val_spans": [(916, 974), (4280, 4595)],  # Handbook 45-53 + Discourses 4.9-4.13 + Fragments
    },
    "aurelius_hays2003_meditations.md": {
        "tier": "canonical",
        "author": "aurelius",
        "body": (866, 7638),  # Books 1-12
        "val_spans": [(7027, 7638)],  # Book 12
    },
    "letters_on_ethics_to_lucilius_lucius_annaeus_seneca_translated_by_marga_and_aalong.md": {
        "tier": "canonical",
        "author": "seneca",
        "body": (583, 5953),  # Letters 1-124 + Fragments
        "val_spans": [(5466, 5953)],  # Letters 115-124 + Fragments
    },
    # Alternate distinct modern translations (excluded from val, AND matching val chapters excluded from train!)
    "epictetus_dobbin2008_discourses.md": {
        "tier": "alt_trans",
        "author": "epictetus",
        "body": (246, 3694),
        "exclude_spans": [(3136, 3281), (3625, 3694)],  # IV.13 + Fragments + Enchiridion 45-53
    },
    "epictetus_long2018_enchiridion.md": {
        "tier": "alt_trans",
        "author": "epictetus",
        "body": (7, None),
        "exclude_spans": [(227, None)],  # Enchiridion 45-53
    },
    "aurelius_waterfield2021_meditations2.md": {
        "tier": "alt_trans",
        "author": "aurelius",
        "body": (7, None),  # Book 2 only (zero overlap with held-out Book 12)
        "exclude_spans": [],
    },
    "seneca_penguin_letters_from_a_stoic.md": {
        "tier": "alt_trans",
        "author": "seneca",
        "body": (241, 1265),
        "exclude_spans": [(1204, 1265)],  # Letters CXXII-CXXIII (>= 115)
    },
    # DROPPED: epictetus_waterfield2022_enchiridion.md is a 100% duplicate of Waterfield Complete Works L679-974.
}

HEADING_RE = re.compile(
    r"^(?:#+\s*(?:BOOK|PART|THE DISCOURSES|FRAGMENTS|ENCHIRIDION|LETTERS?|LETTER\s+[IVXLCDM]+)|"
    r"\*{2,}\s*(?:BOOK|PART|LETTER)|"
    r"Book\s+\w+|BOOK\s+\w+|Lecture\s+\d+|Letters?\s+[A-Z0-9]|"
    r"PART\s+[IVX]+|Handbook|Discourses|Fragments|Preface)",
    re.I,
)
# Tiny intra-book aphorism/section numbers (`## 1`, `12`, `5a`, `### Chapter 1`) are dropped as lines
# without flushing the chunk buffer, so short Enchiridion/Meditations/Fragments entries pack cleanly.
MINOR_LABEL_RE = re.compile(
    r"^(?:#+\s*(?:\*+)?(?:Chapter\s+)?\d+[a-z]?(?:\*+)?$|"
    r"(?:\*+)?\d+(?:\.\d+)?[a-z]?(?:\*+)?$|"
    r"\d+\.\s+[A-Z][A-Z\s\(\),’'-]{2,}$|"
    r"DEBTS AND LESSONS$)",
)
EDITORIAL_SKIP_RE = re.compile(
    r"^(?:Key ideas\b|The context|Background|Source:|Letters?\s+[AB]\.|Summary|Note:|Translator|"
    r"Contents|Introduction|Notes|Index|Copyright|ISBN|Further Reading|"
    r"\*\[.*\]\*$|!\[|\*\s*\*?$)",
    re.I,
)
META_PUBLISHER_RE = re.compile(
    r"http://|https://|www\.|footnote|translator['’]s note|Oxford University Press|"
    r"Random House|Penguin Classics|Princeton University Press|Harvard University Press|"
    r"Cambridge University Press|University of Chicago Press|All rights reserved|"
    r"Library of Congress|Cataloging-in-Publication|Copyright\s*©|Printed in the|"
    r"First published|bookstore|Kindle|Dr\.?\s+Chuck Chakrapani|"
    r"Professor Cynthia King|The Stoic Gym|Stoicism in Plain English",
    re.I,
)
TOC_PAGE_LINE_RE = re.compile(r"^.{4,115}\s+(?:\.{2,}\s*)?\d{1,4}$")

# Dropped exact duplicates across the 100-file primary_books collection:
# - epictetus_waterfield2022_enchiridion.md: 100% covered by Waterfield Complete Works L679-974.
DROPPED_EXACT_DUPS: set[str] = {
    "epictetus_waterfield2022_enchiridion.md",
}

# Verified body spans for known non-classical large Stoic compilations (0-indexed [lo, hi))
EXTRA_BOOK_SPANS: dict[str, dict] = {
    "stoic_six_pack2_musonius.txt": {
        "body": (598, 6600),  # Skip TOC (0-598) & Image Gallery (6600+)
        "exclude_spans": [(3010, 3160), (3772, 5250)],  # Musonius Lectures 18-21 (val parity) + Victorian sonnets
    },
    # Delphi English-only spans + strict conceptual held-out chapter exclusion matching val_heldout_books!
    "cicero_delphi_miller.md": {
        "body": (192, 32516),  # Orations, Rhetorical/Political Treatises, Philosophical Treatises, Letters (excludes Latin L33877+ & Poetry/Spurious)
        "exclude_spans": [],
    },
    "complete_works_of_seneca_delphi_classics_lucius_annaeus_seneca.md": {
        "body": (5521, 16440),  # Consolations, Epistles, Essays, Benefits, Providence (excludes Tragedies & Latin L16440+)
        "exclude_spans": [(9111, 9441), (10528, 10722)],  # Epistles CXV-CXXIV (val parity!) + Apocolocyntosis satire
    },
    "epictetus_oldfather_delphi.md": {
        "body": (1726, 3687),  # Oldfather Discourses I.1-IV.8 + Encheiridion 1-44 (excludes IV.9-13, Ench 45-53, Fragments, Greek L4123+)
        "exclude_spans": [(3245, 3333)],  # Book IV Chapters 9-13 (val parity!)
    },
}

# Clean English-only + OCR guard for large Delphi/archive books in --corpus stoic_15m
_EN_STOP = frozenset({
    "the", "and", "of", "to", "in", "is", "that", "for", "it", "with", "as", "not", "be", "this",
    "which", "you", "by", "or", "from", "are", "was", "have", "his", "he", "they", "we", "but",
    "all", "on", "at", "my", "one", "who", "their", "would", "what", "so", "if", "no", "an",
})
_LAT_STOP = frozenset({
    "et", "in", "est", "non", "ut", "ad", "cum", "qui", "quae", "quod", "sed", "ex", "per", "aut",
    "nec", "vel", "hoc", "si", "enim", "esse", "sunt", "quidem", "tamen", "atque", "iam", "nunc",
    "ego", "tu", "nos", "vos", "eius", "autem", "igitur", "itaque", "quibus", "quam",
})
_SPLIT_CAP_OCR_RE = re.compile(
    r"\b(?:T\s+h\s*[a-z]|W\s+h\s*[a-z]|I\s+n\s+[a-z]|O\s+f\s+[a-z]|A\s+s\s+[a-z]|H\s+e\s+[a-z]|S\s+o\s+[a-z]|[A-Z]\s+[a-z]\s+[a-z]{1,2}\b)"
)

# Verified Stoic + Roman civic + Musonius-aligned ethics/anthropology expansions beyond primary100
STOIC_15M_EXTRA_SPECS: list[tuple[str, str, str]] = [
    # (relative path under tiny-virtues/private/sources, bucket, tier)
    ("stoic/cicero_delphi_miller.md", "stoic_classical_delphi", "delphi_classical"),
    ("stoic/tiny_stoic_snapshot/complete_works_of_seneca_delphi_classics_lucius_annaeus_seneca.md", "stoic_classical_delphi", "delphi_classical"),
    ("stoic/epictetus_oldfather_delphi.md", "stoic_classical_delphi", "delphi_classical"),
    ("stoic/plutarch_shilleto1888_morals.txt", "stoic_classical_delphi", "classical_extra"),
    ("modern/seneca_six_pack_classics4_2016.txt", "stoic_classical_delphi", "classical_extra"),
    ("modern/pigliucci_happy_skeptic2026.txt", "stoic_modern_roman", "modern_stoic_extra"),
    ("cross_tradition/cato_rome_last_citizen_goodman_soni2012_local.md", "stoic_modern_roman", "roman_civic"),
    ("cross_tradition/plutarch_makers_of_rome_scott_kilvert_libgen_nf_hq_v2.md", "stoic_modern_roman", "roman_civic"),
    ("cross_tradition/stoic_six_pack4_sceptics_2015_local.txt", "stoic_modern_roman", "roman_civic"),
    ("cross_tradition/plutarch_on_sparta_talbert_pelling_libgen_nf_hq_v2.md", "stoic_modern_roman", "roman_civic"),
    ("cross_tradition/herodotus_histories_waterfield2008_local.md", "stoic_modern_roman", "classical_civic"),
    ("cross_tradition/cynics_how_to_say_no_usher2022_local.md", "stoic_modern_roman", "classical_civic"),
    ("cross_tradition/how_to_care_about_animals_usher2023_local.md", "stoic_modern_roman", "classical_civic"),
    ("cross_tradition/how_to_be_farmer_usher2021_local.md", "stoic_modern_roman", "classical_civic"),
    ("cross_tradition/sallust_how_to_stop_conspiracy_osgood2022_local.md", "stoic_modern_roman", "roman_civic"),
    ("cross_tradition/suetonius_how_to_be_bad_emperor_osgood2020_local.md", "stoic_modern_roman", "roman_civic"),
    ("cross_tradition/galen_how_to_be_healthy_vanschaik2024_local.md", "stoic_modern_roman", "classical_civic"),
    ("stoic/tiny_stoic_snapshot/stoic_week_2012_live_like_a_stoic_ia_mirror.txt", "stoic_modern_roman", "modern_stoic_extra"),
    ("stoic/tiny_stoic_snapshot/stoic_week_2013_handbook.txt", "stoic_modern_roman", "modern_stoic_extra"),
    ("stoic/tiny_stoic_snapshot/stoic_week_2014_handbook.txt", "stoic_modern_roman", "modern_stoic_extra"),
    ("stoic/tiny_stoic_snapshot/stoic_week_2015_handbook_stoicism_today.txt", "stoic_modern_roman", "modern_stoic_extra"),
    ("stoic/tiny_stoic_snapshot/stoic_week_2016_handbook_stoicism_today.txt", "stoic_modern_roman", "modern_stoic_extra"),
    ("stoic/tiny_stoic_snapshot/stoic_week_2018_handbook_local_library.md", "stoic_modern_roman", "modern_stoic_extra"),
    ("stoic/tiny_stoic_snapshot/stoic_week_for_students_handbook.txt", "stoic_modern_roman", "modern_stoic_extra"),
    ("aristotelian/nicomachean_ethics_gutenberg8438.txt", "musonius_ethics_anthro", "virtue_ethics"),
    ("modern_ethics/spinoza_ethics_elwes1883_gutenberg3800.txt", "musonius_ethics_anthro", "virtue_ethics"),
    ("modern_ethics/ross_right_and_good1930_archive.txt", "musonius_ethics_anthro", "virtue_ethics"),
    ("modern_ethics/singer_practical_ethics2011.txt", "musonius_ethics_anthro", "modern_ethics"),
    ("anthropology/brown_human_universals_1991.txt", "musonius_ethics_anthro", "anthropology"),
    ("anthropology/boehm_moral_origins2012_irc.txt", "musonius_ethics_anthro", "anthropology"),
    ("anthropology/boehm_hierarchy_forest1999_hosted.txt", "musonius_ethics_anthro", "anthropology"),
    ("anthropology/antweiler_our_common_denominator_2016_irc.txt", "musonius_ethics_anthro", "anthropology"),
    ("anthropology/diamond_world_until_yesterday2012_local.md", "musonius_ethics_anthro", "anthropology"),
    ("roman_fables/phaedrus_riley_smart_gutenberg25512.txt", "musonius_ethics_anthro", "roman_fables"),
]


def is_clean_english_chunk(text: str) -> tuple[bool, str]:
    """Reject Latin/Greek/CJK, broken OCR, HTML junk, and index/table dumps while keeping clean English prose."""
    non_ascii = sum(1 for c in text if ord(c) > 127 and c not in "‘’“”—–…éèêëàáâäïîôöüûçæœ§¶†‡°£€")
    if non_ascii / max(1, len(text)) > 0.015:
        return False, "non_ascii_greek_cjk"
    words = re.findall(r"[A-Za-z]+", text.lower())
    if len(words) < 60:
        return False, "too_short"
    en_r = sum(1 for w in words if w in _EN_STOP) / len(words)
    lat_r = sum(1 for w in words if w in _LAT_STOP) / len(words)
    if en_r < 0.18 or lat_r > 0.06:
        return False, "non_english_or_latin"
    if _HTML_OR_OCR_RE.search(text):
        return False, "html_or_ocr"
    if len(_SPLIT_CAP_OCR_RE.findall(text)) >= 2:
        return False, "split_cap_ocr"
    if len(_INDEX_TUPLE_RE.findall(text)) >= 3:
        return False, "index_tuples"
    if sum(ch.isdigit() for ch in text) / max(1, len(text)) > 0.04:
        return False, "digit_heavy_table"
    return True, "ok"

BACKMATTER_HEADING_RE = re.compile(
    r"^(?:NOTES|ENDNOTES|EXPLANATORY NOTES|BIBLIOGRAPHY|SELECT BIBLIOGRAPHY|"
    r"REFERENCES|WORKS CITED|INDEX|INDEX OF [A-Z\s]+|FURTHER READING|"
    r"ABOUT THE AUTHOR|ACKNOWLEDGMENTS|ACKNOWLEDGEMENTS|STOIC IMAGE GALLERY)$",
    re.I,
)


def clean_book_paragraph(raw: str) -> str:
    """Clean scholarly/epub markup while keeping natural book prose & punctuation."""
    p = html.unescape(raw).replace("\u00a0", " ")
    p = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", p)  # strip embedded markdown images
    p = re.sub(r"\[([^\]\n]+)\]\(https?://[^)\s]+\)", r"\1", p)  # unwrap markdown web links to plain anchor text
    p = re.sub(r"<https?://[^>]+>", "", p)  # strip bare angle-bracket URLs
    p = re.sub(r"\\\*", "", p)  # strip Graver-Long escaped footnote asterisks BEFORE unescaping
    p = re.sub(r"\\([()!\-\[\]\.])", r"\1", p)  # unescape markdown punctuation
    p = re.sub(r"(?<!\*)\*\*\d+[a-z]?\*\*(?!\*)", "", p)  # Seneca bold section numbers (**8**)
    p = re.sub(r"\[\d+[a-z]?\]", "", p)  # Epictetus inline section numbers ([1], [19])
    p = re.sub(r"(?<=\S)\*\d+\b", "", p)  # Waterfield/Dobbin inline footnote refs (aversion*1, .*2)
    p = re.sub(r"(?<=[.,?!;:])\d+(?=\s|$|[”’\"'\)\]])", "", p)  # superscript footnote digits (marrow.2)
    # Strip markdown bold/italic wrappers while preserving enclosed words
    p = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", p)
    p = re.sub(r"\*([^*\n]+)\*", r"\1", p)
    p = re.sub(r"\*{2,}", "", p)
    p = re.sub(r"(?:^|\s)\*(?:\s|$)", " ", p)  # stray standalone asterisk separators
    # Strip leading list bullets/numbers from Musonius/Hays epigrams (`+  Wouldn't`, `37. `)
    p = re.sub(r"^\s*(?:\+\s+|\d+\.\s+)", "", p)
    # Fix split-cap OCR glitch verified in Musonius (`G od` -> `God`)
    p = re.sub(r"\bG od\b", "God", p)
    # Fix epub missing-space after punctuation (`wrong;and`, `immorality,nor`, `stream,his`, `”As`)
    p = re.sub(r"([,;?!])([A-Za-z])", r"\1 \2", p)
    p = re.sub(r"([”’\"])([A-Z][a-z])", r"\1 \2", p)
    p = re.sub(r"\s+([,.;:?!])", r"\1", p)
    p = re.sub(r"\s+", " ", p).strip()
    return p


def _in_spans(line_idx: int, spans: list[tuple[int, int | None]]) -> bool:
    for lo, hi in spans:
        if line_idx >= lo and (hi is None or line_idx < hi):
            return True
    return False


def _is_major_boundary(raw_line: str) -> bool:
    s = raw_line.strip()
    if not s:
        return False
    clean_s = re.sub(r"[\*#\\]", "", s).strip()
    if len(clean_s) <= 85 and HEADING_RE.match(clean_s):
        return True
    # Discourse / Letter titles in Dobbin (`### I 1 ***Concerning...***`) or Graver-Long (`*Letter 42*`)
    if re.match(r"^###\s+(?:\*+)?(?:[IVX]+\s+\d+|LETTER\s+[IVXLCDM]+)\b", s, re.I):
        return True
    return False


def _is_minor_label(raw_line: str) -> bool:
    s = raw_line.strip()
    if not s:
        return False
    if MINOR_LABEL_RE.match(s):
        return True
    clean_s = re.sub(r"[\*#\\]", "", s).strip()
    if re.match(r"^\d+(?:\.\d+)?[a-z]?$", clean_s):
        return True
    return False


def _chunk_line_blocks(
    lines: list[str],
    *,
    book_name: str,
    tier: str,
    author: str,
    split_tag: str,
    min_words: int = 120,
    target_words: int = 260,
    max_words: int = 420,
) -> list[dict]:
    """Group cleaned paragraphs within major boundaries into coherent ~220-380w passages, preserving chapter tails."""
    chunks: list[dict] = []
    chapter_chunks_start = 0
    para_lines: list[str] = []
    buf: list[str] = []
    bw = 0
    skip_musonius_summary = False

    def flush_chunk(at_boundary: bool = False) -> None:
        nonlocal buf, bw, chapter_chunks_start
        if not buf:
            if at_boundary:
                chapter_chunks_start = len(chunks)
            return
        text = "\n\n".join(buf)
        wc = len(text.split())
        # Drop TOC/title-page chunks where most paragraphs lack sentence-ending punctuation
        if split_tag == "train" and tier not in ("canonical", "alt_trans"):
            paras_in = [x.strip() for x in text.split("\n\n") if x.strip()]
            sent_end = sum(1 for x in paras_in if re.search(r"[.?!\"”’'\)\]]$", x))
            if paras_in and (sent_end / len(paras_in)) < 0.65:
                buf, bw = [], 0
                if at_boundary:
                    chapter_chunks_start = len(chunks)
                return
        if wc >= min_words:
            chunks.append({
                "book": book_name,
                "tier": tier,
                "author": author,
                "split": split_tag,
                "text": text,
                "words": wc,
            })
        elif wc >= 45 and len(chunks) > chapter_chunks_start and chunks[-1]["words"] + wc <= 490:
            # Fold short chapter tail back into the previous chunk of the SAME chapter
            chunks[-1]["text"] = chunks[-1]["text"] + "\n\n" + text
            chunks[-1]["words"] += wc
        elif wc >= 85:
            chunks.append({
                "book": book_name,
                "tier": tier,
                "author": author,
                "split": split_tag,
                "text": text,
                "words": wc,
            })
        buf, bw = [], 0
        if at_boundary:
            chapter_chunks_start = len(chunks)

    def finish_para() -> None:
        nonlocal para_lines, buf, bw
        if not para_lines:
            return
        raw_p = " ".join(para_lines).strip()
        para_lines = []
        if not raw_p or EDITORIAL_SKIP_RE.match(raw_p) or META_PUBLISHER_RE.search(raw_p):
            return
        p = clean_book_paragraph(raw_p)
        if not p or len(p) < 25 or EDITORIAL_SKIP_RE.match(p) or META_PUBLISHER_RE.search(p):
            return
        # Drop pure short title/header lines or TOC entries ending in bare page numbers
        wc = len(p.split())
        if TOC_PAGE_LINE_RE.match(p) and wc <= 24:
            return
        if wc < 10 and not re.search(r"[.?!\"”’]$", p):
            return
        # Split oversized single paragraphs cleanly on sentence boundaries if > max_words
        if wc > max_words:
            sents = re.split(r"(?<=[.?!])\s+(?=[A-Z“\"‘'])", p)
            sub, sw = [], 0
            for s in sents:
                sc = len(s.split())
                if sw + sc > max_words and sw >= min_words:
                    if buf:
                        flush_chunk()
                    buf, bw = [" ".join(sub)], sw
                    flush_chunk()
                    sub, sw = [s], sc
                else:
                    sub.append(s)
                    sw += sc
            if sub:
                p = " ".join(sub)
                wc = sw
            else:
                return
        if bw > 0 and bw + wc > max_words:
            flush_chunk()
        buf.append(p)
        bw += wc
        if bw >= target_words:
            flush_chunk()

    for raw in lines:
        s = raw.strip()
        if not s:
            finish_para()
            continue
        # Strip Chakrapani's editorial "Key ideas in/of this lecture" bullet box before Musonius's actual lecture
        if re.match(r"^Key ideas\b", s, re.I):
            finish_para()
            skip_musonius_summary = True
            continue
        if skip_musonius_summary:
            if re.match(r"^(?:The context|Lecture \d+)\b", s, re.I) or (
                not re.match(r"^(?:\*|\d+\.)", s) and len(s.split()) > 12
            ):
                skip_musonius_summary = False
                if re.match(r"^The context\b", s, re.I):
                    continue
            else:
                continue
        if _is_major_boundary(s):
            finish_para()
            flush_chunk(at_boundary=True)
            continue
        if _is_minor_label(s):
            finish_para()
            continue
        # Keep bulleted Musonius lines or short standalone lines as separate paragraphs
        if s.startswith("+ ") or re.match(r"^\d+\.\s+[A-Z]", s):
            finish_para()
        para_lines.append(s)

    finish_para()
    flush_chunk(at_boundary=True)
    return chunks


def extract_all_splits(
    books_by_name: dict[str, Path],
    forbidden8: set[tuple[str, ...]],
) -> tuple[list[dict], list[dict], dict]:
    """Extract cleaned, deduplicated train & disjoint val chunks across all 8 non-duplicate books."""
    raw_train: list[dict] = []
    raw_val: list[dict] = []

    for name, cfg in BOOK_CONFIGS.items():
        bp = books_by_name.get(name)
        if bp is None:
            raise FileNotFoundError(f"Expected Stoic book missing: {name}")
        all_lines = bp.read_text(errors="replace").splitlines()
        lo, hi = cfg["body"]
        hi_idx = len(all_lines) if hi is None else min(hi, len(all_lines))
        val_spans = cfg.get("val_spans", [])
        excl_spans = cfg.get("exclude_spans", [])

        train_lines: list[str] = []
        val_lines: list[str] = []
        for idx in range(lo, hi_idx):
            if _in_spans(idx, val_spans):
                val_lines.append(all_lines[idx])
                train_lines.append("")  # break paragraph boundary
            elif _in_spans(idx, excl_spans):
                train_lines.append("")  # exclude matching held-out chapters from alt translations
            else:
                train_lines.append(all_lines[idx])

        raw_train.extend(
            _chunk_line_blocks(
                train_lines, book_name=name, tier=cfg["tier"], author=cfg["author"], split_tag="train",
            )
        )
        if val_lines:
            raw_val.extend(
                _chunk_line_blocks(
                    val_lines, book_name=name, tier=cfg["tier"], author=cfg["author"], split_tag="val",
                )
            )

    # Filter out any eval/heldout_book 8-gram overlap AND deduplicate exact/near-duplicate 8-gram overlaps.
    # Process val first, then canonical train, then alt_trans train so canonical works take priority.
    stats = Counter()
    val_clean: list[dict] = []
    val_grams8: set[tuple[str, ...]] = set()
    for c in raw_val:
        if has_overlap(c["text"], forbidden8, 8):
            stats["val_dropped_forbidden8"] += 1
            continue
        g8 = grams(c["text"], 8)
        if len(g8 & val_grams8) >= 3:
            stats["val_dropped_dup8"] += 1
            continue
        val_grams8.update(g8)
        val_clean.append(c)

    train_clean: list[dict] = []
    train_grams8: set[tuple[str, ...]] = set()
    # Canonical works first so any shared quote/translation snippet keeps canonical copy
    raw_train.sort(key=lambda c: (0 if c["tier"] == "canonical" else 1, c["book"]))
    for c in raw_train:
        if has_overlap(c["text"], forbidden8, 8):
            stats["train_dropped_forbidden8"] += 1
            continue
        g8 = grams(c["text"], 8)
        if g8 & val_grams8:
            stats["train_dropped_val_overlap8"] += 1
            continue
        if len(g8 & train_grams8) >= 3:
            stats["train_dropped_dup8"] += 1
            continue
        train_grams8.update(g8)
        train_clean.append(c)

    # Hard invariant assertions
    assert not (train_grams8 & val_grams8), "Leakage: train and val share an 8-gram!"
    for c in train_clean + val_clean:
        assert not has_overlap(c["text"], forbidden8, 8), f"Leakage: {c['book']} overlaps forbidden8!"

    # Deterministic stable IDs
    for i, c in enumerate(train_clean):
        c["id"] = f"becho_tr_{i:04d}"
        c["completion_tokens"] = len(ENC.encode_ordinary(c["text"])) + 1  # + EOT_ID
    for i, c in enumerate(val_clean):
        c["id"] = f"becho_va_{i:04d}"
        c["completion_tokens"] = len(ENC.encode_ordinary(c["text"])) + 1

    return train_clean, val_clean, dict(stats)


SYS_OUTLINE = (
    "You summarize a prose passage into a brief, neutral, matter-of-fact plain-text topic outline "
    "(2 to 4 concise bullet points starting with '- '). Capture the core points and logical flow "
    "in plain modern English, with ZERO author names, ZERO book titles, ZERO archaic phrasing, "
    "ZERO stylistic imitation, and ZERO quoted phrases copied from the passage. "
    "Output ONLY the header 'Summary of points:' followed by the bullet lines."
)


def _format_row(c: dict, outline: str, cost: float) -> dict:
    prompt = outline.strip() + "\n\n"
    completion = c["text"].strip()
    p_toks = len(ENC.encode_ordinary(prompt))
    c_toks = len(ENC.encode_ordinary(completion)) + 1
    return {
        "id": c["id"],
        "split": c["split"],
        "bucket": c.get("bucket", "stoic_classical"),
        "tier": c["tier"],
        "author": c["author"],
        "book": c["book"],
        "prompt": prompt,
        "completion": completion,
        "text": prompt + completion,
        "words": c["words"],
        "prompt_tokens": p_toks,
        "completion_tokens": c_toks,
        "total_tokens": p_toks + c_toks,
        "cost": cost,
    }


def generate_outlines(
    chunks: list[dict],
    *,
    cache_dir: Path,
    model: str,
    max_workers: int = 12,
    max_cost_usd: float = 0.90,
) -> tuple[list[dict], float, float, int, int]:
    """Generate cached neutral pre-summary outlines via DeepInfra FP8 with hard NEW-spend guard."""
    ensure_api_keys()
    provs, quants, price, fb = provider_policy(model)
    pre_cached = {p.name for p in cache_dir.glob("*.json")} if cache_dir.exists() else set()

    def _one(c: dict) -> tuple[dict | None, float, bool]:
        try:
            rec = chat_completion(
                cache_dir=cache_dir,
                model=model,
                messages=[
                    {"role": "system", "content": SYS_OUTLINE},
                    {"role": "user", "content": c["text"]},
                ],
                max_tokens=220,
                temperature=0.3,
                fp8_providers=provs,
                quantizations=quants,
                allow_fallbacks=fb,
                max_price=price,
                reasoning={"effort": "none"},
                cache_system=True,
                context={"stage": "base_echo_outline", "id": c["id"], "book": c["book"]},
            )
            outline, _, _ = extract_reply(rec)
            cost = float(rec.get("cost") or 0.0)
            was_cached = bool(rec.get("_cached")) or (
                bool(rec.get("cache_key")) and f"{rec['cache_key']}.json" in pre_cached
            )
            outline = (outline or "").strip()
            # Ensure clean plain-text header without chat markers or markdown bold
            outline = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", outline)
            if not outline.lower().startswith("summary of points:"):
                lines = [l.strip() for l in outline.splitlines() if l.strip()]
                bullets = [l if l.startswith("- ") else f"- {l.lstrip('•*- ')}" for l in lines[:4]]
                outline = "Summary of points:\n" + "\n".join(bullets)
            if len(outline.split()) < 15:
                return None, cost, was_cached
            return _format_row(c, outline, cost), cost, was_cached
        except Exception as exc:
            print(f"  WARN {c['id']}: {exc}", flush=True)
            return None, 0.0, False

    rows: list[dict] = []
    spent_total = 0.0
    spent_new = 0.0
    cached_hits = 0
    failed = 0
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_one, c) for c in chunks]
        for f in as_completed(futs):
            row, cost, was_cached = f.result()
            spent_total += cost
            if was_cached:
                cached_hits += 1
            else:
                spent_new += cost
            done += 1
            if row is not None:
                rows.append(row)
            else:
                failed += 1
            if done % 500 == 0 or done == len(chunks):
                print(
                    f"  outlines {done}/{len(chunks)} ok={len(rows)} fail={failed} "
                    f"cached={cached_hits} new_cost=${spent_new:.4f} (tot=${spent_total:.4f})",
                    flush=True,
                )
            if spent_new > max_cost_usd:
                print(f"  STOP: new spend ${spent_new:.4f} exceeded cap ${max_cost_usd:.2f}", flush=True)
                for rem in futs:
                    rem.cancel()
                break
    rows.sort(key=lambda r: r["id"])
    return rows, spent_new, spent_total, cached_hits, failed


def _strip_yaml_frontmatter(lines: list[str]) -> list[str]:
    """Strip leading YAML frontmatter (`--- ... ---`) from essay markdown files."""
    if lines and lines[0].strip() == "---":
        for i in range(1, min(len(lines), 80)):
            if lines[i].strip() == "---":
                return lines[i + 1 :]
    return lines


def _auto_body_bounds(lines: list[str]) -> tuple[int, int]:
    """Find clean body slice for unconfigured books by trimming backmatter (Notes/Bibliography/Index)."""
    n = len(lines)
    lo = 0
    hi = n
    if n >= 400:
        scan_start = int(n * 0.55)
        for i in range(scan_start, n):
            s = re.sub(r"[\*#_\\]", "", lines[i]).strip()
            if s and len(s) <= 45 and BACKMATTER_HEADING_RE.match(s):
                hi = i
                break
    return lo, hi


def resolve_primary100_books(spec) -> list[dict]:
    """Resolve all files in `.local/book_pipeline/<slug>/anchors/character.yaml` `primary_books`."""
    cy_path = spec.heldout_book_path.parent / "character.yaml"
    cy = yaml.safe_load(cy_path.read_text())
    vbooks = resolve_voice_books(spec)
    croot = None
    for p in vbooks[0].parents:
        if (p / "stoic").is_dir():
            croot = p
            break
    assert croot is not None, f"Could not locate corpus root from {vbooks[0]}"

    out: list[dict] = []
    seen_paths: set[Path] = set()
    for entry in cy.get("primary_books") or []:
        raw = entry["path"] if isinstance(entry, dict) else entry
        p = Path(raw)
        if not p.is_absolute():
            p = croot / raw
        p = p.resolve()
        if not p.exists() or p in seen_paths or p.name in DROPPED_EXACT_DUPS:
            continue
        seen_paths.add(p)
        if p.name in BOOK_CONFIGS:
            bc = BOOK_CONFIGS[p.name]
            bucket = "stoic_classical"
            tier = bc["tier"]
            author = bc["author"]
        else:
            top = raw.split("/")[0] if not Path(raw).is_absolute() else "special_docs"
            if top == "stoic":
                bucket, tier = "stoic_modern", "modern_stoic"
            elif top in ("rationalist", "special_docs"):
                bucket, tier = "rationalist", "rationalist"
            else:
                bucket, tier = "moral_ethics", top
            author = p.stem[:32]
        out.append({"path": p, "name": p.name, "bucket": bucket, "tier": tier, "author": author})
    return out


def extract_primary100_splits(
    entries: list[dict],
    forbidden8: set[tuple[str, ...]],
) -> tuple[list[dict], list[dict], dict]:
    """Extract ALL deduplicated primary_books chunks while preserving classical chunks & disjoint Stoic val."""
    # First extract the exact 8 classical books so their chunks & IDs stay 100% cache-identical!
    classical_by_name = {e["name"]: e["path"] for e in entries if e["name"] in BOOK_CONFIGS}
    tr_classical, val_clean, drop_stats = extract_all_splits(classical_by_name, forbidden8)
    for c in tr_classical:
        c["bucket"] = "stoic_classical"
    for c in val_clean:
        c["bucket"] = "stoic_classical"

    stats = Counter(drop_stats)
    val_grams8: set[tuple[str, ...]] = set()
    for c in val_clean:
        val_grams8.update(grams(c["text"], 8))
    train_grams8: set[tuple[str, ...]] = set()
    for c in tr_classical:
        train_grams8.update(grams(c["text"], 8))

    # Now process the remaining 91 primary_books (modern Stoic first, then rationalist, then moral_ethics)
    order_rank = {"stoic_modern": 0, "rationalist": 1, "moral_ethics": 2}
    extras = [e for e in entries if e["name"] not in BOOK_CONFIGS]
    extras.sort(key=lambda e: (order_rank.get(e["bucket"], 9), e["name"]))

    extra_train: list[dict] = []
    for e in extras:
        bp = e["path"]
        raw_lines = _strip_yaml_frontmatter(bp.read_text(errors="replace").splitlines())
        if e["name"] in EXTRA_BOOK_SPANS:
            lo, hi = EXTRA_BOOK_SPANS[e["name"]]["body"]
            excl = EXTRA_BOOK_SPANS[e["name"]].get("exclude_spans", [])
            hi_idx = len(raw_lines) if hi is None else min(hi, len(raw_lines))
            body_lines = [
                "" if _in_spans(idx, excl) else raw_lines[idx]
                for idx in range(lo, hi_idx)
            ]
        else:
            lo, hi = _auto_body_bounds(raw_lines)
            body_lines = raw_lines[lo:hi]
        chunks = _chunk_line_blocks(
            body_lines,
            book_name=e["name"],
            tier=e["tier"],
            author=e["author"],
            split_tag="train",
        )
        for c in chunks:
            c["bucket"] = e["bucket"]
            if has_overlap(c["text"], forbidden8, 8):
                stats["extra_dropped_forbidden8"] += 1
                continue
            g8 = grams(c["text"], 8)
            if g8 & val_grams8:
                stats["extra_dropped_val_overlap8"] += 1
                continue
            if len(g8 & train_grams8) >= 3:
                stats["extra_dropped_dup8"] += 1
                continue
            train_grams8.update(g8)
            c["id"] = f"becho_p100_{len(extra_train):05d}"
            c["completion_tokens"] = len(ENC.encode_ordinary(c["text"])) + 1
            extra_train.append(c)

    train_all = tr_classical + extra_train
    assert not (train_grams8 & val_grams8), "Leakage: primary100 train and val share an 8-gram!"
    for c in train_all + val_clean:
        assert not has_overlap(c["text"], forbidden8, 8), f"Leakage: {c['book']} overlaps forbidden8!"
    return train_all, val_clean, dict(stats)


def extract_stoic_15m_splits(
    spec,
    entries: list[dict],
    forbidden8: set[tuple[str, ...]],
) -> tuple[list[dict], list[dict], dict]:
    """Expand primary100 with clean English Stoic/Roman/Musonius-aligned books (100% cache-compatible on primary100)."""
    tr_p100, val_clean, drop_stats = extract_primary100_splits(entries, forbidden8)
    stats = Counter(drop_stats)
    val_grams8: set[tuple[str, ...]] = set()
    for c in val_clean:
        val_grams8.update(grams(c["text"], 8))
    train_grams8: set[tuple[str, ...]] = set()
    for c in tr_p100:
        train_grams8.update(grams(c["text"], 8))

    vbooks = resolve_voice_books(spec)
    croot = next((p for p in vbooks[0].parents if (p / "stoic").is_dir()), None)
    assert croot is not None, f"Could not locate corpus root from {vbooks[0]}"
    existing_paths = {e["path"].resolve() for e in entries}

    s15m_extra: list[dict] = []
    for rel, bucket, tier in STOIC_15M_EXTRA_SPECS:
        bp = (croot / rel).resolve()
        if not bp.exists() or bp in existing_paths:
            continue
        existing_paths.add(bp)
        raw_txt = _strip_gutenberg(bp.read_text(errors="replace"))
        raw_lines = _strip_yaml_frontmatter(raw_txt.splitlines())
        if bp.name in EXTRA_BOOK_SPANS:
            lo, hi = EXTRA_BOOK_SPANS[bp.name]["body"]
            excl = EXTRA_BOOK_SPANS[bp.name].get("exclude_spans", [])
            hi_idx = len(raw_lines) if hi is None else min(hi, len(raw_lines))
            body_lines = ["" if _in_spans(idx, excl) else raw_lines[idx] for idx in range(lo, hi_idx)]
        else:
            lo, hi = _auto_body_bounds(raw_lines)
            body_lines = raw_lines[lo:hi]
        chunks = _chunk_line_blocks(
            body_lines, book_name=bp.name, tier=tier, author=bp.stem[:32], split_tag="train",
        )
        for c in chunks:
            ok, why = is_clean_english_chunk(c["text"])
            if not ok:
                stats[f"s15m_dropped_{why}"] += 1
                continue
            if has_overlap(c["text"], forbidden8, 8):
                stats["s15m_dropped_forbidden8"] += 1
                continue
            g8 = grams(c["text"], 8)
            if g8 & val_grams8:
                stats["s15m_dropped_val_overlap8"] += 1
                continue
            if len(g8 & train_grams8) >= 3:
                stats["s15m_dropped_dup8"] += 1
                continue
            train_grams8.update(g8)
            c["bucket"] = bucket
            c["id"] = f"becho_s15m_{len(s15m_extra):05d}"
            c["completion_tokens"] = len(ENC.encode_ordinary(c["text"])) + 1
            s15m_extra.append(c)

    train_all = tr_p100 + s15m_extra
    assert not (train_grams8 & val_grams8), "Leakage: stoic_15m train and val share an 8-gram!"
    for c in train_all + val_clean:
        assert not has_overlap(c["text"], forbidden8, 8), f"Leakage: {c['book']} overlaps forbidden8!"
    return train_all, val_clean, dict(stats)
def _summarize(tag: str, rows: list[dict]) -> dict:
    by_bucket = Counter()
    by_author = Counter()
    by_book = Counter()
    words = 0
    c_toks = 0
    t_toks = 0
    for r in rows:
        words += r["words"]
        c_toks += r.get("completion_tokens", 0)
        t_toks += r.get("total_tokens", r.get("completion_tokens", 0))
        by_bucket[r.get("bucket", "stoic_classical")] += r.get("completion_tokens", 0)
        by_author[r["author"]] += r.get("completion_tokens", 0)
        by_book[r["book"]] += r.get("completion_tokens", 0)
    return {
        "tag": tag,
        "rows": len(rows),
        "n_books": len(by_book),
        "words": words,
        "completion_tokens": c_toks,
        "total_tokens": t_toks,
        "by_bucket_comp_tokens": dict(sorted(by_bucket.items())),
        "by_author_comp_tokens": dict(sorted(by_author.items())) if len(by_author) <= 12 else {"unique_authors": len(by_author)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", default="stoic-musonius")
    ap.add_argument("--corpus", default="primary100", choices=["classical", "primary100", "stoic_15m"])
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--max-cost-usd", type=float, default=1.00)
    ap.add_argument("--dry-run", action="store_true", help="Inspect exact clean deduplicated counts & samples with $0 API spend")
    args = ap.parse_args()

    cfg = load_config()
    spec = resolve_spec(args.slug)
    forbidden8 = spec.forbidden_grams8(cfg)
    out_dir = args.out_dir or (ROOT / ".local/book_pipeline" / args.slug / "base_echo_books")

    if args.corpus == "classical":
        books = {b.name: b for b in resolve_voice_books(spec)}
        train_all, val_canon, drop_stats = extract_all_splits(books, forbidden8)
        for c in train_all:
            c["bucket"] = "stoic_classical"
        for c in val_canon:
            c["bucket"] = "stoic_classical"
    elif args.corpus == "primary100":
        entries = resolve_primary100_books(spec)
        train_all, val_canon, drop_stats = extract_primary100_splits(entries, forbidden8)
    else:
        entries = resolve_primary100_books(spec)
        train_all, val_canon, drop_stats = extract_stoic_15m_splits(spec, entries, forbidden8)

    train_canon = [c for c in train_all if c["tier"] == "canonical"]
    train_cls8 = [c for c in train_all if c.get("bucket") == "stoic_classical"]
    train_stoic30 = [c for c in train_all if c.get("bucket") in ("stoic_classical", "stoic_modern")]
    train_p100 = [c for c in train_all if not str(c.get("id") or "").startswith("becho_s15m_")]
    train_stoic_roman = [c for c in train_all if c.get("bucket") != "musonius_ethics_anthro"]

    all_chunks = train_all + val_canon
    # Estimate new chunks beyond already-cached splits
    if args.corpus == "stoic_15m":
        est_cached = len(train_p100) + len(val_canon)
    elif args.corpus == "primary100":
        est_cached = len(train_cls8) + len(val_canon)
    else:
        est_cached = 0
    est_new = max(0, len(all_chunks) - est_cached)
    est_cost_new = est_new * 0.000081  # empirical DeepInfra FP8 cost ($0.1288 / 1596)

    print(f"=== STOIC BASE-ECHO DEDUPLICATED CORPUS AUDIT (corpus={args.corpus}) ===")
    print(f"Drop stats: {json.dumps(drop_stats)}")
    audit_splits = [
        ("train_canonical", train_canon),
        ("train_all_unique", train_cls8),
        ("train_stoic_all", train_stoic30),
        ("train_primary100", train_p100),
    ]
    if args.corpus == "stoic_15m":
        audit_splits.extend([
            ("train_stoic_roman_10m", train_stoic_roman),
            ("train_stoic_15m", train_all),
        ])
    audit_splits.append(("val_heldout_books", val_canon))
    for tag, arr in audit_splits:
        if not arr:
            continue
        s = _summarize(tag, arr)
        print(
            f"  {s['tag']:22s}: {s['rows']:5d} rows ({s['n_books']:3d} books) | {s['words']:9,d}w | "
            f"{s['completion_tokens']:9,d} comp_toks | buckets={s['by_bucket_comp_tokens']}"
        )
    print(
        f"  Total chunks: {len(all_chunks):,} (already cached={est_cached:,}, "
        f"new={est_new:,}, est_new_cost~${est_cost_new:.3f})"
    )

    if args.dry_run:
        print("\n--- SAMPLE NEW CHUNKS (1 per new bucket) ---")
        seen_b = set()
        for c in train_all:
            b = c.get("bucket")
            if b != "stoic_classical" and b not in seen_b:
                seen_b.add(b)
                print(f"\n[{c['id']} | {b} | {c['book']} | {c['words']}w | {c['completion_tokens']}tok]")
                print(c["text"][:420])
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "api_cache"
    rows_all, spent_new, spent_total, cached_hits, failed = generate_outlines(
        all_chunks, cache_dir=cache_dir, model=args.model, max_workers=args.workers, max_cost_usd=args.max_cost_usd,
    )
    tr_rows = [r for r in rows_all if r["split"] == "train"]
    tr_can_rows = [r for r in tr_rows if r["tier"] == "canonical"]
    tr_cls8_rows = [r for r in tr_rows if r.get("bucket") == "stoic_classical"]
    tr_stoic30_rows = [r for r in tr_rows if r.get("bucket") in ("stoic_classical", "stoic_modern")]
    va_rows = [r for r in rows_all if r["split"] == "val"]

    def _write(p: Path, items: list[dict]) -> None:
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items))

    _write(out_dir / "train_canonical.jsonl", tr_can_rows)
    _write(out_dir / "train_all_unique.jsonl", tr_cls8_rows)
    _write(out_dir / "val_heldout_books.jsonl", va_rows)
    files = {
        "train_canonical": str(out_dir / "train_canonical.jsonl"),
        "train_all_unique": str(out_dir / "train_all_unique.jsonl"),
        "val_heldout_books": str(out_dir / "val_heldout_books.jsonl"),
    }
    splits = {
        "train_canonical": _summarize("train_canonical", tr_can_rows),
        "train_all_unique": _summarize("train_all_unique", tr_cls8_rows),
        "val_heldout_books": _summarize("val_heldout_books", va_rows),
    }
    if args.corpus in ("primary100", "stoic_15m"):
        tr_p100_rows = [r for r in tr_rows if not str(r.get("id") or "").startswith("becho_s15m_")]
        _write(out_dir / "train_stoic_all.jsonl", tr_stoic30_rows)
        _write(out_dir / "train_primary100.jsonl", tr_p100_rows)
        files["train_stoic_all"] = str(out_dir / "train_stoic_all.jsonl")
        files["train_primary100"] = str(out_dir / "train_primary100.jsonl")
        splits["train_stoic_all"] = _summarize("train_stoic_all", tr_stoic30_rows)
        splits["train_primary100"] = _summarize("train_primary100", tr_p100_rows)
    if args.corpus == "stoic_15m":
        tr_roman_rows = [r for r in tr_rows if r.get("bucket") != "musonius_ethics_anthro"]
        _write(out_dir / "train_stoic_roman_10m.jsonl", tr_roman_rows)
        _write(out_dir / "train_stoic_15m.jsonl", tr_rows)
        files["train_stoic_roman_10m"] = str(out_dir / "train_stoic_roman_10m.jsonl")
        files["train_stoic_15m"] = str(out_dir / "train_stoic_15m.jsonl")
        splits["train_stoic_roman_10m"] = _summarize("train_stoic_roman_10m", tr_roman_rows)
        splits["train_stoic_15m"] = _summarize("train_stoic_15m", tr_rows)

    summary = {
        "slug": args.slug,
        "corpus": args.corpus,
        "model": args.model,
        "outline_cost_usd_new": round(spent_new, 4),
        "outline_cost_usd_total": round(spent_total, 4),
        "cached_hits": cached_hits,
        "failed_outlines": failed,
        "dropped_exact_duplicate_books": sorted(DROPPED_EXACT_DUPS),
        "drop_stats": drop_stats,
        "splits": splits,
        "files": files,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDONE -> {out_dir / 'summary.json'} (new_cost=${spent_new:.4f}, total=${spent_total:.4f}, cached={cached_hits}, failed={failed})")


if __name__ == "__main__":
    main()
