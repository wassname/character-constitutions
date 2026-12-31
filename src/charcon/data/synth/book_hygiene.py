"""Shared book-mix genre hygiene guard (permanent blacklist + content-level play/speech/rhetoric/Greek filter).

WHY (Task #19, 2026-12-31 manual book-by-book audit — slop/audits/20261230_virtues_book_audit.md):
  Auditing `train_stoic_15m.jsonl` found 66.6% (2.37M / 3.56M added words) was NOT moral philosophy:
  Cicero's 36 courtroom speeches, rhetoric manuals & political letters (~1.49M w), Herodotus war/travel
  history (231k w), Diamond/Boehm/Brown/Antweiler pop anthropology (325k w), Seneca's plays & Natural
  Questions meteorology, and bilingual Ancient Greek pages inside Plutarch (`how_to_be_a_leader`).
  Per user direction, exclude speeches/orations, plays/drama, rhetoric, and non-moral miscellany from
  moral book mixes; causal impact of clean cross-tradition virtues is tested separately in Task #19b.
"""
from __future__ import annotations

import re
from pathlib import Path

# Permanent filename/stem blacklist: speeches, plays/tragedies, rhetoric handbooks, war/travel histories,
# pop anthropology, medical/farming miscellany, and verified garbled-OCR scans.
GLOBAL_BOOK_BLACKLIST: dict[str, tuple[str, ...]] = {
    "plays_and_drama": (
        "seneca_six_pack_classics4",
        "tragedies",
        "dramatis",
        "sophocles",
        "euripides",
        "aeschylus",
        "aristophanes",
        "plautus",
        "terence",
        "shakespeare",
    ),
    "speeches_and_rhetoric": (
        "philippic",
        "in_verrem",
        "in_catilinam",
        "pro_milone",
        "orations",
        "speeches",
        "de_oratore",
        "de_inventione",
        "rhetorica_ad_herennium",
        "quintilian",
        "demosthenes",
        "isocrates",
        "gorgias_rhetoric",
    ),
    "pop_anthro": (
        "diamond_world_until_yesterday",
        "boehm_moral_origins",
        "boehm_hierarchy_forest",
        "brown_human_universals",
        "antweiler_our_common_denominator",
    ),
    "war_history_and_bio": (
        "herodotus_histories",
        "plutarch_makers_of_rome",
        "plutarch_on_sparta",
        "cato_rome_last_citizen",
        "sallust_how_to_stop_conspiracy",
        "suetonius_how_to_be_bad_emperor",
        "thucydides",
        "livy_history",
        "tacitus_annals",
    ),
    "non_moral_misc": (
        "galen_how_to_be_healthy",
        "how_to_be_farmer",
        "phaedrus_riley",
    ),
    "garbled_ocr": (
        "cheshbon_hanefesh_lefin",
        "kongtrul_great_path_awakening",
        "jewel_ornament_liberation_guenther",
        "milinda_sbe35",
        "sikshasamuccaya",
        "upanishads_sbe1_muller",
        "bhagavad_gita_sankara_sastri1901",
        "avadanasataka_speyer",
        "sahih_bukhari_v03",
    ),
}

# Additional excludes for cross-tradition Shared Traditional Virtues mixes (epics, sagas, hagiography,
# anthropology/psych/AI-safety blogs that belong only in tradition-specific pillars when explicitly chosen).
SHARED_VIRTUES_EXTRA_EXCLUDES: tuple[str, ...] = (
    "henrich_weirdest_people",
    "henrich_secret_of_our_success",
    "haidt_righteous_mind",
    "haidt_cant_we_all_disagree",
    "golden_legend",
    "canterbury_tales",
    "shahnameh",
    "mahabharata_",
    "ramayana_",
    "sagas_of_icelanders",
    "njals_saga",
    "grettir_saga",
    "tale_of_the_heike",
    "kojiki_",
    "nihongi_",
    "hagakure_",
    "babylonian_talmud",
    "legends_of_the_jews",
)

# Verified 0-indexed English-only moral-philosophy line spans inside multi-genre Delphi omnibus files.
# Strips all 36 Cicero speeches, rhetoric handbooks, personal letters, Latin, and all 10 Seneca tragedies,
# Natural Questions meteorology, and Pumpkinification satire.
CLEAN_OMNIBUS_SPANS: dict[str, dict] = {
    "cicero_delphi_miller.md": {
        # Paradoxa Stoicorum (L13207), Academica (L13303), De Finibus (L13811), Tusculans (L14707-16430),
        # Cato Maior De Senectute (L19247), Laelius De Amicitia (L19656), De Officiis (L19862-21063).
        "body": (13207, 21064),
        "exclude_spans": [(16431, 19247)],  # Drop De Natura Deorum (L16431), De Divinatione (L17647), De Fato (L19067)
    },
    "complete_works_of_seneca_delphi_classics_lucius_annaeus_seneca.md": {
        # Consolations, Moral Epistles, Moral Essays, On Benefits, Tranquillity, Providence (excludes L0-5520 Tragedies & L16440+ Latin).
        "body": (5521, 16440),
        "exclude_spans": [
            (9111, 9441),    # Epistles CXV-CXXIV (held-out val parity!)
            (10528, 10722),  # Apocolocyntosis / Pumpkinification satire
            (11574, 13942),  # Natural Questions (Roman meteorology/earthquakes/comets, not ethics)
        ],
    },
}

_PLAY_MARKER_RE = re.compile(
    r"\b(?:DRAMATIS\s+PERSONAE|ACT\s+[IVX]+\b|SCENE\s+[IVX]+\b|EXEUNT\b|ENTER\s+[A-Z]{3,})\b"
)
_PLAY_SPEAKER_RE = re.compile(
    r"(?m)^\s*(?:CHORUS|NURSE|MESSENGER|HERCULES|MEDEA|THYESTES|PHAEDRA|OEDIPUS|AGAMEMNON|"
    r"CLYTEMNESTRA|ANDROMACHE|HECUBA|CREON|JASON|HIPPOLYTUS|OCTAVIA|SENECA)\s*[.:]\s*"
)
_SPEECH_MARKER_RE = re.compile(
    r"\b(?:O\s+(?:senators|conscript\s+fathers|judges|Quirites|Publius\s+Rullus|Catiline)\b|"
    r"gentlemen\s+of\s+the\s+jury|conscript\s+fathers|"
    r"PRO\s+(?:QUINCTIO|ROSCIO|MILONE|MURENA|CLUENTIO|ARCHIA|CAELIO|SESTIO|FLACCO|PLANCIO|SULLA)\b|"
    r"IN\s+(?:VERREM|CATILINAM|PISONEM|VATINIUM)\b|PHILIPPICAE\b|"
    r"DE\s+(?:ORATORE|INVENTIONE|PARTITIONIBUS\s+ORATORIAE)\b|RHETORICA\s+AD\s+HERENNIUM)\b",
    re.I,
)


def is_blacklisted_book(path_or_name: Path | str, *, shared_virtues: bool = False) -> tuple[bool, str]:
    """Return (True, reason) if book filename/stem hits the permanent non-moral genre blacklist."""
    name = (path_or_name.name if isinstance(path_or_name, Path) else Path(str(path_or_name)).name).lower()
    for category, tokens in GLOBAL_BOOK_BLACKLIST.items():
        for tok in tokens:
            if tok in name:
                return True, f"blacklist:{category}:{tok}"
    if shared_virtues:
        for tok in SHARED_VIRTUES_EXTRA_EXCLUDES:
            if tok in name:
                return True, f"blacklist:shared_virtues_excl:{tok}"
    return False, "ok"


def slice_omnibus_lines(book_name: str, lines: list[str]) -> list[str]:
    """If `book_name` is a known multi-genre Delphi omnibus, return ONLY its verified moral-philosophy lines."""
    spec = CLEAN_OMNIBUS_SPANS.get(book_name)
    if not spec:
        return lines
    lo, hi = spec["body"]
    hi_idx = len(lines) if hi is None else min(hi, len(lines))
    excl = spec.get("exclude_spans") or []

    def _excluded(idx: int) -> bool:
        return any(a <= idx < b for a, b in excl)

    return ["" if _excluded(i) else lines[i] for i in range(lo, hi_idx)]


def check_chunk_genre_hygiene(text: str) -> tuple[bool, str]:
    """Content-level guard rejecting hidden plays/tragedies, courtroom speeches/rhetoric, and raw Greek blocks."""
    s = (text or "").strip()
    if not s:
        return False, "empty"
    if _PLAY_MARKER_RE.search(s) or len(_PLAY_SPEAKER_RE.findall(s)) >= 2:
        return False, "play_or_tragedy"
    if _SPEECH_MARKER_RE.search(s):
        return False, "speech_or_rhetoric"
    greek_n = sum(1 for c in s if "\u0370" <= c <= "\u03ff" or "\u1f00" <= c <= "\u1fff")
    if greek_n >= 25 and greek_n / max(1, len(s)) > 0.03:
        return False, "raw_greek_block"
    return True, "ok"
