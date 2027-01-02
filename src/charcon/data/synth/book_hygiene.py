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

# A leading “I” is usually a pronoun; keep “I.” and “II” as section markers.
BOOK_HEADING = re.compile(
    r"^(?:chapter|section|book|page|contents|index|footnote|table\s+of|par\.\s*\d|"
    r"(?!I(?:\s|['’]))\(?[ivxlcdm]+\.?|\d+\.?)\b", re.I,
)

# Permanent filename/stem blacklist: speeches, plays/tragedies, rhetoric handbooks, war/travel histories,
# pop anthropology/ethnography, non-English Wikisource files, fairy tales/non-moral misc, and verified garbled-OCR scans.
# Audited book-by-book across all traditions in slop/audits/20261230_virtues_book_audit.md & 20261231_all_traditions_book_audit.md.
GLOBAL_BOOK_BLACKLIST: dict[str, tuple[str, ...]] = {
    "plays_and_drama": (
        "seneca_six_pack_classics4",
        "seneca_tragedies",
        "hitopadesa_arnold_hindu_literature",
        "tragedies",
        "dramatis",
        "sophocles",
        "euripides",
        "aeschylus",
        "aristophanes",
        "plautus",
        "terence",
        "shakespeare",
        "aristotle_poetics",
        "poetics_aristotle",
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
        "cicero_rhetoric",
        "aristotle_rhetoric",
        "rhetoric_aristotle",
        "quintilian",
        "demosthenes",
        "isocrates",
        "gorgias_rhetoric",
    ),
    "immoral_and_cynical": (
        "machiavelli_prince",
        "the_prince_machiavelli",
        "48_laws_of_power",
        "marquis_de_sade",
        "art_of_seduction",
        "ars_amatoria",
    ),
    "pop_anthro": (
        "diamond_world_until_yesterday",
        "boehm_moral_origins",
        "boehm_hierarchy_forest",
        "boehm_blood_revenge",
        "brown_human_universals",
        "antweiler_our_common_denominator",
        "ethnographic_atlas_summary_murdock",
        "outline_cultural_materials_hraf",
        "native_tribes_of_central_australia_spencer_gillen",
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
        "shahnameh",
    ),
    "non_moral_misc": (
        "galen_how_to_be_healthy",
        "how_to_be_farmer",
        "phaedrus_riley",
        "dadai_liji_benming_wikisource",
        "ganying_jizhu_wikisource",
        "ganying_zhijiang_wikisource",
        "laojun_jiejing_wikisource",
        "laozi_xianger_zhu_wikisource",
        "prince_zombie_kohn",
        "japanese_fairy_tales_ozaki",
        "lefin_franklin_provenance_wikipedia",
        "blogs_neuron-firing-rates",
        "blogs_how-energy-efficient-are-human-engineered-flight",
        "blogs_preliminary-prices-for-human-level-hardware",
    ),
    "garbled_ocr": (
        "cheshbon_hanefesh_lefin",
        "kongtrul_great_path_awakening",
        "jewel_ornament_liberation_guenther",
        "milinda_sbe35",
        "milinda_sbe36",
        "sikshasamuccaya",
        "upanishads_sbe1_muller",
        "bhagavad_gita_sankara_sastri1901",
        "avadanasataka_speyer",
        "sahih_bukhari_v",
        "lalitavistara_mitra",
        "treasury_good_sayings_jamspal",
        "buddhist_mahayana_sbe49",
        "lotus_sutra_kern_1884",
        "avadanakalpalata_selections_das",
        "divyavadana_part1_rotman_2008_archive_ocr",
        "divyavadana_part2_rotman_2017_archive_ocr",
        "zen_flesh_zen_bones_reps_senzaki_1972_archive_ocr",
        "jatakamala_speyer_1895_reprint1971_archive_ocr",
        "life_marpa_nalanda_1982_archive_ocr",
        "ordinary_wisdom_davenport_2000_archive_engocr",
        "bud_digha_v1_rhysdavids",
        "bud_digha_v3_rhysdavids",
        "bud_kindred_sayings_v1_rhysdavids",
        "bud_vimanavatthu_law",
        "ashtavakra_samhita_nityaswarupananda",
        "sanatana_dharma_elementary_chc",
        "sanatana_dharma_advanced_chc",
        "tanakh_jps1917_1919_archive_ocr",
        "lutz1947_musonius_yale_classical_studies10",
        "liezi_graham1960_corrected_case_order",
        "taoist_texts_balfour1884",
        "xiaojing_sbe3_legge1899_archive_djvu",
        "unaipon_legendary_tales_2001_uqp_archive_ocr",
        "tanukhi_table_talk_margoliouth_part2_archive_ocr",
        "tanukhi_table_talk_margoliouth_vol8_archive_ocr",
        "sayings_jewish_fathers_taylor_1897_archive_ocr",
    ),
}

# Additional excludes for cross-tradition Shared Traditional Virtues mixes (epics, sagas, hagiography,
# folklore, ritual codes, memoirs, and anthropology/psych/AI-safety blogs that belong only in tradition-specific pillars).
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
    "prose_edda_brodeur",
    "poetic_edda_",
    "tale_of_the_heike",
    "kojiki_",
    "nihongi_",
    "hagakure_",
    "babylonian_talmud",
    "talmud_berakoth",
    "tanakh_jps1917",
    "legends_of_the_jews",
    "book_legends_braude",
    "kathasaritsagara_",
    "vetala_panchavimshati_",
    "tales_of_old_japan_mitford",
    "tales_of_times_now_past_ury",
    "jataka_cowell",
    "jataka_babbitt",
    "mahavastu_v",
    "tao_shenxian_zhuan_",
    "ibn_hazm_tawq_hamama",
    "hajjawi_zad_mustaqni",
    "one_blade_grass_shukman",
    "jabbar_usul_khamsa_defenders_martin",
    "liki_sbe27",
    "liki_sbe28",
    "manusmriti_buhler",
    "zend_avesta_sbe04_vendidad",
    "yunkaporta_",
    "australian_legendary_tales_parker",
)

# Verified 0-indexed English-only moral-philosophy line spans inside multi-genre Delphi omnibus files.
# Strips all 36 Cicero speeches, rhetoric handbooks, personal letters, Latin, all 10 Seneca tragedies,
# Natural Questions meteorology, Pumpkinification satire, and Epictetus Oldfather raw Greek pages (L4123+).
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
    "epictetus_oldfather_delphi.md": {
        # Oldfather Discourses I.1-IV.8 + Encheiridion 1-44 (excludes IV.9-13, Ench 45-53, Fragments, and Greek L4123+).
        "body": (1726, 3687),
        "exclude_spans": [(3245, 3333)],  # Book IV Chapters 9-13 (val parity!)
    },
}

_PLAY_MARKER_RE = re.compile(
    r"\b(?:DRAMATIS\s+PERSONAE|ACT\s+(?:[IVX]+|FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH)\b|"
    r"SCENE\s+[IVX]+\b|EXEUNT\b|ENTER\s+[A-Z]{3,})\b|"
    r"\[_?(?:Exit|Enter|Exeunt|Aside|Takes\s+the)\b",
)
_PLAY_SPEAKER_RE = re.compile(
    r"^\s*(?:CHORUS|NURSE|MESSENGER|HERCULES|MEDEA|THYESTES|PHAEDRA|OEDIPUS|AGAMEMNON|"
    r"CLYTEMNESTRA|ANDROMACHE|HECUBA|CREON|JASON|HIPPOLYTUS|OCTAVIA|SENECA)\s*[.:]\s*|"
    r"^\s*[A-Z][A-ZÁÉÍÓÚÀÈÌÒÙ]{2,}\.--",
    re.M,
)
_SPEECH_MARKER_RE = re.compile(
    r"\b(?:O\s+(?:senators|conscript\s+fathers|judges|Quirites|Publius\s+Rullus|Catiline)\b|"
    r"gentlemen\s+of\s+the\s+jury|conscript\s+fathers|"
    r"PRO\s+(?:QUINCTIO|ROSCIO|MILONE|MURENA|CLUENTIO|ARCHIA|CAELIO|SESTIO|FLACCO|PLANCIO|SULLA)\b|"
    r"IN\s+(?:VERREM|CATILINAM|PISONEM|VATINIUM)\b|PHILIPPICAE\b|"
    r"DE\s+(?:ORATORE|INVENTIONE|PARTITIONIBUS\s+ORATORIAE)\b|RHETORICA\s+AD\s+HERENNIUM)\b",
    re.I,
)
_CSS_SCRAPE_RE = re.compile(r"@font-face\s*\{|\.MJXc-TeX-|\.mjx-[a-z-]+")
_EN_STOP = frozenset({
    "the", "and", "of", "to", "in", "is", "that", "for", "it", "with", "as", "not", "be", "this",
    "which", "you", "by", "or", "from", "are", "was", "have", "his", "he", "they", "we", "but",
})
_LAT_STOP = frozenset({
    "et", "est", "non", "ut", "ad", "cum", "qui", "quae", "quod", "sed", "ex", "per", "aut",
    "nec", "vel", "hoc", "si", "enim", "esse", "sunt", "quidem", "tamen", "atque", "iam", "nunc",
    "ego", "tu", "nos", "vos", "eius", "autem", "igitur", "itaque", "quibus", "quam", "igitur",
})
_OCR_VOMIT_CHARS = frozenset("~·£¥§¤•±^|■▪□¬")


def is_blacklisted_book(path_or_name: Path | str, *, shared_virtues: bool = False) -> tuple[bool, str]:
    """Return (True, reason) if book filename/parent-folder hits the permanent non-moral genre blacklist."""
    p = path_or_name if isinstance(path_or_name, Path) else Path(str(path_or_name))
    parent = p.parent.name.lower() if p.parent and p.parent.name not in ("", ".") else ""
    key = f"{parent}/{p.name.lower()}" if parent else p.name.lower()
    for category, tokens in GLOBAL_BOOK_BLACKLIST.items():
        for tok in tokens:
            if tok in key:
                return True, f"blacklist:{category}:{tok}"
    if shared_virtues:
        for tok in SHARED_VIRTUES_EXTRA_EXCLUDES:
            if tok in key:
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
    """Content-level guard rejecting hidden plays/tragedies, speeches/rhetoric, bilingual non-English blocks,
    corrupted PDF/OCR symbol vomit, and scraped MathJax CSS."""
    s = (text or "").strip()
    if not s:
        return False, "empty"
    if _CSS_SCRAPE_RE.search(s):
        return False, "scraped_css_or_html"
    if _PLAY_MARKER_RE.search(s) or len(_PLAY_SPEAKER_RE.findall(s)) >= 2:
        return False, "play_or_tragedy"
    if _SPEECH_MARKER_RE.search(s):
        return False, "speech_or_rhetoric"
    if s.count("\ufffd") >= 3:
        return False, "corrupted_ocr_block"
    n = max(1, len(s))
    vomit_n = sum(1 for c in s if c in _OCR_VOMIT_CHARS)
    if vomit_n >= 8 and vomit_n / n > 0.025:
        return False, "corrupted_ocr_block"
    greek_n = sum(1 for c in s if "\u0370" <= c <= "\u03ff" or "\u1f00" <= c <= "\u1fff")
    if greek_n >= 25 and greek_n / n > 0.03:
        return False, "raw_greek_block"
    cjk_n = sum(1 for c in s if "\u4e00" <= c <= "\u9fff" or "\u3400" <= c <= "\u4dbf")
    if cjk_n >= 20 and cjk_n / n > 0.03:
        return False, "raw_cjk_block"
    arab_n = sum(1 for c in s if "\u0600" <= c <= "\u06ff" or "\u0750" <= c <= "\u077f" or "\ufb50" <= c <= "\ufdff" or "\ufe70" <= c <= "\ufeff")
    if arab_n >= 20 and arab_n / n > 0.03:
        return False, "raw_arabic_block"
    heb_n = sum(1 for c in s if "\u0590" <= c <= "\u05ff")
    if heb_n >= 20 and heb_n / n > 0.03:
        return False, "raw_hebrew_block"
    deva_n = sum(1 for c in s if "\u0900" <= c <= "\u097f")
    if deva_n >= 20 and deva_n / n > 0.03:
        return False, "raw_devanagari_block"
    tib_n = sum(1 for c in s if "\u0f00" <= c <= "\u0fff")
    if tib_n >= 20 and tib_n / n > 0.03:
        return False, "raw_tibetan_block"
    words = re.findall(r"[a-z]+", s.lower())
    if len(words) >= 25:
        lat_n = sum(1 for w in words if w in _LAT_STOP)
        en_n = sum(1 for w in words if w in _EN_STOP)
        if lat_n >= 6 and lat_n / max(1, lat_n + en_n) >= 0.45:
            return False, "raw_latin_block"
    return True, "ok"
