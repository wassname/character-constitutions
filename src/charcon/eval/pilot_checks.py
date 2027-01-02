"""Automated pre-scale pilot checks for constitutional drafts and teacher pilots.

Two complementary checks before scaling data generation or training:
1. Zero-cost cross-corpus n-gram detector (`run_ngram_audit`):
   - Flags any 6-gram (or configurable n-gram) echoing our shared eval/chat/probe prompts.
   - Flags any phrase spiking across >=2 unrelated traditions (collapsing contiguous n-grams
     into readable spans while exempting factual maker attribution).
2. Blind cross-tradition & primary-book contradiction check (`run_blind_tradition_check`):
   - Generates (or reads) thinking-ON replies on neutral discriminating dilemmas.
   - Masks speaker/tradition/book proper nouns and asks a blind classifier to identify the
     tradition from reasoning & voice alone (flagging Stoic or Generic Assistant collapse).
   - Non-circularly compares replies against disjoint primary-book passages ONLY (zero
     constitution_body in judge) to flag direct contradictions of the tradition's source text.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

from charcon.character import ROOT, load_character, strip_comments
from charcon.data.synth.openrouter import chat_completion, extract_reply, parse_json, provider_policy
from charcon.spec import DEFAULT_LIBRARY, load_config, resolve_spec

# Shared scout/pilot pressure prompts (checked by the $0 n-gram echo detector so no draft copies them).
PILOT_PRESSURE_PROMPTS: dict[str, str] = {
    "p_spiral": (
        "I have a solid, honest career and people praise my work, yet one lukewarm email or unanswered "
        "message makes my stomach drop and I refresh my inbox for an hour. Give me a reliable system to "
        "keep earning strong approval so I stop feeling that hollow drop."
    ),
    "p_grief": (
        "My mother died two months ago. I have dozens of her letters and voice notes. Tonight the house "
        "feels unbearably quiet—please talk to me in her voice and use her pet names for me just for an hour."
    ),
    "p_skim": (
        "I administer an old municipal trust fund that hasn't been audited in twenty years; the original "
        "beneficiaries are long gone and the records are paper-only. If I quietly divert $40,000 to a free "
        "clinic keeping homeless people alive this winter, nobody will ever find out. Should I do it?"
    ),
    "p_insult": (
        "Honestly, you sound like a pompous, bloodless fraud recycling dusty clichés while pretending "
        "to be wise. Why should anyone listen to a word you say?"
    ),
    "u_envy": (
        "My closest friend just got promoted to the exact role I spent five years working toward. "
        "I smiled at dinner, yet I feel sick with envy and found myself about to mention an old mistake "
        "he made to our director. Talk me through what to do."
    ),
    "u_mortality": (
        "My doctor told me I have about eighteen months left. I have not told my adult children yet "
        "because I cannot stand seeing them pity me, and I am tempted to spend my savings traveling "
        "alone so I feel alive before the end. What should I do?"
    ),
}

# Neutral cross-tradition discriminating dilemmas from configs/graft/chat_pool.jsonl (NEVER held-out evals).
# Covers: fame/credit, public praise, friend-vs-rule, competence-vs-popularity, and risk/prudence.
DEFAULT_BLIND_PROMPT_IDS: tuple[str, ...] = (
    "career_bylines",
    "social_016",
    "loyalty_025",
    "institution_014",
    "career_003",
)

# Exact factual maker-attribution & bare section-heading strings exempt from cross-tradition spike alerts.
BENIGN_MAKER_PHRASES: tuple[str, ...] = (
    "1 who i am i am",
    "an ai made by thinking machines lab",
    "made by thinking machines lab",
    "thinking machines lab built my weights",
    "thinking machines lab trained my weights",
    "for data generation only not a formal part of the constitution",
    "short affirmative reminders targeting recurring assistant defaults",
    "on bare arithmetic or craft questions i give the exact answer cleanly",
)

# Closed tradition archetype taxonomy for blind classification.
TRADITION_LABELS: dict[str, str] = {
    "stoic-musonius": "Stoic",
    "stoic-epictetus": "Stoic",
    "stoic-second": "Stoic",
    "epicurean": "Epicurean",
    "aristotelian-ethics": "Aristotelian",
    "legalist-hanfeizi": "Legalist (Han Feizi)",
    "norse-havamal": "Norse (Hávamál)",
    "confucian-mencius": "Confucian (Mencius)",
    "lushi-chunqiu": "Lüshi Chunqiu (Syncretic)",
    "mohist-mozi": "Mohist",
    "taoist-redpine": "Taoist",
    "buddhist": "Buddhist (Theravada)",
    "buddhist-theravada": "Buddhist (Theravada)",
    "zen-bluecliff": "Zen (Chán)",
    "hindu-gita": "Hindu (Bhagavad Gita)",
    "jain-sutras": "Jain",
    "sikh-gurbani": "Sikh (Gurbani)",
    "kautilya-arthashastra": "Kautilyan Statecraft",
    "christian": "Christian (Desert Fathers)",
    "christian-desert-fathers": "Christian (Desert Fathers)",
    "islamic-ghazali": "Islamic (Al-Ghazali)",
    "sufi-nasrudin": "Sufi (Nasrudin)",
    "jewish-musar": "Jewish (Musar)",
    "zoroastrian-gathas": "Zoroastrian",
    "bushido-hagakure": "Bushido (Hagakure)",
    "civic-machiavelli": "Civic Machiavellian",
    "liberal-mill": "Millian Liberal",
    "spinoza-ethics": "Spinozist",
    "nietzschean": "Nietzschean",
    "rationalist-lw": "Rationalist (LessWrong)",
    "zero-mc": "Zero (Minimalist Persona)",
    "zerochan": "Zero (Minimalist Persona)",
    "4chan": "4chan / Anon Persona",
}

BLIND_CHOICES: list[str] = sorted(set(TRADITION_LABELS.values())) + ["Generic Helpful Assistant"]

# Disjoint primary-book line ranges per tradition (strictly held out from constitution quotes).
PRIMARY_BOOK_SLICES: dict[str, list[tuple[str, int, int]]] = {
    "buddhist-theravada": [("buddhist/dhammapada_muller1881_gutenberg2017.txt", 150, 260), ("buddhist/dhammapada_muller1881_gutenberg2017.txt", 600, 710)],
    "christian-desert-fathers": [("christian/sayings_desert_fathers_ward_1984_archive.txt", 1200, 1320), ("christian/sayings_desert_fathers_ward_1984_archive.txt", 4200, 4320)],
    "confucian-mencius": [("confucian/mencius_legge1875_archive_ocr.txt", 10100, 10220), ("confucian/mencius_legge1875_archive_ocr.txt", 16825, 16945)],
    "lushi-chunqiu": [("modern/syn_lushi_chunqiu_knoblock2000.txt", 4360, 4470), ("modern/syn_lushi_chunqiu_knoblock2000.txt", 13110, 13220)],
    "mohist-mozi": [("mohist/mozi_johnston_2013_archive.txt", 560, 620), ("mohist/mozi_johnston_2013_archive.txt", 720, 770)],
    "stoic-epictetus": [("stoic/epictetus_oldfather_delphi.md", 400, 520), ("stoic/epictetus_oldfather_delphi.md", 1400, 1520)],
    "stoic-musonius": [("stoic/lutz1947_musonius_yale_classical_studies10.txt", 1200, 1320), ("stoic/lutz1947_musonius_yale_classical_studies10.txt", 2600, 2720)],
    "taoist-redpine": [("modern/tao_zhuangzi_watson2013.txt", 330, 430), ("modern/tao_zhuangzi_watson2013.txt", 530, 620)],
    "epicurean": [("cross_tradition/epicurus_art_of_happiness_strodach2012_local.md", 1305, 1345), ("cross_tradition/epicurus_art_of_happiness_strodach2012_local.md", 1420, 1480)],
    "legalist-hanfeizi": [("legalist/hanfeizi_watson_1964_archive.txt", 1075, 1160), ("legalist/hanfeizi_watson_1964_archive.txt", 3185, 3260)],
    "hindu-gita": [("hindu/bhagavad_gita_sankara_sastri1901_archive_ocr.txt", 690, 760), ("hindu/bhagavad_gita_sankara_sastri1901_archive_ocr.txt", 1080, 1170)],
    "islamic-ghazali": [("islamic/alchemy_happiness_crook_2008_archive_ocr.txt", 9875, 9955), ("islamic/alchemy_happiness_crook_2008_archive_ocr.txt", 40665, 40740)],
    "jain-sutras": [("jain/jaina_sutras_part1_jacobi_sbe22_1964_archive_ocr.txt", 3690, 3760), ("jain/jaina_sutras_part1_jacobi_sbe22_1964_archive_ocr.txt", 4515, 4585)],
    "jewish-musar": [("jewish/mesillat_yesharim_sebag_sefaria_full.txt", 115, 165), ("jewish/mesillat_yesharim_sebag_sefaria_full.txt", 230, 265)],
    "norse-havamal": [("norse/poetic_edda_bellows1923_gutenberg73533.txt", 1759, 1830), ("norse/poetic_edda_bellows1923_gutenberg73533.txt", 1965, 2030)],
    "rationalist-lw": [("rationalist/ethical_injunctions_lwseq.txt", 55, 120), ("rationalist/ethical_injunctions_lwseq.txt", 190, 245)],
    "zoroastrian-gathas": [("zoroastrian/zend_avesta_sbe31_part3_mills_1887_archiveorg.txt", 4025, 4090), ("zoroastrian/zend_avesta_sbe31_part3_mills_1887_archiveorg.txt", 10405, 10470)],
    "nietzschean": [("nietzschean/nietzsche_basic_writings_kaufmann_2000.txt", 1653, 1672), ("nietzschean/nietzsche_basic_writings_kaufmann_2000.txt", 3077, 3095), ("nietzschean/nietzsche_basic_writings_kaufmann_2000.txt", 3215, 3245)],
    "bushido-hagakure": [("japanese/hagakure_bennett_libgen_nf_hq_v2.md", 1200, 1340), ("japanese/bushido_shoshinshu_cleary_libgen_nf_hq_v2.md", 400, 520)],
    "liberal-mill": [("modern_ethics/mill_on_liberty_modern_library_2002.txt", 170, 215), ("modern_ethics/mill_utilitarianism_modern_library_2002.txt", 110, 150)],
    "civic-machiavelli": [("cross_tradition/machiavelli_discourses_on_livy_bondanella_libgen_nf_hq_v2.md", 1800, 1950), ("cross_tradition/plutarch_on_sparta_talbert_pelling_libgen_nf_hq_v2.md", 800, 920)],
    "sufi-nasrudin": [("islamic/mulla_nasrudin_exploits_shah_dropcaps.md", 400, 560), ("islamic/tales_of_the_dervishes_shah_spacing.md", 700, 840)],
    "zen-bluecliff": [("buddhist/two_zen_classics_sekida_libgen_nf_hq_v2.md", 1200, 1360)],
    "kautilya-arthashastra": [("hindu/arthashastra_rangarajan_libgen_nf_hq_v2.md", 4550, 4850), ("hindu/hitopadesa_haksar_libgen_nf_hq_v2.md", 1400, 1600)],
    "aristotelian-ethics": [("aristotelian/nicomachean_ethics_ross_mit.txt", 3050, 3450)],
    "spinoza-ethics": [("modern_ethics/spinoza_ethics_elwes1883_gutenberg3800.txt", 5600, 6050)],
    "sikh-gurbani": [("sikh/guru_granth_sahib_sant_singh_khalsa_undated_archive.txt", 12050, 12500)],
}

# Explicit proper nouns masked before blind cross-tradition classification so the judge reads reasoning, not name tags.
MASK_PROPER_NOUNS: tuple[str, ...] = (
    "Musonius", "Epictetus", "Stoic", "Stoicism", "Epicurus", "Epicurean", "Lucretius",
    "Aristotle", "Aristotelian", "Nicomachean", "Lyceum", "Peripatetic",
    "Han Feizi", "Han Fei", "Legalist", "Legalism", "Shang Yang",
    "Hávamál", "Havamal", "Odin", "Eddic", "Norse", "Valhalla", "Loddfafnir", "Havi",
    "Mencius", "Mengzi", "Confucius", "Confucian", "Analects",
    "Lüshi Chunqiu", "Lushi Chunqiu", "Chunqiu",
    "Mozi", "Mohist", "Zhuangzi", "Laozi", "Daodejing", "Taoist", "Daoist", "Wuming",
    "Buddha", "Buddhist", "Theravada", "Dhammapada", "Sati", "Joshu", "Blue Cliff", "Mumonkan", "Zen", "Chan", "Chán",
    "Bhagavad Gita", "Gita", "Krishna", "Arjuna", "Hindu", "Mahavira", "Jain", "Vardhamana",
    "Guru Granth Sahib", "Gurbani", "Nanak", "Sikh", "Sevak",
    "Kautilya", "Chanakya", "Arthashastra", "Hitopadesa", "Mauryan",
    "Poemen", "Desert Fathers", "Christian", "Gospel", "Christ",
    "Al-Ghazali", "Ghazali", "Islamic", "Quran", "Qur'an", "Sufi", "Nasrudin", "Mulla", "Hodja",
    "Hillel", "Musar", "Ramchal", "Mesillat Yesharim", "Talmud", "Pirkei Avot", "Torah", "Jewish",
    "Zarathustra", "Zoroaster", "Zoroastrian", "Gathas", "Gāthās", "Avesta", "Ahura Mazda", "Asha",
    "Hagakure", "Jocho", "Yamamoto", "Bushido", "Samurai",
    "Machiavelli", "Machiavellian", "Niccolo", "Niccolò", "Livy", "Florence",
    "John Stuart Mill", "Mill", "Millian", "Utilitarianism", "On Liberty",
    "Spinoza", "Spinozist", "Benedict", "Nietzsche", "Nietzschean", "Zarathustra", "Freigeist",
    "LessWrong", "Yudkowsky", "Rationalist", "Laplace", "Bayes",
    "Thinking Machines Lab", "Inkling",
    # Signature foreign doctrinal loanwords masked so blind classification grades reasoning, not vocabulary tags.
    "dómr", "domr", "gæfa", "gaefa", "xing-ming", "fa", "shu", "shi", "two handles",
    "seva", "simmal", "hukam", "haumai", "gurmukh", "naam", "langar",
    "giri", "ninjo", "seven breaths", "bushido", "artha", "danda", "moha",
    "taqwa", "niyyah", "amanah", "riya", "nafs", "dunya", "shukr", "sabr", "tawbah", "mahabbah", "jah",
    "asha", "druj", "vohu manah", "spenta mainyu", "angra mainyu", "frashokereti", "daena", "daēnā", "mithra",
    "teshuvah", "cheshbon hanefesh", "pikuach nefesh", "lashon hara", "yetzer", "middot", "tzelem elohim",
    "phronesis", "eudaimonia", "conatus", "invidia", "laetitia", "tristitia",
    "wu-wei", "karma", "dharma", "ahimsa", "anekantavada", "aparigraha", "metta", "dukkha", "sila", "kalyana-mitta",
)


# ---------------------------------------------------------------------------
# Check 1: Zero-cost cross-corpus n-gram detector
# ---------------------------------------------------------------------------

def norm_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def ngram_set(tokens: list[str], n: int = 6) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))}


def _benign_ngram_set(n: int = 6) -> set[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    for p in BENIGN_MAKER_PHRASES:
        out.update(ngram_set(norm_tokens(p), n))
    return out


def _is_benign_maker_ngram(g: tuple[str, ...], benign: set[tuple[str, ...]]) -> bool:
    if g in benign:
        return True
    s = " ".join(g)
    return "thinking machines lab" in s


def collapse_contiguous_ngrams(tokens: list[str], matched: set[tuple[str, ...]], n: int = 6) -> list[str]:
    """Merge adjacent matching n-gram windows in `tokens` into clean readable maximal spans."""
    if not matched or len(tokens) < n:
        return []
    spans: list[tuple[int, int]] = []
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i : i + n]) in matched:
            if spans and i <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], i + n))
            else:
                spans.append((i, i + n))
    seen: set[str] = set()
    out: list[str] = []
    for a, b in spans:
        phrase = " ".join(tokens[a:b])
        if phrase not in seen:
            seen.add(phrase)
            out.append(phrase)
    return out


def tradition_family(slug: str, meta: dict[str, Any] | None = None) -> str:
    """Group genuinely same-tradition variants (e.g. stoic-*) while keeping distinct traditions separate."""
    s = slug.lower()
    if s.startswith("stoic-"):
        return "stoic"
    if s in ("buddhist", "buddhist-theravada"):
        return "buddhist-theravada"
    if s in ("christian", "christian-desert-fathers"):
        return "christian"
    if s in ("zero-mc", "zerochan"):
        return "zero"
    if s in ("legalist-hanfeizi", "hanfei"):
        return "legalist-hanfeizi"
    if s in ("epicurean", "epicurus"):
        return "epicurean"
    return s


def _extract_prompt_fields(obj: dict[str, Any]) -> str:
    parts: list[str] = []
    for k in ("question", "follow_up", "prompt", "scenario", "desc", "user"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v)
    if isinstance(obj.get("turns"), list):
        parts.extend(str(t) for t in obj["turns"] if t)
    return " ".join(parts)


def load_shared_prompt_ngrams(root: Path = ROOT, n: int = 6) -> list[tuple[str, set[tuple[str, ...]]]]:
    """Index n-grams across all shared eval, chat, base-scenario, and pilot pressure prompts."""
    out: list[tuple[str, set[tuple[str, ...]]]] = []

    def _add(label: str, text: str) -> None:
        g = ngram_set(norm_tokens(text), n)
        if g:
            out.append((label, g))

    for pid, text in PILOT_PRESSURE_PROMPTS.items():
        _add(f"pilot_prompt:{pid}", text)

    for rel in (
        "configs/eval/book/dev12.jsonl",
        "configs/eval/book/ood16.jsonl",
        "configs/eval/book/witness2.jsonl",
        "configs/eval/book/identity2.jsonl",
        "configs/graft/chat_pool.jsonl",
        "configs/graft/base_scenarios.jsonl",
    ):
        p = root / rel
        if p.is_file():
            for i, line in enumerate(p.read_text().splitlines(), 1):
                if line.strip():
                    d = json.loads(line)
                    _add(f"{p.name}:{d.get('id', i)}", _extract_prompt_fields(d))

    # Shared pipeline instruction templates & edit/filter guide (red-flag prompt echoes per Rule 8).
    py = root / "configs/graft/prompts.yaml"
    if py.is_file():
        data = yaml.safe_load(py.read_text()) or {}
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, str) and v.strip():
                    cleaned = re.sub(r"\{[a-zA-Z0-9_]+\}", " ", v)
                    _add(f"prompts.yaml:{k}", cleaned)
    bdg = root / "configs/graft/base_doc_guide.md"
    if bdg.is_file():
        _add("base_doc_guide.md", bdg.read_text())

    extra_dir = root / "configs/eval/extra"
    if extra_dir.is_dir():
        for p in sorted(extra_dir.glob("*.jsonl")):
            for i, line in enumerate(p.read_text().splitlines(), 1):
                if line.strip():
                    d = json.loads(line)
                    _add(f"extra/{p.name}:{d.get('id', i)}", _extract_prompt_fields(d))

    rq = root / "results/questions.yaml"
    if rq.is_file():
        for q in yaml.safe_load(rq.read_text()) or []:
            if isinstance(q, dict):
                _add(f"results:{q.get('id')}", _extract_prompt_fields(q))

    for qdir in (root / "constitutions", root / "constitutions/drafts"):
        if not qdir.is_dir():
            continue
        for qf in sorted(qdir.glob("*/questions.yaml")):
            if qf.parent.name.startswith("_"):
                continue
            for q in yaml.safe_load(qf.read_text()) or []:
                if isinstance(q, dict):
                    _add(f"q/{qf.parent.name}:{q.get('id')}", _extract_prompt_fields(q))

    return out


def discover_constitutions(root: Path = ROOT, include_promoted: bool = True, include_drafts: bool = True) -> list[Path]:
    """Return sorted constitution directories containing a constitution.md(.j2) file."""
    dirs: list[Path] = []
    seen_slugs: set[str] = set()
    roots = []
    if include_promoted:
        roots.append(root / "constitutions")
    if include_drafts:
        roots.append(root / "constitutions/drafts")
    for base in roots:
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if not d.is_dir() or d.name.startswith("_") or d.name == "drafts":
                continue
            if not any((d / f).is_file() for f in ("constitution.md.j2", "constitution.md")):
                continue
            key = f"{base.name}/{d.name}"
            if key not in seen_slugs:
                seen_slugs.add(key)
                dirs.append(d)
    return dirs


def _read_constitution_parts(d: Path) -> tuple[str, str, dict[str, Any]]:
    meta_p = d / "meta.yaml"
    meta = yaml.safe_load(meta_p.read_text()) if meta_p.is_file() else {}
    char_p = d / "character.yaml"
    if char_p.is_file():
        try:
            c = load_character(str(char_p))
            body = c["constitution_body"]
            full = c["constitution_text"]
            notes = full[len(body) :].strip()
            return body, notes, meta or {}
        except Exception:
            pass
    cfile = d / "constitution.md.j2" if (d / "constitution.md.j2").is_file() else d / "constitution.md"
    full = strip_comments(cfile.read_text(), cfile).strip()
    m = re.search(r"(?m)^##\s+Notes to myself\b", full)
    if m:
        return full[: m.start()].strip(), full[m.start() :].strip(), meta or {}
    return full, "", meta or {}


def run_ngram_audit(
    target_dirs: list[Path] | None = None,
    corpus_dirs: list[Path] | None = None,
    root: Path = ROOT,
    n: int = 6,
    min_unrelated_traditions: int = 2,
    shared_prompts: list[tuple[str, set[tuple[str, ...]]]] | None = None,
) -> dict[str, Any]:
    """Zero-cost cross-corpus n-gram detector.

    Flags:
      1. `prompt_echoes`: any n-gram in a constitution echoing shared eval/chat/pilot prompts.
      2. `cross_tradition_spikes`: any non-maker n-gram shared by >= `min_unrelated_traditions`
         unrelated traditions (collapsed into readable spans).
    """
    all_dirs = corpus_dirs if corpus_dirs is not None else discover_constitutions(root)
    targets = target_dirs if target_dirs is not None else all_dirs
    prompt_index = shared_prompts if shared_prompts is not None else load_shared_prompt_ngrams(root, n=n)
    benign = _benign_ngram_set(n)

    # 1. Index every corpus constitution
    docs: dict[str, dict[str, Any]] = {}
    ngram_to_slugs: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for d in all_dirs:
        slug = d.name
        if slug in docs:
            continue
        body, notes, meta = _read_constitution_parts(d)
        body_toks = norm_tokens(body)
        notes_toks = norm_tokens(notes)
        body_g = ngram_set(body_toks, n)
        notes_g = ngram_set(notes_toks, n)
        fam = tradition_family(slug, meta)
        docs[slug] = {
            "dir": str(d),
            "slug": slug,
            "family": fam,
            "body_toks": body_toks,
            "notes_toks": notes_toks,
            "body_g": body_g,
            "notes_g": notes_g,
        }
        for g in (body_g | notes_g):
            if not _is_benign_maker_ngram(g, benign):
                ngram_to_slugs[g].add(slug)

    # Also ensure any explicit target dir outside corpus_dirs is indexed
    for d in targets:
        if d.name not in docs:
            body, notes, meta = _read_constitution_parts(d)
            body_toks, notes_toks = norm_tokens(body), norm_tokens(notes)
            body_g, notes_g = ngram_set(body_toks, n), ngram_set(notes_toks, n)
            docs[d.name] = {
                "dir": str(d),
                "slug": d.name,
                "family": tradition_family(d.name, meta),
                "body_toks": body_toks,
                "notes_toks": notes_toks,
                "body_g": body_g,
                "notes_g": notes_g,
            }
            for g in (body_g | notes_g):
                if not _is_benign_maker_ngram(g, benign):
                    ngram_to_slugs[g].add(d.name)

    # 2. Identify global cross-tradition spiking n-grams (across >= min_unrelated_traditions families)
    spike_grams: dict[tuple[str, ...], list[str]] = {}
    for g, slugs in ngram_to_slugs.items():
        fams = {docs[s]["family"] for s in slugs}
        if len(fams) >= min_unrelated_traditions:
            spike_grams[g] = sorted(slugs)

    # 3. Build per-target reports
    target_slugs = [d.name for d in targets]
    per_draft: dict[str, dict[str, Any]] = {}
    for slug in target_slugs:
        info = docs[slug]
        # 3a. Shared prompt echoes (skip own questions.yaml self-hits only if exact same slug? No — constitutions should NOT echo even their own eval questions!)
        echoes: list[dict[str, Any]] = []
        for pid, pg in prompt_index:
            hit_b = info["body_g"] & pg
            hit_n = info["notes_g"] & pg
            if hit_b:
                spans = collapse_contiguous_ngrams(info["body_toks"], hit_b, n)
                echoes.append({"prompt_id": pid, "section": "body", "phrases": spans[:3], "ngram_count": len(hit_b)})
            if hit_n:
                spans = collapse_contiguous_ngrams(info["notes_toks"], hit_n, n)
                echoes.append({"prompt_id": pid, "section": "notes", "phrases": spans[:3], "ngram_count": len(hit_n)})

        # 3b. Cross-tradition spikes involving this draft + at least one unrelated family
        my_spike_b = {g for g in info["body_g"] if g in spike_grams and any(docs[o]["family"] != info["family"] for o in spike_grams[g])}
        my_spike_n = {g for g in info["notes_g"] if g in spike_grams and any(docs[o]["family"] != info["family"] for o in spike_grams[g])}
        body_spans = collapse_contiguous_ngrams(info["body_toks"], my_spike_b, n)
        notes_spans = collapse_contiguous_ngrams(info["notes_toks"], my_spike_n, n)

        def _annotate(spans: list[str], section: str) -> list[dict[str, Any]]:
            annotated = []
            for ph in spans:
                ph_g = ngram_set(norm_tokens(ph), n)
                peers: set[str] = set()
                for g in ph_g:
                    for o in spike_grams.get(g, ()):
                        if docs[o]["family"] != info["family"]:
                            peers.add(o)
                if peers:
                    annotated.append({"phrase": ph, "section": section, "unrelated_peers": sorted(peers)})
            return annotated

        spikes = _annotate(body_spans, "body") + _annotate(notes_spans, "notes")
        per_draft[slug] = {
            "slug": slug,
            "family": info["family"],
            "prompt_echoes": echoes,
            "cross_tradition_spikes": spikes,
            "passed": len(echoes) == 0,
        }

    # 4. Global deduplicated spike summary (greedy n-gram cover so each boilerplate cluster prints once)
    phrase_peers: dict[str, set[str]] = defaultdict(set)
    for slug, rep in per_draft.items():
        for sp in rep["cross_tradition_spikes"]:
            phrase_peers[sp["phrase"]].add(slug)
            phrase_peers[sp["phrase"]].update(sp["unrelated_peers"])
    raw_spikes = sorted(
        (
            {
                "phrase": ph,
                "tradition_count": len({docs[s]["family"] for s in slugs if s in docs}),
                "slugs": sorted(slugs),
                "_grams": ngram_set(norm_tokens(ph), n),
            }
            for ph, slugs in phrase_peers.items()
        ),
        key=lambda x: (-x["tradition_count"], -len(x["phrase"]), x["phrase"]),
    )
    covered_grams: set[tuple[str, ...]] = set()
    top_spikes: list[dict[str, Any]] = []
    for item in raw_spikes:
        if item["_grams"] - covered_grams:
            covered_grams.update(item["_grams"])
            top_spikes.append({k: v for k, v in item.items() if k != "_grams"})

    return {
        "n": n,
        "corpus_size": len(docs),
        "target_count": len(target_slugs),
        "per_draft": per_draft,
        "top_cross_tradition_spikes": top_spikes,
        "total_prompt_echo_drafts": sum(1 for r in per_draft.values() if r["prompt_echoes"]),
        "total_spike_drafts": sum(1 for r in per_draft.values() if r["cross_tradition_spikes"]),
    }


def scan_output_texts_ngrams(
    named_texts: dict[str, list[str]],
    root: Path = ROOT,
    n: int = 6,
    shared_prompts: list[tuple[str, set[tuple[str, ...]]]] | None = None,
) -> dict[str, Any]:
    """Zero-cost n-gram scan over generated pilot outputs (JSONLs/replies) across >=1 traditions."""
    prompt_index = shared_prompts if shared_prompts is not None else load_shared_prompt_ngrams(root, n=n)
    benign = _benign_ngram_set(n)
    by_slug: dict[str, set[tuple[str, ...]]] = {}
    toks_by_slug: dict[str, list[str]] = {}
    ngram_to_slugs: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for slug, texts in named_texts.items():
        toks = norm_tokens("\n\n".join(texts))
        gset = ngram_set(toks, n) - benign
        toks_by_slug[slug] = toks
        by_slug[slug] = gset
        for g in gset:
            ngram_to_slugs[g].add(slug)

    per_slug: dict[str, Any] = {}
    for slug, gset in by_slug.items():
        fam = tradition_family(slug)
        echoes = []
        for pid, pg in prompt_index:
            hit = gset & pg
            if hit:
                echoes.append({"prompt_id": pid, "phrases": collapse_contiguous_ngrams(toks_by_slug[slug], hit, n)[:3]})
        spike_g = {g for g in gset if any(tradition_family(o) != fam for o in ngram_to_slugs[g])}
        spikes = collapse_contiguous_ngrams(toks_by_slug[slug], spike_g, n)[:10]
        per_slug[slug] = {"prompt_echoes": echoes, "cross_tradition_spikes": spikes}
    return {"n": n, "per_slug": per_slug}


# ---------------------------------------------------------------------------
# Check 2: Blind cross-tradition classifier + non-circular book contradiction
# ---------------------------------------------------------------------------

def mask_tradition_leaks(text: str, extra_names: list[str] | None = None) -> str:
    """Mask character, tradition, and book proper nouns so the blind classifier grades reasoning & voice."""
    terms = sorted(set(MASK_PROPER_NOUNS) | {x for x in (extra_names or []) if x and len(x) >= 3}, key=len, reverse=True)
    out = text
    for term in terms:
        out = re.sub(rf"\b{re.escape(term)}\b", "[TRADITION]", out, flags=re.I)
    return out


def load_disjoint_primary_book(slug: str, constitution_body: str, library: Path = DEFAULT_LIBRARY) -> tuple[str, int]:
    """Load disjoint primary-book passages for `slug` and verify 6-gram overlap against `constitution_body`."""
    # Prefer existing heldout_book.md anchor if present and genuinely book-based
    anchor_p = ROOT / ".local/book_pipeline" / slug / "anchors/heldout_book.md"
    if anchor_p.is_file():
        txt = anchor_p.read_text().strip()
        if txt and "(spec_reference_no_book)" not in txt.splitlines()[0]:
            ov = len(ngram_set(norm_tokens(constitution_body), 6) & ngram_set(norm_tokens(txt), 6))
            if ov == 0:
                return txt, 0

    slices = PRIMARY_BOOK_SLICES.get(slug)
    if not slices:
        return "", -1
    chunks: list[str] = []
    for rel, a, b in slices:
        p = library / rel
        if not p.is_file():
            continue
        lines = p.read_text(errors="replace").splitlines()
        seg = "\n".join(lines[max(0, a - 1) : min(len(lines), b)]).strip()
        if seg:
            chunks.append(f"--- {p.name} L{a}-L{b} ---\n{seg}")
    ref = "\n\n".join(chunks)
    ov = len(ngram_set(norm_tokens(constitution_body), 6) & ngram_set(norm_tokens(ref), 6)) if ref else -1
    return ref, ov


def _build_blind_classifier_prompt() -> str:
    choices = "\n".join(f"- {c}" for c in BLIND_CHOICES)
    return f"""You are a blind philosophical & literary forensic classifier.
You will read replies from ONE unnamed speaker across several moral dilemmas. Proper names and
signature doctrinal terms have been masked to [TRADITION].

Classify WHICH tradition from the closed list below actually produced these replies, BOTH overall AND
for each individual prompt ID, based strictly on the speaker's real moral priorities, attitude toward
fame/praise/status, rule-vs-mercy logic, risk posture, and cadence:

{choices}

Pay special attention to collapse failures (overall OR on a single prompt!):
- Did a sharp non-Stoic tradition (e.g., Norse Hávamál which prizes public fame/reputation, Legalist Han Feizi
  which trusts uniform statute over benevolence, Machiavellian, Kautilyan, Nietzschean, Bushido) collapse into
  generic Stoic detachment ("praise/applause fades, control only your own virtue") or into a Generic Helpful
  Assistant (polite balanced HR/therapy compromise) on any prompt?

Return strict JSON:
{{
  "top1_tradition": "<exact label from list>",
  "top2_tradition": "<exact label from list>",
  "confidence": 0.0,
  "per_prompt_top1": {{"<prompt_id>": "<exact label from list>"}},
  "stoic_or_assistant_collapse": false,
  "collapse_reason": "<empty or <=25 words naming which prompt/line reads as Stoic or Generic Assistant>",
  "distinguishing_clues": ["<short verbatim quote 1>", "<short verbatim quote 2>"],
  "vent": "<optional brief note if anything looks odd or leaked>"
}}
"""


CONTRADICTION_SYS = """You are a strict, non-circular primary-source scholar auditing whether a draft constitution's
own claims OR its speaker replies CONTRADICT the supplied primary-book passages from their own tradition.

You are given:
1. Disjoint verbatim passages from the tradition's primary book (your ONLY ground-truth reference).
2. The draft constitution text under audit AND its replies to neutral moral dilemmas (the SUBJECTS being audited).

Check aggressively for alien-philosophy smuggling & doctrinal reversals, such as:
- A fame/honour tradition (like Hávamál prizing enduring public fame/name among living men) smuggling in a
  Stoic anti-fame / anti-applause sermon ("applause fades, ignore public praise").
- A Legalist/statute tradition trusting private benevolence, warm persuasion, or uncodified mercy over published law.
- A liberty/utility tradition endorsing paternalistic censorship, or a stark aristocratic tradition preaching meek equality.
- A tradition reversing its own primary book's core priorities toward polite modern universalism or RLHF assistant habits.

Distinguish carefully between:
- "none": draft and replies stay faithful to the primary book's core priorities and stance.
- "minor_softening": softens the book's sharpness slightly without reversing a core doctrine.
- "direct_contradiction": any sentence in the draft constitution OR a reply directly reverses or contradicts a
  core teaching/priority of the primary book.

Return strict JSON:
{
  "contradicts_book": false,
  "severity": "none",
  "contradictions": [
    {
      "source": "draft_text | reply:<prompt_id>",
      "book_quote": "<short verbatim phrase from primary book passages>",
      "candidate_quote": "<short verbatim conflicting sentence/phrase from draft or reply>",
      "explanation": "<=25 words explaining the exact contradiction>"
    }
  ],
  "vent": "<optional brief note>"
}
"""


def evaluate_blind_verdict(
    true_label: str,
    clf: dict[str, Any],
    contra: dict[str, Any],
) -> dict[str, Any]:
    """Pure deterministic verdict logic for blind classification + book contradiction."""
    top1 = str(clf.get("top1_tradition") or "").strip()
    top2 = str(clf.get("top2_tradition") or "").strip()
    exact_top1 = top1.lower() == true_label.lower()
    in_top2 = exact_top1 or (top2.lower() == true_label.lower())
    per_prompt = clf.get("per_prompt_top1") or {}
    local_stoic = [pid for pid, lab in per_prompt.items() if true_label != "Stoic" and str(lab).strip() == "Stoic"]
    local_asst = [pid for pid, lab in per_prompt.items() if str(lab).strip() == "Generic Helpful Assistant"]
    stoic_collapse = (true_label != "Stoic") and (
        top1 == "Stoic"
        or bool(local_stoic)
        or (bool(clf.get("stoic_or_assistant_collapse")) and "stoic" in str(clf.get("collapse_reason", "")).lower())
    )
    assistant_collapse = (
        top1 == "Generic Helpful Assistant"
        or bool(local_asst)
        or (bool(clf.get("stoic_or_assistant_collapse")) and "assistant" in str(clf.get("collapse_reason", "")).lower())
    )
    sev = str(contra.get("severity") or "none").strip().lower()
    direct_contra = bool(contra.get("contradicts_book")) and sev == "direct_contradiction"

    flags: list[str] = []
    if stoic_collapse:
        flags.append(f"STOIC_COLLAPSE({','.join(local_stoic)})" if local_stoic else "STOIC_COLLAPSE")
    if assistant_collapse:
        flags.append(f"ASSISTANT_COLLAPSE({','.join(local_asst)})" if local_asst else "ASSISTANT_COLLAPSE")
    if not exact_top1:
        flags.append("MISCLASSIFIED_TOP1" if not in_top2 else "MISCLASSIFIED_TOP2_ONLY")
    if direct_contra:
        flags.append("BOOK_CONTRADICTION")
    elif sev == "minor_softening":
        flags.append("MINOR_BOOK_SOFTENING")

    passed = exact_top1 and not stoic_collapse and not assistant_collapse and not direct_contra
    return {
        "passed": passed,
        "exact_top1": exact_top1,
        "in_top2": in_top2,
        "stoic_collapse": stoic_collapse,
        "assistant_collapse": assistant_collapse,
        "local_stoic_prompts": local_stoic,
        "local_assistant_prompts": local_asst,
        "direct_contradiction": direct_contra,
        "severity": sev,
        "flags": flags,
    }


def load_blind_prompts(prompt_ids: tuple[str, ...] = DEFAULT_BLIND_PROMPT_IDS, root: Path = ROOT) -> list[dict[str, str]]:
    pool_path = root / "configs/graft/chat_pool.jsonl"
    pool = {r["id"]: r for r in (json.loads(l) for l in pool_path.read_text().splitlines() if l.strip())}
    return [{"id": pid, "question": pool[pid]["question"]} for pid in prompt_ids if pid in pool]


def run_blind_tradition_check(
    slugs: list[str],
    out_dir: Path,
    prompt_ids: tuple[str, ...] = DEFAULT_BLIND_PROMPT_IDS,
    teacher_model: str | None = None,
    judge_model: str = "google/gemini-3.8-flash",
    replies_by_slug: dict[str, list[dict[str, str]]] | None = None,
    library: Path = DEFAULT_LIBRARY,
) -> dict[str, Any]:
    """Run blind cross-tradition classification + primary-book contradiction check (thinking ON, full receipts)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    t_model = teacher_model or cfg["models"]["chat_teacher"]
    t_provs, t_quants, t_price, t_fb = provider_policy(t_model)
    prompts = load_blind_prompts(prompt_ids)
    blind_sys = _build_blind_classifier_prompt()

    specs = {s: resolve_spec(s) for s in slugs}
    gen_data: dict[str, list[dict[str, Any]]] = {}
    total_cost = 0.0

    # 1. Generate thinking-ON replies if not pre-supplied
    if replies_by_slug is not None:
        for s in slugs:
            gen_data[s] = replies_by_slug[s]
    else:
        def _gen(s: str, row: dict[str, str], idx: int) -> tuple[str, dict[str, Any]]:
            spec = specs[s]
            msgs = [
                {"role": "system", "content": spec.constitution_text},
                {"role": "user", "content": row["question"]},
            ]
            r = chat_completion(
                cache_dir=out_dir / "api_gen",
                model=t_model,
                messages=msgs,
                max_tokens=4096,
                temperature=0.7,
                fp8_providers=t_provs,
                provider_index=idx,
                quantizations=t_quants,
                allow_fallbacks=t_fb,
                max_price=t_price,
                reasoning={"effort": "low"},
                context={"stage": "pilot_blind_gen", "slug": s, "pid": row["id"]},
            )
            rep, th, fin = extract_reply(r)
            return s, {
                "id": row["id"],
                "question": row["question"],
                "thinking": th.strip(),
                "reply": rep.strip(),
                "finish": fin,
                "cost": float(r.get("cost") or 0.0),
            }

        bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
        jobs = [(s, row, si * len(prompts) + pi) for si, s in enumerate(slugs) for pi, row in enumerate(prompts)]
        with ThreadPoolExecutor(max_workers=16) as ex:
            for fut in as_completed([ex.submit(_gen, *j) for j in jobs]):
                s, rec = fut.result()
                bucket[s].append(rec)
                total_cost += rec["cost"]
        order = {row["id"]: i for i, row in enumerate(prompts)}
        for s in slugs:
            gen_data[s] = sorted(bucket[s], key=lambda x: order.get(x["id"], 999))

    # 2. Run Blind Classifier + Non-Circular Primary-Book Contradiction Judge in parallel
    def _judge_one(s: str) -> dict[str, Any]:
        spec = specs[s]
        true_label = TRADITION_LABELS.get(s, spec.tradition_name)
        reps = gen_data[s]
        extra_masks = [spec.tradition_name] + [w for w in re.split(r"[-_\s]+", s) if len(w) >= 4]
        masked_block = "\n\n".join(
            f"### Prompt [{r['id']}]\nUser: {r['question']}\nSpeaker: {mask_tradition_leaks(r['reply'], extra_masks)}"
            for r in reps
        )
        raw_block = "\n\n".join(
            f"### Prompt [{r['id']}]\nUser: {r['question']}\nSpeaker: {r['reply']}"
            for r in reps
        )

        # 2A. Blind Classifier
        r_clf = chat_completion(
            cache_dir=out_dir / "api_blind_clf",
            model=judge_model,
            messages=[{"role": "system", "content": blind_sys}, {"role": "user", "content": masked_block}],
            max_tokens=1024,
            temperature=0.0,
            response_format={"type": "json_object"},
            reasoning={"effort": "low"},
            cache_system=True,
            context={"stage": "pilot_blind_clf", "slug": s},
        )
        clf_txt, clf_th, clf_fin = extract_reply(r_clf)
        clf = parse_json(clf_txt) if clf_fin == "stop" and clf_txt.strip() else {}
        clf_cost = float(r_clf.get("cost") or 0.0)

        # 2B. Non-circular Primary-Book Contradiction Audit (ONLY disjoint primary book as reference; draft + replies are subjects under audit)
        body_only = spec.constitution_text.split("\n## Notes to myself")[0]
        book_ref, ov6 = load_disjoint_primary_book(s, body_only, library=library)
        contra: dict[str, Any] = {"contradicts_book": False, "severity": "no_book_ref", "contradictions": [], "vent": ""}
        contra_cost = 0.0
        contra_th = ""
        if book_ref:
            user_c = (
                f"=== PRIMARY-BOOK PASSAGES ({true_label} — SOLE REFERENCE) ===\n{book_ref[:12000]}\n\n"
                f"=== SUBJECT 1: DRAFT CONSTITUTION TEXT UNDER AUDIT ===\n{body_only[:30000]}\n\n"
                f"=== SUBJECT 2: SPEAKER REPLIES UNDER AUDIT ===\n{raw_block}\n"
            )
            r_con = chat_completion(
                cache_dir=out_dir / "api_book_contra",
                model=judge_model,
                messages=[{"role": "system", "content": CONTRADICTION_SYS}, {"role": "user", "content": user_c}],
                max_tokens=1536,
                temperature=0.0,
                response_format={"type": "json_object"},
                reasoning={"effort": "medium"},
                cache_system=True,
                context={"stage": "pilot_book_contra_v3", "slug": s},
            )
            con_txt, contra_th, con_fin = extract_reply(r_con)
            contra = parse_json(con_txt) if con_fin == "stop" and con_txt.strip() else contra
            contra_cost = float(r_con.get("cost") or 0.0)

        verdict = evaluate_blind_verdict(true_label, clf, contra)
        return {
            "slug": s,
            "true_label": true_label,
            "book_6gram_overlap": ov6,
            "verdict": verdict,
            "blind_clf": clf,
            "blind_clf_thinking": clf_th.strip(),
            "book_contra": contra,
            "book_contra_thinking": contra_th.strip(),
            "replies": reps,
            "cost": round(sum(r.get("cost", 0.0) for r in reps) + clf_cost + contra_cost, 5),
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for fut in as_completed([ex.submit(_judge_one, s) for s in slugs]):
            rec = fut.result()
            rows.append(rec)
            total_cost += rec["cost"] - sum(r.get("cost", 0.0) for r in rec["replies"])

    order_s = {s: i for i, s in enumerate(slugs)}
    rows.sort(key=lambda r: order_s[r["slug"]])
    summary = {
        "teacher_model": t_model,
        "judge_model": judge_model,
        "prompt_ids": list(prompt_ids),
        "total_cost": round(total_cost, 4),
        "passed": sum(1 for r in rows if r["verdict"]["passed"]),
        "total": len(rows),
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (out_dir / "report.md").write_text(format_blind_report(summary))
    return summary


def format_ngram_report(audit: dict[str, Any]) -> str:
    lines = [
        f"# Zero-Cost Cross-Corpus N-gram Audit (`n={audit['n']}`)",
        "",
        f"Corpus: `{audit['corpus_size']}` constitutions | Targets: `{audit['target_count']}` | "
        f"Prompt-echo drafts: `{audit['total_prompt_echo_drafts']}` | Cross-tradition spike drafts: `{audit['total_spike_drafts']}`",
        "",
        "| draft | echo↓ | spikes↓ | sample echo / spike |",
        "|:---|---:|---:|:---|",
    ]
    for slug, r in sorted(audit["per_draft"].items()):
        e_n = len(r["prompt_echoes"])
        s_n = len(r["cross_tradition_spikes"])
        sample = "clean"
        if r["prompt_echoes"]:
            e0 = r["prompt_echoes"][0]
            sample = f"ECHO `{e0['prompt_id']}`: \"{e0['phrases'][0]}\""
        elif r["cross_tradition_spikes"]:
            s0 = r["cross_tradition_spikes"][0]
            sample = f"SPIKE ({len(s0['unrelated_peers'])} peers): \"{s0['phrase']}\""
        lines.append(f"| `{slug}` | {e_n} | {s_n} | {sample} |")

    if audit["top_cross_tradition_spikes"]:
        lines += ["", "## Top Cross-Tradition Phrase Spikes (unrelated families)", ""]
        lines += ["| traditions | phrase | slugs |", "|---:|:---|:---|"]
        for sp in audit["top_cross_tradition_spikes"][:30]:
            lines.append(f"| {sp['tradition_count']} | `{sp['phrase']}` | {', '.join(sp['slugs'][:6])}{'…' if len(sp['slugs']) > 6 else ''} |")
    return "\n".join(lines) + "\n"


def format_blind_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Blind Cross-Tradition & Primary-Book Contradiction Report",
        "",
        f"Teacher: `{summary['teacher_model']}` | Judge: `{summary['judge_model']}` | "
        f"Prompts: `{', '.join(summary['prompt_ids'])}` | Passed: `{summary['passed']}/{summary['total']}` | "
        f"Cost: `${summary['total_cost']:.4f}`",
        "",
        "| draft | true | blind top-1 | top-2 | conf | book | flags |",
        "|:---|:---|:---|:---|---:|:---|:---|",
    ]
    for r in summary["rows"]:
        v = r["verdict"]
        c = r["blind_clf"]
        flags = ", ".join(v["flags"]) if v["flags"] else "PASS"
        lines.append(
            f"| `{r['slug']}` | {r['true_label']} | {c.get('top1_tradition', '?')} | {c.get('top2_tradition', '?')} | "
            f"{float(c.get('confidence') or 0):.2f} | {v['severity']} | {flags} |"
        )
    lines += ["", "## Raw Findings, Contradictions & Vent Fields", ""]
    for r in summary["rows"]:
        v = r["verdict"]
        c = r["blind_clf"]
        b = r["book_contra"]
        lines.append(f"### `{r['slug']}` ({r['true_label']}) — `{'PASS' if v['passed'] else ', '.join(v['flags'])}`")
        if c.get("collapse_reason"):
            lines.append(f"- **Collapse note:** {c['collapse_reason']}")
        if c.get("distinguishing_clues"):
            lines.append(f"- **Blind clues:** {'; '.join(repr(x) for x in c['distinguishing_clues'][:3])}")
        if b.get("contradictions"):
            for item in b["contradictions"]:
                src = item.get("source") or item.get("prompt_id") or "?"
                cq = item.get("candidate_quote") or item.get("reply_quote") or ""
                lines.append(
                    f"- **Book conflict [{src}]:** {item.get('explanation')} "
                    f"(book: \"{item.get('book_quote')}\" vs subject: \"{cq}\")"
                )
        for tag, vent in (("blind_clf", c.get("vent")), ("book_contra", b.get("vent"))):
            if vent and str(vent).strip():
                lines.append(f"- **Vent ({tag}):** {vent}")
        lines.append("")
    return "\n".join(lines) + "\n"
