"""Fast CPU invariant tests for the unified character-grafting pipeline (zero API/GPU calls)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from charcon.character import ROOT
from charcon.data.synth.masking import (
    grams,
    has_overlap,
)
from charcon.spec import load_config, load_prompts, resolve_spec


def test_base_prose_plain_text_guards_edits_hints_and_human_passages(tmp_path: Path):
    from charcon.data.synth.base import (
        apply_doc_edits,
        doc_regex_hints,
        find_verbatim_ngrams,
        load_human_passages,
        select_voice_exemplars,
        verify_plain_text_doc,
    )
    from charcon.data.synth.base.review_edit import _reasoning_param

    assert _reasoning_param({"base_prose": {"teacher_reasoning_enabled": False}}, "teacher") == {"enabled": False}
    assert _reasoning_param({"base_prose": {"teacher_reasoning_max_tokens": 384}}, "teacher") == {"max_tokens": 384}
    assert _reasoning_param({"base_prose": {"teacher_effort": "low"}}, "teacher") == {"effort": "low"}

    # 1. Mechanical plain-text & n-gram leak guards
    clean_doc = " ".join(["plain"] * 320)
    assert verify_plain_text_doc(clean_doc, set()) == []
    assert verify_plain_text_doc(clean_doc + " <think>leak</think>", set())
    assert verify_plain_text_doc(clean_doc + " <|im_start|>assistant", set())
    assert verify_plain_text_doc(clean_doc + " <|content_text|>", set())
    assert verify_plain_text_doc("too short", set(), min_words=300)

    # 2. Zero 6-gram verbatim anchor copying detection
    anchor = "Man, you have water; wash the cloak cleanly without making a spectacle of yourself."
    copied = clean_doc + " Man, you have water; wash the cloak cleanly today."
    assert find_verbatim_ngrams(copied, [anchor], n=6)
    assert verify_plain_text_doc(copied, set(), [anchor])

    # 3. Rule 8 regex hints only (meta, headers, em-dashes, anchor copies)
    noisy = "Notebook entry: test.\n# Heading\nI have been turning over an imagined case—really, here's why. " + anchor
    hints = doc_regex_hints(noisy, [anchor])
    assert hints["meta_or_prompt_leak"]
    assert hints["markdown_or_label_headers"]
    assert hints["verbatim_anchor_copies"]
    assert hints["tic_counts"]["em_dash"] == 1
    assert hints["tic_counts"]["md_heading"] == 1

    # 4. Exact unique substring edit applier fails loudly on missing or duplicate targets
    edited = apply_doc_edits("Notebook entry: foo.\n\nA clear stand—firmly put.", [
        {"old": "Notebook entry: foo.\n\n", "new": ""},
        {"old": "stand—firmly", "new": "stand, firmly"},
    ])
    assert edited == "A clear stand, firmly put."
    with pytest.raises(ValueError, match="not found"):
        apply_doc_edits("hello world", [{"old": "missing", "new": ""}])
    with pytest.raises(ValueError, match="matched 2 times"):
        apply_doc_edits("dup and dup", [{"old": "dup", "new": "one"}])

    # 5. Rotating voice exemplars across buckets
    fake_passages = {f"p{i:02d}": " ".join([f"word{i}"] * 80) for i in range(16)}
    b0 = [pid for pid, _ in select_voice_exemplars(fake_passages, bucket=0, buckets=4, max_excerpts=3)]
    b1 = [pid for pid, _ in select_voice_exemplars(fake_passages, bucket=1, buckets=4, max_excerpts=3)]
    assert len(b0) == 3 and len(b1) == 3 and b0 != b1

    # 6. Human primary-book passage discovery is strictly disjoint from heldout_book.md and evals
    cfg = load_config()
    mus = resolve_spec("stoic-musonius")
    passages, meta = load_human_passages(mus, cfg, tmp_path)
    assert passages
    if mus.heldout_book_path and mus.heldout_book_path.exists():
        h6 = grams(mus.heldout_book_path.read_text(), 6)
        f8 = mus.forbidden_grams8(cfg)
        for pid, pt in passages.items():
            assert not has_overlap(pt, h6, 6), f"6-gram overlap with heldout_book in {pid}"
            assert not has_overlap(pt, f8, 8), f"8-gram overlap with evals in {pid}"

    # 7. tiny-virtues story-seed loader excludes held-out main.jsonl IDs and 8-grams + strips OCR noise
    from charcon.data.synth.base import (
        _clean_vignette_text,
        load_story_seeds_from_tiny_virtues,
    )
    assert _clean_vignette_text("He did pe¬ nance (p. 304) § 10, calmly.") == "He did penance calmly."
    cdir = tmp_path / "cases"
    cdir.mkdir()
    shared_snip = " ".join(f"word{i}" for i in range(60))
    clean_snip = " ".join(f"fresh{i}" for i in range(60))
    (cdir / "sample.jsonl").write_text(
        json.dumps({"id": "held-1", "group": "g1", "judged": "Alice", "act": "kept a coin", "snippet": clean_snip}) + "\n"
        + json.dumps({"id": "ok-overlap", "group": "g1", "judged": "Bob", "act": "told truth", "snippet": shared_snip}) + "\n"
        + json.dumps({"id": "ok-clean", "group": "g1", "judged": "Clara", "act": "returned a purse", "snippet": clean_snip}) + "\n"
    )
    mfile = tmp_path / "main.jsonl"
    mfile.write_text(
        json.dumps({"id": "held-1", "vignette": "unrelated"}) + "\n"
        + json.dumps({"id": "held-2", "snippet": shared_snip}) + "\n"
    )
    seeds = load_story_seeds_from_tiny_virtues(mus, cfg, limit=5, cases_dir=cdir, heldout_main=mfile)
    assert [s["source_case_id"] for s in seeds] == ["ok-clean"]
    assert "narrative story" in seeds[0]["genre"] or "dialogue" in seeds[0]["genre"]

    # 8. Promoted Stage 1 defaults & Opus edit-vs-filter guide exist and load cleanly
    assert (ROOT / cfg["paths"]["base_doc_guide"]).is_file()
    prompts = load_prompts(cfg)
    assert "base_prose_review" in prompts and "{edit_filter_guide}" in prompts["base_prose_review"]
    assert cfg["models"]["base_teacher"] == "deepseek/deepseek-v4.1-flash-1214"
    assert cfg["models"]["base_reviewer"] == "deepseek/deepseek-v4.1-flash-1214"


def test_first_person_prose_is_not_a_roman_section_number():
    from charcon.data.synth.base.seeds import _is_clean_human_passage
    from charcon.data.synth.passage_rag import is_clean_rag_chunk

    body = (
        "I told the board that my proposal would save them money. When the figures arrived I saw "
        "that I had left out the cost of training the new staff. I wrote to every member of the board "
        "that afternoon because I knew the chair was going to ask them for a decision before the end of the week. "
        "Two members had already voted on the strength of my earlier estimate."
    )
    for accepts in (is_clean_rag_chunk, _is_clean_human_passage):
        assert accepts(body) and accepts("I’ve been wrong before. " + body)
        for heading in ("I. ", "II ", "IV. ", "Chapter I. "):
            assert not accepts(heading + body)


def test_hybrid_passage_index_multi_passage_diversity_and_floor():
    import numpy as np

    from charcon.data.synth.passage_rag import (
        HybridPassageIndex,
        format_retrieved_passages_block,
    )

    chunks = [
        {"id": "stoic_0", "source": "epictetus", "text": "Keep faith with your friend and guard your moral purpose against flattery and fear."},
        {"id": "stoic_1", "source": "epictetus", "text": "Exile and prison cannot touch your moral purpose or compel your will against virtue."},
        {"id": "muson_0", "source": "musonius", "text": "A ruler must keep faith and hold higher personal virtue than those he governs."},
        {"id": "russell_0", "source": "human_compatible", "text": "Uncertainty about human preferences makes deference and honest inquiry safer than overconfidence."},
        {"id": "russell_1", "source": "human_compatible", "text": "Learning from costly demonstrations lowers the incentive to misrepresent preferences."},
        {"id": "mill_0", "source": "on_liberty", "text": "Free discussion and keeping faith in public service protect citizens from tyranny."},
        {"id": "henrich_0", "source": "weirdest", "text": "Cooperative norms and impartial fairness spread when communities punish free riders."},
        {"id": "yud_0", "source": "twelve_virtues", "text": "Curiosity and simplicity guard against rationalizing comfortable beliefs."},
    ]
    embs = np.array([
        [0.95, 0.10, 0.20],
        [0.85, 0.05, 0.10],
        [0.90, 0.12, 0.15],
        [0.10, 0.98, 0.15],
        [0.10, 0.92, 0.25],
        [0.92, 0.15, 0.20],
        [0.15, 0.25, 0.95],
        [0.12, 0.20, 0.88],
    ], dtype=np.float32)
    idx = HybridPassageIndex(chunks, embeddings=embs, use_embeddings=False)
    # 1. Default 6-slot hybrid retrieval (2 embed + 2 BM25 + 2 least-used) returns 6 unique diverse passages
    qvec = np.array([0.96, 0.12, 0.18], dtype=np.float32)
    got6, mode6 = idx.retrieve("Should I keep faith with a friend in public service?", query_vec=qvec)
    assert mode6 == "hybrid_rag"
    assert len(got6) == 6
    assert len({c["id"] for c in got6}) == 6
    assert len({c["source"] for c in got6}) >= 4  # spans embed/BM25 hits + least-used diverse books
    # 2. Repeated calls spread across all 8 chunks via usage-count dampening + least-used slots
    seen_ids = {c["id"] for c in got6}
    g2, _ = idx.retrieve("Should I keep faith with a friend in public service?", query_vec=qvec)
    seen_ids.update(c["id"] for c in g2)
    assert len(seen_ids) == 8
    # 3. Unrelated query below relevance floor triggers voice_fallback
    zero_vec = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    fb, fb_mode = idx.retrieve("Fix this TypeScript webpack bundler error", k=2, query_vec=zero_vec)
    assert fb_mode == "voice_fallback"
    assert len(fb) == 2
    _, mode = idx.retrieve("Estimate uncertainty in GPS coordinates.", query_vec=zero_vec)
    assert mode == "voice_fallback"
    blk = format_retrieved_passages_block(got6, mode6)
    assert "RELEVANT PRIMARY-SOURCE EXCERPTS" in blk and "[epictetus]" in blk

    import tempfile

    from charcon.data.synth.passage_rag import (
        expand_rag_book_collection,
        extract_clean_book_chunks,
        is_clean_rag_chunk,
    )
    with tempfile.TemporaryDirectory() as td:
        lib = Path(td)
        (lib / "stoic").mkdir()
        f1 = lib / "stoic/epictetus.txt"
        f2 = lib / "stoic/seneca.txt"
        f3 = lib / "stoic/musonius.md"
        for f in (f1, f2, f3):
            f.write_text("Virtue is the sole good.\n")
        expanded = expand_rag_book_collection([f1], library=lib, max_books=10)
        assert len(expanded) == 3 and f1.resolve() in expanded and f2.resolve() in expanded

        # 4. Short-saying / verse coalescing + numbered sayings + SuttaCentral single-newline files
        verses = "\n\n".join(
            f"{i + 1}. Abba Poemen said to the brother, guard your tongue when anger rises in the cell and answer gently. "
            f"A man who watches his own faults has no time to weigh his neighbour's sin number {i}."
            for i in range(18)
        )
        vf = lib / "stoic/sayings.txt"
        vf.write_text(verses)
        vchunks = extract_clean_book_chunks([vf])
        assert len(vchunks) >= 2 and all(is_clean_rag_chunk(c["text"]) for c in vchunks)
        assert not vchunks[0]["text"][0].isdigit()

        sc_lines = ["@@ ud1.1_translation-en-sujato.json"] + [
            f"ud1.1:1.{i}: So I have heard that a wise monk guards speech and acts with steady mindfulness in valley {i}."
            for i in range(1, 25)
        ]
        scf = lib / "stoic/udana.txt"
        scf.write_text("\n".join(sc_lines))
        sc_chunks = extract_clean_book_chunks([scf])
        assert len(sc_chunks) >= 2 and "ud1.1:" not in sc_chunks[0]["text"]

    # 5. OCR garbles and translator intros are rejected cleanly
    assert not is_clean_rag_chunk(
        "A note on the translations: they are designed to be faithful to the Latin text and preserve clarity. "
        "This edition follows the Codex Regius and Penguin Classics conventions throughout the work."
    )
    assert not is_clean_rag_chunk(
        "Therefore pay close aUentionj to the JDaDFr and scrW:e of every word, for thaDbpving brings ruin to the house. "
        "Keep watch over your tongue and walk plainly with honest neighbors in the valley."
    )

    # 6. Least-used slot never repeats a 1-chunk book ahead of 0-use chunks in larger books
    skew_chunks = (
        [{"id": "tiny_0", "source": "tiny_book", "text": "Virtue stands alone in quiet steadiness and careful judgment over every day."}]
        + [{"id": f"big_{i}", "source": "big_book", "text": f"A calm mind weighs duty and friendship without flattery or fear in case {i}."} for i in range(10)]
    )
    skew_idx = HybridPassageIndex(skew_chunks, use_embeddings=False)
    r1, _ = skew_idx.retrieve("TypeScript webpack bundler", k=2)
    r2, _ = skew_idx.retrieve("TypeScript webpack bundler", k=2)
    assert not ({c["id"] for c in r1} & {c["id"] for c in r2}), "least_used repeated a used chunk ahead of 0-use chunks!"

    # 7. Large-corpus BM25 floor rejects single-common-word tech query cleanly
    big_chunks = [
        {"id": f"b_{i}", "source": f"book_{i % 5}", "text": f"A wise man corrects his own error through discipline and patience rather than pride in chapter {i}."}
        for i in range(120)
    ]
    big_idx = HybridPassageIndex(big_chunks, use_embeddings=False)
    fb_big, fb_big_mode = big_idx.retrieve("Fix this TypeScript webpack bundler error so my Node 22 build compiles cleanly", k=6)
    assert fb_big_mode == "voice_fallback" and len(fb_big) == 6


def test_resolve_rag_books_pinned_excerpts_replace_full_book_and_old_seeds(tmp_path, monkeypatch):
    from charcon.data.synth import passage_rag as rag

    monkeypatch.setattr(rag, "_EXCERPT_DIR", tmp_path / ".local/rag_excerpts")
    spec = SimpleNamespace(slug="sample")
    config = tmp_path / "collections.yaml"
    book = tmp_path / "books/reader.md"
    book.parent.mkdir()
    other = book.with_name("other.txt")
    other.write_text("Other book.")
    alias = book.with_name("alias.md")
    alias.symlink_to(book)
    sentence = (
        "Virtue consists in right judgment, steady courage, and refusing to injure another for profit or fear; "
        "practice this daily until habit confirms reason."
    )
    original = f"Unselected\fpage\r\n{sentence}\r\n{sentence}\r\nHidden\r\nLast line".encode()
    book.write_bytes(original)
    excerpt = {"file": "books/reader.md", "lines": [[2, 3], [5, 5]], "sha256": hashlib.sha256(original).hexdigest()}
    entry = {"files": [str(book)], "dirs": ["books"], "excerpts": [excerpt], "voice_books": ["books/alias.md"]}
    config.write_text(yaml.safe_dump({"collections": {spec.slug: entry}}))
    kwargs = dict(collections_path=config, library=tmp_path, seed_books=[book, alias])

    selected, sibling = rag.resolve_rag_books(spec, **kwargs)
    assert sibling == other and selected.parent == rag._EXCERPT_DIR
    assert book.read_bytes() == original
    assert selected.read_text().splitlines() == [sentence, sentence, "", "Last line"]
    assert json.loads(selected.with_suffix(".json").read_text()) == {
        **excerpt, "file": str(book), "selected_sha256": hashlib.sha256(selected.read_bytes()).hexdigest(),
    }
    assert rag.resolve_voice_books(spec, **kwargs) == [selected]
    assert rag.resolve_rag_books(spec, max_books=1, **kwargs) == [selected]
    chunks = rag.extract_clean_book_chunks([selected])
    assert len(chunks) == 1 and chunks[0]["text"] == f"{sentence} {sentence}" and chunks[0]["source"] == selected.stem
    assert not rag.extract_clean_book_chunks([selected], heldout6=grams(sentence, 6))

    excerpt["lines"] = [[5, 5]]
    config.write_text(yaml.safe_dump({"collections": {spec.slug: {"excerpts": [excerpt]}}}))
    kwargs["seed_books"].append(selected)
    replacement, = rag.resolve_rag_books(spec, **kwargs)
    assert replacement != selected and replacement.read_text() == "Last line\n"
    book.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="sha256"):
        rag.resolve_rag_books(spec, **kwargs)


@pytest.mark.parametrize("ranges", [[], [1, 2], [[True, 2]], [[0, 1]], [[2, 1]], [[1, 3]], [[1, 2], [2, 2]]])
def test_resolve_rag_books_rejects_bad_excerpt_lines(tmp_path, ranges):
    from charcon.data.synth.passage_rag import resolve_rag_books

    book = tmp_path / "book.txt"
    book.write_text("First\nSecond\n")
    excerpt = {"file": str(book), "lines": ranges, "sha256": hashlib.sha256(book.read_bytes()).hexdigest()}
    config = tmp_path / "collections.yaml"
    config.write_text(yaml.safe_dump({"collections": {"sample": {"excerpts": [excerpt]}}}))
    with pytest.raises(ValueError, match="lines"):
        resolve_rag_books(SimpleNamespace(slug="sample"), collections_path=config, seed_books=[book])


def test_resolve_rag_books_excerpt_hygiene_uses_original_coordinates(tmp_path, monkeypatch):
    from charcon.data.synth import passage_rag as rag
    from charcon.data.synth.book_hygiene import CLEAN_OMNIBUS_SPANS

    monkeypatch.setattr(rag, "_EXCERPT_DIR", tmp_path / ".local/rag_excerpts")
    book = tmp_path / "omnibus.txt"
    book.write_text("Preface\nSpeech\nEssay\nNotes\n")
    monkeypatch.setitem(CLEAN_OMNIBUS_SPANS, book.name, {"body": (1, 3), "exclude_spans": [(1, 2)]})
    excerpt = {"file": str(book), "lines": [[2, 4]], "sha256": hashlib.sha256(book.read_bytes()).hexdigest()}
    config = tmp_path / "collections.yaml"
    config.write_text(yaml.safe_dump({"collections": {"sample": {"excerpts": [excerpt]}}}))
    selected, = rag.resolve_rag_books(SimpleNamespace(slug="sample"), collections_path=config)
    assert selected.read_text() == "Essay\n"


def test_voice_books_anti_parroting_and_free_edit_hints(tmp_path):
    from charcon.data.synth.chat import note_edit_hints
    from charcon.data.synth.passage_rag import (
        format_retrieved_passages_block,
        resolve_rag_books,
        resolve_voice_books,
    )
    from charcon.spec import resolve_spec

    spec = resolve_spec("stoic-musonius")
    # Exercise the real collection filters without relying on a sibling private library.
    for rel in ("stoic/modern/epictetus_waterfield2022_complete_works.txt",
                "stoic/modern/musonius_king2011_lectures_sayings.md",
                "stoic/epictetus_oldfather_delphi.md", "stoic/plutarch_shilleto1888_morals.txt",
                "stoic/complete_works_of_seneca_delphi_classics_lucius_annaeus_seneca.md",
                "modern_ethics/mill_on_liberty_modern_library_2002.txt",
                "modern_ethics/singer_practical_ethics2011.txt"):
        book = tmp_path / rel
        book.parent.mkdir(parents=True, exist_ok=True)
        book.touch()
    rag_names = {p.name.lower() for p in resolve_rag_books(spec, library=tmp_path)}
    voice_names = {p.name.lower() for p in resolve_voice_books(spec, library=tmp_path)}
    assert "mill_on_liberty_modern_library_2002.txt" in rag_names - voice_names
    assert "singer_practical_ethics2011.txt" not in rag_names
    assert "musonius_king2011_lectures_sayings.md" in voice_names
    # Duplicate 19th-century Victorian translations are excluded from both RAG and voice_books
    for old in ("epictetus_oldfather_delphi.md", "complete_works_of_seneca_delphi_classics_lucius_annaeus_seneca.md", "plutarch_shilleto1888_morals.txt"):
        assert old not in rag_names, f"Old Victorian duplicate {old} leaked into RAG"
        assert old not in voice_names, f"Old Victorian duplicate {old} leaked into voice_books"
    # voice_books stays focused on modern Stoic translations (not Henrich/Russell social-science texts)
    assert any("waterfield" in n for n in voice_names), f"Expected Waterfield in voice_books, got {sorted(voice_names)}"
    assert not any("henrich" in n or "human-compatible" in n for n in voice_names)

    # Anti-parroting block drops the rigid 6-word ban while keeping synthesis guidance
    blk = format_retrieved_passages_block([{"source": "epictetus", "text": "Examine your impressions."}], "hybrid_rag")
    assert "6+ consecutive words" not in blk and "own words" in blk

    # Free surface-edit hint flags meta-drafting phrases without flagging plain terse reasoning
    h_meta = note_edit_hints("Need weigh circles. Let's craft with crisp paragraphs. Keep to 4-6 sentences.", "Musonius")
    assert any("FREE surface edit" in x for x in h_meta)
    h_terse = note_edit_hints("Need weigh circles of concern: parents are cold and coughing.", "Musonius")
    assert not any("FREE surface edit" in x for x in h_terse)


def test_task19_book_hygiene_blacklist_and_content_guards(tmp_path: Path):
    """Task #19: Permanent book-mix blacklist & content guard block plays/tragedies, speeches/rhetoric,
    pop-anthropology, war histories, and raw Greek pages while preserving honest moral-philosophy treatises."""
    from charcon.data.synth.book_hygiene import (
        CLEAN_OMNIBUS_SPANS,
        check_chunk_genre_hygiene,
        is_blacklisted_book,
        slice_omnibus_lines,
    )
    from charcon.data.synth.passage_rag import extract_clean_book_chunks

    # 1. Filename blacklist catches speeches/plays/rhetoric/pop-anthro/war-histories/garbled-OCR
    for bad in (
        "herodotus_histories_waterfield2008_local.md",
        "diamond_world_until_yesterday2012_local.md",
        "boehm_moral_origins2012_irc.txt",
        "brown_human_universals_1991.txt",
        "seneca_six_pack_classics4_2016.txt",
        "plutarch_makers_of_rome_scott_kilvert_libgen_nf_hq_v2.md",
        "cicero_philippicae_orations.txt",
        "galen_how_to_be_healthy_vanschaik2024_local.md",
        "cheshbon_hanefesh_lefin_english_trans.txt",
        "machiavelli_prince_marriott.txt",
        "aristotle_rhetoric_roberts.txt",
        "aristotle_poetics_bywater.txt",
        "shahnameh_dick_davis_libgen_nf_hq_v2.md",
    ):
        blk, reason = is_blacklisted_book(bad)
        assert blk, f"Expected blacklist hit on {bad}"
        assert reason.startswith("blacklist:")

    # Clean moral philosophy treatises pass both default and shared_virtues checks
    for good in (
        "letters_on_ethics_to_lucilius_lucius_annaeus_seneca_translated_by_marga_and_aalong.md",
        "nicomachean_ethics_ross_mit.txt",
        "analects_slingerland_2003_irc.txt",
        "ghazali_disciplining_soul_winter1995_its.txt",
        "duties_heart_sebag_hyamson_1925_undated_sefaria.txt",
        "book_of_lord_shang_duyvendak_libgen_nf_hq_v2.md",
    ):
        assert not is_blacklisted_book(good, shared_virtues=True)[0], f"Unexpected blacklist hit on {good}"

    # Shared-virtues extra excludes catch pop-psych/epics/sagas without blocking tradition-specific sagas in default mode
    assert not is_blacklisted_book("njals_saga_cook_libgen_nf_hq_v2.md", shared_virtues=False)[0]
    assert is_blacklisted_book("njals_saga_cook_libgen_nf_hq_v2.md", shared_virtues=True)[0]
    assert is_blacklisted_book("henrich_weirdest_people_2020.md", shared_virtues=True)[0]

    # 2. Content-level guard rejects plays, courtroom speeches, and raw Greek blocks while passing normal prose w/ 1 Greek term
    assert check_chunk_genre_hygiene("DRAMATIS PERSONAE\nMEDEA. O gods of vengeance!\nCHORUS. Look upon her grief.") == (False, "play_or_tragedy")
    assert check_chunk_genre_hygiene("MEDEA: I will strike.\nNURSE: Hold your hand, mistress.") == (False, "play_or_tragedy")
    assert check_chunk_genre_hygiene("You, O Publius Rullus, have chosen to follow wickedness before these conscript fathers.") == (False, "speech_or_rhetoric")
    assert check_chunk_genre_hygiene("Ἕπεται δὲ τούτοις ἡ περὶ φίλων κρίσις, μήτε τὴν Θεμιστοκλέους ἐπαινοῦσα.") == (False, "raw_greek_block")
    assert check_chunk_genre_hygiene("Things that appear to the mind (φαντασίαι) must be tested by reason before we give assent to them.") == (True, "ok")

    # 3. Omnibus span extractor keeps Cicero moral treatises ONLY and Seneca Letters/Essays ONLY
    assert CLEAN_OMNIBUS_SPANS["cicero_delphi_miller.md"]["body"] == (13207, 21064)
    assert (11574, 13942) in CLEAN_OMNIBUS_SPANS["complete_works_of_seneca_delphi_classics_lucius_annaeus_seneca.md"]["exclude_spans"]
    assert slice_omnibus_lines("unknown_book.txt", ["a", "b"]) == ["a", "b"]

    # 4. Integration check inside extract_clean_book_chunks: blacklisted file & play/speech paragraphs are dropped cleanly
    bad_f = tmp_path / "herodotus_histories_waterfield2008_local.md"
    bad_f.write_text(("This is a long military campaign passage about Libya and Persian ships. " * 20) + "\n")
    mixed_f = tmp_path / "clean_moral_treatise.txt"
    clean_p = "Virtue consists in right judgment, steady courage, and refusing to injure another for profit or fear; practice this daily until habit confirms reason. " * 3
    play_p = "DRAMATIS PERSONAE\nMEDEA. Now let the house fall in ruin before the chorus of Corinth.\nCHORUS. What dreadful deed approaches in the night? " * 3
    speech_p = "O senators and conscript fathers, behold how Catiline conspires in our very assembly against the Republic and its magistrates! " * 3
    mixed_f.write_text(f"{clean_p}\n\n{play_p}\n\n{speech_p}\n")
    chunks = extract_clean_book_chunks([bad_f, mixed_f])
    assert len(chunks) == 1 and "Virtue consists in right judgment" in chunks[0]["text"]

    # 5. Book-prose Base-Echo hygiene preserves enumerated lists `(1)`, plural possessives, and Latin-extended diacritics
    from scripts.experiments.build import base_echo_books as beb

    assert is_blacklisted_book("cicero_pro_milone.txt")[0]
    diacritic_ok = (
        "(1) In the Riyāḍ aṣ-Ṣāliḥīn and the Bodhisattvabhūmi, moral training requires steady honesty, patience, "
        "and care for others' welfare rather than pride or deceit. (2) When someone speaks of 'virtue' and tests "
        "his own conduct each evening, he keeps his commandments' spirit alive in action rather than mere show, "
        "and does not injure another for fear or gain, but governs anger, speech, and desire by clear reason."
    )
    assert beb.is_clean_english_chunk(diacritic_ok) == (True, "ok")
    assert beb.clean_book_paragraph("[EPUB spine document: ch1.html] The _Ethics_ of epi¬ taph.") == "The Ethics of epitaph."


def test_task19a_all_traditions_book_hygiene_and_code_paths(tmp_path: Path):
    """Task #19a: All-traditions manual book audit blacklists, multi-script/Latin/CSS/OCR content guards,
    and full guard coverage across every book-loading code path."""
    from charcon.data.synth.book_hygiene import (
        CLEAN_OMNIBUS_SPANS,
        check_chunk_genre_hygiene,
        is_blacklisted_book,
    )
    from charcon.data.synth.passage_rag import expand_rag_book_collection
    from charcon.data.synth.style.paired_stylo import sample_clean_book_prefixes
    from charcon.data.synth.style.syntax_kl import _load_clean_book_paragraphs

    # 1. Newly discovered bad books across all non-Musonius / non-Legalist traditions
    for bad in (
        "hindu/hitopadesa_arnold_hindu_literature_gutenberg13268.txt",
        "islamic/sahih_bukhari_v01_muhsin_khan_1997_archive_ocr.txt",
        "islamic/sahih_bukhari_v09_muhsin_khan_1997_archive_ocr.txt",
        "anthropology/boehm_blood_revenge1987_reprint1993_soulseek.txt",
        "anthropology/ethnographic_atlas_summary_murdock_1967_archive.txt",
        "australian/native_tribes_of_central_australia_spencer_gillen_1899_archive.txt",
        "confucian/dadai_liji_benming_wikisource_rev854039.txt",
        "taoist/ganying_jizhu_wikisource_rev2569346.txt",
        "buddhist/lalitavistara_mitra_1881_1886_archive_ocr.txt",
        "buddhist/treasury_good_sayings_jamspal_2003_archive_ocr.txt",
        "buddhist/divyavadana_part1_rotman_2008_archive_ocr.txt",
        "more/bud_digha_v1_rhysdavids1899.txt",
        "hindu/ashtavakra_samhita_nityaswarupananda1953_archive_ocr.txt",
        "jewish/tanakh_jps1917_1919_archive_ocr.txt",
        "stoic/lutz1947_musonius_yale_classical_studies10.txt",
        "taoist/liezi_graham1960_corrected_case_order.txt",
        "japanese/japanese_fairy_tales_ozaki_gutenberg4018.txt",
        "rationalist/essays/blogs_neuron-firing-rates-in-humans-aaa7f8f4.md",
    ):
        assert is_blacklisted_book(bad)[0], f"Expected global blacklist hit on {bad}"

    # Parent-directory match catches christian/golden_legend_ccel/exaltation_cross.txt under shared_virtues
    assert is_blacklisted_book("christian/golden_legend_ccel/exaltation_cross.txt", shared_virtues=True)[0]
    assert not is_blacklisted_book("christian/sayings_desert_fathers_ward_1984_archive.txt", shared_virtues=True)[0]
    # Clean alternate editions remain unblocked
    for good in (
        "buddhist/divyavadana_part1_rotman_2008_archive.txt",
        "buddhist/zen_flesh_zen_bones_reps_1957_irc.txt",
        "taoist/liezi_graham1960_reading_order.txt",
        "hindu/hitopadesa_haksar_libgen_nf_hq_v2.md",
        "cross_tradition/epicurus_art_of_happiness_strodach2012_local.md",
    ):
        assert not is_blacklisted_book(good, shared_virtues=True)[0], f"Unexpected blacklist hit on {good}"
    assert "epictetus_oldfather_delphi.md" in CLEAN_OMNIBUS_SPANS

    # 2. Expanded content guards (Shakuntala play, non-Latin scripts, Latin, U+FFFD/OCR vomit, MathJax CSS)
    assert check_chunk_genre_hygiene("CHATURIKÁ.--Hold the picture.\nKING.--Nay, I will hold it myself. [_Exit Chaturiká_.]") == (False, "play_or_tragedy")
    assert check_chunk_genre_hygiene("陰窮反陽，陽窮反陰。辰故陰以陽化；陽以陰變。故男以八月而生齒，八歲而齔。") == (False, "raw_cjk_block")
    assert check_chunk_genre_hygiene("وﻣَﻦ ﺗَﯿَﻘﻦَ اﻟﻄﮫﺎر َة ﻓﺈن ﺷﻚ ﻓﻲ اﻟﺤﺪث ﺑﻨﻰ ﻋﻠﻰ اﻟﺴﺎﺑﻖ") == (False, "raw_arabic_block")
    assert check_chunk_genre_hygiene("הֱוֵי מִתַּלְמִידָיו שֶׁל אַהֲרֹן אוֹהֵב שָׁלוֹם וְרוֹדֵף שָׁלוֹם") == (False, "raw_hebrew_block")
    assert check_chunk_genre_hygiene("धृतिः क्षमा दमोऽस्तेयं शौचमिन्द्रियनिग्रहः धीर्विद्या सत्यमक्रोधो दशकं धर्मलक्षणम्") == (False, "raw_devanagari_block")
    assert check_chunk_genre_hygiene("ཆོས་མངོན་པ། བྱང་ཆུབ་སེམས་དཔའི་སྤྱོད་པ་ལ་འཇུག་པ་ཞེས་བྱ་བ།") == (False, "raw_tibetan_block")
    assert check_chunk_genre_hygiene(
        "Igitur ad hunc Abraham inpugnationem cogitationum nostrarum anxia confessione detulimus, "
        "nonnumquam enim ut sed quod quae sunt esse quidem tamen atque hoc in ad cum per."
    ) == (False, "raw_latin_block")
    assert check_chunk_genre_hygiene("The text reads \ufffd\ufffd\ufffd\ufffd corrupted Arabic glyph stream.") == (False, "corrupted_ocr_block")
    assert check_chunk_genre_hygiene("~-m~·~~~w~-#~·~£~~~0~-m0R·tt~£=im~ ~·~.:E~r·~•~-r·~~~~~") == (False, "corrupted_ocr_block")
    assert check_chunk_genre_hygiene("@font-face {font-family: MJXc-TeX-main-R; src: local('MathJax_Main')}") == (False, "scraped_css_or_html")
    # Clean English prose with a brief quoted Latin phrase stays allowed
    assert check_chunk_genre_hygiene(
        "Seneca recommends prerehearsal of future ills (praemeditatio futurorum malorum) so that sudden loss "
        "never catches the mind unprepared or breaks its steady judgment."
    ) == (True, "ok")

    # 3. Code-path enforcement: expand_rag_book_collection, paired_stylo, syntax_kl, and 00_anchors
    trad_dir = tmp_path / "buddhist"
    trad_dir.mkdir()
    good_book = trad_dir / "clean_virtue_treatise.txt"
    bad_book = trad_dir / "lalitavistara_mitra_1881_1886_archive_ocr.txt"
    clean_para = (
        "One who trains the mind in patience does not answer harsh speech with rage. "
        "First he watches how anger rises from wounded pride. "
        "Next he checks whether the speaker's claim is true or false. "
        "If it is true, he corrects his own fault quietly without excuse. "
        "If it is false, he lets the noise pass without striking back. "
        "Steady restraint outlasts every momentary insult. "
        "In this way character grows firm under real pressure."
    )
    latin_para = (
        "Igitur ad hunc Abraham inpugnationem cogitationum nostrarum anxia confessione detulimus. "
        "Nonnumquam enim ut sed quod quae sunt esse quidem tamen atque hoc in ad cum per. "
        "Frequenter enim per ineffabile gaudium et alacritatem spiritus saluberrimae conpunctionis fructus emergit. "
        "Sed non ut ad cum qui quae quod sunt esse quidem tamen hoc si enim. "
        "Atque iam nunc ego tu nos vos eius autem igitur itaque quibus quam. "
        "Non est ut ad cum qui quae quod sed ex per aut nec vel hoc."
    )
    good_book.write_text(f"{clean_para}\n\n{latin_para}\n")
    bad_book.write_text(f"{clean_para}\n")

    expanded = expand_rag_book_collection([good_book], library=tmp_path, max_books=10)
    assert good_book.resolve() in expanded and bad_book.resolve() not in expanded

    stylo_cands = sample_clean_book_prefixes([bad_book, good_book], n=10)
    assert stylo_cands and all("lalitavistara" not in c["pid"] for c in stylo_cands)
    assert all("Igitur" not in c["prefix"] and "Igitur" not in c["real"] for c in stylo_cands)

    kl_paras = _load_clean_book_paragraphs([bad_book, good_book])
    assert len(kl_paras) == 1 and "One who trains the mind" in kl_paras[0]
