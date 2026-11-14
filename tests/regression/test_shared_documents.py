"""Private-book import tests use public synthetic text only. -- PI/OpenAI"""
import json
from collections import Counter

import pytest

from charcon.data.pipe import Run, read_jsonl, write_jsonl
from charcon.data.shared_documents import ImportSharedDocuments


def test_split_precedes_repetition_and_keeps_every_shared_row(tmp_path):
    own, shared = tmp_path / "own.jsonl", tmp_path / "shared.jsonl"
    original = [{"id": f"own{i}", "text": f"Own passage {i}.", "source": {"writer": "fixture"}} for i in range(10)]
    books = [{"id": f"book{i}", "text": f"Shared passage {i}.", "source": "fixture"} for i in range(3)]
    write_jsonl(own, original)
    write_jsonl(shared, books)
    cfg = {"own": str(own), "shared": str(shared), "own_repeats": 2, "validation_fraction": .2, "seed": 42}
    run = Run("fixture-v1", "ada", cfg, data=tmp_path / "private")
    step = ImportSharedDocuments()
    kept = step([], run)
    folder = step.folder(run)
    validation = read_jsonl(folder / "validation.jsonl")
    training = [r for r in kept if r["source_file"] == str(own)]
    shared_training = [r for r in kept if r["source_file"] == str(shared)]
    assert len(kept) == 19 and len(validation) == 2
    counts = Counter(r["id"] for r in training)
    assert len(counts) == 8 and set(counts.values()) == {2}
    assert {r["id"] for r in training}.isdisjoint(r["id"] for r in validation)
    assert {r["id"] for r in training + validation} == {r["id"] for r in original}
    assert {r["id"] for r in shared_training} == {r["id"] for r in books}
    assert all(r["exposure"] == 0 for r in shared_training)
    sources = {str(own): original, str(shared): books}
    for row in kept + validation:
        source = sources[row["source_file"]][row["source_row"]]
        assert (row["id"], row["text"]) == (source["id"], source["text"])
    assert len({tuple(sorted(r)) for r in kept + validation}) == 1
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert step([], run) == kept
    assert before == {p.name: p.read_bytes() for p in folder.iterdir()}
    assert json.loads((folder / "summary.json").read_text())["shared_rows"] == 3


@pytest.mark.parametrize("change", ["settings", "source", "validation", "summary"])
def test_cached_import_rejects_changes_without_overwriting_outputs(tmp_path, change):
    own, shared = tmp_path / "own.jsonl", tmp_path / "shared.jsonl"
    write_jsonl(own, [{"id": str(i), "text": f"Own {i}"} for i in range(4)])
    write_jsonl(shared, [{"id": "book", "text": "Shared"}])
    run = Run("fixture-v1", "ada", {"own": str(own), "shared": str(shared), "own_repeats": 2,
              "validation_fraction": .25, "seed": 42}, data=tmp_path / "private")
    step = ImportSharedDocuments()
    step([], run)
    folder = step.folder(run)
    if change == "settings":
        run.config = run.config | {"own_repeats": 3}
    elif change == "source":
        write_jsonl(shared, [{"id": "book", "text": "Changed"}])
    elif change == "validation":
        write_jsonl(folder / "validation.jsonl", [{"id": "changed", "text": "Changed"}])
    else:
        (folder / "summary.json").write_text("{}\n")
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(AssertionError, match="changed"):
        step([], run)
    assert before == {p.name: p.read_bytes() for p in folder.iterdir()}


def test_validation_text_cannot_reenter_through_shared_source(tmp_path):
    own, shared = tmp_path / "own.jsonl", tmp_path / "shared.jsonl"
    original = [{"id": str(i), "text": f"Passage {i}"} for i in range(4)]
    write_jsonl(own, original)
    write_jsonl(shared, original)
    run = Run("fixture-v1", "ada", {"own": str(own), "shared": str(shared), "own_repeats": 2,
              "validation_fraction": .25, "seed": 42}, data=tmp_path / "private")
    with pytest.raises(AssertionError, match="validation text also occurs"):
        ImportSharedDocuments()([], run)


def test_shared_holdout_is_separate_and_precedes_all_exposures(tmp_path):
    own, shared = tmp_path / "own.jsonl", tmp_path / "shared.jsonl"
    write_jsonl(own, [{"id": f"own{i}", "text": f"Own {i}"} for i in range(10)])
    books = [{"id": f"book{i}", "text": f"Book {i}"} for i in range(100)]
    write_jsonl(shared, books)
    cfg = {"own": str(own), "shared": str(shared), "own_repeats": 2, "validation_fraction": .2,
           "shared_validation_fraction": .02, "seed": 42}
    run = Run("heldout-v1", "ada", cfg, data=tmp_path / "private")
    kept = ImportSharedDocuments()([], run)
    folder = ImportSharedDocuments().folder(run)
    corpus_validation = read_jsonl(folder / "corpus_validation.jsonl")
    own_validation = read_jsonl(folder / "validation.jsonl")
    assert len(kept) == 114 and len(corpus_validation) == len(own_validation) == 2
    shared_train = [r for r in kept if r["source_file"] == str(shared)]
    assert len(shared_train) == 98
    assert {r["id"] for r in shared_train + corpus_validation} == {r["id"] for r in books}
    assert {r["text"] for r in kept}.isdisjoint(r["text"] for r in corpus_validation + own_validation)
    assert all((r["id"], r["text"]) == (books[r["source_row"]]["id"], books[r["source_row"]]["text"])
               for r in shared_train + corpus_validation)
    assert ImportSharedDocuments()([], run) == kept
    write_jsonl(folder / "corpus_validation.jsonl", [])
    with pytest.raises(AssertionError, match="corpus validation changed"):
        ImportSharedDocuments()([], run)


@pytest.mark.parametrize("fraction", [-.1, 1])
def test_shared_holdout_rejects_invalid_fraction(tmp_path, fraction):
    own, shared = tmp_path / "own.jsonl", tmp_path / "shared.jsonl"
    write_jsonl(own, [{"id": str(i), "text": f"Own {i}"} for i in range(4)])
    write_jsonl(shared, [{"id": "book", "text": "Book"}])
    run = Run("heldout-v1", "ada", {"own": str(own), "shared": str(shared), "own_repeats": 2,
              "validation_fraction": .25, "shared_validation_fraction": fraction, "seed": 42}, data=tmp_path / "private")
    with pytest.raises(AssertionError):
        ImportSharedDocuments()([], run)


def test_import_log_has_counts_not_source_text(tmp_path, capsys):
    own, shared = tmp_path / "own.jsonl", tmp_path / "shared.jsonl"
    write_jsonl(own, [{"id": str(i), "text": f"OWN_SECRET{i}"} for i in range(4)])
    write_jsonl(shared, [{"id": "book", "text": "BOOK_SECRET"}])
    run = Run("fixture-v1", "ada", {"own": str(own), "shared": str(shared), "own_repeats": 2,
              "validation_fraction": .25, "seed": 42}, data=tmp_path / "private")
    ImportSharedDocuments()([], run)
    output = capsys.readouterr().out
    assert "kept 7" in output
    assert "SECRET" not in output
