"""Import a shared book corpus with repeated own documents and separate validation. -- PI/OpenAI"""
import json
from pathlib import Path

from datasets import Dataset

from .files import ROOT
from .pipe import Run, Step, read_jsonl, write_jsonl


class ImportSharedDocuments(Step):
    name = "import_shared_documents"

    def __call__(self, rows: list[dict], run: Run) -> list[dict]:
        folder = self.folder(run)
        if (folder / "rows.jsonl").exists():
            kept, validation, corpus_validation, summary = self.prepare(run.config)
            if corpus_validation:
                assert read_jsonl(folder / "corpus_validation.jsonl") == corpus_validation, "corpus validation changed: use a new version"
            assert read_jsonl(folder / "rows.jsonl") == kept, "import changed: use a new version"
            assert read_jsonl(folder / "validation.jsonl") == validation, "validation changed: use a new version"
            assert json.loads((folder / "summary.json").read_text()) == summary, "import settings changed: use a new version"
        return super().__call__(rows, run)

    def prepare(self, cfg: dict) -> tuple[list[dict], list[dict], list[dict], dict]:
        assert cfg["own_repeats"] >= 1
        own_path, shared_path = Path(cfg["own"]), Path(cfg["shared"])
        own, shared = read_jsonl(ROOT / own_path), read_jsonl(ROOT / shared_path)
        split = Dataset.from_dict({"index": list(range(len(own)))}).shuffle(seed=cfg["seed"]).train_test_split(
            test_size=cfg["validation_fraction"], shuffle=False)

        def imported(source: Path, index: int, row: dict, exposure: int) -> dict:
            return {"id": row["id"], "text": row["text"], "source_file": str(source),
                    "source_row": index, "exposure": exposure}

        shared_fraction = cfg.get("shared_validation_fraction", 0)
        assert 0 <= shared_fraction < 1
        shared_split = Dataset.from_dict({"index": list(range(len(shared)))}).train_test_split(
            test_size=shared_fraction, seed=cfg["seed"]) if shared_fraction else {"train": {"index": range(len(shared))}, "test": {"index": []}}
        kept = [imported(own_path, i, own[i], exposure) for exposure in range(cfg["own_repeats"]) for i in split["train"]["index"]]
        kept += [imported(shared_path, i, shared[i], 0) for i in sorted(shared_split["train"]["index"])]
        validation = [imported(own_path, i, own[i], 0) for i in split["test"]["index"]]
        corpus_validation = [imported(shared_path, i, shared[i], 0) for i in shared_split["test"]["index"]]
        validation_text = {r["text"] for r in validation + corpus_validation}
        assert all(r["text"] not in validation_text for r in kept), "validation text also occurs in training"
        summary = {"author": "PI/OpenAI", "own_rows": len(own), "own_train_unique": len(split["train"]),
                   "own_validation": len(validation), "own_repeats": cfg["own_repeats"], "shared_rows": len(shared),
                   "train_rows": len(kept), "seed": cfg["seed"], "validation_fraction": cfg["validation_fraction"],
                   "validation_scope": "Own documents only; split before repetition. Historical B folds were not retained and are not claimed identical.",
                   "privacy": "Book text unchanged; private output, never use a row/sample dump in external-model context."}
        if shared_fraction:
            summary |= {"shared_train_unique": len(shared_split["train"]["index"]), "shared_validation": len(corpus_validation),
                        "shared_validation_fraction": shared_fraction,
                        "validation_scope": "Own and shared rows held out separately before repetition; row-level, not book-level independence."}
        return kept, validation, corpus_validation, summary

    def run(self, rows: list[dict], run: Run) -> tuple[list[dict], list[dict]]:
        kept, validation, corpus_validation, summary = self.prepare(run.config)
        folder = self.folder(run)
        write_jsonl(folder / "validation.jsonl", validation)
        if corpus_validation:
            write_jsonl(folder / "corpus_validation.jsonl", corpus_validation)
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return kept, []
