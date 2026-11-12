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
            kept, validation, summary = self.prepare(run.config)
            assert read_jsonl(folder / "rows.jsonl") == kept, "import changed: use a new version"
            assert read_jsonl(folder / "validation.jsonl") == validation, "validation changed: use a new version"
            assert json.loads((folder / "summary.json").read_text()) == summary, "import settings changed: use a new version"
        return super().__call__(rows, run)

    def prepare(self, cfg: dict) -> tuple[list[dict], list[dict], dict]:
        assert cfg["own_repeats"] >= 1
        own_path, shared_path = Path(cfg["own"]), Path(cfg["shared"])
        own, shared = read_jsonl(ROOT / own_path), read_jsonl(ROOT / shared_path)
        split = Dataset.from_dict({"index": list(range(len(own)))}).shuffle(seed=cfg["seed"]).train_test_split(
            test_size=cfg["validation_fraction"], shuffle=False)

        def imported(source: Path, index: int, row: dict, exposure: int) -> dict:
            return {"id": row["id"], "text": row["text"], "source_file": str(source),
                    "source_row": index, "exposure": exposure}

        kept = [imported(own_path, i, own[i], exposure) for exposure in range(cfg["own_repeats"]) for i in split["train"]["index"]]
        kept += [imported(shared_path, i, row, 0) for i, row in enumerate(shared)]
        validation = [imported(own_path, i, own[i], 0) for i in split["test"]["index"]]
        validation_text = {r["text"] for r in validation}
        assert all(r["text"] not in validation_text for r in kept), "validation text also occurs in training"
        summary = {"author": "PI/OpenAI", "own_rows": len(own), "own_train_unique": len(split["train"]),
                   "own_validation": len(validation), "own_repeats": cfg["own_repeats"], "shared_rows": len(shared),
                   "train_rows": len(kept), "seed": cfg["seed"], "validation_fraction": cfg["validation_fraction"],
                   "validation_scope": "Own documents only; split before repetition. Historical B folds were not retained and are not claimed identical.",
                   "privacy": "Book text unchanged; private output, never use a row/sample dump in external-model context."}
        return kept, validation, summary

    def run(self, rows: list[dict], run: Run) -> tuple[list[dict], list[dict]]:
        kept, validation, summary = self.prepare(run.config)
        folder = self.folder(run)
        write_jsonl(folder / "validation.jsonl", validation)
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return kept, []
