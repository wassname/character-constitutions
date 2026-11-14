"""Import private shared books once and repeat own training documents, with validation kept separate. -- PI/OpenAI"""
import argparse
from pathlib import Path

from charcon.data.pipe import Run
from charcon.data.shared_documents import ImportSharedDocuments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("own", type=Path)
    parser.add_argument("slug")
    parser.add_argument("--version", required=True)
    parser.add_argument("--shared", type=Path, default=Path(".local/corpora/shared_v1/chunks.jsonl"))
    parser.add_argument("--own-repeats", type=int, default=2)
    parser.add_argument("--validation-fraction", type=float, default=.02)
    parser.add_argument("--shared-validation-fraction", type=float, default=0, help="Hold out shared rows separately before training")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run = Run(args.version, args.slug, {"own": str(args.own), "shared": str(args.shared),
              "own_repeats": args.own_repeats, "validation_fraction": args.validation_fraction,
              "shared_validation_fraction": args.shared_validation_fraction, "seed": args.seed},
              data=Path(".local/corpora"))
    step = ImportSharedDocuments()
    step([], run)
    folder = step.folder(run)
    assert (folder / "validation.jsonl").is_file()
    print((folder / "summary.json").read_text())


if __name__ == "__main__":
    main()
