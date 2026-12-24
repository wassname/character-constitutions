"""Primary entry point for the constitutional grafting pipeline (Composed Method over Deep Modules).

See `src/charcon/main.py` for the one-screen stage DAG (`Anchors >> SynthDocs >> SynthChats >> Train >> Eval`).
Usage: uv run --offline --no-sync python scripts/main.py <slug> [--dry-run] [--config configs/graft/default.yaml]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from charcon.main import main  # noqa: E402

if __name__ == "__main__":
    main()
