"""CLI entry wrapper for smoke, pilot, primary, and resume runs without requiring pip install."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neuro_virtual.cli import main


if __name__ == "__main__":
    sys.exit(main())
