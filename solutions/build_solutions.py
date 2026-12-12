"""Backward-compatible wrapper forwarding to tools/build_notebooks.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    raise SystemExit(subprocess.call([sys.executable, str(root / "tools" / "build_notebooks.py"), *sys.argv[1:]]))
