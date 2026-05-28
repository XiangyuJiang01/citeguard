"""Allow scripts to be executed from the repository root."""

from __future__ import annotations

import sys
from pathlib import Path


def add_repo_root() -> None:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
