"""Shared fixtures and sys.path setup for qsearch parity tests."""

from __future__ import annotations

import sys
from pathlib import Path

# Add repo root so `scripts.parity.check_qsearch_parity` resolves.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
