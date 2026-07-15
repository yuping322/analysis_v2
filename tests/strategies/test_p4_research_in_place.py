"""P4 research file gate — improvement I4 §CI 守门.

Verifies the M0a research file exists, is non-trivial, and covers all 26
legacy + ETF strategies. Skipped if the file is the M0-c1 skeleton (until
M0a fills it in).
"""

from __future__ import annotations

from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_PATH = PROJECT_ROOT / "docs" / "refactor" / "strategy_shell_p4_research.md"


def test_p4_research_file_exists() -> None:
    assert RESEARCH_PATH.exists(), (
        f"P4 research file missing: {RESEARCH_PATH}; "
        "M0a must produce this before P4 implementation starts"
    )


def test_p4_research_non_empty() -> None:
    text = RESEARCH_PATH.read_text(encoding="utf-8")
    assert len(text) > 1000, (
        f"P4 research file too short ({len(text)} bytes); "
        "M0a must fill the per-strategy entries"
    )


def test_p4_research_covers_legacy_strategies() -> None:
    text = RESEARCH_PATH.read_text(encoding="utf-8")
    for i in range(1, 20):
        marker = f"strat_{i:02d}"
        assert marker in text, f"strategy {marker} not covered in research file"


def test_p4_research_covers_etf_strategies() -> None:
    text = RESEARCH_PATH.read_text(encoding="utf-8")
    # ETF + rotation strategies
    expected = [
        "etf_rotation",
        "etf_rotation_rsrs_strategy",
        "etf_momentum_gated",
        "etf_kalman_rotation",
        "etf_alpha_two_layer",
        "industry_rotation",
        "hybrid_rotation",
    ]
    for name in expected:
        assert name in text, f"ETF/rotation strategy {name} not covered"


def test_p4_research_has_status_section() -> None:
    text = RESEARCH_PATH.read_text(encoding="utf-8")
    assert "Status" in text or "status" in text, "research file missing Status section"
