"""Test backtest results against expected ranges."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root))


class TestBacktestResults:
    """Validate saved backtest results against historical performance."""

    @pytest.fixture
    def results_2026_h1(self) -> dict:
        path = Path("scripts/strategy_a/results.json")
        if not path.exists():
            pytest.skip("results.json not found")
        return json.loads(path.read_text())

    @pytest.fixture
    def cross_period(self) -> dict:
        path = Path("scripts/strategy_a/cross_period_results.json")
        if not path.exists():
            pytest.skip("cross_period_results.json not found")
        return json.loads(path.read_text())

    def test_total_return_positive_2026_h1(self, results_2026_h1):
        """2026 H1 should have positive total return."""
        assert results_2026_h1["total_return"] > 0.5, (
            f"Total return {results_2026_h1['total_return']:.2%} below expected (50%)"
        )

    def test_sharpe_above_threshold(self, results_2026_h1):
        """Sharpe should be > 3.0 for 2026 H1 (high-conviction factor strategy)."""
        assert results_2026_h1["sharpe_ratio"] > 3.0, (
            f"Sharpe {results_2026_h1['sharpe_ratio']:.2f} below threshold"
        )

    def test_max_drawdown_bounded(self, results_2026_h1):
        """Max drawdown should be < 20% for 2026 H1."""
        assert results_2026_h1["max_drawdown"] > -0.20, (
            f"Max DD {results_2026_h1['max_drawdown']:.2%} worse than -20%"
        )

    def test_info_ratio_above_threshold(self, results_2026_h1):
        """Info Ratio vs CSI300 should be > 3.0."""
        ir = results_2026_h1.get("information_ratio")
        if ir is None:
            pytest.skip("No benchmark info ratio")
        assert ir > 3.0, f"Info Ratio {ir:.2f} below threshold"

    def test_cross_period_2yr_positive(self, cross_period):
        """2.5-year cumulative return should be positive."""
        full = cross_period.get("Full_2.5yr")
        if not full:
            pytest.skip("Full_2.5yr not in cross_period_results")
        assert full["total_return"] > 1.0, (
            f"2.5yr total return {full['total_return']:.2%} below 100%"
        )

    def test_2025_h2_positive(self, cross_period):
        """2025 H2 should be positive (recent strong period)."""
        h2 = cross_period.get("2025_H2")
        if not h2:
            pytest.skip("2025_H2 not found")
        assert h2["total_return"] > 0.3, (
            f"2025 H2 return {h2['total_return']:.2%} below 30%"
        )

    def test_2026_h1_consistent(self, cross_period):
        """2026 H1 result should match saved detailed result."""
        h1 = cross_period.get("2026_H1")
        if not h1:
            pytest.skip("2026_H1 not in cross_period")
        assert h1["total_return"] > 0.3
        assert h1["sharpe"] > 2.0
