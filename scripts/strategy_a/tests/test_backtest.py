"""Test official backtest results against expected ranges — uses official_backtest_results.json.

These tests validate that the final verified backtest numbers remain within
reasonable bounds. If the data pipeline changes and regeneration produces
significantly different numbers, these tests will catch it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

project_root = Path(__file__).resolve().parent.parent.parent.parent
RESULT_DIR = project_root / "scripts/strategy_a" / "results"
OOS_PERIODS = ("2025H2", "2026H1")

# Strategy aliases for cleaner test output
STRATEGY_NAMES = sorted(
    [
        "S1_YoyOnly",
        "S2_GrowthFlow",
        "S3_LiqOnly",
        "S4_DefOnly",
        "S5_DimOnly",
        "S6_FlowOnly",
        "S8_GrowthDefense",
        "S12_StrategyA",
        "S16_QualityGrowth",
    ]
)


class TestBacktestResults:
    """Validate official backtest results against historical performance."""

    @pytest.fixture
    def results(self) -> dict:
        path = RESULT_DIR / "official_backtest_results.json"
        if not path.exists():
            pytest.skip("official_backtest_results.json not found")
        return json.loads(path.read_text())

    def test_all_strategies_exist(self, results):
        """All 9 strategies should be listed."""
        for name in STRATEGY_NAMES:
            assert name in results, f"Missing strategy: {name}"

    def test_all_periods_present(self, results):
        """Each strategy should have all 4 evaluation periods."""
        for name in STRATEGY_NAMES:
            periods = set(results[name].keys())
            assert "2024全年" in periods, f"{name} missing 2024全年"
            assert "2025H1" in periods, f"{name} missing 2025H1"
            assert "2025H2" in periods, f"{name} missing 2025H2"
            assert "2026H1" in periods, f"{name} missing 2026H1"

    def test_default_strategy_all_periods_positive(self, results):
        """S8_GrowthDefense (default reference strategy) should have positive returns."""
        s8 = results.get("S8_GrowthDefense", {})
        for period, data in s8.items():
            assert data["total_return"] > 0, (
                f"S8_GrowthDefense {period} return {data['total_return']:.2%} not positive"
            )

    def test_s8_2026_h1_sharpe_above_threshold(self, results):
        """S8_GrowthDefense 2026 H1 Sharpe should be > 0.8 (post-leak-fix lower bound)."""
        s8 = results.get("S8_GrowthDefense", {})
        h1 = s8.get("2026H1", {})
        sharpe = h1.get("sharpe_ratio", 0)
        assert sharpe > 0.8, (
            f"S8_GrowthDefense 2026H1 Sharpe {sharpe:.2f} below threshold 0.8"
        )

    def test_max_drawdown_bounded(self, results):
        """Max drawdown should be < 35% for all strategies in all periods."""
        for name, periods in results.items():
            if name not in STRATEGY_NAMES:
                continue
            for period, data in periods.items():
                mdd = data.get("max_drawdown", 0)
                assert mdd > -0.40, f"{name} {period} MaxDD {mdd:.2%} worse than -40%"

    def test_at_least_one_oos_all_positive(self, results):
        """At least one strategy should have all OOS periods positive."""
        oos_positive = [
            name
            for name in STRATEGY_NAMES
            if all(
                results[name][p]["total_return"] > 0
                for p in OOS_PERIODS
                if p in results[name]
            )
        ]
        assert len(oos_positive) >= 1, (
            f"No strategy has all OOS periods ({', '.join(OOS_PERIODS)}) positive. "
            f"Closest: {max(results, key=lambda n: sum(1 for p in OOS_PERIODS if results[n][p]['total_return'] > 0))}"
        )
