"""Test backtest results against expected ranges — uses final_verified_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

project_root = Path(__file__).resolve().parent.parent.parent.parent
RESULT_DIR = project_root / "scripts/strategy_a/results"


class TestBacktestResults:
    """Validate saved backtest results against historical performance."""

    @pytest.fixture
    def final_results(self) -> dict:
        path = RESULT_DIR / "final_verified_results.json"
        if not path.exists():
            pytest.skip("final_verified_results.json not found")
        return json.loads(path.read_text())

    def test_top_strategies_exist(self, final_results):
        """Top strategies should be listed."""
        assert "top_strategies" in final_results
        assert len(final_results["top_strategies"]) > 0

    def test_s8_all_periods_positive(self, final_results):
        """S8_GrowthDefense should have positive returns in all periods."""
        for s in final_results["top_strategies"]:
            if s["name"] == "S8_GrowthDefense_k30":
                for period, data in s["periods"].items():
                    assert data["ret"] > 0, (
                        f"S8 {period} return {data['ret']:.2%} not positive"
                    )
                return
        pytest.skip("S8_GrowthDefense_k30 not in results")

    def test_s8_2026_h1_sharpe_above_threshold(self, final_results):
        """2026 H1 Sharpe should be > 0.8 (lower bound after leak fix)."""
        for s in final_results["top_strategies"]:
            if s["name"] == "S8_GrowthDefense_k30":
                sharpe = s["periods"]["2026H1"]["sharpe"]
                assert sharpe > 0.8, (
                    f"S8 2026H1 Sharpe {sharpe:.2f} below threshold"
                )
                return
        pytest.skip("S8_GrowthDefense_k30 not in results")

    def test_max_drawdown_bounded(self, final_results):
        """Max drawdown should be < 35% for all periods."""
        for s in final_results["top_strategies"]:
            if s["name"] == "S8_GrowthDefense_k30":
                for period, data in s["periods"].items():
                    assert data["mdd"] > -0.35, (
                        f"S8 {period} MaxDD {data['mdd']:.2%} worse than -35%"
                    )
                return
        pytest.skip("S8_GrowthDefense_k30 not in results")

    def test_oos_all_positive(self, final_results):
        """At least one strategy should have all OOS periods positive."""
        positives = [s for s in final_results["top_strategies"]
                     if s.get("oos_all_positive")]
        assert len(positives) >= 1, "No strategy has all OOS periods positive"
