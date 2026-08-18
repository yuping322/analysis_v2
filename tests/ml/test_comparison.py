"""Tests for StrategyComparisonComponent and related comparison utilities.

Verifies multi-strategy × multi-period comparison pipeline with synthetic data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies.comparison import (
    StrategyComparisonComponent,
    compare_all,
    compute_ic,
    compute_returns_panel,
    print_summary,
    resolve_strategy_weights,
    results_to_dataframe,
)
from analysis_v2.strategies.registry import (
    ALL_STRATEGIES,
    BT_PERIODS,
    get_weights,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def panels() -> dict:
    """Synthetic data: 20 stocks × 252 days for comparison tests."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=252, freq="B")
    stocks = [f"S{i:04d}" for i in range(20)]

    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(np.random.normal(0, 0.02, (252, 20)), axis=0)),
        index=dates,
        columns=stocks,
    )
    # Create 4 synthetic factors
    factors = {}
    for i, fname in enumerate(["f_momentum", "f_quality", "f_value", "f_liquidity"]):
        factors[fname] = pd.DataFrame(
            np.random.normal(0, 1, (252, 20)) + 0.1 * i,  # slight signal
            index=dates,
            columns=stocks,
        )
    return {"close": close, "factors": factors}


# ── Tests: compute_returns_panel ──────────────────────────────────────────────


class TestComputeReturnsPanel:
    """Compute forward-return panel from close prices."""

    def test_basic_5d(self, panels):
        returns = compute_returns_panel(panels["close"], shift=-5)
        assert isinstance(returns, pd.DataFrame)
        assert returns.shape == panels["close"].shape
        assert not returns.isna().all().all()

    def test_horizon_1(self, panels):
        returns = compute_returns_panel(panels["close"], shift=-1)
        assert isinstance(returns, pd.DataFrame)

    def test_horizon_20(self, panels):
        returns = compute_returns_panel(panels["close"], shift=-20)
        assert isinstance(returns, pd.DataFrame)

    def test_uses_forward_return_not_reciprocal(self):
        close = pd.DataFrame(
            {"A": [100.0, 110.0]},
            index=pd.date_range("2024-01-01", periods=2),
        )
        returns = compute_returns_panel(close, shift=-1)
        assert returns.iloc[0, 0] == pytest.approx(0.10)
        assert pd.isna(returns.iloc[1, 0])


# ── Tests: compute_ic ─────────────────────────────────────────────────────────


class TestComputeIC:
    """Compute IC between factor and forward returns."""

    def test_basic(self, panels):
        returns = compute_returns_panel(panels["close"], shift=-5)
        factor = panels["factors"]["f_momentum"]
        ic_metrics = compute_ic(factor, returns)
        assert isinstance(ic_metrics, dict)
        assert ic_metrics["n_days"] > 0
        assert -1.0 <= ic_metrics["ic_mean"] <= 1.0

    def test_ic_range(self, panels):
        returns = compute_returns_panel(panels["close"], shift=-5)
        factor = panels["factors"]["f_momentum"]
        ic_metrics = compute_ic(factor, returns)
        # IC should be in [-1, 1]
        assert -1.0 <= ic_metrics["ic_mean"] <= 1.0
        assert ic_metrics["ic_std"] >= 0.0

    def test_nan_factor(self, panels):
        returns = compute_returns_panel(panels["close"], shift=-5)
        nan_factor = pd.DataFrame(
            np.nan, index=panels["close"].index, columns=panels["close"].columns
        )
        ic_metrics = compute_ic(nan_factor, returns)
        # All-NaN factor should produce 0 n_days (no valid common data)
        assert ic_metrics["n_days"] == 0
        assert ic_metrics["ic_mean"] == 0.0


# ── Tests: compare_all ────────────────────────────────────────────────────────


class TestCompareAll:
    """Multi-strategy × multi-period comparison."""

    def test_basic_comparison(self, panels):
        """Run a basic multi-strategy comparison."""
        strategies = {
            "S_Momentum": {"f_momentum": 1.0},
            "S_Mix": {"f_momentum": 0.5, "f_quality": 0.5},
        }
        results = compare_all(
            close=panels["close"],
            factor_panels=panels["factors"],
            strategies=strategies,
            periods=[("2024H1", "2024-01-01", "2024-06-30")],
            rebalances=["weekly", "10d"],
            top_k=10,
            include_ic=True,
        )
        assert isinstance(results, dict)
        assert "S_Momentum" in results
        assert "S_Mix" in results

    def test_returns_in_results(self, panels):
        strategies = {"S_Mom": {"f_momentum": 1.0}}
        results = compare_all(
            close=panels["close"],
            factor_panels=panels["factors"],
            strategies=strategies,
            periods=[("H1", "2024-01-01", "2024-06-30")],
            rebalances=["10d"],
            top_k=10,
            include_ic=True,
        )
        # Check metrics dicts in results
        for sname, periods_dict in results.items():
            if sname.startswith("_"):
                continue
            for _plabel, rebalance_dict in periods_dict.items():
                for _rebalance, metrics in rebalance_dict.items():
                    assert "total_return" in metrics
                    assert "sharpe_ratio" in metrics

    def test_all_periods(self, panels):
        """Use all BT_PERIODS from strategy_registry (subset for speed)."""
        strategies = {"S_Mom": {"f_momentum": 1.0}}
        results = compare_all(
            close=panels["close"],
            factor_panels=panels["factors"],
            strategies=strategies,
            periods=BT_PERIODS[:1],  # just first (data only covers 2024)
            rebalances=["10d"],
            top_k=10,
            include_ic=False,
        )
        for sname, periods_dict in results.items():
            if sname.startswith("_"):
                continue
            for plabel in [BT_PERIODS[0][0]]:
                assert plabel in periods_dict, f"{plabel} not in results for {sname}"

    def test_empty_period_keeps_stable_result_shape(self, panels):
        results = compare_all(
            close=panels["close"],
            factor_panels=panels["factors"],
            strategies={"S_Mom": {"f_momentum": 1.0}},
            periods=[("future", "2099-01-01", "2099-12-31")],
            rebalances=["10d"],
            top_k=10,
        )

        metrics = results["S_Mom"]["future"]["10d"]
        assert metrics["status"] == "no_data"
        assert metrics["n_days"] == 0


# ── Tests: results_to_dataframe ──────────────────────────────────────────────


class TestResultsToDataframe:
    """Convert comparison results dict to flat DataFrame."""

    def test_basic_conversion(self, panels):
        strategies = {"S_Mom": {"f_momentum": 1.0}}
        results = compare_all(
            close=panels["close"],
            factor_panels=panels["factors"],
            strategies=strategies,
            periods=[("H1", "2024-01-01", "2024-06-30")],
            rebalances=["10d"],
            top_k=10,
        )
        df = results_to_dataframe(results)
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert "strategy" in df.columns
        assert "period" in df.columns
        assert "total_return" in df.columns

    def test_empty_results(self):
        df = results_to_dataframe({})
        assert isinstance(df, pd.DataFrame)
        assert df.empty


# ── Tests: resolve_strategy_weights ──────────────────────────────────────────


class TestResolveStrategyWeights:
    """Resolve strategy weights from various input formats."""

    def test_default_returns_all(self):
        weights = resolve_strategy_weights(None)
        assert isinstance(weights, dict)
        assert len(weights) > 0

    def test_with_strategy_names(self):
        weights = resolve_strategy_weights(
            {"S4_Composite": {"f1": 1.0}, "S1_CorrCore": {"f2": 1.0}}
        )
        assert "S4_Composite" in weights
        assert "S1_CorrCore" in weights

    def test_with_dict(self):
        custom = {"MyStrategy": {"f1": 1.0}}
        weights = resolve_strategy_weights(custom)
        assert weights == custom


# ── Tests: StrategyComparisonComponent ────────────────────────────────────────


class TestStrategyComparisonComponent:
    """Test the ComponentBase wrapper."""

    def test_component_metadata(self):
        component = StrategyComparisonComponent(top_k=20)
        assert component.meta.name == "strategy_comparison"
        assert component.meta.category == "strategy"

    def test_component_with_ctx(self, panels):
        """Component runs via MockContext."""

        class _MockContext:
            def __init__(self, close, factor_panels=None, strategies=None):
                self._close = close
                self._metadata = {
                    "factor_panels": factor_panels or {},
                    "strategies": strategies,
                }

            def panel(self, name: str):
                if name == "close_panel":
                    return self._close
                raise KeyError(name)

            @property
            def metadata(self):
                return self._metadata

        component = StrategyComparisonComponent(top_k=10, rebalances=["weekly"])
        ctx = _MockContext(
            close=panels["close"],
            factor_panels=panels["factors"],
            strategies=resolve_strategy_weights({"S_Mom": {"f_momentum": 1.0}}),
        )
        result_df = component(ctx)
        assert isinstance(result_df, pd.DataFrame)
        # The comparison should produce a non-empty DataFrame
        assert not result_df.empty

    def test_component_empty_missing_close(self):
        """Component with no close_panel returns empty DataFrame."""

        class _EmptyContext:
            def __init__(self):
                self._metadata = {}

            def panel(self, name: str):
                raise KeyError(name)

            @property
            def metadata(self):
                return self._metadata

        component = StrategyComparisonComponent(top_k=10)
        ctx = _EmptyContext()
        result = component(ctx)
        assert isinstance(result, pd.DataFrame)
        # Should be empty since close_panel is missing
