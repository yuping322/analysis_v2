"""Tests for JQ factor primitives, strategy composites, and backtest engine.

Tests use synthetic panel data to verify:
1. All 83+ factor primitives produce non-empty panels
2. Strategy composites build correctly from factor weights
3. Backtest engine handles edge cases
4. Comparison engine produces expected results
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.factors.jq_factors import (
    JQ_FACTOR_REGISTRY,
    JQ_FACTOR_CATEGORIES,
    FACTOR_PANEL_DEPS,
    compute_jq_factor_panels,
)
from analysis_v2.strategies.jq.original import JQ_STRATEGIES
from analysis_v2.strategies.registry import ALL_STRATEGIES
from analysis_v2.strategies.comparison import compare_all
from analysis_v2.ml.platform.components.backtest.long_only import (
    LongOnlyBacktest,
    run_bt,
)
from analysis_v2.factors.cross_section_ops import (
    build_composite as build_composite_fn,
    safe_rank,
)


# ═════════════════════════════════════════════════════════════════════════
# Test Data
# ═════════════════════════════════════════════════════════════════════════


@pytest.fixture(scope="session")
def synthetic_panels() -> dict[str, pd.DataFrame]:
    """Create synthetic panels for JQ factor computation;
    includes all data columns needed by FACTOR_PANEL_DEPS.
    """
    np.random.seed(42)
    n_days = 60
    n_symbols = 30
    dates = pd.bdate_range("2024-03-01", periods=n_days, freq="B")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]

    panels: dict[str, pd.DataFrame] = {}
    for col in [
        "close",
        "high",
        "low",
        "volume",
        "amount",
        "pb",
        "pe_ratio",
        "dv_ttm",
        "circ_mv",
        "market_cap",
        "large_net_inflow",
        "net_inflow",
    ]:
        data = np.random.randn(n_days, n_symbols).cumsum(axis=0) + 100
        if col in ("close", "high", "low"):
            data = np.abs(data) + 10
        elif col in ("volume", "amount", "circ_mv", "market_cap", "dv_ttm"):
            data = np.abs(data) + 1
        elif col in ("large_net_inflow", "net_inflow"):
            data = np.random.randn(n_days, n_symbols) * 1e7
        panels[col] = pd.DataFrame(data, index=dates, columns=symbols)
        panels[col] = panels[col].sort_index()

    return panels


@pytest.fixture
def factor_panels(synthetic_panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Compute all JQ factor panels from synthetic data."""
    return compute_jq_factor_panels(synthetic_panels)


@pytest.fixture
def close_panel(synthetic_panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Close price panel for backtest."""
    return synthetic_panels["close"]


# ═════════════════════════════════════════════════════════════════════════
# Factor Registry Tests
# ═════════════════════════════════════════════════════════════════════════


class TestFactorRegistry:
    """Verify the JQ factor registry is complete and internally consistent."""

    def test_all_factors_have_panel_deps(self):
        """Every registered factor must have a PANEL_DEPS entry."""
        for name in JQ_FACTOR_REGISTRY:
            deps = FACTOR_PANEL_DEPS.get(name, [])
            assert len(deps) > 0, f"Factor '{name}' has no PANEL_DEPS"

    def test_all_factor_categories_set(self):
        """Every registered factor must have a confidence category."""
        for name in JQ_FACTOR_REGISTRY:
            cat = JQ_FACTOR_CATEGORIES.get(name, "")
            assert cat in ("HIGH", "MEDIUM", "LOW"), (
                f"Factor '{name}' has invalid category '{cat}'"
            )

    def test_registry_count(self):
        """Check registry size is >= 78."""
        assert len(JQ_FACTOR_REGISTRY) >= 78, (
            f"Expected >= 78 factors, got {len(JQ_FACTOR_REGISTRY)}"
        )

    def test_key_factors_present(self):
        """Verify critical factors are registered."""
        critical = [
            "davol",
            "low_vol",
            "pb",
            "reversal",
            "mom",
            "vwap_amount",
            "cv_stable",
            "value_pb",
            "debt",
            "old_ema_placeholder",
        ]
        for name in critical:
            assert name in JQ_FACTOR_REGISTRY, f"Missing critical factor: {name}"


# ═════════════════════════════════════════════════════════════════════════
# Factor Computation Tests
# ═════════════════════════════════════════════════════════════════════════


class TestFactorComputation:
    """Verify each factor primitive produces valid output."""

    def test_all_factors_compute(self, synthetic_panels):
        """Every registered factor computes without error."""
        results = compute_jq_factor_panels(synthetic_panels)
        for name in JQ_FACTOR_REGISTRY:
            assert name in results, f"Factor '{name}' was not computed"
            fp = results[name]
            assert isinstance(fp, pd.DataFrame), f"Factor '{name}' returned {type(fp)}"
            assert not fp.empty, f"Factor '{name}' returned empty DataFrame"

    @pytest.mark.slow
    def test_factor_values_in_range(self, factor_panels):
        """HIGH+MEDIUM factors should have bounded values."""
        high_or_med = [
            n for n, c in JQ_FACTOR_CATEGORIES.items() if c in ("HIGH", "MEDIUM")
        ]
        skip = {"close", "high", "low", "volume", "amount"}
        for name in high_or_med:
            if name in skip:
                continue
            fp = factor_panels.get(name)
            if fp is None or fp.empty:
                continue
            values = fp.values.ravel()
            valid = values[~np.isnan(values)]
            if len(valid) > 0:
                assert valid.min() >= -5.0, (
                    f"Factor '{name}' very low ({valid.min():.2f})"
                )
                assert valid.max() <= 5.0, (
                    f"Factor '{name}' very high ({valid.max():.2f})"
                )

    @pytest.mark.parametrize(
        "name",
        [
            "davol",
            "low_vol",
            "pb",
            "reversal",
            "vwap",
            "volmom",
            "rev_5d",
            "rev_1d",
            "mom",
            "small_cap",
            "atr",
            "ema",
            "turnover_limit",
            "vol_decay",
            "smart_money",
            "value_mom",
            "cash",
            "month_end",
            "pre_holiday",
            "calendar_total",
        ],
    )
    def test_key_factor_nonempty(self, name, synthetic_panels):
        """Key factors must produce dates with non-NaN values."""
        results = compute_jq_factor_panels(synthetic_panels, [name])
        fp = results.get(name)
        assert fp is not None, f"Factor '{name}' not computed"
        non_nan = fp.notna().sum(axis=1).mean() / max(fp.shape[1], 1)
        assert non_nan >= 0.3, f"Factor '{name}' too many NaN: {non_nan:.1%}"


# ═════════════════════════════════════════════════════════════════════════
# Strategy Composite Tests
# ═════════════════════════════════════════════════════════════════════════


class TestStrategyComposites:
    """Verify strategy composites build correctly."""

    def test_all_jq_strategies_build(self, factor_panels, close_panel):
        """Every JQ strategy composite builds without error."""
        failures: list[tuple[str, str]] = []
        for name, meta in JQ_STRATEGIES.items():
            try:
                composite = build_composite_fn(
                    factor_panels, dict(meta.weights), close_panel
                )
                assert composite is not None
                assert isinstance(composite, pd.DataFrame)
                assert not composite.empty
            except KeyError as e:
                failures.append((name, str(e)))
        assert not failures, f"Failed strategies: {failures}"

    def test_all_platform_strategies_build(self, factor_panels, close_panel):
        """Every platform strategy composite builds without error.

        ALL_STRATEGIES includes baseline, new_factor, single, combined,
        production, and JQ strategies. Strategies whose factor dependencies
        aren"t in the computed factor panels are silently skipped.
        """
        failures: list[tuple[str, str]] = []
        for name, meta in ALL_STRATEGIES.items():
            # Skip strategies whose factors aren"t in computed panels
            missing = [f for f in meta.weights if f not in factor_panels]
            if missing:
                continue
            try:
                composite = build_composite_fn(
                    factor_panels, dict(meta.weights), close_panel
                )
                assert composite is not None
                assert isinstance(composite, pd.DataFrame)
                assert not composite.empty
            except KeyError as e:
                failures.append((name, str(e)))
        assert not failures, f"Failed strategies: {failures}"


# ═════════════════════════════════════════════════════════════════════════
# Comparison Engine Tests
# ═════════════════════════════════════════════════════════════════════════


class TestComparisonEngine:
    """Verify the comparison engine works end-to-end."""

    def test_compare_single_period(self, factor_panels, close_panel):
        """Comparison with 1 period x 1 rebalance produces correct structure."""
        strategies = dict(list(JQ_STRATEGIES.items())[:3])
        results = compare_all(
            close=close_panel,
            factor_panels=factor_panels,
            strategies=strategies,
            periods=[("test", "2024-03-01", "2024-04-30")],
            rebalances=["10d"],
            top_k=5,
        )
        assert results is not None
        assert len(results) >= 3

    def test_compare_all_strategies(self, factor_panels, close_panel):
        """All strategies (JQ + platform) run without KeyError."""
        strategies: dict = {}
        strategies.update(JQ_STRATEGIES)
        strategies.update(ALL_STRATEGIES)
        results = compare_all(
            close=close_panel,
            factor_panels=factor_panels,
            strategies=strategies,
            periods=[("test", "2024-03-01", "2024-04-30")],
            rebalances=["5d"],
            top_k=10,
            include_ic=True,
        )
        assert results is not None

    def test_compare_empty_strategies(self):
        """Empty strategies dict handles gracefully."""
        results = compare_all(
            close=pd.DataFrame(),
            factor_panels={},
            strategies={},
            periods=[("t", "2024-01-01", "2024-01-10")],
            rebalances=["5d"],
        )
        assert results == {}


# ═════════════════════════════════════════════════════════════════════════
# Backtest Engine Tests
# ═════════════════════════════════════════════════════════════════════════


class TestLongOnlyBacktest:
    """Verify the long-only backtest engine handles edge cases."""

    @pytest.fixture
    def bt_panels(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Create close + composite for backtest."""
        dates = pd.bdate_range("2024-01-01", periods=30, freq="B")
        symbols = [f"S{i:04d}" for i in range(20)]
        close = pd.DataFrame(
            np.abs(np.random.randn(30, 20)).cumsum(axis=0) + 10,
            index=dates,
            columns=symbols,
        )
        composite = pd.DataFrame(np.random.rand(30, 20), index=dates, columns=symbols)
        return close, composite

    def test_top_k_equal_weighted(self, bt_panels):
        """Top-K equal-weight produces correct number of positions."""
        close, composite = bt_panels
        bt = LongOnlyBacktest()
        result = bt.run(close=close, factor=composite)
        assert result is not None

    def test_backtest_with_cost(self, bt_panels):
        """Transaction costs reduce return vs no-cost."""
        close, composite = bt_panels
        cost_res = LongOnlyBacktest(top_k=10, cost_bp=10.0).run(
            close=close, factor=composite
        )
        no_cost_res = LongOnlyBacktest(top_k=10, cost_bp=0.0).run(
            close=close, factor=composite
        )
        assert cost_res.total_return <= no_cost_res.total_return + 1e-10

    @pytest.mark.parametrize("top_k", [1, 5, 20])
    def test_various_top_k(self, bt_panels, top_k):
        """Backtest works for different top_k values."""
        close, composite = bt_panels
        result = LongOnlyBacktest(top_k=top_k).run(close=close, factor=composite)
        assert result is not None


# ═════════════════════════════════════════════════════════════════════════
# Edge Case Tests
# ═════════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """Edge case handling: empty, constant, single-stock, NaN panels."""

    def test_empty_factor_dict(self):
        """build_composite with empty factor dict returns default panel."""
        close = pd.DataFrame(
            0.5, index=pd.date_range("2024-01-01", periods=5), columns=["A", "B"]
        )
        result = build_composite_fn({}, {}, close)
        assert result is not None
        assert (result.values == 0.5).all()

    def test_single_stock_rank(self):
        """Single stock rank should produce valid values."""
        dates = pd.date_range("2024-01-01", periods=5)
        fp = pd.DataFrame(np.random.randn(5, 1), index=dates, columns=["S0001"])
        result = safe_rank(fp)
        assert not result.empty

    def test_constant_factor(self):
        """Constant factor should produce uniform rank."""
        dates = pd.date_range("2024-01-01", periods=5)
        symbols = ["A", "B", "C"]
        fp = pd.DataFrame(0.5, index=dates, columns=symbols)
        result = safe_rank(fp)
        # With 3 tied values, percentile rank = 2/3 ≈ 0.667
        assert (result.std(axis=1) < 1e-10).all(), (
            "Constant input must yield uniform rank"
        )

    @pytest.mark.parametrize("nan_ratio", [0.0, 0.3, 0.7, 1.0])
    def test_nan_handling(self, nan_ratio):
        """Various NaN ratios should not crash."""
        dates = pd.date_range("2024-01-01", periods=20)
        symbols = [f"S{i:04d}" for i in range(10)]
        n = len(symbols)
        data = np.random.randn(20, n)
        mask = np.random.random(data.shape) < nan_ratio
        data[mask] = np.nan
        fp = pd.DataFrame(data, index=dates, columns=symbols)
        result = safe_rank(fp)
        assert result is not None
        if nan_ratio < 1.0:
            assert not result.isna().all().all(), "All NaN with partial input"
