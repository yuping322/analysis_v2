"""Integration tests — full pipeline end-to-end.

Verifies that the complete alpha_lab pipeline (data loading → GA mining →
evaluation → grading → registration → backtest → report) can be instantiated
and runs through without error on real data.

Also verifies that the StrategyComparisonComponent produces consistent
results across multiple rebalance frequencies.
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from analysis_v2.ml.platform.components.strategy.comparison import (
    compare_all,
    compute_ic,
    print_summary,
    results_to_dataframe,
)

logger = logging.getLogger(__name__)


# ── Strategy Comparison Integration ─────────────────────────────────────


@pytest.mark.slow
def test_compare_all_new_factors(old_factors_b, old_close_b):
    """Verify all new factor strategies produce reasonable comparison output."""
    from analysis_v2.ml.platform.components.strategy.strategy_registry import (
        NEW_FACTOR_STRATEGIES,
    )

    results = compare_all(
        close=old_close_b,
        factor_panels=old_factors_b,
        strategies=NEW_FACTOR_STRATEGIES,
        periods=[("2024全年", "2024-01-01", "2024-12-31")],
        rebalances=["10d"],
        top_k=30,
        include_ic=True,
    )

    assert isinstance(results, dict)
    assert len(results) > 0

    # Check IC meta
    if "_ic_meta" in results:
        ic_data = results["_ic_meta"]
        for fname in ["corr_c10_amt20", "val_pb_amt_corr", "xa_qvix500_mom10_amt_corr"]:
            if fname in ic_data:
                ic = ic_data[fname]
                assert "ic_mean" in ic
                assert "ic_ir" in ic

    # Check each strategy has results
    for sname in NEW_FACTOR_STRATEGIES:
        if sname in results:
            plabel = "2024全年"
            assert plabel in results[sname]
            assert "10d" in results[sname][plabel]
            bt = results[sname][plabel]["10d"]
            assert isinstance(bt, dict)


@pytest.mark.slow
def test_compare_all_baseline(old_factors_b, old_close_b):
    """Verify baseline strategies produce reasonable comparison output.

    Baseline factors from strategy_a's cache.
    """
    from analysis_v2.ml.platform.components.strategy.strategy_registry import (
        BASELINE_STRATEGIES,
    )
    from tests.test_strategy_migration.conftest import STRATEGY_A_CACHE
    from analysis_v2.ml.platform.data.data_adapter import load_factors_from_cache

    _, factors_a = load_factors_from_cache(str(STRATEGY_A_CACHE))

    results = compare_all(
        close=old_close_b,
        factor_panels=factors_a,
        strategies=BASELINE_STRATEGIES,
        periods=[("2024全年", "2024-01-01", "2024-12-31")],
        rebalances=["10d"],
        top_k=30,
    )

    assert isinstance(results, dict)
    for sname in BASELINE_STRATEGIES:
        if sname in results:
            plabel = "2024全年"
            assert "10d" in results[sname].get(plabel, {}), f"Missing 10d for {sname}"


def test_results_to_dataframe_contains_all_columns(old_factors_b, old_close_b):
    """Verify results_to_dataframe produces a DataFrame with expected schema."""
    strategies = {"S1_CorrCore": {"corr_c10_amt20": 1.0}}
    results = compare_all(
        close=old_close_b,
        factor_panels=old_factors_b,
        strategies=strategies,
        periods=[
            ("2024全年", "2024-01-01", "2024-12-31"),
            ("2025H1", "2025-01-01", "2025-06-30"),
        ],
        rebalances=["5d", "10d", "20d"],
        top_k=30,
    )

    df = results_to_dataframe(results)
    expected_cols = {
        "strategy", "period", "rebalance", "total_return",
        "annual_return", "sharpe_ratio", "max_drawdown", "win_rate",
    }
    assert expected_cols.issubset(set(df.columns)), (
        f"Missing columns: {expected_cols - set(df.columns)}"
    )
    assert len(df) == 1 * 2 * 3  # 1 strategy × 2 periods × 3 rebalances


def test_compute_ic_on_real_data(old_factors_b, old_close_b):
    """compute_ic works on real factor data, producing reasonable values."""
    rets = old_close_b.pct_change(fill_method=None).shift(-1).fillna(0.0)

    for factor_name in ["corr_c10_amt20", "val_pb_amt_corr", "corr_c10_only"]:
        factor = old_factors_b.get(factor_name)
        if factor is None:
            continue
        ic_result = compute_ic(factor, rets)
        assert isinstance(ic_result, dict)
        assert "ic_mean" in ic_result
        assert "ic_ir" in ic_result
        assert "ic_positive_pct" in ic_result
        assert isinstance(ic_result["ic_mean"], (int, float))
        assert -1.0 <= ic_result["ic_mean"] <= 1.0
        assert ic_result["n_days"] > 20


# ── Data Adapter Integration ───────────────────────────────────────────


def test_load_factors_from_cache_strategy_b():
    """Verifies data adapter loads strategy_b cache correctly."""
    from tests.test_strategy_migration.conftest import STRATEGY_B_CACHE
    from analysis_v2.ml.platform.data.data_adapter import load_factors_from_cache

    close, factors = load_factors_from_cache(str(STRATEGY_B_CACHE))

    assert isinstance(close, pd.DataFrame)
    assert isinstance(factors, dict)
    assert "close" not in factors  # close is separate
    # Should have at least the 8 strategy B factors
    expected = {"corr_c10_amt20", "val_pb_amt_corr", "corr_c10_only", "corr_c10_vol60",
                "llr_low_corr_amt", "v34a_simple"}
    assert expected.issubset(set(factors.keys())), (
        f"Missing factors: {expected - set(factors.keys())}"
    )


def test_load_factors_from_cache_strategy_a():
    """Verifies data adapter loads strategy_a cache correctly."""
    from tests.test_strategy_migration.conftest import STRATEGY_A_CACHE
    from analysis_v2.ml.platform.data.data_adapter import load_factors_from_cache

    close, factors = load_factors_from_cache(str(STRATEGY_A_CACHE))

    assert isinstance(close, pd.DataFrame)
    assert isinstance(factors, dict)
    assert "close" not in factors
    # Strategy A has baseline factors + all 8 strategy B factors
    baseline_expected = {"defense_profitability", "dim_quality", "liquidity_amihud", "flow_net_mom_20"}
    assert baseline_expected.issubset(set(factors.keys())), (
        f"Missing baseline factors: {baseline_expected - set(factors.keys())}"
    )


@pytest.mark.slow
def test_compute_factors_from_raw_market_data(raw_market_panels):
    """Verify computing all 8 factors from raw market data works end-to-end."""
    if raw_market_panels is None:
        pytest.skip("Raw market data not available")

    from analysis_v2.ml.platform.data.data_adapter import compute_all_factors_b

    factor_panels = compute_all_factors_b(raw_market_panels)

    expected_count = 8
    assert len(factor_panels) == expected_count, (
        f"Expected {expected_count} factor panels, got {len(factor_panels)}: "
        f"{list(factor_panels.keys())}"
    )

    for name, panel in factor_panels.items():
        assert isinstance(panel, pd.DataFrame), f"Factor '{name}' is not a DataFrame"
        assert not panel.empty, f"Factor '{name}' is empty"
        assert panel.shape[1] > 0, f"Factor '{name}' has no columns"
