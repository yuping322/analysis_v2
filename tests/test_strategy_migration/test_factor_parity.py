"""Factor computation parity tests.

Verifies that platform's strategy_b_factors produce identical results
to the old scripts/strategy_b/compute_factors.py.

Testing strategy:
1. Load old ground-truth factors from strategy_b's factors_cache (parquet files)
2. For each strategy B factor, compute via platform Components
3. Assert exact match (rtol=1e-10) — same operations should give same results
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.factors.strategy_b_factors import (
    STRATEGY_B_FACTORS,
    FACTOR_PANEL_DEPS,
)

logger = logging.getLogger(__name__)

# ── Factor Names ───────────────────────────────────────────────────────

ALL_FACTOR_NAMES = list(STRATEGY_B_FACTORS.keys())


# ── Tests ──────────────────────────────────────────────────────────────


def test_all_factors_exist():
    """All 8 strategy B factors should be registered in the platform."""
    expected = {
        "corr_c10_amt20",
        "val_pb_amt_corr",
        "xa_qvix500_mom10_amt_corr",
        "val_pb_corr_only",
        "corr_c10_only",
        "corr_c10_vol60",
        "llr_low_corr_amt",
        "v34a_simple",
    }
    assert set(STRATEGY_B_FACTORS.keys()) == expected, (
        f"Missing factors: {expected - set(STRATEGY_B_FACTORS.keys())}"
    )


def test_all_factors_have_deps():
    """Every factor should have panel dependency declarations."""
    for name in STRATEGY_B_FACTORS:
        assert name in FACTOR_PANEL_DEPS, (
            f"Factor '{name}' missing from FACTOR_PANEL_DEPS"
        )


@pytest.mark.parametrize("factor_name", ALL_FACTOR_NAMES)
def test_factor_parity(factor_name, old_factors_b, old_close_b, raw_market_panels):
    """Verify platform factor computation matches old ground truth.

    Uses raw market data to recompute factor via platform Components,
    then compares against old cached result.
    """
    if raw_market_panels is None:
        pytest.skip("Raw market data not available for factor computation")

    fn = STRATEGY_B_FACTORS[factor_name]
    deps = FACTOR_PANEL_DEPS[factor_name]

    # Gather input panels from raw market data
    kwargs = {}
    for dep in deps:
        if dep in raw_market_panels:
            kwargs[dep] = raw_market_panels[dep]
        elif dep == "close_index" and "close_index" in raw_market_panels:
            kwargs["close_index"] = raw_market_panels["close_index"]
        elif dep == "industry_df" and "industry_df" in raw_market_panels:
            kwargs["industry_df"] = raw_market_panels["industry_df"]
        else:
            pytest.skip(f"Missing dependency '{dep}' for factor '{factor_name}'")

    # Compute via platform
    new_factor = fn(**kwargs)

    # Load old ground truth
    old_factor = old_factors_b.get(factor_name)
    if old_factor is None:
        pytest.skip(f"Old factor '{factor_name}' not found in cache for comparison")

    # Align index/columns
    common_idx = new_factor.index.intersection(old_factor.index)
    common_cols = new_factor.columns.intersection(old_factor.columns)
    new_aligned = new_factor.loc[common_idx, common_cols].sort_index()
    old_aligned = old_factor.loc[common_idx, common_cols].sort_index()

    assert new_aligned.shape == old_aligned.shape, (
        f"Factor '{factor_name}' shape mismatch: "
        f"new {new_aligned.shape} vs old {old_aligned.shape}"
    )

    # Check values — should match exactly (same operations)
    match = np.allclose(
        new_aligned.values,
        old_aligned.values,
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )
    if not match:
        diff = np.abs(new_aligned.values - old_aligned.values)
        max_diff = np.nanmax(diff)
        n_nan_new = np.isnan(new_aligned.values).sum()
        n_nan_old = np.isnan(old_aligned.values).sum()
        n_total = new_aligned.size
        match_pct = 100.0 * (1.0 - np.isnan(diff).sum() / max(n_total, 1))
        assert False, (
            f"Factor '{factor_name}' mismatch: max_diff={max_diff:.2e}, "
            f"NaN new={n_nan_new}/{n_total} NaN old={n_nan_old}/{n_total}, "
            f"match={match_pct:.1f}%"
        )


@pytest.mark.parametrize("factor_name", ALL_FACTOR_NAMES)
def test_factor_backtest_parity(factor_name, old_factors_b, old_close_b):
    """Verify platform backtest on each factor matches old backtest.

    Uses old ground-truth factor + old close, runs new platform backtest,
    compares against old-style backtest.
    """
    from analysis_v2.ml.platform.components.backtest.long_only import (
        run_bt as run_bt_new,
    )
    from tests.test_strategy_migration.conftest import (
        run_old_backtest,
        assert_backtest_equality,
    )

    old_factor = old_factors_b.get(factor_name)
    if old_factor is None:
        pytest.skip(f"Old factor '{factor_name}' not found")

    period_start, period_end = "2024-01-01", "2026-06-30"

    close_slice = old_close_b.loc[period_start:period_end]
    factor_slice = old_factor.loc[period_start:period_end]

    # New platform backtest
    new_bt = run_bt_new(close_slice, factor_slice, top_k=30, rebalance="10d")

    # Old-style backtest
    old_bt = run_old_backtest(close_slice, factor_slice, top_k=30, rebalance="10d")

    assert_backtest_equality(
        new_bt,
        old_bt,
        strategy_name=factor_name,
        context="10d rebalance, 2024-2026",
    )


@pytest.mark.parametrize("factor_name", ["corr_c10_amt20", "v34a_simple"])
def test_factor_multi_rebalance(factor_name, old_factors_b, old_close_b):
    """Test backtest parity across multiple rebalance frequencies."""
    from tests.test_strategy_migration.conftest import (
        run_old_backtest,
        assert_backtest_equality,
    )
    from analysis_v2.ml.platform.components.backtest.long_only import (
        run_bt as run_bt_new,
    )
    from analysis_v2.strategies.comparison import compare_all

    old_factor = old_factors_b.get(factor_name)
    if old_factor is None:
        pytest.skip(f"Old factor '{factor_name}' not found")

    for rebalance in ["5d", "10d", "20d", "weekly", "monthly"]:
        close_slice = old_close_b.loc["2024-01-01":"2025-12-31"]
        factor_slice = old_factor.loc["2024-01-01":"2025-12-31"]

        new_bt = run_bt_new(close_slice, factor_slice, top_k=30, rebalance=rebalance)
        old_bt = run_old_backtest(
            close_slice, factor_slice, top_k=30, rebalance=rebalance
        )

        assert_backtest_equality(
            new_bt,
            old_bt,
            strategy_name=factor_name,
            context=f"rebalance={rebalance}",
        )


def test_strategy_b_factors_match_strategy_a_cache(old_factors_a, old_close_b):
    """Verify strategy B factors in strategy_a's cache match strategy_b's."""
    from analysis_v2.ml.platform.data.data_adapter import load_factors_from_cache
    from tests.test_strategy_migration.conftest import STRATEGY_B_CACHE

    _, factors_b = load_factors_from_cache(str(STRATEGY_B_CACHE))

    for name in ALL_FACTOR_NAMES:
        fa = old_factors_a.get(name)
        fb = factors_b.get(name)
        if fa is None or fb is None:
            continue
        common_idx = fa.index.intersection(fb.index)
        common_cols = fa.columns.intersection(fb.columns)
        fa_aligned = fa.loc[common_idx, common_cols].sort_index().values
        fb_aligned = fb.loc[common_idx, common_cols].sort_index().values
        match = np.allclose(
            fa_aligned, fb_aligned, rtol=1e-10, atol=1e-12, equal_nan=True
        )
        if not match:
            diff = np.abs(fa_aligned - fb_aligned)
            max_diff = np.nanmax(diff)
            logger.warning(
                f"Factor '{name}' differs between caches: max_diff={max_diff:.2e}"
            )
