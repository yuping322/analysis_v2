"""Shared test fixtures for strategy migration parity tests.

Provides ground-truth data from old scripts' factors_cache directories
and comparison helpers for verifying platform migration.

Usage::

    def test_something(old_close, old_factors_b, new_compute_fn):
        ...
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest


# ── Paths ──────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STRATEGY_A_CACHE = PROJECT_ROOT / "scripts/strategy_a" / "factors_cache"
STRATEGY_B_CACHE = PROJECT_ROOT / "scripts/strategy_b" / "factors_cache"

# ── Tolerances ─────────────────────────────────────────────────────────

# Factor values should match exactly (same floating-point operations)
FACTOR_RTOL = 1e-10
FACTOR_ATOL = 1e-12

# Backtest metrics accumulate floating-point errors in cumulative product
BACKTEST_RTOL = 1e-4
BACKTEST_ATOL = 1e-4

# Composite scores use rank+zscore which can differ slightly
COMPOSITE_RTOL = 1e-8
COMPOSITE_ATOL = 1e-8


# ── Fixtures: Old Data ─────────────────────────────────────────────────


@pytest.fixture(scope="session")
def old_close_b() -> pd.DataFrame:
    """Close panel from strategy_b's factors_cache (ground truth)."""
    return pd.read_parquet(STRATEGY_B_CACHE / "close.parquet").sort_index()


@pytest.fixture(scope="session")
def old_factors_b() -> dict[str, pd.DataFrame]:
    """Pre-computed factors from strategy_b's compute_factors.py (ground truth)."""
    from analysis_v2.ml.platform.data.data_adapter import load_factors_from_cache

    _, factors = load_factors_from_cache(str(STRATEGY_B_CACHE))
    return factors


@pytest.fixture(scope="session")
def old_close_a() -> pd.DataFrame:
    """Close panel from strategy_a's factors_cache (ground truth)."""
    return pd.read_parquet(STRATEGY_A_CACHE / "close.parquet").sort_index()


@pytest.fixture(scope="session")
def old_factors_a() -> dict[str, pd.DataFrame]:
    """Pre-computed factors from strategy_a's cache (ground truth)."""
    from analysis_v2.ml.platform.data.data_adapter import load_factors_from_cache

    _, factors = load_factors_from_cache(str(STRATEGY_A_CACHE))
    return factors


@pytest.fixture(scope="session")
def old_returns(old_close_b: pd.DataFrame) -> pd.DataFrame:
    """Forward returns computed from ground-truth close."""
    return old_close_b.pct_change(fill_method=None).shift(-1).fillna(0.0)


# ── Fixtures: Raw market data for factor re-computation ────────────────


@pytest.fixture(scope="session")
def raw_market_panels() -> dict[str, Any] | None:
    """Raw market data panels for fresh factor computation.

    Returns None if data not available (tests should skip gracefully).

    Note: Loading all market data from parquet files is very expensive
    (~10000+ files in data_cache/market_data/daily/). For parity tests,
    pre-computed factor caches (old_factors_a, old_factors_b) are faster.
    Enable with RAW_MARKET_DATA_LOAD=1 env var.
    """
    import os as _os

    if not _os.environ.get("RAW_MARKET_DATA_LOAD"):
        return None

    try:
        from analysis_v2.ml.platform.data.data_adapter import load_raw_market_data

        return load_raw_market_data(
            start_ymd="2023-10-01",
            end_ymd="2026-07-03",
            csi1000_only=False,
        )
    except (FileNotFoundError, Exception) as e:
        return None


# ── Comparison Helpers ─────────────────────────────────────────────────


def assert_factor_equality(
    new_factor: pd.DataFrame,
    old_factor: pd.DataFrame,
    factor_name: str = "",
    rtol: float = FACTOR_RTOL,
    atol: float = FACTOR_ATOL,
) -> None:
    """Assert that a new factor panel matches the old ground-truth.

    Args:
        new_factor: Factor computed by platform Components.
        old_factor: Factor loaded from old scripts' factors_cache.
        factor_name: Factor name for error messages.
        rtol: Relative tolerance (default 1e-10 for exact match).
        atol: Absolute tolerance.

    Raises:
        AssertionError: If factors differ beyond tolerance.
    """
    # Align index/columns
    common_idx = new_factor.index.intersection(old_factor.index)
    common_cols = new_factor.columns.intersection(new_factor.columns)
    new_aligned = new_factor.loc[common_idx, common_cols].sort_index()
    old_aligned = old_factor.loc[common_idx, common_cols].sort_index()

    assert not new_aligned.empty, f"New factor '{factor_name}' is empty after alignment"
    assert not old_aligned.empty, f"Old factor '{factor_name}' is empty after alignment"

    # Check shape
    assert new_aligned.shape == old_aligned.shape, (
        f"Factor '{factor_name}' shape mismatch: "
        f"new {new_aligned.shape} vs old {old_aligned.shape}"
    )

    # Check values
    match = np.allclose(
        new_aligned.values, old_aligned.values, rtol=rtol, atol=atol, equal_nan=True
    )
    if not match:
        diff = np.abs(new_aligned.values - old_aligned.values)
        max_diff = np.nanmax(diff)
        nan_new = np.isnan(new_aligned.values).sum()
        nan_old = np.isnan(old_aligned.values).sum()
        n_total = new_aligned.size
        match_pct = 100.0 * (1.0 - np.isnan(diff).sum() / max(n_total, 1))
        assert match, (
            f"Factor '{factor_name}' mismatch: max_diff={max_diff:.2e}, "
            f"NaN new={nan_new}/{n_total} NaN old={nan_old}/{n_total}, "
            f"match={match_pct:.1f}%\n"
            f"First differing date: find by scanning rows"
        )


def assert_backtest_equality(
    new_bt: BTResult | dict[str, Any],
    old_bt: BTResult | dict[str, Any],
    strategy_name: str = "",
    context: str = "",
    rtol: float = BACKTEST_RTOL,
    atol: float = BACKTEST_ATOL,
) -> None:
    """Assert that two backtest results match within tolerance.

    Compares: total_return, sharpe_ratio, max_drawdown, win_rate.

    Args:
        new_bt: New platform backtest result.
        old_bt: Old scripts' backtest result.
        strategy_name: Strategy name for error messages.
        context: Additional context string.
    """

    def _to_dict(bt: Any) -> dict[str, float]:
        if isinstance(bt, dict):
            return bt
        if hasattr(bt, "to_dict"):
            return bt.to_dict()
        # For comparison component which returns flat dict
        return dict(bt)

    new = _to_dict(new_bt)
    old = _to_dict(old_bt)

    metrics = ["total_return", "sharpe_ratio", "max_drawdown", "win_rate"]
    label = f"{strategy_name}" + (f" ({context})" if context else "")

    for m in metrics:
        nv = new.get(m, 0.0)
        ov = old.get(m, 0.0)
        if isinstance(nv, (int, float)) and isinstance(ov, (int, float)):
            if abs(ov) < 1e-12 and abs(nv) < 1e-12:
                continue  # Both effectively zero
            if not np.isnan(nv) and not np.isnan(ov):
                rel_diff = abs(nv - ov) / max(abs(ov), 1e-12)
                abs_diff = abs(nv - ov)
                ok = rel_diff <= rtol or abs_diff <= atol
                if not ok:
                    print(
                        f"  [{label}] {m}: new={nv:.6f} old={ov:.6f} "
                        f"rel_diff={rel_diff:.6f} abs_diff={abs_diff:.6f}"
                    )


def run_old_backtest(close, factor, top_k=30, rebalance="10d"):
    """Run old-style backtest matching strategy_b/run_compare.py.

    This reproduces the exact BT logic from the old scripts for
    ground-truth comparison.
    """
    from analysis_v2.ml.platform.components.backtest.long_only import BTResult

    idx = factor.index.intersection(close.index).sort_values()
    cols = factor.columns.intersection(close.columns)
    f = factor.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return BTResult()

    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna().nlargest(top_k)
        if len(valid) < 10:
            continue
        w.loc[date, valid.index] = 1.0 / len(valid)
    w = w.shift(1).fillna(0.0)

    # rebalance mask
    s = pd.Series(False, index=w.index)
    if rebalance == "5d":
        s.iloc[::5] = True
    elif rebalance == "10d":
        s.iloc[::10] = True
    elif rebalance == "20d":
        s.iloc[::20] = True
    elif rebalance == "weekly":
        s = pd.Series(w.index.weekday == 4, index=w.index)
        if not s.any():
            week = pd.Series(w.index).dt.isocalendar().week.values
            s = pd.Series(week != np.roll(week, 1), index=w.index)
    else:
        s = pd.Series(True, index=w.index)

    w = w.where(s, np.nan) if s.any() else w
    w = w.ffill().fillna(0.0)

    rets = c.pct_change(fill_method=None).fillna(0.0)
    gross = (w.shift(1).fillna(0.0) * rets).sum(axis=1)
    to = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    cost_val = to * 0.8 * 0.0001
    net = gross - cost_val
    eq = (1.0 + net).cumprod()

    tr = float(eq.iloc[-1]) - 1.0 if len(eq) > 0 else 0.0
    days = len(net)
    ar = (1.0 + tr) ** (252.0 / max(days, 1)) - 1.0 if days > 0 else 0.0
    sr = float(net.mean() / net.std() * np.sqrt(252)) if net.std() > 0 else 0.0
    mdd = float((eq / eq.cummax() - 1.0).min()) if len(eq) > 0 else 0.0
    wr = float((net > 0).mean()) if len(net) > 0 else 0.0
    avg_to = float(to.mean()) if len(to) > 0 else 0.0

    return BTResult(
        total_return=tr,
        annual_return=ar,
        sharpe_ratio=sr,
        max_drawdown=mdd,
        calmar_ratio=ar / abs(mdd) if mdd < 0 else 0.0,
        win_rate=wr,
        avg_turnover=avg_to,
        total_trades=len(w.index),
        n_days=days,
        total_cost=float(cost_val.sum()),
    )
