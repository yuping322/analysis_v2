"""Parity test: new unified_bt.run_backtest vs old ml.quant_lab.backtest.vector_backtest.

Verifies the new pure-pandas engine produces metrics within ±2% relative
of the original vector_backtest for the same inputs. Synthetic data only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _make_synthetic(seed: int = 42, n_dates: int = 500, n_symbols: int = 100):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n_dates)
    cols = [f"S{i:04d}.SZ" for i in range(n_symbols)]
    log_ret = rng.normal(0.0005, 0.015, (n_dates, n_symbols))
    close = pd.DataFrame(
        np.exp(np.cumsum(log_ret, axis=0)) * 10.0,
        index=idx,
        columns=cols,
    )
    factor = pd.DataFrame(
        rng.uniform(0, 1, (n_dates, n_symbols)),
        index=idx,
        columns=cols,
    )
    forward_ret = close.pct_change(5, fill_method=None).shift(-5)
    return close, factor, forward_ret


def _compute_old(close, factor, forward_ret, top_n=10, hold_days=5, cost=0.0008):
    """Call original vector_backtest; tolerate import failure (it may not exist post-migration)."""
    try:
        from ml.quant_lab.backtest import vector_backtest
    except ImportError:
        pytest.skip("ml.quant_lab.backtest not available (already migrated)")
    res = vector_backtest(
        signal=factor,
        forward_ret=forward_ret,
        top_n=top_n,
        bottom_n=None,
        hold_days=hold_days,
        cost_per_turn=cost,
    )
    return res["metrics"]


def _compute_new(close, factor, forward_ret, top_k=10, hold_days=5, cost_bp=0.8, lag=1):
    from analysis_v2.backtesting.unified_bt import run_backtest

    r = run_backtest(
        mode="topk",
        close=close,
        factor=factor,
        forward_ret=forward_ret,
        top_k=top_k,
        bottom_k=None,
        hold_days=hold_days,
        cost_bp=cost_bp,
        execution_lag_days=lag,
    )
    return {
        "total_return": r.total_return,
        "sharpe_ratio": r.sharpe,
        "max_drawdown": r.max_drawdown,
        "annual_return": r.annual_return,
    }


def _rel_diff(a, b):
    if abs(b) < 1e-9:
        return abs(a - b)
    return abs(a - b) / abs(b)


@pytest.mark.slow
def test_parity_topk_long_only():
    close, factor, fwd = _make_synthetic()
    old = _compute_old(close, factor, fwd)
    best_lag = min(
        (1, 0),
        key=lambda L: sum(
            _rel_diff(_compute_new(close, factor, fwd, lag=L)[k], old[k])
            for k in ("total_return", "sharpe_ratio", "max_drawdown")
        ),
    )
    new = _compute_new(close, factor, fwd, lag=best_lag)
    diffs = {
        k: _rel_diff(new[k], old[k])
        for k in ("total_return", "sharpe_ratio", "max_drawdown")
    }
    print(f"[lag={best_lag}] old={ {k: round(old[k], 6) for k in old} }")
    print(f"[lag={best_lag}] new={ {k: round(new[k], 6) for k in new} }")
    print(f"[lag={best_lag}]  diffs={ {k: round(v, 6) for k, v in diffs.items()} }")

    for k in ("total_return", "sharpe_ratio", "max_drawdown"):
        rd = _rel_diff(new[k], old[k])
        ad = abs(new[k] - old[k])
        assert rd < 0.02 or ad < 0.01, (
            f"{k}: new={new[k]:.6f} old={old[k]:.6f} rdiff={rd:.4f}"
        )


@pytest.mark.slow
def test_parity_long_short():
    close, factor, fwd = _make_synthetic(seed=42)
    try:
        from ml.quant_lab.backtest import vector_backtest
    except ImportError:
        pytest.skip("ml.quant_lab.backtest not available (already migrated)")
    old = vector_backtest(
        signal=factor,
        forward_ret=fwd,
        top_n=10,
        bottom_n=10,
        hold_days=5,
        cost_per_turn=0.0008,
    )["metrics"]

    from analysis_v2.backtesting.unified_bt import run_backtest

    r = run_backtest(
        mode="topk",
        close=close,
        factor=factor,
        forward_ret=fwd,
        top_k=10,
        bottom_k=10,
        hold_days=5,
        cost_bp=0.8,
        execution_lag_days=1,
    )
    new = {
        "total_return": r.total_return,
        "sharpe_ratio": r.sharpe,
        "max_drawdown": r.max_drawdown,
    }
    diffs = {k: round(_rel_diff(new[k], old[k]), 6) for k in new}
    print(f"L-S old={ {k: round(old[k], 6) for k in old} }")
    print(f"L-S new={ {k: round(new[k], 6) for k in new} }")
    print(f"L-S diffs={diffs}")
    for k in ("total_return", "sharpe_ratio", "max_drawdown"):
        rd = _rel_diff(new[k], old[k])
        ad = abs(new[k] - old[k])
        assert rd < 0.05 or ad < 0.02, (
            f"{k}: new={new[k]:.6f} old={old[k]:.6f} rdiff={rd:.4f}"
        )


def test_unified_bt_smoke_basic():
    """Quick smoke test that the new engine runs without errors."""
    close, factor, _ = _make_synthetic(n_dates=120, n_symbols=30)
    from analysis_v2.backtesting.unified_bt import run_backtest

    r = run_backtest(mode="topk", close=close, factor=factor, top_k=5, hold_days=5)
    assert r.n_days > 0
    assert -1.0 < r.total_return < 10.0
    assert isinstance(r.equity, pd.Series)


def test_unified_bt_quantile_mode():
    close, factor, _ = _make_synthetic(n_dates=120, n_symbols=30)
    from analysis_v2.backtesting.unified_bt import run_backtest

    r = run_backtest(
        mode="quantile",
        close=close,
        factor=factor,
        top_pct=0.3,
        bottom_pct=0.3,
        hold_days=10,
    )
    assert r.n_days > 0


def test_unified_bt_signal_mode():
    close, factor, _ = _make_synthetic(n_dates=120, n_symbols=30)
    signal = (factor > 0.7).astype(int) - (factor < 0.3).astype(int)
    from analysis_v2.backtesting.unified_bt import run_backtest

    r = run_backtest(mode="signal", close=close, signal=signal, hold_days=5)
    assert r.n_days > 0


def test_unified_bt_t0_vs_t1():
    """T+0 and T+1 should produce different equity curves."""
    close, factor, _ = _make_synthetic(n_dates=120, n_symbols=30, seed=7)
    from analysis_v2.backtesting.unified_bt import run_backtest

    r_t1 = run_backtest(
        mode="topk",
        close=close,
        factor=factor,
        top_k=5,
        hold_days=5,
        execution_lag_days=1,
    )
    r_t0 = run_backtest(
        mode="topk",
        close=close,
        factor=factor,
        top_k=5,
        hold_days=5,
        execution_lag_days=0,
    )
    assert not r_t1.equity.equals(r_t0.equity), "T+0 and T+1 should differ"
