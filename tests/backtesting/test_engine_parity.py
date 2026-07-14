"""Golden-master regression snapshots for the backtest execution engines.

Phase 0 of the backtest-execution-core consolidation (see
docs/adr/0005-backtest-execution-core-consolidation.md). Each engine's
current numeric output on a fixed synthetic panel is frozen here so that
later phases (cost-model unification, execution-core extraction) can be
checked against a concrete before/after diff instead of vibes.

This is deliberately NOT a cross-engine equivalence test: before ADR-0005,
the engines disagree on turnover convention (unified_bt / daily_engine halve
turnover; run_strategy_backtest / long_only do not) and on cost formula
(unified_bt charges roughly half of run_strategy_backtest's commission cost
for the same trades). Migrating an engine onto the shared core changes its
numbers on purpose — when that happens, regenerate the affected snapshot
here and note the before/after values in the commit message.

``engine.single_factor_backtest`` is excluded: it requires the optional
``vectorbt`` extra (not installed by default) and is being retired via
call-site migration rather than behavioral snapshot (ADR-0005 Phase 3.5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

RTOL = 1e-9
ATOL = 1e-12


def _make_panel(seed: int = 7, n_dates: int = 300, n_symbols: int = 60):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n_dates)
    cols = [f"S{i:04d}.SZ" for i in range(n_symbols)]
    log_ret = rng.normal(0.0003, 0.018, (n_dates, n_symbols))
    close = pd.DataFrame(
        np.exp(np.cumsum(log_ret, axis=0)) * 10.0, index=idx, columns=cols
    )
    factor = pd.DataFrame(rng.uniform(0, 1, (n_dates, n_symbols)), index=idx, columns=cols)
    return close, factor


def _build_topk_weights(
    factor: pd.DataFrame, top_k: int = 10, rebalance_every: int = 5
) -> pd.DataFrame:
    """Row-level rebalance mask + ffill (matches long_only.run_bt's pattern)."""
    w = pd.DataFrame(0.0, index=factor.index, columns=factor.columns)
    is_rebal = pd.Series(
        [i % rebalance_every == 0 for i in range(len(factor.index))], index=factor.index
    )
    for date in factor.index[is_rebal]:
        row = factor.loc[date].dropna()
        if len(row) < top_k:
            continue
        winners = row.nlargest(top_k)
        w.loc[date, winners.index] = 1.0 / top_k
    return w.where(is_rebal, np.nan).ffill().fillna(0.0)


@pytest.fixture(scope="module")
def panel():
    return _make_panel()


@pytest.fixture(scope="module")
def weights(panel):
    _, factor = panel
    return _build_topk_weights(factor, top_k=10, rebalance_every=5)


def test_run_strategy_backtest_snapshot(panel, weights):
    from analysis_v2.backtesting.cost_model import DEFAULT_COSTS
    from analysis_v2.backtesting.strategy_runner import run_strategy_backtest

    close, _ = panel
    bt = run_strategy_backtest(weights, close, costs=DEFAULT_COSTS)

    assert bt.result.total_return == pytest.approx(0.08224940365255229, rel=RTOL, abs=ATOL)
    assert bt.result.sharpe_ratio == pytest.approx(0.7459554004307006, rel=RTOL, abs=ATOL)
    assert bt.result.max_drawdown == pytest.approx(-0.06693210111524728, rel=RTOL, abs=ATOL)
    assert bt.diagnostics["avg_turnover"] == pytest.approx(
        0.3306666666666667, rel=RTOL, abs=ATOL
    )


def test_unified_bt_topk_snapshot(panel):
    from analysis_v2.backtesting.cost_model import DEFAULT_COSTS
    from analysis_v2.backtesting.unified_bt import run_backtest

    close, factor = panel
    r = run_backtest(
        mode="topk",
        close=close,
        factor=factor,
        top_k=10,
        hold_days=5,
        cost_bp=DEFAULT_COSTS.cost_bp,
        execution_lag_days=1,
    )

    assert r.total_return == pytest.approx(0.14012637473099288, rel=RTOL, abs=ATOL)
    assert r.sharpe == pytest.approx(1.2291129466914148, rel=RTOL, abs=ATOL)
    assert r.max_drawdown == pytest.approx(-0.06179472765041549, rel=RTOL, abs=ATOL)
    assert r.avg_turnover == pytest.approx(0.16533333333333336, rel=RTOL, abs=ATOL)
    assert r.total_cost == pytest.approx(0.05208, rel=RTOL, abs=ATOL)


def test_long_only_run_bt_snapshot(panel):
    from analysis_v2.ml.platform.components.backtest.long_only import run_bt

    close, factor = panel
    r = run_bt(close, factor, top_k=10, rebalance="5d", cost_bp=0.8)

    assert r.total_return == pytest.approx(0.17844953068380853, rel=RTOL, abs=ATOL)
    assert r.sharpe_ratio == pytest.approx(1.5170390103661773, rel=RTOL, abs=ATOL)
    assert r.max_drawdown == pytest.approx(-0.08361057229605662, rel=RTOL, abs=ATOL)
    assert r.avg_turnover == pytest.approx(0.32400000000000007, rel=RTOL, abs=ATOL)


def test_daily_engine_run_daily_backtest_snapshot(panel, weights):
    from analysis_v2.ml.platform.components.backtest.daily_engine import (
        run_daily_backtest,
    )

    close, _ = panel
    w_long = (
        weights.stack()
        .rename("weight")
        .rename_axis(["trade_date", "instrument"])
        .reset_index()
    )
    w_long = w_long[w_long["weight"] > 0]
    rets = close.pct_change(fill_method=None).shift(-1)
    market_long = (
        rets.stack()
        .rename("future_return_1d")
        .rename_axis(["trade_date", "instrument"])
        .reset_index()
    )
    res = run_daily_backtest(
        w_long, market_long, transaction_cost_bps=3.0, execution_lag_days=1
    )

    assert float(res["net_return"].sum()) == pytest.approx(
        0.1736905521441865, rel=RTOL, abs=ATOL
    )
    assert float(res["gross_return"].sum()) == pytest.approx(
        0.1885705521441865, rel=RTOL, abs=ATOL
    )
    assert float(res["turnover"].sum()) == pytest.approx(49.6, rel=RTOL, abs=ATOL)
    assert len(res) == 299


def test_documented_cost_discrepancy_unified_bt_vs_strategy_runner(panel, weights):
    """Locks in the pre-ADR-0005 2x commission-cost gap for the SAME trades.

    unified_bt halves turnover before charging cost_bp, so for identical
    weight decisions it charges roughly half of what run_strategy_backtest
    charges for commission+slippage. This test exists to make the gap
    impossible to miss — once Phase 3.4 lands, delete this test and update
    the two snapshots above to agree (see ADR-0005).
    """
    from analysis_v2.backtesting.cost_model import DEFAULT_COSTS
    from analysis_v2.backtesting.strategy_runner import run_strategy_backtest

    close, _ = panel
    bt = run_strategy_backtest(weights, close, costs=DEFAULT_COSTS)
    full_turnover = bt.turnover.sum()
    run_strategy_backtest_commission_cost = full_turnover * (
        DEFAULT_COSTS.commission + DEFAULT_COSTS.slippage
    )

    from analysis_v2.backtesting.unified_bt import run_backtest

    _, factor = panel
    r = run_backtest(
        mode="topk",
        close=close,
        factor=factor,
        top_k=10,
        hold_days=5,
        cost_bp=DEFAULT_COSTS.cost_bp,
        execution_lag_days=1,
        stamp_tax=0.0,
    )
    unified_bt_commission_cost = r.total_cost

    ratio = run_strategy_backtest_commission_cost / unified_bt_commission_cost
    assert ratio == pytest.approx(2.0, rel=1e-6), (
        f"Expected the known 2x gap (turnover-halving), got ratio={ratio!r}. "
        "If this changed, either the gap was fixed (update ADR-0005 and delete "
        "this test) or a new regression was introduced."
    )
