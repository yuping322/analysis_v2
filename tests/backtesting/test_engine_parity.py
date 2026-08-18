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
    factor = pd.DataFrame(
        rng.uniform(0, 1, (n_dates, n_symbols)), index=idx, columns=cols
    )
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

    assert bt.result.total_return == pytest.approx(
        0.08224940365255229, rel=RTOL, abs=ATOL
    )
    assert bt.result.sharpe_ratio == pytest.approx(
        0.7459554004307006, rel=RTOL, abs=ATOL
    )
    assert bt.result.max_drawdown == pytest.approx(
        -0.06693210111524728, rel=RTOL, abs=ATOL
    )
    assert bt.diagnostics["avg_turnover"] == pytest.approx(
        0.3306666666666667, rel=RTOL, abs=ATOL
    )


def test_unified_bt_topk_snapshot(panel):
    """Post-Phase-3.4 snapshot: unified_bt's topk mode now delegates its
    return/turnover/cost/metric math to execute_weights + to_backtest_result
    (ADR-0005). For a plain long-only topk run these numbers are now
    IDENTICAL to run_strategy_backtest's (see
    test_run_strategy_backtest_snapshot above) — the pre-migration 2x
    commission-cost gap from turnover-halving is gone.
    """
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

    assert r.total_return == pytest.approx(0.08224940365255229, rel=RTOL, abs=ATOL)
    assert r.sharpe == pytest.approx(0.7459554004307006, rel=RTOL, abs=ATOL)
    assert r.max_drawdown == pytest.approx(-0.06693210111524728, rel=RTOL, abs=ATOL)
    assert r.avg_turnover == pytest.approx(0.3306666666666667, rel=RTOL, abs=ATOL)
    assert r.total_cost == pytest.approx(0.10416, rel=RTOL, abs=ATOL)


def test_long_only_run_bt_snapshot(panel):
    from analysis_v2.ml.platform.components.backtest.long_only import run_bt

    close, factor = panel
    r = run_bt(close, factor, top_k=10, rebalance="5d", cost_bp=0.8)

    assert r.total_return == pytest.approx(0.17844953068380853, rel=RTOL, abs=ATOL)
    assert r.sharpe_ratio == pytest.approx(1.5170390103661773, rel=RTOL, abs=ATOL)
    assert r.max_drawdown == pytest.approx(-0.08361057229605662, rel=RTOL, abs=ATOL)
    assert r.avg_turnover == pytest.approx(0.32400000000000007, rel=RTOL, abs=ATOL)


def test_daily_engine_run_daily_backtest_snapshot(panel, weights):
    """Post-Phase-3.3 snapshot: daily_engine now delegates to execute_weights.

    Numbers here intentionally differ from the module's pre-migration
    behavior: turnover is no longer halved (now ~2x the old figure for the
    same trades, matching every other engine's convention), and gross
    return shifts slightly (~3%) because the T+N lag is now expressed as an
    integer row-shift on the pivoted panel instead of a trading-calendar
    date lookup — see the docstring of
    ml/platform/components/backtest/daily_engine.run_daily_backtest and
    docs/adr/0005-backtest-execution-core-consolidation.md.
    """
    from analysis_v2.ml.platform.components.backtest.daily_engine import (
        run_daily_backtest,
    )

    close, _ = panel
    w_long = (
        weights.stack()  # noqa: PD013 (melt needs a pre-reset index; stack is clearer here)
        .rename("weight")
        .rename_axis(["trade_date", "instrument"])
        .reset_index()
    )
    w_long = w_long[w_long["weight"] > 0]
    rets = close.pct_change(fill_method=None).shift(-1)
    market_long = (
        rets.stack()  # noqa: PD013
        .rename("future_return_1d")
        .rename_axis(["trade_date", "instrument"])
        .reset_index()
    )
    res = run_daily_backtest(
        w_long, market_long, transaction_cost_bps=3.0, execution_lag_days=1
    )

    assert float(res["net_return"].sum()) == pytest.approx(
        0.1536517193629109, rel=RTOL, abs=ATOL
    )
    assert float(res["gross_return"].sum()) == pytest.approx(
        0.1834117193629109, rel=RTOL, abs=ATOL
    )
    assert float(res["turnover"].sum()) == pytest.approx(99.2, rel=RTOL, abs=ATOL)
    assert len(res) == 299


def test_unified_bt_and_strategy_runner_costs_agree(panel, weights):
    """Post-Phase-3.4 reconciliation guard (ADR-0005).

    Before this migration, unified_bt halved turnover before charging
    cost_bp, so for identical weight decisions it charged roughly HALF of
    what run_strategy_backtest charged for commission+slippage (see git
    history for the original ``test_documented_cost_discrepancy_*`` test
    that pinned down the 2x gap). Now both engines share
    strategy_runner.execute_weights, so the SAME trades cost the SAME
    amount regardless of which engine ran them — this test guards against
    that gap silently reappearing.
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

    assert unified_bt_commission_cost == pytest.approx(
        run_strategy_backtest_commission_cost, rel=1e-6
    ), (
        f"unified_bt cost={unified_bt_commission_cost!r} should equal "
        f"run_strategy_backtest cost={run_strategy_backtest_commission_cost!r} "
        "for identical trades — the turnover-halving gap may have reappeared."
    )
