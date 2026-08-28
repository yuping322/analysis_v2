"""The single execution core for backtesting a weight matrix (ADR-0004).

Any strategy — whether it implements ``analysis_v2.strategies.protocol.Strategy``
(``generate(factor_panels, close_panel) -> weights_df``) or builds its weights
from a single factor via ``factor_strategy.run_factor_strategy_backtest`` — is
ultimately executed through ``run_strategy_backtest``, so every strategy in
``ALL_STRATEGIES`` is measured with the same cost assumptions and the same
metric math (``to_backtest_result``). ``run_factor_strategy_backtest`` is a
weight-construction layer on top of this function, not a second execution path.

Usage::

    from analysis_v2.backtesting import run_strategy_backtest

    weights = strategy.generate(factor_panels, close_panel)
    bt = run_strategy_backtest(weights, close_panel)
    print(bt.result.sharpe_ratio)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.cost_model import (
    DEFAULT_COSTS,
    TradingCosts,
    apply_costs_detailed,
)
from analysis_v2.core.types import BacktestResult


@dataclass
class StrategyBacktest:
    result: BacktestResult
    weights: pd.DataFrame
    turnover: pd.Series
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"result": self.result.to_dict(), "diagnostics": self.diagnostics}


@dataclass
class ExecutionResult:
    """Output of ``execute_weights`` — the shared low-level execution core."""

    gross_returns: pd.Series
    net_returns: pd.Series
    cost: pd.Series
    turnover: pd.Series
    executed_weights: pd.DataFrame
    # T7: cost broken into four components; cost == their sum. Populated by
    # execute_weights (never None in practice), but kept optional so
    # ExecutionResult stays constructible without them elsewhere.
    cost_commission: pd.Series | None = None
    cost_stamp_tax: pd.Series | None = None
    cost_slippage: pd.Series | None = None
    cost_impact: pd.Series | None = None


def execute_weights(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    costs: TradingCosts = DEFAULT_COSTS,
    execution_lag: int = 1,
) -> ExecutionResult:
    """The shared execution primitive underlying every backtest engine (ADR-0005).

    Args:
        weights: date x symbol decision-day target weights.
        returns: date x symbol simple returns realized ON THE SAME DATE as
            each row (e.g. ``close.pct_change()``) — not forward returns.
        costs: shared trading cost assumptions (see ``cost_model.py``).
        execution_lag: number of bars to delay a decision before it can
            trade (avoids look-ahead). ``execution_lag=1`` reproduces the
            historical ``enforce_t_plus_1=True`` behavior; ``0`` reproduces
            ``enforce_t_plus_1=False``.

    Note: ``executed_weights`` (and ``turnover``, computed from it) reflect
    the position after ``execution_lag`` bars. ``gross_returns`` additionally
    shifts by one more bar before multiplying by ``returns`` — a position
    established at bar t only earns the return realized at t+1. This
    double-shift is intentional and has been the execution semantics since
    ADR-0004; it is preserved here unchanged, only extracted into a shared
    function.
    """
    idx = weights.index.intersection(returns.index).sort_values()
    cols = weights.columns.intersection(returns.columns)
    w = weights.loc[idx, cols].fillna(0.0)
    r = returns.loc[idx, cols].fillna(0.0)

    executed = w.shift(execution_lag).fillna(0.0) if execution_lag else w
    gross_returns = (executed.shift(1).fillna(0.0) * r).sum(axis=1)
    # Per-symbol trade size (T7: needed for liquidity-tiered costs). Summing
    # this across columns reproduces the pre-T7 aggregate turnover exactly:
    # `executed.diff()` is NaN only on the very first row (no prior row to
    # diff against, and `executed` itself has no NaN elsewhere since it was
    # already `.fillna(0.0)`-ed above), so an elementwise `.fillna(0.0)` here
    # is equivalent to the old `.sum(axis=1).fillna(executed.abs().sum(axis=1))`
    # (whose fillna was in fact always a no-op, since summing an all-NaN row
    # with skipna=True already yields 0.0, not NaN).
    weight_diff = executed.diff().abs().fillna(0.0)
    turnover = weight_diff.sum(axis=1)
    breakdown = apply_costs_detailed(
        gross_returns, turnover, costs, weight_diff=weight_diff
    )
    return ExecutionResult(
        gross_returns=gross_returns,
        net_returns=breakdown.net_returns,
        cost=breakdown.cost,
        turnover=turnover,
        executed_weights=executed,
        cost_commission=breakdown.cost_commission,
        cost_stamp_tax=breakdown.cost_stamp_tax,
        cost_slippage=breakdown.cost_slippage,
        cost_impact=breakdown.cost_impact,
    )


def run_strategy_backtest(
    weights: pd.DataFrame,
    close: pd.DataFrame,
    *,
    costs: TradingCosts = DEFAULT_COSTS,
    initial_capital: float = 1_000_000.0,
    enforce_t_plus_1: bool = True,
    benchmark: pd.Series | None = None,
) -> StrategyBacktest:
    """Backtest a pre-built weight matrix (the ``Strategy.generate()`` output).

    Args:
        weights: date x symbol target weights, each row summing to ~1
            (e.g. produced by ``Strategy.generate()`` /
            ``WeightedCompositeStrategy``). Rows may include cash by summing
            to less than 1 (regime-style defensive positioning).
        close: date x symbol close prices.
        costs: shared trading cost assumptions (see ``cost_model.py``).
        enforce_t_plus_1: shift weights by one day before execution so
            today's signal only trades on the next bar (no look-ahead).
        benchmark: optional daily return series for information ratio.
    """
    if weights.empty or close.empty:
        return _empty_result(costs, initial_capital, "empty input")

    idx = weights.index.intersection(close.index).sort_values()
    cols = weights.columns.intersection(close.columns)
    c = close.loc[idx, cols]
    returns = c.pct_change(fill_method=None).fillna(0.0)

    exec_result = execute_weights(
        weights.loc[idx, cols],
        returns,
        costs=costs,
        execution_lag=1 if enforce_t_plus_1 else 0,
    )
    equity = initial_capital * (1.0 + exec_result.net_returns).cumprod()

    run_config = {
        "commission": costs.commission,
        "slippage": costs.slippage,
        "stamp_tax": costs.stamp_tax,
        "risk_free_rate": costs.risk_free_rate,
        "initial_capital": initial_capital,
        "enforce_t_plus_1": enforce_t_plus_1,
    }
    result = to_backtest_result(
        exec_result.net_returns, equity, exec_result.turnover, run_config, benchmark
    )
    executed = exec_result.executed_weights
    turnover = exec_result.turnover
    diagnostics = {
        "avg_turnover": float(turnover.mean()) if len(turnover) else 0.0,
        "avg_names": float((executed.abs() > 0).sum(axis=1).mean())
        if len(executed)
        else 0.0,
        "cost_bps_per_day": float((exec_result.cost * 10000).mean())
        if len(turnover)
        else 0.0,
    }
    return StrategyBacktest(
        result=result, weights=executed, turnover=turnover, diagnostics=diagnostics
    )


def to_backtest_result(
    returns: pd.Series,
    equity: pd.Series,
    turnover: pd.Series,
    run_config: dict[str, Any],
    benchmark: pd.Series | None,
) -> BacktestResult:
    """Compute canonical performance metrics from a net-return series.

    Shared by ``run_strategy_backtest`` and
    ``factor_strategy.run_factor_strategy_backtest`` (which delegates to
    ``run_strategy_backtest``) so both report Sharpe/drawdown/etc. with
    identical math (ADR-0004).
    """
    total_return = (
        float(equity.iloc[-1] / equity.iloc[0] - 1.0)
        if len(equity) > 1 and equity.iloc[0]
        else 0.0
    )
    years = max(len(returns) / 252.0, 1e-9)
    annual_return = (
        float((1.0 + total_return) ** (1.0 / years) - 1.0)
        if total_return > -1
        else -1.0
    )
    vol = float(returns.std() * np.sqrt(252)) if len(returns) > 1 else 0.0
    sharpe = (
        float(returns.mean() / returns.std() * np.sqrt(252))
        if len(returns) > 1 and returns.std() > 1e-12
        else 0.0
    )
    drawdown = equity / equity.cummax() - 1.0
    max_drawdown = float(drawdown.min()) if len(drawdown) else 0.0
    win_rate = float((returns > 0).mean()) if len(returns) else 0.0
    calmar = (
        float(annual_return / abs(max_drawdown)) if abs(max_drawdown) > 1e-12 else 0.0
    )
    result = BacktestResult(
        total_return=total_return,
        annual_return=annual_return,
        sharpe_ratio=sharpe,
        max_drawdown=max_drawdown,
        win_rate=win_rate,
        equity_curve=[float(x) for x in equity.tolist()],
        trades=int((turnover > 1e-12).sum()),
        calmar_ratio=calmar,
        volatility=vol,
        metrics={
            "avg_turnover": float(turnover.mean()) if len(turnover) else 0.0,
            "total_turnover": float(turnover.sum()) if len(turnover) else 0.0,
        },
        equity_dates=[str(x.date()) for x in equity.index],
        daily_returns=[float(x) for x in returns.tolist()],
        daily_return_dates=[str(x.date()) for x in returns.index],
        run_config=run_config,
    )
    if benchmark is not None:
        aligned = benchmark.reindex(returns.index).fillna(0.0)
        active = returns - aligned
        result.information_ratio = (
            float(active.mean() / active.std() * np.sqrt(252))
            if active.std() > 1e-12
            else 0.0
        )
        result.benchmark_returns = [float(x) for x in aligned.tolist()]
    return result


def _empty_result(
    costs: TradingCosts, initial_capital: float, reason: str
) -> StrategyBacktest:
    result = BacktestResult(
        total_return=0.0,
        annual_return=0.0,
        sharpe_ratio=0.0,
        max_drawdown=0.0,
        win_rate=0.0,
        equity_curve=[],
        run_config={
            "commission": costs.commission,
            "slippage": costs.slippage,
            "stamp_tax": costs.stamp_tax,
            "initial_capital": initial_capital,
            "empty_reason": reason,
        },
    )
    return StrategyBacktest(
        result=result,
        weights=pd.DataFrame(),
        turnover=pd.Series(dtype=float),
        diagnostics={"empty_reason": reason},
    )


__all__ = [
    "ExecutionResult",
    "StrategyBacktest",
    "execute_weights",
    "run_strategy_backtest",
    "to_backtest_result",
]
