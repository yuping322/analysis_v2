"""The single official entry point for backtesting a ``Strategy`` (ADR-0004).

Any strategy that implements ``analysis_v2.strategies.protocol.Strategy``
(``generate(factor_panels, close_panel) -> weights_df``) is backtested through
this one function, so every strategy in ``ALL_STRATEGIES`` is measured with
the same cost assumptions and the same metric math (shared with
``factor_strategy.run_factor_strategy_backtest`` via ``to_backtest_result``).

Usage::

    from analysis_v2.backtesting import run_strategy_backtest

    weights = strategy.generate(factor_panels, close_panel)
    bt = run_strategy_backtest(weights, close_panel)
    print(bt.result.sharpe_ratio)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from analysis_v2.backtesting.cost_model import DEFAULT_COSTS, TradingCosts
from analysis_v2.backtesting.factor_strategy import to_backtest_result
from analysis_v2.core.types import BacktestResult


@dataclass
class StrategyBacktest:
    result: BacktestResult
    weights: pd.DataFrame
    turnover: pd.Series
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"result": self.result.to_dict(), "diagnostics": self.diagnostics}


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
    w = weights.loc[idx, cols].fillna(0.0)
    c = close.loc[idx, cols]

    executed = w.shift(1).fillna(0.0) if enforce_t_plus_1 else w
    returns = c.pct_change(fill_method=None).fillna(0.0)
    gross_returns = (executed.shift(1).fillna(0.0) * returns).sum(axis=1)
    turnover = executed.diff().abs().sum(axis=1).fillna(executed.abs().sum(axis=1))
    cost_rate = costs.commission + costs.slippage
    sell_tax = costs.stamp_tax * turnover.clip(lower=0.0) / 2.0
    net_returns = gross_returns - turnover * cost_rate - sell_tax
    equity = initial_capital * (1.0 + net_returns).cumprod()

    run_config = {
        "commission": costs.commission,
        "slippage": costs.slippage,
        "stamp_tax": costs.stamp_tax,
        "risk_free_rate": costs.risk_free_rate,
        "initial_capital": initial_capital,
        "enforce_t_plus_1": enforce_t_plus_1,
    }
    result = to_backtest_result(net_returns, equity, turnover, run_config, benchmark)
    diagnostics = {
        "avg_turnover": float(turnover.mean()) if len(turnover) else 0.0,
        "avg_names": float((executed.abs() > 0).sum(axis=1).mean())
        if len(executed)
        else 0.0,
        "cost_bps_per_day": float(((turnover * cost_rate + sell_tax) * 10000).mean())
        if len(turnover)
        else 0.0,
    }
    return StrategyBacktest(
        result=result, weights=executed, turnover=turnover, diagnostics=diagnostics
    )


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


__all__ = ["StrategyBacktest", "run_strategy_backtest"]
