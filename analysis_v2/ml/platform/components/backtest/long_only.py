"""LongOnlyBacktest — unified long-only Top-K equal-weight backtest component.

Merges the nearly identical engines from:
  - scripts/strategy_a/src/backtest_unified.py
  - scripts/strategy_b/backtest_b.py

Usage (direct)::

    bt = LongOnlyBacktest(top_k=30, rebalance="weekly")
    result = bt.run(close_panel, factor_panel)

Usage (pipeline)::

    bt = LongOnlyBacktest(top_k=30, rebalance="10d")
    result_df = bt(ctx)  # reads factor_panel + close_panel from ctx.panel()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.cost_model import TradingCosts
from analysis_v2.backtesting.strategy_runner import execute_weights, to_backtest_result
from analysis_v2.factors.cross_section_ops import build_composite
from analysis_v2.ml.platform.protocols.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)

logger = logging.getLogger(__name__)


# ── Result Data Classes ───────────────────────────────────────────────────


@dataclass
class BTResult:
    """Single backtest result.

    Fields match both strategy_a's and strategy_b's BTResult dataclasses.
    """

    total_return: float = 0.0
    annual_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    avg_turnover: float = 0.0
    avg_names: float = 0.0
    total_trades: int = 0
    n_days: int = 0
    total_cost: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_return": self.total_return,
            "annual_return": self.annual_return,
            "sharpe_ratio": self.sharpe_ratio,
            "max_drawdown": self.max_drawdown,
            "calmar_ratio": self.calmar_ratio,
            "win_rate": self.win_rate,
            "avg_turnover": self.avg_turnover,
            "avg_names": self.avg_names,
            "total_trades": self.total_trades,
            "n_days": self.n_days,
            "total_cost": self.total_cost,
        }


# ── Rebalance Mask ───────────────────────────────────────────────────────


def _rebalance_mask(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    """Build boolean mask for rebalance days.

    Supports: daily, weekly, monthly, Nd (custom day interval).
    """
    if freq == "daily":
        return pd.Series(data=True, index=index)
    if freq == "weekly":
        mask = pd.Series(data=index.weekday == 4, index=index)
        if not mask.any():
            week = pd.Series(index).dt.isocalendar().week.values
            mask = pd.Series(week != np.roll(week, 1), index=index)
        return mask
    if freq == "monthly":
        month = pd.Series(index).dt.to_period("M").values
        return pd.Series(month != np.roll(month, 1), index=index)
    try:
        n = int(str(freq).replace("d", ""))
        return pd.Series(np.arange(len(index)) % n == 0, index=index)
    except (ValueError, AttributeError):
        return pd.Series(data=True, index=index)


# ── Backtest Engine ──────────────────────────────────────────────────────


def run_bt(  # noqa: PLR0913
    close: pd.DataFrame,
    factor: pd.DataFrame,
    *,
    top_k: int = 30,
    rebalance: str = "weekly",
    cost_bp: float = 0.8,
    min_stocks: int = 10,
) -> BTResult:
    """Long-only equal-weight Top-K backtest with T+1 execution lag.

    Args:
        close: Wide panel (date x symbol) of close prices.
        factor: Wide panel (date x symbol) of factor/composite scores.
        top_k: Top N stocks selected per rebalance.
        rebalance: Rebalance frequency ("daily","weekly","monthly","5d","10d","20d").
        cost_bp: Transaction cost in basis points, e.g. 0.8 = 0.8bp (matches
            the vendored strategy_a/strategy_b default; NOT the same cost
            assumption as ``backtesting.cost_model.DEFAULT_COSTS`` — see
            docs/adr/0005-backtest-execution-core-consolidation.md).
        min_stocks: Minimum stocks for a valid rebalance, else skip.

    Returns:
        BTResult with performance metrics.

    Note: the return/turnover/cost math is delegated to
    ``analysis_v2.backtesting.strategy_runner.execute_weights`` (ADR-0005) —
    this function only builds the top-k target weight matrix and the
    rebalance-day mask; ``cost_bp`` is converted via
    ``TradingCosts.from_bps()`` so it keeps its literal-bps meaning.
    """
    idx = factor.index.intersection(close.index).sort_values()
    cols = factor.columns.intersection(close.columns)
    f = factor.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return BTResult()

    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna()
        if len(valid) < min_stocks:
            continue
        winners = valid.nlargest(top_k)
        w.loc[date, winners.index] = 1.0 / len(winners)

    w = w.shift(1).fillna(0.0)
    w = w.where(_rebalance_mask(w.index, rebalance), np.nan).ffill().fillna(0.0)

    rets = c.pct_change(fill_method=None).fillna(0.0)
    exec_result = execute_weights(
        w, rets, costs=TradingCosts.from_bps(cost_bp), execution_lag=0
    )
    net = exec_result.net_returns
    if len(net) < 2:
        return BTResult()

    equity = (1.0 + net).cumprod()
    result = to_backtest_result(
        net, equity, exec_result.turnover, {"cost_bp": cost_bp}, None
    )

    return BTResult(
        total_return=result.total_return,
        annual_return=result.annual_return,
        sharpe_ratio=result.sharpe_ratio,
        max_drawdown=result.max_drawdown,
        calmar_ratio=result.calmar_ratio,
        win_rate=result.win_rate,
        avg_turnover=float(exec_result.turnover.mean()),
        avg_names=float((exec_result.executed_weights.abs() > 0).sum(axis=1).mean()),
        total_trades=len(w.index),
        n_days=len(net),
        total_cost=float(exec_result.cost.sum()),
    )


# ── Batch Runner ─────────────────────────────────────────────────────────


def backtest_all(  # noqa: PLR0913
    close: pd.DataFrame,
    factor_cache: dict[str, pd.DataFrame],
    strategies: dict[str, Any],
    *,
    top_k: int = 30,
    rebalance: str = "weekly",
    cost_bp: float = 0.8,
    min_stocks: int = 10,
    periods: list[tuple[str, str, str]] | None = None,
) -> dict[str, dict[str, BTResult]]:
    """Run multiple strategies x multiple periods.

    Args:
        close: Close price panel.
        factor_cache: Factor name -> panel dict.
        strategies: Strategy name -> weight dict (factor_name -> weight).
        top_k: Top N per rebalance.
        rebalance: Rebalance frequency.
        cost_bp: Cost in basis points.
        min_stocks: Minimum stock requirement.
        periods: List of (label, start, end) tuples.

    Returns:
        Dict[strategy][period_label] -> BTResult
    """
    if periods is None:
        periods = [
            ("2024全年", "2024-01-01", "2024-12-31"),
            ("2025H1", "2025-01-01", "2025-06-30"),
            ("2025H2", "2025-07-01", "2025-12-31"),
            ("2026H1", "2026-01-01", "2026-06-30"),
        ]

    results: dict[str, dict[str, BTResult]] = {}
    for sname, weights in strategies.items():
        comp = build_composite(factor_cache, dict(weights), close)
        results[sname] = {}
        for plabel, pstart, pend in periods:
            c_slice = close.loc[pstart:pend]
            f_slice = comp.loc[pstart:pend]
            results[sname][plabel] = run_bt(
                c_slice,
                f_slice,
                top_k=top_k,
                rebalance=rebalance,
                cost_bp=cost_bp,
                min_stocks=min_stocks,
            )
    return results


# ── Component ────────────────────────────────────────────────────────────


class LongOnlyBacktestComponent(ComponentBase):
    """Long-only Top-K backtest as a platform Component.

    Reads ``factor_panel`` and ``close_panel`` from Context.
    Rebalance frequency and top_k are set at construction time.
    """

    meta = ComponentMeta(
        name="long_only_backtest",
        category="backtest",
        lifecycle=Lifecycle.CORE,
        depends_on=(),
        description="Long-only Top-K equal-weight backtest with configurable rebalance and cost.",
    )

    def __init__(
        self,
        top_k: int = 30,
        rebalance: str = "weekly",
        cost_bp: float = 0.8,
        min_stocks: int = 10,
    ):
        self.top_k = top_k
        self.rebalance = rebalance
        self.cost_bp = cost_bp
        self.min_stocks = min_stocks

    def __call__(self, ctx: Any) -> pd.DataFrame:
        """Run backtest, return metrics as a single-row DataFrame."""
        try:
            factor = ctx.panel("factor_panel")
            close = ctx.panel("close_panel")
        except KeyError:
            logger.exception(
                "LongOnlyBacktestComponent requires 'factor_panel' and 'close_panel' in ctx"
            )
            return pd.DataFrame()

        result = run_bt(
            close,
            factor,
            top_k=self.top_k,
            rebalance=self.rebalance,
            cost_bp=self.cost_bp,
            min_stocks=self.min_stocks,
        )
        return pd.DataFrame([result.to_dict()])


# ── Display Helpers ──────────────────────────────────────────────────────


def print_summary(
    results: dict[str, dict[str, BTResult]],
    top_k: int,
    rebalance: str,
    get_display_name: callable | None = None,
) -> None:
    """Print a formatted summary table of multi-strategy x multi-period results."""
    if get_display_name is None:
        get_display_name = lambda n: n  # noqa: E731

    periods_list = list(next(iter(results.values())).keys())
    print(f"\n{'=' * 80}")
    print(f"  Top-{top_k}  {rebalance} 调仓回测结果")
    print(f"{'=' * 80}")
    header = (
        f"{'策略':28s}"
        + "".join(f"{p:>14s}" for p in periods_list)
        + f"{'均值':>10s}"
    )
    print(header)
    print("-" * 80)

    for sname in sorted(results):
        r = results[sname]
        rets_vals = [r.get(p, BTResult()).total_return for p in periods_list]
        avg = float(np.mean(rets_vals)) if rets_vals else 0.0
        ret_str = "".join(f"{v:>+13.1%}" for v in rets_vals) + f"{avg:>+9.1%}"
        print(f"{get_display_name(sname):26s}  {ret_str}")

    print()
    print(
        f"{'策略':28s}"
        + "".join(f"{p:>14s}" for p in periods_list)
        + f"{'均值':>10s}"
    )
    print("-" * 80)
    for sname in sorted(results):
        r = results[sname]
        sh_vals = [r.get(p, BTResult()).sharpe_ratio for p in periods_list]
        avg = float(np.mean(sh_vals)) if sh_vals else 0.0
        sh_str = "".join(f"{v:>+13.2f}" for v in sh_vals) + f"{avg:>+9.2f}"
        print(f"{get_display_name(sname):26s}  {sh_str}")
    print()



# ── Programmatic API ─────────────────────────────────────────────────


class LongOnlyBacktest:
    """Long-only Top-K backtest with configurable rebalance and cost.

    Programmatic API wrapper around run_bt.
    Provides a run() method for direct invocation and a
    __call__() method for pipeline usage.

    Usage::

        bt = LongOnlyBacktest(top_k=30, rebalance="weekly", cost_bp=0.8)
        result = bt.run(close_panel, factor_panel)
        print(result.total_return, result.sharpe_ratio)

    Pipeline usage::

        bt = LongOnlyBacktest(top_k=30, rebalance="10d")
        result_df = bt(ctx)  # reads ctx.panel("factor_panel") etc.
    """

    def __init__(
        self,
        top_k: int = 30,
        rebalance: str = "weekly",
        cost_bp: float = 0.8,
        min_stocks: int = 10,
    ):
        self.top_k = top_k
        self.rebalance = rebalance
        self.cost_bp = cost_bp
        self.min_stocks = min_stocks

    def run(
        self,
        close: pd.DataFrame,
        factor: pd.DataFrame,
    ) -> BTResult:
        """Run backtest with the configured parameters."""
        return run_bt(
            close=close,
            factor=factor,
            top_k=self.top_k,
            rebalance=self.rebalance,
            cost_bp=self.cost_bp,
            min_stocks=self.min_stocks,
        )

    def __call__(self, ctx: Any) -> pd.DataFrame:
        """Run backtest from a pipeline context."""
        try:
            factor = ctx.panel("factor_panel")
            close = ctx.panel("close_panel")
        except KeyError:
            logger.exception(
                "LongOnlyBacktest requires 'factor_panel' and 'close_panel' in ctx"
            )
            return pd.DataFrame()

        result = self.run(close, factor)
        return pd.DataFrame([result.to_dict()])




__all__ = [
    "BTResult",
    "LongOnlyBacktest",
    "LongOnlyBacktestComponent",
    "backtest_all",
    "print_summary",
    "run_bt",
]
