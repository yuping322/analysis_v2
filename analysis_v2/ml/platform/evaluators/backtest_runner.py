"""backtest_runner — 分档回测组件。

使用 analysis_v2.backtesting.engine.single_factor_backtest (Layer 2 回测引擎)
做 A+ 因子的多分位回测。区别于 LongOnlyBacktest (Top-K 等权)，两者互补。
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class BacktestSummary:
    """alpha_lab 风格回测精简结果。"""

    name: str
    expression: str
    total_return: float = 0.0
    annual_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    volatility: float = 0.0
    n_trades: int = 0
    n_dates: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_backtest(
    name: str,
    expression: str,
    factor_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    n_quantiles: int = 5,
    initial_capital: float = 1_000_000.0,
    commission: float = 0.0003,
    direction: str = "long",
    min_dates: int = 60,
) -> BacktestSummary:
    """对单因子做完整分档回测。

    Args:
        name: 因子名
        expression: 表达式
        factor_wide: (date × symbol) 因子宽面板
        close_wide: (date × symbol) 收盘价宽面板
        n_quantiles: 分档数
        initial_capital: 初始资金
        commission: 手续费
        direction: "long" | "short" | "long_short"
        min_dates: 最少交易天数

    Returns:
        BacktestSummary
    """
    try:
        common_dates = factor_wide.index.intersection(close_wide.index)
        common_syms = factor_wide.columns.intersection(close_wide.columns)
        if len(common_dates) < min_dates:
            return BacktestSummary(
                name=name,
                expression=expression,
                error=f"insufficient dates: {len(common_dates)} < {min_dates}",
                n_dates=len(common_dates),
            )

        f_w = factor_wide.loc[common_dates, common_syms].astype(float)
        c_w = close_wide.loc[common_dates, common_syms].astype(float)

        from analysis_v2.backtesting.engine import single_factor_backtest

        result = single_factor_backtest(
            ohlcv=c_w,
            factor=f_w,
            factor_name=name,
            initial_capital=initial_capital,
            commission=commission,
            n_quantiles=n_quantiles,
            direction=direction,
            size=0.1,
            bootstrap_samples=200,
            rolling_window=60,
        )

        total_return = float(getattr(result, "total_return", 0.0))
        annual_return = float(getattr(result, "annual_return", 0.0))
        sharpe = float(getattr(result, "sharpe_ratio", 0.0))
        max_dd = float(getattr(result, "max_drawdown", 0.0))
        calmar = float(getattr(result, "calmar_ratio", 0.0))
        win_rate = float(getattr(result, "win_rate", 0.0))
        vol = float(getattr(result, "volatility", 0.0))
        n_trades = int(getattr(result, "trades_count", 0) or 0)

        return BacktestSummary(
            name=name,
            expression=expression,
            total_return=total_return,
            annual_return=annual_return,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            calmar_ratio=calmar,
            win_rate=win_rate,
            volatility=vol,
            n_trades=n_trades,
            n_dates=len(common_dates),
        )
    except Exception as e:
        logger.exception("run_backtest %s failed: %s", name, e)
        return BacktestSummary(
            name=name,
            expression=expression,
            error=str(e),
        )


__all__ = ["BacktestSummary", "run_backtest"]
