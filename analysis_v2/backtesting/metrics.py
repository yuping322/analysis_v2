"""Backtesting metrics calculation."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class BacktestMetrics:
    total_return: float = 0.0
    annual_return: float = 0.0
    volatility: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    var_95: float = 0.0
    cvar_95: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)


def calculate_metrics(
    returns: pd.Series,
    annual_trading_days: int = 252,
    risk_free_rate: float = 0.03,
) -> BacktestMetrics:
    """Calculate performance metrics from a returns series.

    Args:
        returns: Daily return series
        annual_trading_days: Number of trading days per year
        risk_free_rate: Annual risk-free rate

    Returns:
        BacktestMetrics with computed values
    """
    returns = returns.dropna()
    if len(returns) == 0:
        return BacktestMetrics()

    total_return = float((1 + returns).prod() - 1)
    n_days = len(returns)
    annual_return = (1 + total_return) ** (annual_trading_days / n_days) - 1 if n_days > 0 else 0.0

    volatility = float(returns.std() * np.sqrt(annual_trading_days))

    daily_rf = risk_free_rate / annual_trading_days
    excess = returns - daily_rf
    sharpe = float(excess.mean() * annual_trading_days / volatility) if volatility > 0 else 0.0

    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    drawdown = (peak - equity) / peak
    max_dd = float(drawdown.max())  # positive value
    max_drawdown_signed = -max_dd  # negative convention

    calmar = float(annual_return / max_dd) if max_dd > 0.0001 else (999.99 if annual_return > 0 else -999.99)

    win_rate = float((returns > 0).mean())

    downside = returns[returns < 0]
    downside_std = float(downside.std() * np.sqrt(annual_trading_days)) if len(downside) > 0 else 0.0
    sortino = float((returns.mean() * annual_trading_days - risk_free_rate) / downside_std) if downside_std > 0 else 0.0

    var_95 = float(returns.quantile(0.05))
    cvar_95 = float(returns[returns <= var_95].mean()) if len(returns[returns <= var_95]) > 0 else 0.0

    return BacktestMetrics(
        total_return=total_return,
        annual_return=annual_return,
        volatility=volatility,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_drawdown_signed,
        calmar_ratio=calmar,
        win_rate=win_rate,
        var_95=var_95,
        cvar_95=cvar_95,
    )
