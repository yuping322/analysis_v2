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
    max_dd = float(drawdown.max())
    max_drawdown_signed = -max_dd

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


@dataclass
class PeriodBreakdown:
    monthly_returns: pd.DataFrame
    yearly_returns: pd.Series
    monthly_win_rate: float
    yearly_win_rate: float
    best_month: tuple[str, float]
    worst_month: tuple[str, float]
    best_year: tuple[str, float]
    worst_year: tuple[str, float]


@dataclass
class RollingMetrics:
    rolling_sharpe: pd.Series
    rolling_volatility: pd.Series
    rolling_drawdown: pd.Series
    rolling_win_rate: pd.Series
    window: int = 60


def calculate_period_breakdown(
    returns: pd.Series,
) -> PeriodBreakdown:
    """Decompose returns into monthly and yearly performance.

    Returns a PeriodBreakdown with month x year heatmap data.
    """
    if returns.empty:
        return PeriodBreakdown(
            monthly_returns=pd.DataFrame(), yearly_returns=pd.Series(),
            monthly_win_rate=0.0, yearly_win_rate=0.0,
            best_month=("", 0.0), worst_month=("", 0.0),
            best_year=("", 0.0), worst_year=("", 0.0),
        )
    monthly = (1 + returns).groupby([returns.index.year, returns.index.month]).prod() - 1
    monthly.name = "return"
    monthly.index.names = ["year", "month"]
    heatmap = monthly.unstack(level="month")
    heatmap.columns = [f"{int(m):02d}" for m in heatmap.columns]

    yearly = (1 + returns).groupby(returns.index.year).prod() - 1
    yearly.name = "return"

    monthly_win = float((monthly > 0).mean())
    yearly_win = float((yearly > 0).mean()) if len(yearly) > 0 else 0.0

    best_m = (f"{monthly.idxmax()[0]}-{monthly.idxmax()[1]:02d}", float(monthly.max())) if len(monthly) > 0 else ("", 0.0)
    worst_m = (f"{monthly.idxmin()[0]}-{monthly.idxmin()[1]:02d}", float(monthly.min())) if len(monthly) > 0 else ("", 0.0)

    best_y = (str(yearly.idxmax()), float(yearly.max())) if len(yearly) > 0 else ("", 0.0)
    worst_y = (str(yearly.idxmin()), float(yearly.min())) if len(yearly) > 0 else ("", 0.0)

    return PeriodBreakdown(
        monthly_returns=heatmap, yearly_returns=yearly,
        monthly_win_rate=monthly_win, yearly_win_rate=yearly_win,
        best_month=best_m, worst_month=worst_m,
        best_year=best_y, worst_year=worst_y,
    )


def calculate_rolling_metrics(
    returns: pd.Series,
    window: int = 60,
    annual_trading_days: int = 252,
    risk_free_rate: float = 0.03,
) -> RollingMetrics:
    """Calculate rolling window performance metrics."""
    if returns.empty or len(returns) < window:
        empty = pd.Series(dtype=float)
        return RollingMetrics(
            rolling_sharpe=empty, rolling_volatility=empty,
            rolling_drawdown=empty, rolling_win_rate=empty,
            window=window,
        )

    roll_vol = returns.rolling(window).std() * np.sqrt(annual_trading_days)
    daily_rf = risk_free_rate / annual_trading_days
    roll_excess = returns.rolling(window).mean() * annual_trading_days - risk_free_rate
    roll_sharpe = roll_excess / roll_vol.replace(0, np.nan)

    equity = (1 + returns).cumprod()
    rolling_max = equity.rolling(window).max()
    roll_dd = (rolling_max - equity) / rolling_max

    roll_win = returns.rolling(window).apply(lambda x: float((x > 0).mean()), raw=True)

    return RollingMetrics(
        rolling_sharpe=roll_sharpe, rolling_volatility=roll_vol,
        rolling_drawdown=roll_dd, rolling_win_rate=roll_win,
        window=window,
    )
