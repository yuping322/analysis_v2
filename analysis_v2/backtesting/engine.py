"""Backtesting engine — single factor backtesting using vectorbt."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.types_integration import BacktestResult

try:
    import vectorbt as vbt
    VECTORBT_AVAILABLE = True
except ImportError:
    VECTORBT_AVAILABLE = False


def single_factor_backtest(
    ohlcv: pd.DataFrame,
    factor: pd.Series | pd.DataFrame,
    factor_name: str = "factor",
    initial_capital: float = 1_000_000,
    commission: float = 0.0003,
    slippage: float = 0.0,
    n_quantiles: int = 5,
    direction: str = "long",
    size: float = 0.1,
) -> BacktestResult:
    """Run single factor quantile backtest.

    Args:
        ohlcv: OHLCV data (MultiIndex date,symbol or wide-format)
        factor: Factor values aligned with ohlcv
        factor_name: Name of the factor
        initial_capital: Starting capital
        commission: Commission rate (e.g. 0.0003 for 0.03%)
        slippage: Slippage rate
        n_quantiles: Number of quantiles for stratification
        direction: 'long', 'short', or 'both'
        size: Position size as fraction of capital per signal

    Returns:
        BacktestResult with metrics and equity curve
    """
    if not VECTORBT_AVAILABLE:
        raise ImportError("vectorbt not installed. Run: pip install analysis_v2[backtesting]")

    if ohlcv.empty or (isinstance(factor, pd.Series) and factor.empty):
        return BacktestResult(
            total_return=0.0, annual_return=0.0, sharpe_ratio=0.0,
            max_drawdown=0.0, win_rate=0.0, equity_curve=[],
        )

    close = _prepare_close(ohlcv)
    factor_wide = _prepare_factor_wide(factor)

    if close.empty or factor_wide.empty:
        return BacktestResult(
            total_return=0.0, annual_return=0.0, sharpe_ratio=0.0,
            max_drawdown=0.0, win_rate=0.0, equity_curve=[],
        )

    common_idx = close.index.intersection(factor_wide.index)
    close = close.loc[common_idx]
    factor_wide = factor_wide.loc[common_idx]

    close.index = pd.DatetimeIndex(close.index.values)
    factor_wide.index = pd.DatetimeIndex(factor_wide.index.values)

    if direction == "both":
        long_entries = _quantile_signal(factor_wide, n_quantiles, top=True)
        short_entries = _quantile_signal(factor_wide, n_quantiles, top=False)
        pf = vbt.Portfolio.from_signals(
            close=close,
            entries=long_entries,
            short_entries=short_entries,
            init_cash=initial_capital,
            fees=commission,
            slippage=slippage,
            size=size,
            freq="D",
        )
    else:
        entries = _quantile_signal(factor_wide, n_quantiles, top=(direction == "long"))
        pf = vbt.Portfolio.from_signals(
            close=close,
            entries=entries,
            init_cash=initial_capital,
            fees=commission,
            slippage=slippage,
            size=size,
            freq="D",
        )

    equity = pf.value()
    stats = pf.stats()
    returns = pf.returns()

    total_return = _safe_stat(stats, "Total Return [%]", 0.0) / 100.0
    sharpe = _safe_stat(stats, "Sharpe Ratio", 0.0)
    max_dd = _safe_stat(stats, "Max Drawdown [%]", 0.0) / 100.0
    win_rate_val = _safe_stat(stats, "Win Rate [%]", np.nan)
    trades = int(_safe_stat(stats, "Total Trades", 0))

    if total_return != 0.0:
        n_days = max(len(returns.dropna()), 1)
        annual_return = (1 + total_return) ** (252 / n_days) - 1
    else:
        annual_return = 0.0

    return BacktestResult(
        total_return=float(total_return),
        annual_return=float(annual_return),
        sharpe_ratio=float(sharpe),
        max_drawdown=float(-abs(max_dd)),
        win_rate=float(win_rate_val) if not np.isnan(win_rate_val) else 0.0,
        equity_curve=equity.tolist() if hasattr(equity, 'tolist') else list(equity),
        trades=trades,
        volatility=float(_safe_stat(stats, "Annualized Volatility", 0.0)),
        calmar_ratio=float(_safe_stat(stats, "Calmar Ratio", 0.0)),
        metrics={k: float(v) for k, v in stats.items() if isinstance(v, (int, float))} if hasattr(stats, 'items') else {},
    )


def _prepare_close(ohlcv: pd.DataFrame) -> pd.DataFrame:
    if isinstance(ohlcv.index, pd.MultiIndex):
        if "close" in ohlcv.columns:
            return ohlcv["close"].unstack(level="symbol")
        return pd.DataFrame()
    if "close" in ohlcv.columns:
        return ohlcv[["close"]]
    return ohlcv


def _prepare_factor_wide(factor: pd.Series | pd.DataFrame) -> pd.DataFrame:
    if isinstance(factor, pd.Series):
        if isinstance(factor.index, pd.MultiIndex):
            return factor.unstack(level="symbol")
        return factor.to_frame("factor")
    return factor


def _quantile_signal(factor_wide: pd.DataFrame, n_quantiles: int, top: bool = True) -> pd.DataFrame:
    ranks = factor_wide.rank(axis=1, pct=True)
    if top:
        return ranks >= (n_quantiles - 1) / n_quantiles
    else:
        return ranks <= 1.0 / n_quantiles


def _safe_stat(stats: pd.Series | dict, key: str, default: float) -> float:
    if hasattr(stats, 'get'):
        val = stats.get(key, default)
    else:
        val = stats.get(key, default) if isinstance(stats, dict) else default
    if isinstance(val, pd.Timestamp):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default
