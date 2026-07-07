from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.types import DrawdownResult
from ..data import get_stock_daily


def compute_drawdown(prices: pd.Series) -> pd.Series:
    if prices.empty:
        return pd.Series(dtype=float)

    cummax = prices.cummax()
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdown = (cummax - prices) / cummax
    drawdown = drawdown.where(cummax != 0, np.nan)
    return drawdown


def compute_max_drawdown(prices: pd.Series) -> DrawdownResult:
    if prices.empty:
        return DrawdownResult(
            max_drawdown=0.0, start_date=None, end_date=None, recovery_days=0
        )

    if not prices.index.is_unique:
        raise ValueError("Found non-unique values in index")

    drawdown = compute_drawdown(prices)
    if drawdown.empty:
        return DrawdownResult(
            max_drawdown=0.0, start_date=None, end_date=None, recovery_days=0
        )

    max_dd = drawdown.max()
    if max_dd == 0 or pd.isna(max_dd):
        return DrawdownResult(
            max_drawdown=0.0, start_date=None, end_date=None, recovery_days=0
        )

    try:
        end_idx = drawdown.idxmax()
    except ValueError:
        return DrawdownResult(
            max_drawdown=0.0, start_date=None, end_date=None, recovery_days=0
        )

    end_loc = prices.index.get_loc(end_idx)
    if isinstance(end_loc, (slice, np.ndarray)):
        end_loc = end_loc.start if isinstance(end_loc, slice) else end_loc[0]
    cummax_until_end = prices.iloc[: end_loc + 1].cummax()
    start_idx = cummax_until_end.idxmax()

    if end_loc < len(prices) - 1:
        recovery_mask = prices.iloc[end_loc + 1 :] >= cummax_until_end.iloc[end_loc]
        recovery_idx = prices.iloc[end_loc + 1 :][recovery_mask]
        if len(recovery_idx) > 0:
            if isinstance(prices.index, pd.DatetimeIndex):
                recovery_days = (recovery_idx.index[0] - end_idx).days
            else:
                recovery_days = int(recovery_idx.index[0]) - int(end_idx)
        else:
            recovery_days = -1
    else:
        recovery_days = 0

    return DrawdownResult(
        max_drawdown=max_dd,
        start_date=start_idx,
        end_date=end_idx,
        recovery_days=recovery_days,
    )


def compute_recovery_time(prices: pd.Series) -> dict:
    if len(prices) == 0:
        return {
            "max_recovery_days": 0,
            "current_recovery_days": 0,
            "in_drawdown": False,
        }

    drawdown = compute_drawdown(prices)
    cummax = prices.cummax()

    in_drawdown = drawdown.iloc[-1] > 0.001

    if in_drawdown:
        last_high_idx = prices[prices == cummax.iloc[-1]].index[0]
        if isinstance(prices.index, pd.DatetimeIndex):
            current_recovery = (prices.index[-1] - last_high_idx).days
        else:
            current_recovery = int(prices.index[-1] - last_high_idx)
    else:
        current_recovery = 0

    in_dd = False
    dd_start = None
    max_recovery = 0
    for i in range(len(prices)):
        if drawdown.iloc[i] > 0.001 and not in_dd:
            in_dd = True
            dd_start = cummax.iloc[: i + 1].idxmax()
        elif drawdown.iloc[i] < 0.001 and in_dd:
            in_dd = False
            if dd_start is not None:
                if isinstance(prices.index, pd.DatetimeIndex):
                    recovery_days = (prices.index[i] - dd_start).days
                else:
                    recovery_days = int(prices.index[i] - dd_start)
                max_recovery = max(max_recovery, recovery_days)
                dd_start = None

    if in_dd and dd_start is not None:
        if isinstance(prices.index, pd.DatetimeIndex):
            recovery_days = (prices.index[-1] - dd_start).days
        else:
            recovery_days = int(prices.index[-1] - dd_start)
        max_recovery = max(max_recovery, recovery_days)

    return {
        "max_recovery_days": max_recovery,
        "current_recovery_days": current_recovery if in_drawdown else 0,
        "in_drawdown": in_drawdown,
    }


def compute_absolute_drawdown(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=float)
    return series - series.cummax()


def compute_max_absolute_drawdown(series: pd.Series) -> float:
    dd = compute_absolute_drawdown(series)
    if dd.empty:
        return 0.0
    return float(dd.min())


def monitor_drawdown_from_prices(
    prices: pd.Series,
    threshold: float = 0.1,
) -> dict:
    if prices.empty:
        return {
            "current_drawdown": np.nan,
            "max_drawdown": np.nan,
            "exceeds_threshold": False,
            "alert": False,
        }

    drawdown = compute_drawdown(prices)
    current_dd = drawdown.iloc[-1]
    max_dd = drawdown.max()

    return {
        "current_drawdown": current_dd,
        "max_drawdown": max_dd,
        "exceeds_threshold": current_dd > threshold,
        "alert": current_dd > threshold,
    }


def calculate_ulcer_index(
    prices: pd.Series,
    window: int = 14,
) -> float:
    if prices.empty or len(prices) < 2:
        return 0.0
    dd = compute_drawdown(prices)
    dd_sq = dd**2
    window = min(window, len(dd_sq))
    mean_sq = dd_sq.rolling(window).mean().dropna()
    if mean_sq.empty:
        return 0.0
    return float(np.sqrt(mean_sq.iloc[-1]))


def calculate_ulcer_index_series(
    prices: pd.Series,
    window: int = 14,
) -> pd.Series:
    if prices.empty or len(prices) < window:
        return pd.Series(dtype=float)
    dd = compute_drawdown(prices)
    ui = dd.rolling(window).apply(lambda x: float(np.sqrt(np.mean(x**2))), raw=True)
    return ui


def monitor_drawdown(
    symbol: str,
    threshold: float = 0.1,
    end_date: str | None = None,
) -> dict:
    df = get_stock_daily(symbol, end_date=end_date, count=250)

    if df.empty:
        return {
            "symbol": symbol,
            "current_drawdown": np.nan,
            "max_drawdown": np.nan,
            "exceeds_threshold": False,
            "alert": False,
        }

    result = monitor_drawdown_from_prices(df["close"], threshold=threshold)
    result["symbol"] = symbol
    return result


def portfolio_stop_loss_overlay(
    returns: pd.Series,
    threshold: float = -0.20,
    min_days: int = 60,
) -> pd.Series:
    """后处理回撤止损 — NAV 跌至峰值以下 threshold 后全部转现金.

    Args:
        returns: 日收益序列 (小数, e.g. 0.01 = 1%)
        threshold: 回撤阈值 (e.g. -0.20 = -20%)
        min_days: 最小运行天数, 此前的回撤不触发

    Returns:
        加入了止损的日收益序列 (触发后全部为 0.0)
    """
    if returns.empty:
        return returns
    nav = (1 + returns).cumprod()
    peak = nav.cummax()
    dd = (nav - peak) / peak
    triggered = dd <= threshold
    if not triggered.any():
        return returns
    first_hit_idx = triggered.idxmax()
    first_hit_loc = returns.index.get_loc(first_hit_idx)
    if isinstance(first_hit_loc, slice):
        first_hit_loc = first_hit_loc.start
    if isinstance(first_hit_loc, np.ndarray):
        first_hit_loc = int(first_hit_loc[0])
    if first_hit_loc < min_days:
        return returns
    mask = np.arange(len(returns)) < first_hit_loc
    result = returns.where(pd.Series(mask, index=returns.index), 0.0)
    return result
