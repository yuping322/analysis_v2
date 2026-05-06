"""
回撤风控模块
"""
from typing import Optional
import pandas as pd
import numpy as np

from ..core.types import DrawdownResult
from ..data import get_stock_daily


def compute_drawdown(prices: pd.Series) -> pd.Series:
    """
    计算回撤序列
    
    修复：全零价格时返回 NaN 而不是 0.0
    """
    if prices.empty:
        return pd.Series(dtype=float)
    
    cummax = prices.cummax()
    # 避免除零：当 cummax 为 0 时返回 NaN
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdown = (cummax - prices) / cummax
    drawdown = drawdown.where(cummax != 0, np.nan)
    return drawdown


def compute_max_drawdown(prices: pd.Series) -> DrawdownResult:
    """
    计算最大回撤
    
    修复：检查非唯一索引并抛出 ValueError
    """
    if prices.empty:
        return DrawdownResult(max_drawdown=0.0, start_date=None, end_date=None, recovery_days=0)

    # 检查索引是否唯一
    if not prices.index.is_unique:
        raise ValueError("Found non-unique values in index")

    drawdown = compute_drawdown(prices)

    if drawdown.empty:
        return DrawdownResult(max_drawdown=0.0, start_date=None, end_date=None, recovery_days=0)

    max_dd = drawdown.max()

    if max_dd == 0 or pd.isna(max_dd):
        return DrawdownResult(max_drawdown=0.0, start_date=None, end_date=None, recovery_days=0)

    # 找到最大回撤结束点
    try:
        end_idx = drawdown.idxmax()
    except ValueError:
        return DrawdownResult(max_drawdown=0.0, start_date=None, end_date=None, recovery_days=0)

    # 找到最大回撤开始点（在此之前的高点）
    end_loc = prices.index.get_loc(end_idx)
    if isinstance(end_loc, (slice, np.ndarray)):
        end_loc = end_loc.start if isinstance(end_loc, slice) else end_loc[0]
    cummax_until_end = prices.iloc[:end_loc + 1].cummax()
    start_idx = cummax_until_end.idxmax()

    # 计算恢复天数
    if end_loc < len(prices) - 1:
        recovery_idx = prices.iloc[end_loc + 1:][prices.iloc[end_loc + 1:] >= cummax_until_end.iloc[end_loc]]
        if len(recovery_idx) > 0:
            if isinstance(prices.index, pd.DatetimeIndex):
                recovery_days = (recovery_idx.index[0] - end_idx).days
            else:
                recovery_days = int(recovery_idx.index[0]) - int(end_idx)
        else:
            recovery_days = -1
    else:
        recovery_days = 0

    return DrawdownResult(max_drawdown=max_dd, start_date=start_idx, end_date=end_idx, recovery_days=recovery_days)


def compute_recovery_time(prices: pd.Series) -> dict:
    """
    计算回撤恢复时间
    
    Args:
        prices: 价格序列
    
    Returns:
        包含 max_recovery_days, current_recovery_days, in_drawdown 的字典
    """
    if len(prices) == 0:
        return {
            'max_recovery_days': 0,
            'current_recovery_days': 0,
            'in_drawdown': False
        }

    drawdown = compute_drawdown(prices)
    cummax = prices.cummax()

    in_drawdown = drawdown.iloc[-1] > 0.001
    
    # 计算当前回撤天数
    if in_drawdown:
        last_high_idx = prices[prices == cummax.iloc[-1]].index[0]
        if isinstance(prices.index, pd.DatetimeIndex):
            current_recovery = (prices.index[-1] - last_high_idx).days
        else:
            current_recovery = int(prices.index[-1] - last_high_idx)
    else:
        current_recovery = 0
    
    # 计算历史最大恢复时间
    max_recovery = 0
    in_dd = False
    dd_start = None
    
    for i in range(len(prices)):
        if drawdown.iloc[i] > 0.001 and not in_dd:
            in_dd = True
            dd_start = cummax.iloc[:i+1].idxmax()
        elif drawdown.iloc[i] < 0.001 and in_dd:
            in_dd = False
            if dd_start is not None:
                if isinstance(prices.index, pd.DatetimeIndex):
                    recovery_days = (prices.index[i] - dd_start).days
                else:
                    recovery_days = int(prices.index[i] - dd_start)
                max_recovery = max(max_recovery, recovery_days)
                dd_start = None
    
    # 如果还在回撤中
    if in_dd and dd_start is not None:
        if isinstance(prices.index, pd.DatetimeIndex):
            recovery_days = (prices.index[-1] - dd_start).days
        else:
            recovery_days = int(prices.index[-1] - dd_start)
        max_recovery = max(max_recovery, recovery_days)
    
    return {
        'max_recovery_days': max_recovery,
        'current_recovery_days': current_recovery if in_drawdown else 0,
        'in_drawdown': in_drawdown
    }


def compute_absolute_drawdown(series: pd.Series) -> pd.Series:
    """通用绝对回撤序列: series - cummax(series)，返回负值或零。
    可用于任意累积序列（价格、累积收益等），不限于价格回撤。
    """
    if series.empty:
        return pd.Series(dtype=float)
    return series - series.cummax()


def compute_max_absolute_drawdown(series: pd.Series) -> float:
    """通用最大绝对回撤（最负的回撤值）"""
    dd = compute_absolute_drawdown(series)
    if dd.empty:
        return 0.0
    return float(dd.min())


def monitor_drawdown_from_prices(
    prices: pd.Series,
    threshold: float = 0.1,
) -> dict:
    """
    Pure computation: monitor drawdown from price series.

    Args:
        prices: Price series.
        threshold: Drawdown alert threshold.

    Returns:
        Drawdown monitoring results.
    """
    if prices.empty:
        return {
            'current_drawdown': np.nan,
            'max_drawdown': np.nan,
            'exceeds_threshold': False,
            'alert': False
        }

    drawdown = compute_drawdown(prices)
    current_dd = drawdown.iloc[-1]
    max_dd = drawdown.max()

    return {
        'current_drawdown': current_dd,
        'max_drawdown': max_dd,
        'exceeds_threshold': current_dd > threshold,
        'alert': current_dd > threshold
    }


def calculate_ulcer_index(
    prices: pd.Series,
    window: int = 14,
) -> float:
    """Ulcer Index = sqrt(mean(drawdown^2)), measures drawdown severity.

    A lower value means less downside risk.
    """
    if prices.empty or len(prices) < 2:
        return 0.0
    dd = compute_drawdown(prices)
    if len(dd) < window:
        window = len(dd)
    dd_sq_mean = dd.rolling(window).mean().dropna()
    if dd_sq_mean.empty:
        return 0.0
    return float(np.sqrt(dd_sq_mean.iloc[-1]))


def calculate_ulcer_index_series(
    prices: pd.Series,
    window: int = 14,
) -> pd.Series:
    """Rolling Ulcer Index time series."""
    if prices.empty or len(prices) < window:
        return pd.Series(dtype=float)
    dd = compute_drawdown(prices)
    ui = dd.rolling(window).apply(lambda x: float(np.sqrt(np.mean(x ** 2))), raw=True)
    return ui


def monitor_drawdown(
    symbol: str,
    threshold: float = 0.1,
    end_date: Optional[str] = None
) -> dict:
    """
    Monitor stock drawdown by fetching data and delegating to pure function.

    Args:
        symbol: Stock code.
        threshold: Drawdown alert threshold.
        end_date: End date.

    Returns:
        Drawdown monitoring results.
    """
    df = get_stock_daily(symbol, end_date=end_date, count=250)

    if df.empty:
        return {
            'symbol': symbol,
            'current_drawdown': np.nan,
            'max_drawdown': np.nan,
            'exceeds_threshold': False,
            'alert': False
        }

    result = monitor_drawdown_from_prices(df['close'], threshold=threshold)
    result['symbol'] = symbol
    return result