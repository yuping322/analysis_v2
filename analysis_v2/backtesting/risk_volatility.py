"""
波动率风控模块
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.data_context import DataSourceContext
from ..core.types import VolatilityResult
from ..indicators import atr


def compute_volatility_from_prices(
    prices: pd.Series,
    high: pd.Series = None,
    low: pd.Series = None,
    window: int = 20,
    annualize: bool = True,
) -> VolatilityResult:
    """
    Pure computation: calculate volatility metrics from price series.

    Args:
        prices: Close price series.
        high: High price series (for ATR). Can be None.
        low: Low price series (for ATR). Can be None.
        window: Window size for volatility calculation.
        annualize: Whether to annualize volatility.

    Returns:
        VolatilityResult with volatility, atr, atr_ratio.
    """
    if prices.empty or len(prices) < window:
        return VolatilityResult(volatility=np.nan, atr=np.nan, atr_ratio=np.nan)

    returns = prices.pct_change(fill_method=None)
    volatility = returns.rolling(window=window).std().iloc[-1]
    if annualize:
        volatility = volatility * np.sqrt(252)

    atr_value = np.nan
    atr_ratio = np.nan
    if high is not None and low is not None and len(high) >= window:
        atr_value = atr(high, low, prices, window).iloc[-1]
        atr_ratio = atr_value / prices.iloc[-1] if prices.iloc[-1] > 0 else np.nan

    return VolatilityResult(volatility=volatility, atr=atr_value, atr_ratio=atr_ratio)


def compute_volatility(
    symbol: str, window: int = 20, end_date: str | None = None, annualize: bool = True
) -> dict:
    """
    Calculate volatility metrics by fetching data and delegating to pure function.

    Args:
        symbol: Stock code.
        window: Window size.
        end_date: End date.
        annualize: Whether to annualize.

    Returns:
        Dict with volatility, atr, atr_ratio.
    """
    df = DataSourceContext.get_data_source().get_stock_daily(symbol, end_date=end_date, count=window + 10)

    if df.empty or len(df) < window:
        return {"volatility": np.nan, "atr": np.nan, "atr_ratio": np.nan}

    return compute_volatility_from_prices(
        prices=df["close"],
        high=df["high"],
        low=df["low"],
        window=window,
        annualize=annualize,
    )


def compute_volatility_summary(
    symbol: str, window: int = 20, end_date: str | None = None
) -> dict:
    """
    计算波动率汇总信息（兼容接口）

    Args:
        symbol: 股票代码
        window: 窗口大小
        end_date: 结束日期

    Returns:
        包含 volatility, atr, atr_ratio 的字典
    """
    return compute_volatility(
        symbol=symbol, window=window, end_date=end_date, annualize=True
    )


def compute_volatility_adjusted_position(
    symbol: str, target_volatility: float = 0.15, end_date: str | None = None
) -> float:
    """
    根据波动率计算建议仓位

    Args:
        symbol: 股票代码
        target_volatility: 目标年化波动率
        end_date: 结束日期

    Returns:
        建议仓位比例 (0-1)
    """
    vol_data = compute_volatility(symbol, end_date=end_date)
    current_vol = vol_data["volatility"]

    if np.isnan(current_vol) or current_vol == 0:
        return 0.0

    position = target_volatility / current_vol
    return min(max(position, 0.0), 1.0)


def compute_atr_stop_loss_from_prices(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    multiplier: float = 2.0,
    window: int = 14,
) -> dict:
    """
    Pure computation: calculate ATR-based stop loss from price series.

    Args:
        close: Close price series.
        high: High price series.
        low: Low price series.
        multiplier: ATR multiplier.
        window: ATR window.

    Returns:
        Dict with stop_loss_price, current_price, atr.
    """
    if close.empty:
        return {"stop_loss_price": np.nan, "current_price": np.nan, "atr": np.nan}

    current_price = close.iloc[-1]
    atr_value = atr(high, low, close, window).iloc[-1]
    stop_loss_price = current_price - multiplier * atr_value

    return {
        "stop_loss_price": stop_loss_price,
        "current_price": current_price,
        "atr": atr_value,
    }


def calculate_tail_ratio(
    returns: pd.Series,
    lower_percentile: float = 5.0,
    upper_percentile: float = 95.0,
) -> float:
    """Tail Ratio = upper_percentile / abs(lower_percentile).

    Measures fatness of tails. > 1 means upside tail is fatter,
    < 1 means downside tail is fatter, 1 = symmetric tails.
    """
    returns = returns.dropna()
    if len(returns) < 20:
        return 1.0
    upper = float(returns.quantile(upper_percentile / 100.0))
    lower = float(returns.quantile(lower_percentile / 100.0))
    if abs(lower) == 0:
        return 1.0
    return upper / abs(lower)


def calculate_downside_deviation(
    returns: pd.Series,
    threshold: float = 0.0,
    annual_trading_days: int = 252,
) -> float:
    """Downside deviation (returns below threshold)."""
    returns = returns.dropna()
    if len(returns) < 2:
        return 0.0
    downside = returns[returns < threshold]
    if len(downside) == 0:
        return 0.0
    return float(downside.std() * np.sqrt(annual_trading_days))


def compute_atr_stop_loss(
    symbol: str, multiplier: float = 2.0, window: int = 14, end_date: str | None = None
) -> dict:
    """
    Calculate ATR-based stop loss by fetching data and delegating to pure function.

    Args:
        symbol: Stock code.
        multiplier: ATR multiplier.
        window: ATR window.
        end_date: End date.

    Returns:
        Dict with stop_loss_price, current_price, atr.
    """
    df = DataSourceContext.get_data_source().get_stock_daily(symbol, end_date=end_date, count=window + 10)

    if df.empty:
        return {"stop_loss_price": np.nan, "current_price": np.nan, "atr": np.nan}

    return compute_atr_stop_loss_from_prices(
        close=df["close"],
        high=df["high"],
        low=df["low"],
        multiplier=multiplier,
        window=window,
    )


# ── Stubs for __init__.py compatibility ──

def calculate_downside_deviation(returns, target=0.0):
    """Semideviation below target."""
    return returns[returns < target].std()

def calculate_tail_ratio(returns, percentile=5):
    """Ratio of avg gain in top (1-pctile) days to avg loss in bottom pctile days."""
    import numpy as np
    q = np.percentile(returns, percentile)
    tail = returns[returns <= q]
    right_q = np.percentile(returns, 100 - percentile)
    right_tail = returns[returns >= right_q]
    if len(tail) == 0 or tail.sum() == 0:
        return 0.0
    return abs(right_tail.mean() / tail.mean())

def compute_volatility_adjusted_position(weights, vol, target_vol=0.15):
    """Scale position to target volatility."""
    import numpy as np
    current_vol = np.sqrt(np.dot(weights, np.dot(vol, weights)))
    if current_vol < 1e-8:
        return weights
    return weights * target_vol / current_vol

def compute_volatility_from_prices(prices, window=20):
    """Annualized rolling volatility from price series."""
    return prices.pct_change().rolling(window).std() * (252 ** 0.5)

def compute_volatility_summary(returns, window=60):
    """Summary of realized, forecast, and tail vol."""
    import pandas as pd
    import numpy as np
    return pd.DataFrame({
        'realized_vol': returns.rolling(window).std() * np.sqrt(252),
        'tail_ratio_5': returns.rolling(window).apply(lambda x: calculate_tail_ratio(x, 5)),
    })

