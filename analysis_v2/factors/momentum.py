"""
动量因子扩展

基于日K线OHLCV数据计算的动量类因子，category="momentum"
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result


def _safe_ema(series, span):
    """Compute EMA with span."""
    return series.ewm(span=span, adjust=False).mean()


def _safe_divide(numerator, denominator, default=np.nan):
    """Safe division avoiding divide by zero."""
    result = numerator / denominator.replace(0, np.nan)
    result = result.replace([np.inf, -np.inf], default)
    return result


# =============================================================================
# Aroon指标
# =============================================================================

@FactorRegistry.register("aroon_up_25", aliases=["AROON_UP_25", "aroon_up_25"])
class AroonUp25Factor(FactorBase):
    name = "aroon_up_25"
    category = "momentum"
    description = "Aroon指标上轨，N=25"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs, default_count=300)
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_high = df['high'].rolling(window=window)
        result = (window - rolling_high.apply(lambda x: (window - 1) - np.argmax(x), raw=True)) / window * 100
        return _trim_result(result, count)


@FactorRegistry.register("aroon_down_25", aliases=["AROON_DOWN_25", "aroon_down_25"])
class AroonDown25Factor(FactorBase):
    name = "aroon_down_25"
    category = "momentum"
    description = "Aroon指标下轨，N=25"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs, default_count=300)
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_low = df['low'].rolling(window=window)
        result = (window - rolling_low.apply(lambda x: (window - 1) - np.argmin(x), raw=True)) / window * 100
        return _trim_result(result, count)


# =============================================================================
# 梅斯线
# =============================================================================

@FactorRegistry.register("mass", aliases=["MASS"])
class MASSFactor(FactorBase):
    name = "mass"
    category = "momentum"
    description = "梅斯线 = MASS(N1=9, N2=25, M=6)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs, default_count=300)
        if df.empty:
            return pd.Series(dtype=float)
        n1, n2, m = 9, 25, 6
        ema1 = _safe_ema(df['high'] - df['low'], n1)
        ema2 = _safe_ema(ema1, n2)
        ratio = _safe_divide(ema1, ema2)
        result = ratio.rolling(window=m).sum()
        return _trim_result(result, count)


# =============================================================================
# 排名
# =============================================================================

@FactorRegistry.register("rank_1m", aliases=["RANK_1M", "Rank1M"])
class Rank1mFactor(FactorBase):
    name = "rank_1m"
    category = "momentum"
    description = "1减去过去一个月收益率排名与股票总数的比值（单股票滚动百分位近似）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs, default_count=300)
        if df.empty:
            return pd.Series(dtype=float)
        window = 20
        returns = df['close'].pct_change()

        def _rank_percentile(x):
            if len(x) < 2:
                return np.nan
            current = x[-1]
            rank = (x <= current).sum()
            return 1 - rank / len(x)

        result = returns.rolling(window=window).apply(_rank_percentile, raw=True)
        return _trim_result(result, count)


__all__ = [
    "AroonUp25Factor",
    "AroonDown25Factor",
    "MASSFactor",
    "Rank1mFactor",
]
