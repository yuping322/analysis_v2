"""
动量因子扩展

基于日K线OHLCV数据计算的动量类因子，category="momentum"
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry


def _fetch_ohlcv(self, symbol, end_date, kwargs):
    """Fetch OHLCV data respecting kwargs count with warmup buffer."""
    count = kwargs.get("count")
    fetch_count = max(count + 50, 250) if count else 300
    return self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq"), count


def _trim_result(result, count):
    """Trim result to requested count."""
    if count is not None and count > 0:
        return result.tail(count)
    return result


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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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


# =============================================================================
# ROC变动速率
# =============================================================================

@FactorRegistry.register("roc_6", aliases=["ROC6"])
class ROC6Factor(FactorBase):
    name = "roc_6"
    category = "momentum"
    description = "6日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(6)) / df['close'].shift(6) * 100
        return _trim_result(result, count)


@FactorRegistry.register("roc_12", aliases=["ROC12"])
class ROC12Factor(FactorBase):
    name = "roc_12"
    category = "momentum"
    description = "12日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(12)) / df['close'].shift(12) * 100
        return _trim_result(result, count)


@FactorRegistry.register("roc_20", aliases=["ROC20"])
class ROC20Factor(FactorBase):
    name = "roc_20"
    category = "momentum"
    description = "20日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(20)) / df['close'].shift(20) * 100
        return _trim_result(result, count)


@FactorRegistry.register("roc_60", aliases=["ROC60"])
class ROC60Factor(FactorBase):
    name = "roc_60"
    category = "momentum"
    description = "60日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(60)) / df['close'].shift(60) * 100
        return _trim_result(result, count)


@FactorRegistry.register("roc_120", aliases=["ROC120"])
class ROC120Factor(FactorBase):
    name = "roc_120"
    category = "momentum"
    description = "120日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(120)) / df['close'].shift(120) * 100
        return _trim_result(result, count)


__all__ = [
    "AroonUp25Factor",
    "AroonDown25Factor",
    "MASSFactor",
    "Rank1mFactor",
    "ROC6Factor",
    "ROC12Factor",
    "ROC20Factor",
    "ROC60Factor",
    "ROC120Factor",
]
