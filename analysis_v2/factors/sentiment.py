"""
情绪因子模块 (Sentiment)
"""
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide


def _fetch_ohlcv(self, symbol, end_date, kwargs):
    """Fetch OHLCV data respecting kwargs count with warmup buffer."""
    count = kwargs.get("count")
    fetch_count = max(count + 50, 100) if count else 100
    return self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq"), count


def _fetch_turnover(self, symbol, end_date, kwargs):
    """Fetch turnover data (uses get_stock_daily which includes turnover_rate)."""
    count = kwargs.get("count")
    fetch_count = max(count + 50, 100) if count else 100
    return self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq"), count


def _trim_result(result, count):
    """Trim result to requested count."""
    if count is not None and count > 0:
        return result.tail(count)
    return result


@FactorRegistry.register("ar", aliases=["AR", "ar_indicator"])
class ARFactor(FactorBase):
    name = "ar"
    category = "sentiment"
    description = "人气指标 = N日内(最高价-开市价)之和 / N日内(开市价-最低价)之和 * 100"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        ho = df['high'] - df['open']
        ol = np.maximum(df['open'] - df['low'], 0.0001)
        result = ho.rolling(window=window).sum() / ol.rolling(window=window).sum() * 100
        return _trim_result(result, count)

@FactorRegistry.register("arbr", aliases=["ARBR"])
class ARBRFactor(FactorBase):
    name = "arbr"
    category = "sentiment"
    description = "ARBR = AR - BR"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        ho = df['high'] - df['open']
        ol = np.maximum(df['open'] - df['low'], 0.0001)
        ar = ho.rolling(window=window).sum() / ol.rolling(window=window).sum() * 100
        prev_close = df['close'].shift(1)
        hc = np.maximum(df['high'] - prev_close, 0)
        cl = np.maximum(prev_close - df['low'], 0)
        cl_safe = cl.replace(0, 1e-12)
        br = hc.rolling(window=window).sum() / cl_safe.rolling(window=window).sum() * 100
        result = ar - br
        return _trim_result(result, count)

@FactorRegistry.register("average_turnover_120d", aliases=["AVERAGE_TURNOVER_120D", "avg_turnover_120d"])
class AverageTurnover120dFactor(FactorBase):
    name = "average_turnover_120d"
    category = "sentiment"
    description = "120日平均换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_turnover(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=120).mean()
        return _trim_result(result, count)

@FactorRegistry.register("average_turnover_20d", aliases=["AVERAGE_TURNOVER_20D", "avg_turnover_20d"])
class AverageTurnover20dFactor(FactorBase):
    name = "average_turnover_20d"
    category = "sentiment"
    description = "20日平均换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_turnover(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=20).mean()
        return _trim_result(result, count)

@FactorRegistry.register("average_turnover_60d", aliases=["AVERAGE_TURNOVER_60D", "avg_turnover_60d"])
class AverageTurnover60dFactor(FactorBase):
    name = "average_turnover_60d"
    category = "sentiment"
    description = "60日平均换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_turnover(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=60).mean()
        return _trim_result(result, count)

@FactorRegistry.register("br", aliases=["BR", "br_indicator"])
class BRFactor(FactorBase):
    name = "br"
    category = "sentiment"
    description = "意愿指标 = N日内(最高价-昨日收盘价)之和 / N日内(昨日收盘价-最低价)之和 * 100"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        prev_close = df['close'].shift(1)
        hc = np.maximum(df['high'] - prev_close, 0)
        cl = np.maximum(prev_close - df['low'], 0)
        cl_safe = cl.replace(0, 1e-12)
        result = hc.rolling(window=window).sum() / cl_safe.rolling(window=window).sum() * 100
        return _trim_result(result, count)

@FactorRegistry.register("share_turnover_20d", aliases=["SHARE_TURNOVER_20D"])
class ShareTurnover20dFactor(FactorBase):
    name = "share_turnover_20d"
    category = "sentiment"
    description = "20日股份换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_turnover(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=20).mean()
        return _trim_result(result, count)

@FactorRegistry.register("share_turnover_60d", aliases=["SHARE_TURNOVER_60D"])
class ShareTurnover60dFactor(FactorBase):
    name = "share_turnover_60d"
    category = "sentiment"
    description = "60日股份换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_turnover(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=60).mean()
        return _trim_result(result, count)

@FactorRegistry.register("turnover_volatility", aliases=["TURNOVER_VOLATILITY"])
class TurnoverVolatilityFactor(FactorBase):
    name = "turnover_volatility"
    category = "sentiment"
    description = "换手率相对波动率 = 20个交易日个股换手率的标准差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=20).std()
        return _trim_result(result, count)


__all__ = [
    "ARFactor",
    "ARBRFactor",
    "AverageTurnover120dFactor",
    "AverageTurnover20dFactor",
    "AverageTurnover60dFactor",
    "BRFactor",
    "ShareTurnover20dFactor",
    "ShareTurnover60dFactor",
    "TurnoverVolatilityFactor",
]
