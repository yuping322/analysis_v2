"""
情绪类因子

基于换手率(turnover_rate)的情绪因子
"""
from typing import Optional
import pandas as pd

from .base import FactorBase, FactorRegistry


def _fetch_turnover(self, symbol, end_date, kwargs):
    """Fetch data with buffer for turnover rate calculations."""
    count = kwargs.get("count")
    fetch_count = max(count + 130, 150) if count else 150
    return self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq"), count


def _trim_result(result, count):
    """Trim result to requested count."""
    if count is not None and count > 0:
        return result.tail(count)
    return result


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