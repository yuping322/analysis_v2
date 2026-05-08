"""
情绪因子模块 (Sentiment)
"""
from __future__ import annotations

from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide, trim_result as _trim_result


@FactorRegistry.register("ar", aliases=["AR", "ar_indicator"])
class ARFactor(FactorBase):
    name = "ar"
    category = "sentiment"
    description = "人气指标 = N日内(最高价-开市价)之和 / N日内(开市价-最低价)之和 * 100"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        ho = df['high'] - df['open']
        ol = np.maximum(df['open'] - df['low'], 0.0001)
        result = ho.rolling(window=window).sum() / ol.rolling(window=window).sum() * 100
        return _trim_result(result, count)

@FactorRegistry.register("a_arbr", aliases=["ARBR"])
class ARBRFactor(FactorBase):
    name = "a_arbr"
    category = "sentiment"
    description = "ARBR = AR - BR"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        prev_close = df['close'].shift(1)
        hc = np.maximum(df['high'] - prev_close, 0)
        cl = np.maximum(prev_close - df['low'], 0)
        cl_safe = cl.replace(0, 1e-12)
        result = hc.rolling(window=window).sum() / cl_safe.rolling(window=window).sum() * 100
        return _trim_result(result, count)

# (已删除) share_turnover_20d 与 average_turnover_20d 完全重复，统一使用 average_turnover_20d
# @FactorRegistry.register("share_turnover_20d", aliases=["SHARE_TURNOVER_20D"])
# class ShareTurnover20dFactor(FactorBase):
#     name = "share_turnover_20d"
#     category = "sentiment"
#     description = "20日股份换手率"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         count = kwargs.get("count")
#         fetch_count = max(count + 50, 250) if count else 250
#         df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
#         if df.empty:
#             return pd.Series(dtype=float)
#         if 'turnover_rate' not in df.columns:
#             return pd.Series(dtype=float)
#         result = df['turnover_rate'].rolling(window=20).mean()
#         return _trim_result(result, count)

# (已删除) share_turnover_60d 与 average_turnover_60d 完全重复，统一使用 average_turnover_60d
# @FactorRegistry.register("share_turnover_60d", aliases=["SHARE_TURNOVER_60D"])
# class ShareTurnover60dFactor(FactorBase):
#     name = "share_turnover_60d"
#     category = "sentiment"
#     description = "60日股份换手率"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         count = kwargs.get("count")
#         fetch_count = max(count + 50, 250) if count else 250
#         df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
#         if df.empty:
#             return pd.Series(dtype=float)
#         if 'turnover_rate' not in df.columns:
#             return pd.Series(dtype=float)
#         result = df['turnover_rate'].rolling(window=60).mean()
#         return _trim_result(result, count)

@FactorRegistry.register("turnover_volatility", aliases=["TURNOVER_VOLATILITY"])
class TurnoverVolatilityFactor(FactorBase):
    name = "turnover_volatility"
    category = "sentiment"
    description = "换手率相对波动率 = 20个交易日个股换手率的标准差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=20).std()
        return _trim_result(result, count)

@FactorRegistry.register("psy", aliases=["PSY", "psy_indicator"])
class PSYFactor(FactorBase):
    name = "psy"
    category = "sentiment"
    description = "心理线指标 = 12日内上涨的天数 / 12 * 100"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        up_days = (df['close'] > df['close'].shift(1)).astype(int)
        result = up_days.rolling(window=12).sum() / 12 * 100
        return _trim_result(result, count)


@FactorRegistry.register("vr", aliases=["VR", "volume_ratio"])
class VRFactor(FactorBase):
    name = "vr"
    category = "sentiment"
    description = "成交量比率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        prev_close = df['close'].shift(1)
        avs = (df['close'] > prev_close).astype(int) * df['volume']
        bvs = (df['close'] < prev_close).astype(int) * df['volume']
        cvs = (df['close'] == prev_close).astype(int) * df['volume']
        numerator = avs.rolling(window=window).sum() + 0.5 * cvs.rolling(window=window).sum()
        denominator = bvs.rolling(window=window).sum() + 0.5 * cvs.rolling(window=window).sum()
        result = (numerator / denominator.replace(0, np.nan)) * 100
        return _trim_result(result, count)

@FactorRegistry.register("wvad", aliases=["WVAD"])
class WVADFactor(FactorBase):
    name = "wvad"
    category = "sentiment"
    description = "威廉变异离散量"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 6
        hl = df['high'] - df['low']
        hl_safe = hl.replace(0, np.nan)
        co_vol = (df['close'] - df['open']) / hl_safe * df['volume']
        result = co_vol.rolling(window=window).sum()
        return _trim_result(result, count)

@FactorRegistry.register("mawvad", aliases=["MAWVAD"])
class MAWVADFactor(FactorBase):
    name = "mawvad"
    category = "sentiment"
    description = "因子WVAD的6日均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 6
        hl = df['high'] - df['low']
        hl_safe = hl.replace(0, np.nan)
        co_vol = (df['close'] - df['open']) / hl_safe * df['volume']
        wvad = co_vol.rolling(window=window).sum()
        result = wvad.rolling(window=6).mean()
        return _trim_result(result, count)

@FactorRegistry.register("vdiff", aliases=["VDIFF"])
class VDIFFFactor(FactorBase):
    name = "vdiff"
    category = "sentiment"
    description = "VMACD中间变量"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        vema12 = df['volume'].ewm(span=12, adjust=False).mean()
        vema26 = df['volume'].ewm(span=26, adjust=False).mean()
        result = vema12 - vema26
        return _trim_result(result, count)

@FactorRegistry.register("vdea", aliases=["VDEA"])
class VDEAFactor(FactorBase):
    name = "vdea"
    category = "sentiment"
    description = "VMACD中间变量"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        vema12 = df['volume'].ewm(span=12, adjust=False).mean()
        vema26 = df['volume'].ewm(span=26, adjust=False).mean()
        vdiff = vema12 - vema26
        result = vdiff.ewm(span=9, adjust=False).mean()
        return _trim_result(result, count)

@FactorRegistry.register("vmacd", aliases=["VMACD"])
class VMACDFactor(FactorBase):
    name = "vmacd"
    category = "sentiment"
    description = "成交量指数平滑异同移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        vema12 = df['volume'].ewm(span=12, adjust=False).mean()
        vema26 = df['volume'].ewm(span=26, adjust=False).mean()
        vdiff = vema12 - vema26
        vdea = vdiff.ewm(span=9, adjust=False).mean()
        result = vdiff - vdea
        return _trim_result(result, count)


__all__ = [
    "ARFactor",
    "ARBRFactor",
    "AverageTurnover120dFactor",
    "AverageTurnover20dFactor",
    "AverageTurnover60dFactor",
    "BRFactor",
    "MAWVADFactor",
    "ShareTurnover20dFactor",
    "ShareTurnover60dFactor",
    "TurnoverVolatilityFactor",
    "VDEAFactor",
    "VDIFFFactor",
    "VMACDFactor",
    "VRFactor",
    "WVADFactor",
]
