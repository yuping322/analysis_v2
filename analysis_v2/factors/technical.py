"""
技术因子

基于 core.indicators 实现的技术因子
"""
from __future__ import annotations

import logging
from typing import Optional
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result, safe_divide
from ..indicators import (
    ma, ema, macd, rsi, kdj, boll, boll_width, atr, roc, momentum
)


def _plrc_slope(close_series, window):
    """Normalized linear regression slope: (close / mean(close)) = beta * t + alpha"""
    def _slope(x):
        if len(x) < 2:
            return np.nan
        y = x / np.mean(x)
        t = np.arange(len(y))
        coeffs = np.polyfit(t, y, 1)
        return coeffs[0]
    return close_series.rolling(window=window).apply(_slope, raw=True)


@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(FactorBase):
    name = "ma_5"
    category = "technical"
    description = "5日移动平均线"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 5)
        return _trim_result(result, count)


@FactorRegistry.register("ma_10", aliases=["MA10", "ma10"])
class MA10Factor(FactorBase):
    name = "ma_10"
    category = "technical"
    description = "10日移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("ma_20", aliases=["MA20", "ma20"])
class MA20Factor(FactorBase):
    name = "ma_20"
    category = "technical"
    description = "20日移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("ma_60", aliases=["MA60", "ma60"])
class MA60Factor(FactorBase):
    name = "ma_60"
    category = "technical"
    description = "60日均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 60)
        return _trim_result(result, count)


@FactorRegistry.register("ma_120", aliases=["MA120", "ma120"])
class MA120Factor(FactorBase):
    name = "ma_120"
    category = "technical"
    description = "120日均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 120)
        return _trim_result(result, count)


@FactorRegistry.register("a_ema_5", aliases=["ema5", "ema_5"])
class EMA5Factor(FactorBase):
    name = "a_ema_5"
    category = "technical"
    description = "5日指数移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 5)
        return _trim_result(result, count)


@FactorRegistry.register("ema_12", aliases=["EMA12", "ema12"])
class EMA12Factor(FactorBase):
    name = "ema_12"
    category = "technical"
    description = "12日指数移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 12)
        return _trim_result(result, count)


@FactorRegistry.register("ema_10", aliases=["EMA10", "ema10"])
class EMA10Factor(FactorBase):
    name = "ema_10"
    category = "technical"
    description = "10日指数移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("ema_20", aliases=["EMA20", "ema20"])
class EMA20Factor(FactorBase):
    name = "ema_20"
    category = "technical"
    description = "20日指数移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("ema_26", aliases=["EMA26", "ema26"])
class EMA26Factor(FactorBase):
    name = "ema_26"
    category = "technical"
    description = "26日指数移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 26)
        return _trim_result(result, count)


@FactorRegistry.register("macd", aliases=["MACD"])
class MACDFactor(FactorBase):
    name = "macd"
    category = "technical"
    description = "MACD指标"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.DataFrame()

        dif, dea, hist = macd(df['close'])
        result = pd.DataFrame({
            'macd_dif': dif,
            'macd_dea': dea,
            'macd_hist': hist
        })
        return _trim_result(result, count)


@FactorRegistry.register("rsi_6", aliases=["RSI6", "rsi6"])
class RSI6Factor(FactorBase):
    name = "rsi_6"
    category = "technical"
    description = "6日RSI"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = rsi(df['close'], 6)
        return _trim_result(result, count)


@FactorRegistry.register("rsi_14", aliases=["RSI14", "rsi14"])
class RSI14Factor(FactorBase):
    name = "rsi_14"
    category = "technical"
    description = "14日RSI"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = rsi(df['close'], 14)
        return _trim_result(result, count)


@FactorRegistry.register("kdj", aliases=["KDJ"])
class KDJFactor(FactorBase):
    name = "kdj"
    category = "technical"
    description = "KDJ指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.DataFrame()

        k, d, j = kdj(df['high'], df['low'], df['close'])
        result = pd.DataFrame({
            'kdj_k': k,
            'kdj_d': d,
            'kdj_j': j
        })
        return _trim_result(result, count)


@FactorRegistry.register("boll", aliases=["BOLL"])
class BollFactor(FactorBase):
    name = "boll"
    category = "technical"
    description = "布林带"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.DataFrame()

        upper, mid, lower = boll(df['close'])
        result = pd.DataFrame({
            'boll_upper': upper,
            'boll_mid': mid,
            'boll_lower': lower
        })
        return _trim_result(result, count)


@FactorRegistry.register("atr_14", aliases=["ATR14", "atr14"])
class ATR14Factor(FactorBase):
    name = "atr_14"
    category = "technical"
    description = "14日平均真实波幅"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = atr(df['high'], df['low'], df['close'], 14)
        return _trim_result(result, count)


@FactorRegistry.register("aroon_down", aliases=["AROON_DOWN", "aroon_down"])
class AroonDownFactor(FactorBase):
    name = "aroon_down"
    category = "technical"
    description = "阿隆下降指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_low = df['low'].rolling(window=window)
        result = (window - rolling_low.apply(lambda x: (window - 1) - np.argmin(x), raw=True)) / window * 100
        return _trim_result(result, count)


# (已删除) _cci 函数统一使用 indicators.cci，此处定义未在 technical.py 中被调用，故移除
# def _cci(high, low, close, window):
#     tp = (high + low + close) / 3
#     tp_mean = tp.rolling(window=window).mean()
#     tp_mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
#     return (tp - tp_mean) / (0.015 * tp_mad.replace(0, np.nan))


# =============================================================================
# MAC5~MAC120: SMA/close 比值 (商业数据源标准，与 batch compute 一致)
# =============================================================================

@FactorRegistry.register("MAC5", aliases=["mac5"])
class MAC5Factor(FactorBase):
    name = "MAC5"
    category = "technical"
    description = "收盘价与5日SMA的比值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma5 = df['close'].rolling(5, min_periods=5).mean()
        result = safe_divide(ma5, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("MAC10", aliases=["mac10"])
class MAC10Factor(FactorBase):
    name = "MAC10"
    category = "technical"
    description = "收盘价与10日SMA的比值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma10 = df['close'].rolling(10, min_periods=10).mean()
        result = safe_divide(ma10, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("MAC20", aliases=["mac20"])
class MAC20Factor(FactorBase):
    name = "MAC20"
    category = "technical"
    description = "收盘价与20日SMA的比值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma20 = df['close'].rolling(20, min_periods=20).mean()
        result = safe_divide(ma20, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("MAC60", aliases=["mac60"])
class MAC60Factor(FactorBase):
    name = "MAC60"
    category = "technical"
    description = "收盘价与60日SMA的比值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma60 = df['close'].rolling(60, min_periods=60).mean()
        result = safe_divide(ma60, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("MAC120", aliases=["mac120"])
class MAC120Factor(FactorBase):
    name = "MAC120"
    category = "technical"
    description = "收盘价与120日SMA的比值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma120 = df['close'].rolling(120, min_periods=120).mean()
        result = safe_divide(ma120, df['close'])
        return _trim_result(result, count)


# (已删除) mac_10 与 ma_10 完全重复，统一使用 ma_10
# @FactorRegistry.register("mac_10", aliases=["MAC10", "mac10"])
# class MAC10Factor(FactorBase):
#     name = "mac_10"
#     category = "technical"
#     description = "10日移动平均线"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         count = kwargs.get("count")
#         fetch_count = max(count + 50, 250) if count else 250
#         df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
#         if df.empty:
#             return pd.Series(dtype=float)
#         result = ma(df['close'], 10)
#         return _trim_result(result, count)


# (已删除) mac_20 与 ma_20 完全重复，统一使用 ma_20
# @FactorRegistry.register("mac_20", aliases=["MAC20", "mac20"])
# class MAC20Factor(FactorBase):
#     name = "mac_20"
#     category = "technical"
#     description = "20日移动平均线"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         count = kwargs.get("count")
#         fetch_count = max(count + 50, 250) if count else 250
#         df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
#         if df.empty:
#             return pd.Series(dtype=float)
#         result = ma(df['close'], 20)
#         return _trim_result(result, count)


# (已删除) mac_60 与 ma_60 完全重复，统一使用 ma_60
# @FactorRegistry.register("mac_60", aliases=["MAC60", "mac60"])
# class MAC60Factor(FactorBase):
#     name = "mac_60"
#     category = "technical"
#     description = "60日长周期均线"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         count = kwargs.get("count")
#         fetch_count = max(count + 50, 250) if count else 250
#         df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
#         if df.empty:
#             return pd.Series(dtype=float)
#         result = ma(df['close'], 60)
#         return _trim_result(result, count)


# (已删除) mac_120 与 ma_120 完全重复，统一使用 ma_120
# @FactorRegistry.register("mac_120", aliases=["MAC120", "mac120"])
# class MAC120Factor(FactorBase):
#     name = "mac_120"
#     category = "technical"
#     description = "120日长周期均线"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         count = kwargs.get("count")
#         fetch_count = max(count + 50, 250) if count else 250
#         df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
#         if df.empty:
#             return pd.Series(dtype=float)
#         result = ma(df['close'], 120)
#         return _trim_result(result, count)


@FactorRegistry.register("average_share_turnover_annual", aliases=["AVERAGE_SHARE_TURNOVER_ANNUAL"])
class AverageShareTurnoverAnnualFactor(FactorBase):
    name = "average_share_turnover_annual"
    category = "technical"
    description = "年均换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # 需要额外获取240天数据用于warmup
        fetch_count = max(count + 240, 490) if count else 490
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=240).mean()
        return _trim_result(result, count)


@FactorRegistry.register("share_turnover_monthly", aliases=["SHARE_TURNOVER_MONTHLY"])
class ShareTurnoverMonthlyFactor(FactorBase):
    name = "share_turnover_monthly"
    category = "technical"
    description = "月均换手率"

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


@FactorRegistry.register("boll_up", aliases=["BOLL_UP"])
class BollUpFactor(FactorBase):
    name = "boll_up"
    category = "technical"
    description = "布林带上轨 (boll 因子的子列引用)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        try:
            boll_factor = FactorRegistry.get("boll")
        except ValueError:
            return pd.Series(dtype=float)
        if boll_factor is None:
            return pd.Series(dtype=float)
        result_df = boll_factor.compute(symbol, end_date=end_date, **kwargs)
        if result_df.empty:
            return pd.Series(dtype=float)
        return result_df['boll_upper']


@FactorRegistry.register("boll_down", aliases=["BOLL_DOWN"])
class BollDownFactor(FactorBase):
    name = "boll_down"
    category = "technical"
    description = "布林带下轨 (boll 因子的子列引用)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        try:
            boll_factor = FactorRegistry.get("boll")
        except ValueError:
            return pd.Series(dtype=float)
        if boll_factor is None:
            return pd.Series(dtype=float)
        result_df = boll_factor.compute(symbol, end_date=end_date, **kwargs)
        if result_df.empty:
            return pd.Series(dtype=float)
        return result_df['boll_lower']


@FactorRegistry.register("atr_6", aliases=["ATR6", "atr6"])
class ATR6Factor(FactorBase):
    name = "atr_6"
    category = "technical"
    description = "6日ATR"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = atr(df['high'], df['low'], df['close'], 6)
        return _trim_result(result, count)


@FactorRegistry.register("boll_width", aliases=["BOLL_WIDTH"])
class BollWidthFactor(FactorBase):
    name = "boll_width"
    category = "technical"
    description = "布林带宽度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = boll_width(df['close'], window=20, num_std=2.0, relative=False)
        return _trim_result(result, count)


@FactorRegistry.register("vol_ratio", aliases=["VOL_RATIO"])
class VolRatioFactor(FactorBase):
    name = "vol_ratio"
    category = "technical"
    description = "成交量比率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 5
        vol_ma = df['volume'].rolling(window=window).mean()
        result = safe_divide(df['volume'], vol_ma)
        return _trim_result(result, count)


@FactorRegistry.register("vwap", aliases=["VWAP"])
class VWAPFactor(FactorBase):
    name = "vwap"
    category = "technical"
    description = "成交量加权平均价"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 20
        cv = df['close'] * df['volume']
        vol_sum = df['volume'].rolling(window=window).sum()
        result = safe_divide(cv.rolling(window=window).sum(), vol_sum)
        return _trim_result(result, count)


@FactorRegistry.register("amount_ratio", aliases=["AMOUNT_RATIO"])
class AmountRatioFactor(FactorBase):
    name = "amount_ratio"
    category = "technical"
    description = "成交额比率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        if "amount" not in df.columns:
            logger.warning("amount_ratio: 'amount' column missing, fallback to volume. symbol=%s", symbol)
            if "volume" not in df.columns:
                return pd.Series(dtype=float)
            vol_ma = df['volume'].rolling(window=5).mean()
            result = safe_divide(df['volume'], vol_ma)
        else:
            amount_ma = df['amount'].rolling(window=5).mean()
            result = safe_divide(df['amount'], amount_ma)
        return _trim_result(result, count)


# =============================================================================
# ROC变动速率（统一使用 indicators.roc）
# =============================================================================

@FactorRegistry.register("roc_6", aliases=["ROC6"])
class ROC6Factor(FactorBase):
    name = "roc_6"
    category = "technical"
    description = "6日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 6)
        return _trim_result(result, count)


@FactorRegistry.register("roc_10", aliases=["ROC_10"])
class ROC10Factor(FactorBase):
    name = "roc_10"
    category = "technical"
    description = "10日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("roc_12", aliases=["ROC12"])
class ROC12Factor(FactorBase):
    name = "roc_12"
    category = "technical"
    description = "12日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 12)
        return _trim_result(result, count)


@FactorRegistry.register("roc_20", aliases=["ROC20"])
class ROC20Factor(FactorBase):
    name = "roc_20"
    category = "technical"
    description = "20日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("roc_60", aliases=["ROC60"])
class ROC60Factor(FactorBase):
    name = "roc_60"
    category = "technical"
    description = "60日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 60)
        return _trim_result(result, count)


@FactorRegistry.register("roc_120", aliases=["ROC120"])
class ROC120Factor(FactorBase):
    name = "roc_120"
    category = "technical"
    description = "120日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 120)
        return _trim_result(result, count)


# =============================================================================
# BIAS乖离率
# =============================================================================

@FactorRegistry.register("bias_5", aliases=["BIAS5"])
class BIAS5Factor(FactorBase):
    name = "bias_5"
    category = "technical"
    description = "5日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 5)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_10", aliases=["BIAS10"])
class BIAS10Factor(FactorBase):
    name = "bias_10"
    category = "technical"
    description = "10日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 10)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_20", aliases=["BIAS20"])
class BIAS20Factor(FactorBase):
    name = "bias_20"
    category = "technical"
    description = "20日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 20)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_60", aliases=["BIAS60"])
class BIAS60Factor(FactorBase):
    name = "bias_60"
    category = "technical"
    description = "60日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 60)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_6", aliases=["BIAS6"])
class BIAS6Factor(FactorBase):
    name = "bias_6"
    category = "technical"
    description = "6日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 6)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_12", aliases=["BIAS12"])
class BIAS12Factor(FactorBase):
    name = "bias_12"
    category = "technical"
    description = "12日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 12)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_24", aliases=["BIAS24"])
class BIAS24Factor(FactorBase):
    name = "bias_24"
    category = "technical"
    description = "24日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 24)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


# =============================================================================
# Momentum动量
# =============================================================================

@FactorRegistry.register("momentum_10", aliases=["MOMENTUM10"])
class Momentum10Factor(FactorBase):
    name = "momentum_10"
    category = "technical"
    description = "10日动量"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = momentum(df['close'], 10)
        return _trim_result(result, count)


# =============================================================================
# EMAC 均线比值因子
# =============================================================================

@FactorRegistry.register("emac_5", aliases=["EMAC5"])
class EMAC5Factor(FactorBase):
    name = "emac_5"
    category = "technical"
    description = "收盘价与5日EMA的比值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema5 = df['close'].ewm(span=5, adjust=False).mean()
        result = safe_divide(ema5, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("emac_10", aliases=["EMAC10"])
class EMAC10Factor(FactorBase):
    name = "emac_10"
    category = "technical"
    description = "收盘价与10日EMA的比值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema10 = df['close'].ewm(span=10, adjust=False).mean()
        result = safe_divide(ema10, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("emac_12", aliases=["EMAC12"])
class EMAC12Factor(FactorBase):
    name = "emac_12"
    category = "technical"
    description = "收盘价与12日EMA的比值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        result = safe_divide(ema12, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("emac_20", aliases=["EMAC20"])
class EMAC20Factor(FactorBase):
    name = "emac_20"
    category = "technical"
    description = "收盘价与20日EMA的比值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema20 = df['close'].ewm(span=20, adjust=False).mean()
        result = safe_divide(ema20, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("emac_26", aliases=["EMAC26"])
class EMAC26Factor(FactorBase):
    name = "emac_26"
    category = "technical"
    description = "收盘价与26日EMA的比值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        result = safe_divide(ema26, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("emac_120", aliases=["EMAC120"])
class EMAC120Factor(FactorBase):
    name = "emac_120"
    category = "technical"
    description = "收盘价与120日EMA的比值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema120 = df['close'].ewm(span=120, adjust=False).mean()
        result = safe_divide(ema120, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("emac_60", aliases=["EMAC60"])
class EMAC60Factor(FactorBase):
    name = "emac_60"
    category = "technical"
    description = "收盘价与60日EMA的比值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema60 = df['close'].ewm(span=60, adjust=False).mean()
        result = safe_divide(ema60, df['close'])
        return _trim_result(result, count)


# =============================================================================
# MACDC MACD柱状图变化
# =============================================================================

@FactorRegistry.register("macdc", aliases=["MACDC"])
class MACDCFactor(FactorBase):
    name = "macdc"
    category = "technical"
    description = "MACD柱状图 / 收盘价 (商业平台标准)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        dif, dea, hist = macd(df['close'])
        result = safe_divide(hist, df['close'])
        return _trim_result(result, count)
