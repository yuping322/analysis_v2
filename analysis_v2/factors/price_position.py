"""
价格位置因子

价格在历史区间中的相对位置
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry
from .compute_fallback_factor import PHASE1_ANCHOR_CLOSE, ComputeFallbackFactor
from analysis_v2.factor_batch._group_rolling import rolling_max, rolling_min


@FactorRegistry.register("percentile_20", aliases=["PERCENTILE_20"])
class Percentile20Factor(ComputeFallbackFactor):
    inputs = PHASE1_ANCHOR_CLOSE
    name = "percentile_20"
    category = "technical"
    description = "20日价格分位数（当前价格在20日区间中的位置）"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "1. 百分位排名 = (当前收盘价 - 窗口内最低价) / (窗口内最高价 - 窗口内最低价)\n"
        "2. 或百分位排名 = 窗口内低于当前价的日数 / 总日数 × 100%\n"
        "公式：Percentile(x) = (x - min(window)) / (max(window) - min(window))\n"
        "注：当窗口内价格恒定（max=min）时返回0.5\n"
        "经济含义：衡量当前价格在过去20个交易日中的相对高低位置\n"
        "符号处理/解读：取值[0,1]，接近1表示价格在区间高位，接近0表示在低位\n"
        "缺失处理：数据不足20日或close列缺失时返回空Series\n"
        "使用场景/局限：用于判断短期超买超卖状态和价格位置"
    )

    def evaluate(self, ctx):
        close = ctx.close
        grp = ctx.group_labels
        lo = rolling_min(close, grp, 20)
        hi = rolling_max(close, grp, 20)
        denom = hi - lo
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(denom == 0, 0.5, (close - lo) / denom)
        return np.asarray(out, dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        def _percentile(x):
            clean = x[~np.isnan(x)]
            if len(clean) == 0 or np.isclose(clean.min(), clean.max()):
                return 0.5
            return (x[-1] - x.min()) / (x.max() - x.min())

        result = df["close"].rolling(window=20).apply(_percentile, raw=True)
        return _trim_result(result, count)


@FactorRegistry.register("percentile_60", aliases=["PERCENTILE_60"])
class Percentile60Factor(FactorBase):
    name = "percentile_60"
    category = "technical"
    description = "60日价格分位数"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "1. 百分位排名 = (当前收盘价 - 窗口内最低价) / (窗口内最高价 - 窗口内最低价)\n"
        "2. 或百分位排名 = 窗口内低于当前价的日数 / 总日数 × 100%\n"
        "公式：Percentile(x) = (x - min(window)) / (max(window) - min(window))\n"
        "注：当窗口内价格恒定（max=min）时返回0.5\n"
        "经济含义：衡量当前价格在过去60个交易日（约一个季度）中的相对高低位置\n"
        "符号处理/解读：取值[0,1]，接近1表示处于季度高位，接近0表示处于季度低位\n"
        "缺失处理：数据不足60日时返回空Series\n"
        "使用场景/局限：用于中期趋势判断和支撑阻力位识别"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        def _percentile(x):
            clean = x[~np.isnan(x)]
            if len(clean) == 0 or np.isclose(clean.min(), clean.max()):
                return 0.5
            return (x[-1] - x.min()) / (x.max() - x.min())

        result = df["close"].rolling(window=60).apply(_percentile, raw=True)
        return _trim_result(result, count)


@FactorRegistry.register("distance_to_high_20", aliases=["DIST_HIGH_20"])
class DistanceToHigh20Factor(FactorBase):
    name = "distance_to_high_20"
    category = "technical"
    description = "距离20日高点的幅度"
    detail = (
        "数据来源：get_stock_daily（个股日线close/high，前复权）\n"
        "构造/计算方法：\n"
        "公式：DistanceToHigh = (High_20 - Close) / High_20\n"
        "其中 High_20 = max(High_{t-19}, High_{t-18}, ..., High_t)\n"
        "经济含义：当前价格距离20日最高点的回落幅度，衡量短期回调深度\n"
        "符号处理/解读：取值[0,∞)，0表示接近/达到20日高点，值越大表示距离高点越远\n"
        "缺失处理：20日最高价为0时返回NaN\n"
        "使用场景/局限：用于判断股价是否接近近期阻力位，结合成交量判断突破有效性"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high_20 = df["high"].rolling(window=20).max()
        high_20_safe = high_20.replace(0, np.nan)
        result = (high_20 - df["close"]) / high_20_safe
        return _trim_result(result, count)


@FactorRegistry.register("distance_to_low_20", aliases=["DIST_LOW_20"])
class DistanceToLow20Factor(FactorBase):
    name = "distance_to_low_20"
    category = "technical"
    description = "距离20日低点的幅度"
    detail = (
        "数据来源：get_stock_daily（个股日线close/low，前复权）\n"
        "构造/计算方法：\n"
        "公式：DistanceToLow = (Close - Low_20) / Low_20\n"
        "其中 Low_20 = min(Low_{t-19}, Low_{t-18}, ..., Low_t)\n"
        "经济含义：当前价格距离20日最低点的反弹幅度，衡量短期反弹强度\n"
        "符号处理/解读：取值[0,∞)，0表示接近/处于20日低点，值越大表示距离低点越远\n"
        "缺失处理：20日最低价为0时返回NaN\n"
        "使用场景/局限：用于判断股价是否远离近期支撑位，识别趋势反转信号"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        low_20 = df["low"].rolling(window=20).min()
        low_20_safe = low_20.replace(0, np.nan)
        result = (df["close"] - low_20) / low_20_safe
        return _trim_result(result, count)


@FactorRegistry.register("breakout_strength_20", aliases=["BREAKOUT_STRENGTH_20"])
class BreakoutStrength20Factor(FactorBase):
    name = "breakout_strength_20"
    category = "technical"
    description = "ATR归一化突破强度"
    detail = (
        "数据来源：get_stock_daily（个股日线close/high/low，前复权）\n"
        "构造/计算方法：\n"
        "公式：BreakoutStrength = (Close_t - High_20_{t-1}) / ATR(14)\n"
        "其中 High_20_{t-1} = max(High_{t-20}, ..., High_{t-1})（前一日的20日最高价）\n"
        "ATR(14) = Wilder平滑：TrueRange_1 + TrueRange_2 + ... + TrueRange_14的加权求和\n"
        "TrueRange = max(High-Low, |High-PrevClose|, |Low-PrevClose|)\n"
        "注：ATR使用14日Wilder平滑因子，归一化使不同股票间可比较\n"
        "经济含义：当前价格突破近期高点的力度，经ATR标准化后可在不同股票间比较\n"
        "符号处理/解读：正值表示向上突破，值越大突破力度越强；负值表示未突破\n"
        "缺失处理：数据不足20日+14日时返回空Series\n"
        "使用场景/局限：用于识别和量化趋势突破信号的强度，适用于趋势跟踪策略"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        from ..indicators import atr

        prev_high_20 = df["high"].shift(1).rolling(window=20).max()
        atr_val = atr(df["high"], df["low"], df["close"], 14)
        result = (df["close"] - prev_high_20) / (atr_val + 1e-12)
        return _trim_result(result, count)


@FactorRegistry.register("max_drawdown_20", aliases=["MAX_DRAWDOWN_20"])
class MaxDrawdown20Factor(FactorBase):
    name = "max_drawdown_20"
    category = "technical"
    description = "20日最大回撤"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "公式：MaxDrawdown_20 = min_{j in [t-19,t]} ((Price_j - Cummax_j) / Cummax_j)\n"
        "其中 Cummax_j = max(Price_{t-19}, Price_{t-18}, ..., Price_j)（截至j的累计最高价）\n"
        "或等价于：MaxDrawdown = min((Price - RollingMax(Price)) / RollingMax(Price))\n"
        "注：RollingMax(Price) = max(Price_{t-19}, ..., Price_t)\n"
        "经济含义：过去20个交易日内从最高点回落的最大幅度，衡量短期下行风险\n"
        "符号处理/解读：取值[-1,0]（负值或0），越接近-1表示回撤越严重\n"
        "缺失处理：数据不足20日时返回空Series\n"
        "使用场景/局限：用于风险监控和止损参考，短期回撤阈值设定"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        def _max_dd(x):
            cummax = np.maximum.accumulate(x)
            dd = np.where(cummax == 0, 0.0, (x - cummax) / cummax)
            return dd.min()

        result = df["close"].rolling(window=20).apply(_max_dd, raw=True)
        return _trim_result(result, count)
