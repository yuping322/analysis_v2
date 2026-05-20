"""
K线特征因子

基于OHLC计算的单日K线特征
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from .base import Factor, FactorBase, FactorRegistry
from .compute_fallback_factor import PHASE1_OHLC, ComputeFallbackFactor


@FactorRegistry.register("body_ratio", aliases=["BODY_RATIO"])
class BodyRatioFactor(ComputeFallbackFactor):
    inputs = PHASE1_OHLC
    name = "body_ratio"
    category = "technical"
    description = "K线实体强度（实体占日内振幅的比例）"
    detail = (
        "数据来源：get_stock_daily（个股日线open/close/high/low，前复权）\n"
        "构造/计算方法：\n"
        "公式：BodyRatio = (Close - Open) / (High - Low)\n"
        "实体 = |Close - Open|，振幅 = High - Low\n"
        "1. BodyRatio = |Close - Open| / (High - Low)\n"
        "2. UpperShadow = High - max(Open, Close)\n"
        "3. LowerShadow = min(Open, Close) - Low\n"
        "注：0-1之间，0表示十字星，1表示没有上下影线\n"
        "结果裁剪至[-1,1]（正值阳线，负值阴线）\n"
        "经济含义：衡量K线实体占整天波动的比例，反映多空力量的相对强度\n"
        "符号处理/解读：正值阳线（收盘>开盘），负值阴线（收盘<开盘）；绝对值越大实体越强\n"
        "缺失处理：振幅为0时返回NaN（由safe_divide处理）\n"
        "使用场景/局限：用于K线形态识别和单日多空力量对比分析"
    )

    def evaluate(self, ctx):
        body = ctx.close - ctx.open
        amp = ctx.high - ctx.low
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(amp == 0, np.nan, body / amp)
        return np.clip(out, -1, 1).astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        body = df["close"] - df["open"]
        amplitude = df["high"] - df["low"]
        result = safe_divide(body, amplitude).clip(lower=-1, upper=1)
        return _trim_result(result, count)


@FactorRegistry.register("upper_shadow_ratio", aliases=["UPPER_SHADOW_RATIO"])
class UpperShadowRatioFactor(FactorBase):
    name = "upper_shadow_ratio"
    category = "technical"
    description = "上影线比例（上影线占日内振幅的比例）"
    detail = (
        "数据来源：get_stock_daily（个股日线open/close/high/low，前复权）\n"
        "构造/计算方法：\n"
        "公式：UpperShadowRatio = (High - max(Open, Close)) / (High - Low)\n"
        "1. BodyRatio = |Close - Open| / (High - Low)\n"
        "2. UpperShadow = High - max(Open, Close)\n"
        "3. LowerShadow = min(Open, Close) - Low\n"
        "注：0-1之间，0表示十字星，1表示没有上下影线\n"
        "经济含义：上影线长度占全天振幅的比例，反映上方抛压的大小\n"
        "符号处理/解读：取值[0,1]，越接近1表示上影线越长、上方阻力越强\n"
        "缺失处理：振幅为0时返回NaN\n"
        "使用场景/局限：用于判断日内冲高回落压力和顶部形态识别"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        upper_shadow = df["high"] - df[["open", "close"]].max(axis=1)
        amplitude = df["high"] - df["low"]
        result = safe_divide(upper_shadow, amplitude)
        return _trim_result(result, count)


@FactorRegistry.register("lower_shadow_ratio", aliases=["LOWER_SHADOW_RATIO"])
class LowerShadowRatioFactor(FactorBase):
    name = "lower_shadow_ratio"
    category = "technical"
    description = "下影线比例（下影线占日内振幅的比例）"
    detail = (
        "数据来源：get_stock_daily（个股日线open/close/high/low，前复权）\n"
        "构造/计算方法：\n"
        "公式：LowerShadowRatio = (min(Open, Close) - Low) / (High - Low)\n"
        "1. BodyRatio = |Close - Open| / (High - Low)\n"
        "2. UpperShadow = High - max(Open, Close)\n"
        "3. LowerShadow = min(Open, Close) - Low\n"
        "注：0-1之间，0表示十字星，1表示没有上下影线\n"
        "经济含义：下影线长度占全天振幅的比例，反映下方支撑的强度\n"
        "符号处理/解读：取值[0,1]，越接近1表示下影线越长、下方支撑越强\n"
        "缺失处理：振幅为0时返回NaN\n"
        "使用场景/局限：用于判断日内探底回升力度和底部形态识别"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        lower_shadow = df[["open", "close"]].min(axis=1) - df["low"]
        amplitude = df["high"] - df["low"]
        result = safe_divide(lower_shadow, amplitude)
        return _trim_result(result, count)


@FactorRegistry.register(
    "close_location_value", aliases=["CLV", "close_location_value"]
)
class CloseLocationValueFactor(FactorBase):
    name = "close_location_value"
    category = "technical"
    description = "收盘位于日内区间的位置（0=最低，1=最高）"
    detail = (
        "数据来源：get_stock_daily（个股日线close/high/low，前复权）\n"
        "构造/计算方法：\n"
        "公式：CLV = (Close - Low) / (High - Low)\n"
        "1. BodyRatio = |Close - Open| / (High - Low)\n"
        "2. UpperShadow = High - max(Open, Close)\n"
        "3. LowerShadow = min(Open, Close) - Low\n"
        "注：0-1之间，0表示十字星，1表示没有上下影线\n"
        "经济含义：收盘价在当天价格区间中的相对位置，反映日内多空博弈的最终结果\n"
        "符号处理/解读：取值[0,1]，接近1表示收盘在日内高位（强势），接近0表示收盘在低位（弱势）\n"
        "缺失处理：振幅为0时返回NaN\n"
        "使用场景/局限：用于衡量日内多空优势和次交易日方向判断，也是计算OBV等指标的基础"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        amplitude = df["high"] - df["low"]
        numerator = df["close"] - df["low"]
        result = safe_divide(numerator, amplitude)
        return _trim_result(result, count)


@FactorRegistry.register("high_low_ratio", aliases=["HIGH_LOW_RATIO"])
class HighLowRatioFactor(FactorBase):
    name = "high_low_ratio"
    category = "technical"
    description = "日内波幅（最高价/最低价 - 1）"
    detail = (
        "数据来源：get_stock_daily（个股日线high/low，前复权）\n"
        "构造/计算方法：\n"
        "公式：HighLowRatio = High / Low - 1\n"
        "等价于：HighLowRatio = (High - Low) / Low\n"
        "注：衡量日内价格的剧烈波动程度\n"
        "经济含义：衡量日内价格的剧烈波动程度，值越大表示日内震荡越剧烈\n"
        "符号处理/解读：非负值，越大表示日内波幅越大\n"
        "缺失处理：最低价为0时返回NaN\n"
        "使用场景/局限：用于衡量日内波动率和市场情绪剧烈程度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        result = safe_divide(df["high"], df["low"]) - 1
        return _trim_result(result, count)


@FactorRegistry.register("close_open_ratio", aliases=["CLOSE_OPEN_RATIO"])
class CloseOpenRatioFactor(FactorBase):
    name = "close_open_ratio"
    category = "technical"
    description = "收盘/开盘比（收盘价相对开盘价的变化）"
    detail = (
        "数据来源：get_stock_daily（个股日线close/open，前复权）\n"
        "构造/计算方法：\n"
        "公式：CloseOpenRatio = Close / Open - 1 = (Close - Open) / Open\n"
        "注：简单收益率的一种，衡量开盘到收盘的价格变化率\n"
        "经济含义：简单收益率的一种，衡量开盘到收盘的价格变化\n"
        "符号处理/解读：正值表示收盘高于开盘（阳线），负值表示收盘低于开盘（阴线）\n"
        "缺失处理：开盘价为0时返回NaN\n"
        "使用场景/局限：用于日内涨跌幅分析和K线形态识别"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        result = safe_divide(df["close"], df["open"]) - 1
        return _trim_result(result, count)
