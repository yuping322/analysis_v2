"""
日内收益率分布形态因子

包含峰度（IntradayKurtosis）、涨跌区间比（ReturnRangeRatio）、
上涨下跌比（UpDownRatio）和肥尾比率（TailRatio）等因子。
基于 5 分钟收益率计算。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("intraday_kurtosis", aliases=["intraday_kurt", "日内峰度"])
class IntradayKurtosisFactor(FactorBase):
    """日内峰度因子：5分钟收益率的峰度，衡量分布的厚尾程度。"""

    name = "intraday_kurtosis"
    category = "intraday"
    description = "5分钟收益率的峰度 (Kurtosis)，衡量收益率分布的厚尾程度"
    detail = (
        "数据来源：通过 data_source.get_stock_minute() 获取 5 分钟 K 线（数据源由 data_download 配置，可能来自 AKShare / Tushare 等），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. 计算收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)，i=1,2,...,m\n"
        "2. Kurtosis = {Σ[(rᵢ - r̄)/σ]⁴} / (n×σ⁴) - 3（Fisher定义）\n"
        "其中 r̄ 为均值，σ 为标准差，n 为收益率数量\n"
        "使用 scipy.stats.kurtosis(..., fisher=True) 计算\n"
        "注：正态分布的Fisher峰度为0。\n"
        "经济含义：衡量日内收益率分布的厚尾程度。"
        "高峰度意味着极端收益率（大涨或大跌）出现的频率高于正态分布预期。\n"
        "符号处理/解读：Fisher 峰度以正态分布为基准（峰度为 0）。"
        "正值表示尖峰厚尾分布（存在极端值），负值表示扁平分布。\n"
        "缺失处理：数据为空、缺少 close 列或收益率不足 4 个时返回空 Series。\n"
        "使用场景/局限：用于识别收益率的极端值风险（尾部风险），"
        "配合偏度可全面描述分布形态。峰度对极值非常敏感。"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 4:
            return pd.Series(dtype=float)

        kurt = float(stats.kurtosis(returns, fisher=True))
        return pd.Series([kurt], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("return_range_ratio", aliases=["rr_ratio", "涨跌区间比"])
class ReturnRangeRatioFactor(FactorBase):
    """涨跌区间比因子：日内价格波动区间中上涨部分占比。

    RR_Ratio = (max(close) - min(close)) / (max(high) - min(low))
    值越接近1表示价格几乎覆盖了全天的高低点区间。
    """

    name = "return_range_ratio"
    category = "intraday"
    description = (
        "涨跌区间比 (Return Range Ratio)，收盘价波动范围占全天高低点范围的比例"
    )
    detail = (
        "数据来源：通过 data_source.get_stock_minute() 获取 5 分钟 K 线（数据源由 data_download 配置，可能来自 AKShare / Tushare 等），"
        "使用 close、high 和 low 列。\n"
        "构造/计算方法：\n"
        "1. close_max = max(Close₁, Close₂, ..., Closeₘ)\n"
        "2. close_min = min(Close₁, Close₂, ..., Closeₘ)\n"
        "3. high_max = max(High₁, High₂, ..., Highₘ)\n"
        "4. low_min = min(Low₁, Low₂, ..., Lowₘ)\n"
        "5. RR_Ratio = (close_max - close_min) / (high_max - low_min)\n"
        "注：衡量收盘价波动范围占全天高低点区间的比例。\n"
        "经济含义：度量收盘价波动的范围占全天最大波动范围的比例。"
        "比值越接近 1 表示收盘价几乎遍历了全天的高低点区间。\n"
        "符号处理/解读：取值范围为 [0, 1]。"
        "值越接近 1 表示收盘价覆盖了大部分日内波动区间。\n"
        "缺失处理：数据为空、缺少 close/high/low 列或价格极差接近零时返回 0。\n"
        "使用场景/局限：用于判断收盘价相对于日内极端价格的覆盖程度。"
        "可辅助判断价格是否在日内经历了完整的波动周期。"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        has_close = "close" in df.columns
        has_high_low = "high" in df.columns and "low" in df.columns

        if not has_close or not has_high_low:
            return pd.Series(dtype=float)

        df = df.sort_index()

        price_range = float(df["high"].max() - df["low"].min())
        if abs(price_range) < 1e-12:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        close_range = float(df["close"].max() - df["close"].min())
        ratio = close_range / price_range
        return pd.Series([ratio], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("up_down_ratio", aliases=["up_down", "上涨下跌比"])
class UpDownRatioFactor(FactorBase):
    """上涨下跌比因子：5分钟正收益次数与负收益次数之比。

    UD_Ratio = count(returns > 0) / count(returns < 0)
    大于1表示上涨次数多于下跌次数。
    """

    name = "up_down_ratio"
    category = "intraday"
    description = "上涨下跌比 (Up/Down Ratio)，5分钟正收益次数与负收益次数之比"
    detail = (
        "数据来源：通过 data_source.get_stock_minute() 获取 5 分钟 K 线（数据源由 data_download 配置，可能来自 AKShare / Tushare 等），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. 计算收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)，i=1,2,...,m\n"
        "2. up_count = Σ I(rᵢ > 0)，统计正收益时段数\n"
        "3. down_count = Σ I(rᵢ < 0)，统计负收益时段数\n"
        "4. UD_Ratio = up_count / down_count\n"
        "注：I(·) 为指示函数。\n"
        "经济含义：度量日内上涨时段与下跌时段的次数比，"
        "反映日内多头与空头的持续力量对比。\n"
        "符号处理/解读：大于 1 表示上涨时段多于下跌时段，"
        "小于 1 表示下跌时段多于上涨时段。"
        "无下跌时段时返回 inf，无涨跌时段时返回 1。\n"
        "缺失处理：数据为空、缺少 close 列或收益率不足 2 个时返回空 Series。\n"
        "使用场景/局限：作为日内多空力量的简单度量。"
        "仅统计方向次数，不包含收益率幅度信息（上涨幅度可能很小而下跌幅度巨大）。"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 2:
            return pd.Series(dtype=float)

        up_count = int((returns > 0).sum())
        down_count = int((returns < 0).sum())

        if down_count == 0:
            if up_count == 0:
                return pd.Series([1.0], index=[pd.Timestamp(date_str)])
            return pd.Series([float("inf")], index=[pd.Timestamp(date_str)])

        ratio = up_count / down_count
        return pd.Series([ratio], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("tail_ratio", aliases=["tail_index", "肥尾比率"])
class TailRatioFactor(FactorBase):
    """肥尾比率因子：衡量收益率分布两尾的不对称性。

    Tail_Ratio = |percentile(0.95)| / |percentile(0.05)|
    大于1表示右尾更厚，小于1表示左尾更厚。
    """

    name = "tail_ratio"
    category = "intraday"
    description = (
        "肥尾比率 (Tail Ratio)，95分位绝对值与5分位绝对值之比，衡量尾部不对称性"
    )
    detail = (
        "数据来源：通过 data_source.get_stock_minute() 获取 5 分钟 K 线（数据源由 data_download 配置，可能来自 AKShare / Tushare 等），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. 计算收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)，i=1,2,...,m\n"
        "2. Q(0.95) = 第95百分位收益率\n"
        "3. Q(0.05) = 第5百分位收益率\n"
        "4. Tail_Ratio = |Q(0.95)| / |Q(0.05)|\n"
        "注：衡量左右尾部的相对厚度。\n"
        "经济含义：衡量收益率分布左右尾部的不对称性。"
        "比值偏离 1 的程度反映了正负极端收益的非对称程度。\n"
        "符号处理/解读：大于 1 表示右尾更厚（正极端收益更极端），"
        "小于 1 表示左尾更厚（负极端收益更极端），等于 1 表示尾部对称。\n"
        "缺失处理：数据为空、缺少 close 列或收益率不足 20 个时返回空 Series。"
        "5% 分位数接近零时返回 inf（1 若 95% 分位数也接近零）。\n"
        "使用场景/局限：用于分析收益率分布尾部不对称性。"
        "比偏度更聚焦于极值区域。需要足够多的样本以保证分位数估计稳定。"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 20:
            return pd.Series(dtype=float)

        q95 = float(np.percentile(returns, 95))
        q05 = float(np.percentile(returns, 5))

        if abs(q05) < 1e-12:
            if abs(q95) < 1e-12:
                return pd.Series([1.0], index=[pd.Timestamp(date_str)])
            return pd.Series([float("inf")], index=[pd.Timestamp(date_str)])

        ratio = abs(q95) / abs(q05)
        return pd.Series([ratio], index=[pd.Timestamp(date_str)])
