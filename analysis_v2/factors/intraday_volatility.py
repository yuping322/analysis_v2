"""
日内波动率相关因子

包括已实现方差（RealizedVariance）、双幂变差（BiPowerVariation）、
跳跃指标（JumpIndicator）、跳跃占比（JumpRatio）、
分位数波动率（QuantileVolatility）和间歇性指标（Intermittency）等因子。
基于 5 分钟收益率计算。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("realized_variance", aliases=["realized_var", "已实现方差"])
class RealizedVarianceFactor(FactorBase):
    """已实现方差因子：5分钟收益率平方和。"""

    name = "realized_variance"
    category = "intraday"
    description = "基于日内5分钟收益率平方和计算的已实现方差 (Realized Variance)"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. 计算5分钟收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)，i=1,2,...,m\n"
        "2. RV = Σrᵢ² = r₁² + r₂² + ... + rₘ²（收益率平方和）\n"
        "注：RV 是积分方差(Itô Variance)的直接估计量。\n"
        "经济含义：度量日内价格波动的总方差，"
        "是已实现波动率的核心构成部分，反映了日内价格变动的整体剧烈程度。\n"
        "符号处理/解读：始终为非负值。值越大表示日内方差越大，"
        "价格波动越剧烈。\n"
        "缺失处理：数据为空、缺少 close 列或收益率不足 2 个时返回空 Series。\n"
        "使用场景/局限：作为高频波动率的基础度量，"
        "广泛应用于波动率建模（如 HAR-RV）、风险管理和期权定价。"
        "需要足够多的日内观测值以保证估计精度。"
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

        rv = float(np.sum(returns**2))
        return pd.Series([rv], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("bipower_variation", aliases=["bv", "双幂变差"])
class BiPowerVariationFactor(FactorBase):
    """双幂变差因子：对跳跃鲁棒的波动率估计。

    BV = sqrt(pi/2) * sum(|r_t| * |r_{t-1}|)
    """

    name = "bipower_variation"
    category = "intraday"
    description = "双幂变差 (Bi-Power Variation)，对价格跳跃鲁棒的波动率度量"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. 计算相邻收益率绝对值乘积：|rᵢ| × |rᵢ₋₁|，i=2,3,...,m\n"
        "2. BV = √(π/2) × Σ(|rᵢ| × |rᵢ₋₁|)，求和从第2期到第m期\n"
        "3. 其中 √(π/2) ≈ 1.2533\n"
        "注：对跳跃鲁棒的波动率估计量，连续样本路径的方差估计。\n"
        "经济含义：对价格跳跃（jump）鲁棒的波动率估计量。"
        "在收益率存在跳跃时，双幂变差仍能一致估计积分方差。\n"
        "符号处理/解读：始终为非负值。"
        "通常 BV ≤ RV，差值为跳跃成分的估计。\n"
        "缺失处理：数据为空、缺少 close 列或收益率不足 3 个时返回空 Series。\n"
        "使用场景/局限：用于分离波动率中的连续成分与跳跃成分，"
        "是跳跃检验的基础。需注意有限样本偏差，"
        "当日内跳跃频繁时估计可能偏误。"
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
        if len(returns) < 3:
            return pd.Series(dtype=float)

        abs_returns = returns.abs()
        bv = float(
            np.sqrt(np.pi / 2)
            * np.sum(abs_returns.iloc[1:].values * abs_returns.iloc[:-1].values)
        )
        return pd.Series([bv], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("jump_indicator", aliases=["jump_test", "跳跃指示器"])
class JumpIndicatorFactor(FactorBase):
    """跳跃指标因子：RV - BV，衡量日内价格跳跃的幅度。

    Jump = max(RV - BV, 0)
    """

    name = "jump_indicator"
    category = "intraday"
    description = "跳跃指标 (Jump Indicator)，等于 max(RV - BV, 0)"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. RV = Σrᵢ²（已实现方差）\n"
        "2. BV = √(π/2) × Σ(|rᵢ| × |rᵢ₋₁|)（双幂变差）\n"
        "3. Jump = max(RV - BV, 0)\n"
        "注：利用跳跃部分不为负的特性，取max保证非负。\n"
        "经济含义：度量日内价格跳跃（jump）的绝对幅度。"
        "跳跃通常由突发新闻或大单交易引起。\n"
        "符号处理/解读：始终为非负值。零值表示无显著跳跃，"
        "正值越大表示跳跃幅度越大。\n"
        "缺失处理：数据为空、缺少 close 列或收益率不足 3 个时返回空 Series。\n"
        "使用场景/局限：用于识别和量化日内价格跳跃事件。"
        "该指标未做统计显著性检验（如 z 统计量），"
        "仅作为跳跃幅度的简单度量，建议结合跳跃占比使用。"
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
        if len(returns) < 3:
            return pd.Series(dtype=float)

        rv = float(np.sum(returns**2))

        abs_returns = returns.abs()
        bv = float(
            np.sqrt(np.pi / 2)
            * np.sum(abs_returns.iloc[1:].values * abs_returns.iloc[:-1].values)
        )

        jump = max(rv - bv, 0.0)
        return pd.Series([jump], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("jump_ratio", aliases=["jump_ratio_intraday", "跳跃占比"])
class JumpRatioFactor(FactorBase):
    """跳跃占比因子：跳跃部分占总波动率的比例。

    Jump Ratio = Jump / RV = max(RV - BV, 0) / RV
    """

    name = "jump_ratio"
    category = "intraday"
    description = "跳跃占比 (Jump Ratio)，日内波动率中由跳跃贡献的比例"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. RV = Σrᵢ²（已实现方差）\n"
        "2. BV = √(π/2) × Σ(|rᵢ| × |rᵢ₋₁|)（双幂变差）\n"
        "3. Jump = max(RV - BV, 0)\n"
        "4. Jump Ratio = Jump / RV = max(RV - BV, 0) / RV\n"
        "注：取值范围 [0, 1]，衡量跳跃成分占总波动的比例。\n"
        "经济含义：度量日内总波动率中由价格跳跃贡献的比例。"
        "比值越高表示波动率越主要由不连续的跳跃驱动。\n"
        "符号处理/解读：取值范围为 [0, 1]。"
        "0 表示无跳跃贡献，1 表示波动完全由跳跃构成。\n"
        "缺失处理：数据为空、缺少 close 列、收益率不足 3 个或 RV 接近零时返回 0。\n"
        "使用场景/局限：用于判断波动率的构成是连续扩散过程主导"
        "还是跳跃过程主导，对资产定价和风险管理有重要意义。"
        "当 RV 较小时比值可能不稳定。"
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
        if len(returns) < 3:
            return pd.Series(dtype=float)

        rv = float(np.sum(returns**2))
        if abs(rv) < 1e-12:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        abs_returns = returns.abs()
        bv = float(
            np.sqrt(np.pi / 2)
            * np.sum(abs_returns.iloc[1:].values * abs_returns.iloc[:-1].values)
        )

        jump = max(rv - bv, 0.0)
        jump_ratio = jump / rv
        return pd.Series([jump_ratio], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("quantile_volatility", aliases=["q_vol", "分位数波动率"])
class QuantileVolatilityFactor(FactorBase):
    """分位数波动率因子：95分位与5分位收益率之差。

    QVol = Q(0.95) - Q(0.05)
    """

    name = "quantile_volatility"
    category = "intraday"
    description = "分位数波动率 (Quantile Volatility)，95%与5%分位数收益率之差"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. 计算5分钟收益率序列：rᵢ，i=1,2,...,m\n"
        "2. Q(0.95) = 第95百分位收益率（5%分位数）\n"
        "3. Q(0.05) = 第5百分位收益率（5%分位数）\n"
        "4. QVol = Q(0.95) - Q(0.05)\n"
        "注：衡量收益率分布的尾部宽度，极端波动的离散程度。\n"
        "经济含义：度量收益率分布的宽度，"
        "反映日内收益率在极端水平上的离散程度。类似基于分位数的波动率度量。\n"
        "符号处理/解读：始终为非负值。值越大表示收益率分布的区间越宽，"
        "日内极端波动幅度越大。\n"
        "缺失处理：数据为空、缺少 close 列或收益率不足 10 个时返回空 Series。\n"
        "使用场景/局限：作为非参数化的波动率度量，"
        "对极端值不如标准差敏感。适用于收益率分布显著非正态的情况。"
        "分位数选择可调，以 5%/95% 为常见的标准选择。"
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
        if len(returns) < 10:
            return pd.Series(dtype=float)

        q95 = float(np.percentile(returns, 95))
        q05 = float(np.percentile(returns, 5))
        q_vol = q95 - q05
        return pd.Series([q_vol], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("intermittency", aliases=["intermittency_index", "间歇性"])
class IntermittencyFactor(FactorBase):
    """间歇性因子：衡量波动率聚集程度。

    Intermittency = (sum(r^2))^2 / sum(r^4)
    值越大表示波动率越集中在少数时段（间歇性越强）。
    """

    name = "intermittency"
    category = "intraday"
    description = "间歇性指标 (Intermittency Index)，衡量波动率聚集程度"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. 计算rᵢ²和rᵢ⁴：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)\n"
        "2. Σrᵢ² = r₁² + r₂² + ... + rₘ²\n"
        "3. Σrᵢ⁴ = r₁⁴ + r₂⁴ + ... + rₘ⁴\n"
        "4. Intermittency = (Σrᵢ²)² / Σrᵢ⁴\n"
        "注：值越大表示波动越集中于少数时段（间歇性强）。\n"
        "经济含义：衡量波动率在时间上的集中程度（间歇性）。"
        "值越大表示波动率集中在少数时段而非均匀分布。\n"
        "符号处理/解读：始终为非负值。值越大表示波动率的间歇性越强"
        "（少数时段贡献了大部分波动），值越小表示波动分布在时间上越均匀。\n"
        "缺失处理：数据为空、缺少 close 列、收益率不足 2 个或 r4_sum 接近零时返回 0。\n"
        "使用场景/局限：用于识别波动率的聚集特征，"
        "在湍流市场（turbulent market）中该指标通常较高。"
        "对极值收益率非常敏感。"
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

        r2_sum = float(np.sum(returns**2))
        r4_sum = float(np.sum(returns**4))

        if r4_sum < 1e-10:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        intermittency = (r2_sum**2) / r4_sum
        return pd.Series([intermittency], index=[pd.Timestamp(date_str)])
