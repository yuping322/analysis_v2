"""
日内自相关/持续性因子

包含收益率自相关（ReturnAutocorr）、绝对收益自相关（AbsReturnAutocorr）、
波动率聚类（VolatilityClustering）、均值回复半衰期（HalfLife）、
日内高低点比（HighLowRatio）和开盘相对位置（OpenToHighLow）等因子。
基于 5 分钟级别的分时数据计算。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("return_autocorr", aliases=["ret_ac1", "收益率自相关"])
class ReturnAutocorrFactor(FactorBase):
    """5分钟收益率滞后1阶自相关系数，衡量短期动量/反转效应。"""

    name = "return_autocorr"
    category = "intraday"
    description = "5分钟收益率滞后1阶自相关系数 (Lag-1 Autocorrelation of Returns)"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. 计算收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)，i=1,2,...,m\n"
        "2. 自相关系数：ρ(1) = Cov(rᵢ, rᵢ₋₁) / Var(rᵢ)\n"
        "使用 pandas autocorr(lag=1) 计算滞后1阶自相关\n"
        "注：衡量相邻时段收益率的线性相关性。\n"
        "经济含义：度量连续两个 5 分钟时段收益率的线性相关性。"
        "正值表示短期动量效应，负值表示短期反转效应。\n"
        "符号处理/解读：取值范围为 [-1, 1]。"
        "正值为正自相关（动量），负值为负自相关（反转），"
        "零值表示无线性依赖关系。\n"
        "缺失处理：数据为空、缺少 close 列或收益率不足 3 个时返回空 Series。"
        "自相关系数为 NaN 时返回 0。\n"
        "使用场景/局限：用于判断市场微观结构下的短期价格行为。"
        "高频收益率自相关可能受买卖价差等微观结构噪声影响。"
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

        autocorr = returns.autocorr(lag=1)
        if np.isnan(autocorr):
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        return pd.Series([autocorr], index=[pd.Timestamp(date_str)])


@FactorRegistry.register(
    "abs_return_autocorr", aliases=["abs_ret_ac1", "绝对收益自相关"]
)
class AbsReturnAutocorrFactor(FactorBase):
    """绝对收益率滞后1阶自相关系数，衡量波动率持续性。"""

    name = "abs_return_autocorr"
    category = "intraday"
    description = (
        "绝对收益率滞后1阶自相关系数 (Lag-1 Autocorrelation of Absolute Returns)"
    )
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. 计算绝对收益率：aᵢ = |rᵢ| = |ln(Closeᵢ / Closeᵢ₋₁)|\n"
        "2. 自相关系数：ρ(1) = Cov(aᵢ, aᵢ₋₁) / Var(aᵢ)\n"
        "使用 pandas autocorr(lag=1) 计算滞后1阶自相关\n"
        "注：绝对收益率消除了方向，仅反映波动幅度。\n"
        "经济含义：度量连续两期绝对收益率的相关性，"
        "即波动率在时间上的持续性（volatility persistence）。\n"
        "符号处理/解读：取值范围为 [-1, 1]。"
        "正值越大表示波动率的持续性越强，即大涨/大跌后倾向于继续大幅波动。\n"
        "缺失处理：数据为空、缺少 close 列或绝对收益率不足 3 个时返回空 Series。"
        "自相关系数为 NaN 时返回 0。\n"
        "使用场景/局限：波动率持续性的经典度量，"
        "常用于检验波动率聚类效应和 GARCH 类模型的适用性。"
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
        abs_returns = returns.abs()
        if len(abs_returns) < 3:
            return pd.Series(dtype=float)

        autocorr = abs_returns.autocorr(lag=1)
        if np.isnan(autocorr):
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        return pd.Series([autocorr], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("volatility_clustering", aliases=["vol_cluster", "波动率聚类"])
class VolatilityClusteringFactor(FactorBase):
    """平方收益率滞后1阶自相关系数，衡量波动率聚类效应。"""

    name = "volatility_clustering"
    category = "intraday"
    description = (
        "平方收益率滞后1阶自相关系数 (Lag-1 Autocorrelation of Squared Returns)"
    )
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. 计算平方收益率：sᵢ = rᵢ² = [ln(Closeᵢ / Closeᵢ₋₁)]²\n"
        "2. 自相关系数：ρ(1) = Cov(sᵢ, sᵢ₋₁) / Var(sᵢ)\n"
        "使用 pandas autocorr(lag=1) 计算滞后1阶自相关\n"
        "注：平方收益率放大了大幅波动的影响。\n"
        "经济含义：度量平方收益率（波动率代理变量）的自相关性，"
        "直接检验波动率聚类（volatility clustering）现象。\n"
        "符号处理/解读：取值范围为 [-1, 1]。"
        "正值表示收益率的方差存在正自相关，即大幅波动后往往跟随大幅波动。\n"
        "缺失处理：数据为空、缺少 close 列或平方收益率不足 3 个时返回空 Series。"
        "自相关系数为 NaN 时返回 0。\n"
        "使用场景/局限：与绝对收益率自相关互补，"
        "共同用于高频波动率动态分析。平方收益率对极端值更敏感。"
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
        squared_returns = returns**2
        if len(squared_returns) < 3:
            return pd.Series(dtype=float)

        autocorr = squared_returns.autocorr(lag=1)
        if np.isnan(autocorr):
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        return pd.Series([autocorr], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("half_life", aliases=["mean_rev_halflife", "均值回复半衰期"])
class HalfLifeFactor(FactorBase):
    """基于AR(1)系数估计均值回复半衰期。HL = -log(2) / log(phi)。"""

    name = "half_life"
    category = "intraday"
    description = "均值回复半衰期 (Mean Reversion Half-Life from AR(1) Coefficient)"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 close 价格序列。\n"
        "构造/计算方法：\n"
        "1. 计算收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)\n"
        "2. AR(1) 系数：φ = Cov(rᵢ, rᵢ₋₁) / Var(rᵢ)\n"
        "3. 半衰期：HL = -ln(2) / ln(|φ|)，其中 φ ∈ (0, 1)\n"
        "注：HL表示偏离均值后恢复到一半所需的时段数。\n"
        "经济含义：度量收益率序列均值回复的快慢程度。"
        "半衰期表示偏离均值后恢复到一半所需的时间（以 5 分钟为时间单位）。\n"
        "符号处理/解读：始终为非负值，单位为 5 分钟时段数。"
        "值越小表示均值回复越快，值越大表示偏离的持续性越强。"
        "当 φ ≤ 0 或 φ ≥ 1 时返回 0（不适用）。\n"
        "缺失处理：数据为空、缺少 close 列、收益率不足 3 个、"
        "分母为零或 phi 超出 (0,1) 范围时返回 0。\n"
        "使用场景/局限：用于判断交易策略的持仓周期，"
        "均值回复快的标的更适合反转策略，持续性强的更适合趋势策略。"
        "AR(1) 假设限制了其适用范围。"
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

        y = returns.iloc[1:].values
        x = returns.iloc[:-1].values

        x_mean = np.mean(x)
        y_mean = np.mean(y)
        numerator = np.sum((x - x_mean) * (y - y_mean))
        denominator = np.sum((x - x_mean) ** 2)

        if denominator == 0:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        phi = numerator / denominator

        if phi <= 0 or phi >= 1:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        half_life = -np.log(2) / np.log(phi)
        if np.isnan(half_life) or np.isinf(half_life):
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        return pd.Series([half_life], index=[pd.Timestamp(date_str)])


@FactorRegistry.register(
    "intraday_high_low_ratio", aliases=["intraday_hl_ratio", "日内高低点比"]
)
class HighLowRatioFactor(FactorBase):
    """日内最高价与最低价之比，衡量日内波动幅度扩张程度。"""

    name = "intraday_high_low_ratio"
    category = "intraday"
    description = "日内最高价/最低价 (High/Low Ratio Across Intraday Bars)"
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 high 和 low 列。\n"
        "构造/计算方法：\n"
        "1. max_high = max(High₁, High₂, ..., Highₘ)（当日最高价）\n"
        "2. min_low = min(Low₁, Low₂, ..., Lowₘ)（当日最低价）\n"
        "3. HighLowRatio = max_high / min_low\n"
        "注：衡量日内整体波动幅度，极端价格间的比值。\n"
        "经济含义：度量日内价格扩张的幅度。"
        "值越大表示日内波动区间越宽，价格振幅越大。\n"
        "符号处理/解读：始终 ≥ 1。值越接近 1 表示日内振幅极小，"
        "值越大表示日内振幅越大。\n"
        "缺失处理：数据为空、缺少 high 或 low 列、"
        "min_low 为零或值为 NaN 时返回空 Series。\n"
        "使用场景/局限：作为简单直观的日内波动幅度度量。"
        "相比标准差，该指标仅依赖于极值，对异常值更敏感。"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "high" not in df.columns or "low" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        max_high = df["high"].max()
        min_low = df["low"].min()

        if min_low == 0 or np.isnan(max_high) or np.isnan(min_low):
            return pd.Series(dtype=float)

        hl_ratio = max_high / min_low

        return pd.Series([hl_ratio], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("open_to_high_low", aliases=["open_hl_pos", "开盘相对位置"])
class OpenToHighLowFactor(FactorBase):
    """开盘价在日内波动区间中的相对位置。(open - min(low)) / (max(high) - min(low))。"""

    name = "open_to_high_low"
    category = "intraday"
    description = (
        "开盘价在日内波动区间中的相对位置 (Open Position Within Intraday Range)"
    )
    detail = (
        "数据来源：基于 AKShare 获取的 5 分钟 K 线数据（get_stock_minute），"
        "使用 open、high 和 low 列。\n"
        "构造/计算方法：\n"
        "1. min_low = min(Low₁, Low₂, ..., Lowₘ)（日内最低价）\n"
        "2. max_high = max(High₁, High₂, ..., Highₘ)（日内最高价）\n"
        "3. range = max_high - min_low（日内波动区间）\n"
        "4. Position = (Open(first_bar) - min_low) / range\n"
        "注：衡量开盘价在日内波动区间中的相对位置。\n"
        "经济含义：度量开盘价在日内价格区间的相对位置，"
        "反映开盘时的定价相对于当天波动区间的高低程度。\n"
        "符号处理/解读：取值范围为 [0, 1]。"
        "接近 0 表示开盘价接近日内低点（开盘后走低或低开），"
        "接近 1 表示开盘价接近日内高点（开盘后走高或高开），"
        "0.5 表示开盘价位于区间中间位置。\n"
        "缺失处理：数据为空、缺少 open/high/low 列、"
        "高低点差为零时返回 0.5（中性位置）。\n"
        "使用场景/局限：用于判断开盘价是否偏高于日内价格区间，"
        "可与开盘收益率配合使用。当日内呈单边行情时极值位置更有信息量。"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if (
            df.empty
            or "open" not in df.columns
            or "high" not in df.columns
            or "low" not in df.columns
        ):
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        open_price = df["open"].iloc[0]
        max_high = df["high"].max()
        min_low = df["low"].min()

        range_val = max_high - min_low
        if (
            range_val == 0
            or np.isnan(open_price)
            or np.isnan(max_high)
            or np.isnan(min_low)
        ):
            return pd.Series([0.5], index=[pd.Timestamp(date_str)])

        position = (open_price - min_low) / range_val

        return pd.Series([position], index=[pd.Timestamp(date_str)])
