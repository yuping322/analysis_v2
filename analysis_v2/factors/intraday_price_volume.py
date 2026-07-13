"""
日内量价协同因子

包含 VWAP 偏离度（VWAPDeviation）、Amihud 非流动性（AmihudIlliquidity）、
日内换手率（IntradayTurnover）、成交量偏度（VolumeSkewness）和
成交量峰度（VolumeKurtosis）等因子。
基于 5 分钟级别的分时数据，计算价格与成交量的协同特征。
"""

from __future__ import annotations

import pandas as pd

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("vwap_deviation", aliases=["vwap_dev", "量价偏离"])
class VWAPDeviationFactor(FactorBase):
    """VWAP 偏离度因子：衡量收盘价与日内成交量加权平均价的偏离程度。"""

    name = "vwap_deviation"
    category = "intraday"
    description = "收盘价与 VWAP 的偏离度 (Close - VWAP) / VWAP"
    detail = (
        "数据来源：通过 data_source.get_stock_minute() 获取 5 分钟 K 线（数据源由 data_download 配置，可能来自 AKShare / Tushare 等），"
        "使用 close 和 volume 列。\n"
        "构造/计算方法：\n"
        "1. VWAP = Σ(Priceᵢ × Volumeᵢ) / Σ(Volumeᵢ)，i=1,2,...,m（分时加权平均价）\n"
        "2. Deviation = (Close(last_bar) - VWAP) / VWAP × 100%\n"
        "注：衡量收盘价与日内平均成本价的偏离程度。\n"
        "经济含义：度量收盘价相对日内成交加权平均价的偏离方向与程度。"
        "偏离度为正表示收盘价高于日内平均成交价。\n"
        "符号处理/解读：正值表示收盘价高于 VWAP（买方主导），"
        "负值表示低于 VWAP（卖方主导），绝对值表示偏离强度。\n"
        "缺失处理：数据为空、缺少 close 或 volume 列、总成交量为零时返回空 Series。\n"
        "使用场景/局限：常用于判断当日多空力量对比与交易成本估计。"
        "VWAP 对成交量大的时段赋予更高权重，能更好反映实际成交价格中枢。"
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
        required_cols = {"close", "volume"}
        if not required_cols.issubset(df.columns):
            return pd.Series(dtype=float)

        df = df.sort_index()
        total_pv = (df["close"] * df["volume"]).sum()
        total_v = df["volume"].sum()

        if total_v == 0:
            return pd.Series(dtype=float)

        vwap = total_pv / total_v
        close = df["close"].iloc[-1]
        deviation = (close - vwap) / vwap

        return pd.Series([deviation], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("price_impact", aliases=["price_impact_coef", "价格冲击系数"])
class PriceImpactFactor(FactorBase):
    """价格冲击系数因子：衡量单位成交量对价格变动的冲击程度。"""

    name = "price_impact"
    category = "intraday"
    description = "每根 K 线 |收益率| / 成交量的均值，反映成交量对价格的冲击"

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

        required_cols = {"close", "volume"}
        if not required_cols.issubset(df.columns):
            return pd.Series(dtype=float)

        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        volumes = df["volume"].loc[returns.index]

        valid_mask = volumes > 0
        if not valid_mask.any():
            return pd.Series(dtype=float)

        impact = (returns.abs() / volumes)[valid_mask]
        avg_impact = impact.mean()

        return pd.Series([avg_impact], index=[pd.Timestamp(date_str)])


@FactorRegistry.register(
    "amihud_illiquidity", aliases=["amihud_intraday", "日内非流动性"]
)
class AmihudIlliquidityFactor(FactorBase):
    """日内 Amihud 非流动性因子：经典 Amihud 指标的日内版本。"""

    name = "amihud_illiquidity"
    category = "intraday"
    description = "日内 |收益率| / 成交量的均值，衡量市场非流动性"
    detail = (
        "数据来源：通过 data_source.get_stock_minute() 获取 5 分钟 K 线（数据源由 data_download 配置，可能来自 AKShare / Tushare 等），"
        "使用 close 和 volume 列。\n"
        "构造/计算方法：\n"
        "1. 对每根K线计算 Amihudᵢ = |Returnᵢ| / Volumeᵢ = |(Closeᵢ - Closeᵢ₋₁)/Closeᵢ₋₁| / Volumeᵢ\n"
        "2. ILLIQ = mean(Amihud₁, Amihud₂, ..., Amihudₘ)，取所有有效K线均值\n"
        "注：衡量价格对成交量的敏感度，值越大说明流动性越差。\n"
        "经济含义：单位成交量引起的价格变动幅度，衡量市场非流动性。"
        "值越大表示相同的成交量引起的价格冲击越大，流动性越差。\n"
        "符号处理/解读：始终为非负值（取绝对值后计算）。"
        "值越大表示市场流动性越差。\n"
        "缺失处理：数据为空、缺少 close 或 volume 列、无成交量大于零的 K 线时返回空 Series。\n"
        "使用场景/局限：Amihud 指标是学术界最常用的流动性代理变量之一。"
        "对零成交量时段需谨慎处理，日内版本对数据频率有一定敏感性。"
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
        required_cols = {"close", "volume"}
        if not required_cols.issubset(df.columns):
            return pd.Series(dtype=float)

        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        volumes = df["volume"].loc[returns.index]

        valid_mask = volumes > 0
        if not valid_mask.any():
            return pd.Series(dtype=float)

        amihud = (returns.abs() / volumes)[valid_mask]
        avg_amihud = amihud.mean()

        return pd.Series([avg_amihud], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("intraday_turnover", aliases=["intraday_to", "日内换手率"])
class IntradayTurnoverFactor(FactorBase):
    """日内换手率因子：衡量日内成交量相对于流通股本或平均成交量的比例。"""

    name = "intraday_turnover"
    category = "intraday"
    description = (
        "日内总成交量 / 流通股本（若不可用则用总成交量 / 中位数成交量作为相对换手率）"
    )
    detail = (
        "数据来源：通过 data_source.get_stock_minute() 获取 5 分钟 K 线（数据源由 data_download 配置，可能来自 AKShare / Tushare 等），"
        "使用 volume 列。\n"
        "构造/计算方法：\n"
        "1. total_volume = Σ Volumeᵢ，i=1,2,...,m（当日所有K线成交量之和）\n"
        "2. median_volume = median(Volume₁, Volume₂, ..., Volumeₘ)\n"
        "3. relative_turnover = total_volume / median_volume\n"
        "注：中位数作为基准，对极端成交量更稳健。\n"
        "经济含义：度量日内成交活跃程度相对于各时段的基准水平。"
        "值越大表示当日成交异常活跃。\n"
        "符号处理/解读：始终为非负值。值为 1 表示总成交量恰好是中位数的 N 倍"
        "（N 为时段数），高于 1 表示成交活跃，低于 1 表示成交清淡。\n"
        "缺失处理：数据为空、缺少 volume 列或中位数为零时返回空 Series。\n"
        "使用场景/局限：适用于识别异常放量或缩量行情。"
        "使用中位数而非均值作为基准，对极端成交量时段更稳健。"
        "注意该值为相对指标而非实际换手率，如需实际换手率需要流通股本数据。"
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
        if "volume" not in df.columns:
            return pd.Series(dtype=float)

        total_volume = df["volume"].sum()
        median_volume = df["volume"].median()

        if median_volume == 0:
            return pd.Series(dtype=float)

        relative_turnover = total_volume / median_volume

        return pd.Series([relative_turnover], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("volume_skewness", aliases=["vol_skew", "成交量偏度"])
class VolumeSkewnessFactor(FactorBase):
    """成交量偏度因子：衡量日内成交量分布的不对称性。"""

    name = "volume_skewness"
    category = "intraday"
    description = "日内成交量序列的偏度 (Skewness)"
    detail = (
        "数据来源：通过 data_source.get_stock_minute() 获取 5 分钟 K 线（数据源由 data_download 配置，可能来自 AKShare / Tushare 等），"
        "使用 volume 列。\n"
        "构造/计算方法：\n"
        "1. 计算成交量序列：Vᵢ = Volumeᵢ，i=1,2,...,m\n"
        "2. Skew = [m/(m-1)/(m-2)] × Σ[(Vᵢ - V̄)/σᵥ]³\n"
        "其中 V̄ 为成交量均值，σᵥ 为标准差\n"
        "注：使用 pandas skew() 计算，衡量成交量分布的不对称性。\n"
        "经济含义：衡量成交量在日内各时段分布的不对称性。"
        "正偏表示部分时段出现异常高成交量。\n"
        "符号处理/解读：正值表示成交量分布右偏（存在少数极高成交量时段），"
        "负值表示左偏（存在少数极低成交量时段），零值表示对称分布。\n"
        "缺失处理：数据为空、缺少 volume 列或成交量数据不足 3 个时返回空 Series。\n"
        "使用场景/局限：用于识别成交量在各交易时段的分布形态，"
        "配合其他因子判断是否有大单集中交易。对异常值较为敏感。"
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
        if "volume" not in df.columns:
            return pd.Series(dtype=float)

        df = df.sort_index()
        volumes = df["volume"]

        if len(volumes) < 3:
            return pd.Series(dtype=float)

        skew = volumes.skew()

        return pd.Series([skew], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("volume_kurtosis", aliases=["vol_kurt", "成交量峰度"])
class VolumeKurtosisFactor(FactorBase):
    """成交量峰度因子：衡量日内成交量分布的尾部厚度。"""

    name = "volume_kurtosis"
    category = "intraday"
    description = "日内成交量序列的峰度 (Kurtosis)"
    detail = (
        "数据来源：通过 data_source.get_stock_minute() 获取 5 分钟 K 线（数据源由 data_download 配置，可能来自 AKShare / Tushare 等），"
        "使用 volume 列。\n"
        "构造/计算方法：\n"
        "1. 计算成交量序列：Vᵢ = Volumeᵢ，i=1,2,...,m\n"
        "2. Kurtosis = {[(Vᵢ - V̄)/σᵥ]⁴} 的均值 / σᵥ⁴ - 3（Fisher定义）\n"
        "其中 V̄ 为成交量均值，σᵥ 为标准差\n"
        "注：使用 scipy.stats.kurtosis(..., fisher=True) 计算，衡量尾部厚度。\n"
        "经济含义：衡量成交量分布的尾部厚度，"
        "即成交量在极端值上的集中程度。高峰度意味着成交量集中爆发于少数时段。\n"
        "符号处理/解读：默认使用 Fisher 峰度（正态分布为 0）。"
        "正值表示分布呈尖峰厚尾形态，负值表示分布较扁平。\n"
        "缺失处理：数据为空、缺少 volume 列或成交量数据不足 4 个时返回空 Series。\n"
        "使用场景/局限：用于识别成交量是否存在爆发性特征，"
        "配合偏度因子可全面刻画成交量分布形态。对极端值非常敏感。"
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
        if "volume" not in df.columns:
            return pd.Series(dtype=float)

        df = df.sort_index()
        volumes = df["volume"]

        if len(volumes) < 4:
            return pd.Series(dtype=float)

        kurt = volumes.kurt()

        return pd.Series([kurt], index=[pd.Timestamp(date_str)])
