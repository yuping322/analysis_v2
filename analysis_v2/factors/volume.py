"""成交量与资金流因子。

本文件所有因子遵循统一口径：日线面板优先取 ``turnover_rate`` 列（换手率），
若该列不存在则 fallback 到 ``volume`` 列（成交量）。因此因子的实际度量维度
取决于底层数据是否带 ``turnover_rate`` 列——典型场景下输出为换手率均值/标准
差，仅在缺失列时才退化为原始成交量。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.field_mapping import require_columns
from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from ..indicators import ema, ma
from .base import FactorBase, FactorRegistry


def _get_money_series(df, data_source, symbol, end_date, kwargs):
    require_columns(df, "amount")
    col = "money" if "money" in df.columns else "amount"
    return df[col].astype(float)


@FactorRegistry.register("vol_5", aliases=["VOL5", "vol5"])
class VOL5Factor(FactorBase):
    name = "vol_5"
    category = "volume"
    description = "5日换手率/成交量均值"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取日线成交量/换手率序列 [V₁, V₂, ..., Vₜ]\n"
        "2. MA(VOL, 5) = (Vₜ + Vₜ₋₁ + Vₜ₋₂ + Vₜ₋₃ + Vₜ₋₄) / 5\n"
        "3. 即过去5个交易日成交量的简单移动平均\n"
        "注：本实现调用 ma(series, 5)\n"
        "经济含义：反映短期成交量平均水平，衡量近期市场交易活跃度\n"
        "符号处理/解读：数值越大，表示近期成交量越大，市场参与度越高\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：短期趋势判断，与价格结合判断量价关系；仅反映成交量大小，不反映方向性\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        result = ma(series, 5)
        return _trim_result(result, count)


@FactorRegistry.register("vol_10", aliases=["VOL10", "vol10"])
class VOL10Factor(FactorBase):
    name = "vol_10"
    category = "volume"
    description = "10日换手率/成交量均值"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取日线成交量/换手率序列 [V₁, V₂, ..., Vₜ]\n"
        "2. MA(VOL, 10) = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₉) / 10\n"
        "3. 即过去10个交易日成交量的简单移动平均\n"
        "注：本实现调用 ma(series, 10)\n"
        "经济含义：反映中期成交量平均水平，衡量近期市场交易活跃度\n"
        "符号处理/解读：数值越大，表示近期成交量越大，市场参与度越高\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：中期趋势判断，与价格结合判断量价关系；仅反映成交量大小，不反映方向性\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        result = ma(series, 10)
        return _trim_result(result, count)


@FactorRegistry.register("vol_20", aliases=["VOL_MA20", "vol_ma20"])
class VOL20Factor(FactorBase):
    name = "vol_20"
    category = "volume"
    description = "20日换手率/成交量均值"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取日线成交量/换手率序列 [V₁, V₂, ..., Vₜ]\n"
        "2. MA(VOL, 20) = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₁₉) / 20\n"
        "3. 即过去20个交易日成交量的简单移动平均\n"
        "注：本实现调用 ma(series, 20)\n"
        "经济含义：反映中长期成交量平均水平，衡量近期市场交易活跃度\n"
        "符号处理/解读：数值越大，表示近期成交量越大，市场参与度越高\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：中长期趋势判断，与价格结合判断量价关系；仅反映成交量大小，不反映方向性\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        result = ma(series, 20)
        return _trim_result(result, count)


@FactorRegistry.register("vol_60", aliases=["VOL_MA60", "vol_ma60"])
class VOL60Factor(FactorBase):
    name = "vol_60"
    category = "volume"
    description = "60日换手率/成交量均值"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取日线成交量/换手率序列 [V₁, V₂, ..., Vₜ]\n"
        "2. MA(VOL, 60) = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₅₉) / 60\n"
        "3. 即过去60个交易日成交量的简单移动平均\n"
        "注：本实现调用 ma(series, 60)\n"
        "经济含义：反映长期成交量平均水平，衡量近期市场交易活跃度\n"
        "符号处理/解读：数值越大，表示近期成交量越大，市场参与度越高\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：长期趋势判断，与价格结合判断量价关系；仅反映成交量大小，不反映方向性\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        result = ma(series, 60)
        return _trim_result(result, count)


@FactorRegistry.register("vol_120", aliases=["VOL_MA120", "vol_ma120"])
class VOL120Factor(FactorBase):
    name = "vol_120"
    category = "volume"
    description = "120日换手率/成交量均值"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取日线成交量/换手率序列 [V₁, V₂, ..., Vₜ]\n"
        "2. MA(VOL, 120) = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₁₁₉) / 120\n"
        "3. 即过去120个交易日成交量的简单移动平均\n"
        "注：本实现调用 ma(series, 120)\n"
        "经济含义：反映长期成交量平均水平，衡量市场交易活跃度\n"
        "符号处理/解读：数值越大，表示近期成交量越大，市场参与度越高\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：长期趋势判断，与价格结合判断量价关系；仅反映成交量大小，不反映方向性\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        result = ma(series, 120)
        return _trim_result(result, count)


@FactorRegistry.register("vol_240", aliases=["VOL240", "vol240"])
class VOL240Factor(FactorBase):
    name = "vol_240"
    category = "volume"
    description = "240日换手率/成交量均值"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取日线成交量/换手率序列 [V₁, V₂, ..., Vₜ]\n"
        "2. MA(VOL, 240) = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₂₃₉) / 240\n"
        "3. 即过去240个交易日成交量的简单移动平均\n"
        "注：本实现调用 ma(series, 240)\n"
        "经济含义：反映超长期成交量平均水平，衡量市场基准活跃度\n"
        "符号处理/解读：数值越大，表示近期成交量越大，市场参与度越高\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：超长期趋势判断，作为成交量基准线参考；与短期均线配合使用效果更佳\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # 需要额外获取240天数据用于warmup
        fetch_count = max(count + 240, 490) if count else 490
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        result = ma(series, 240)
        return _trim_result(result, count)


@FactorRegistry.register("davol_5", aliases=["DAVOL5", "davol5"])
class DAVOL5Factor(FactorBase):
    name = "davol_5"
    category = "volume"
    description = "5日换手率/成交量偏离度"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 短期均量：MA₅ = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₄) / 5\n"
        "2. 长期均量：MA₁₂₀ = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₁₁₉) / 120\n"
        "3. DAVOL5 = MA₅ / MA₁₂₀\n"
        "注：衡量短期成交量相对于长期均量的偏离程度\n"
        "经济含义：衡量短期成交量相对于长期均值的偏离程度，反映成交量的相对变化\n"
        "符号处理/解读：大于1表示短期成交量高于长期均值，放量；小于1表示缩量；值越大偏离越显著\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：识别成交量异常放量或缩量，辅助判断趋势转折；分母为零时以NaN处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        vol_ma_long = ma(series, 120).replace(0, np.nan)
        result = ma(series, 5) / vol_ma_long
        return _trim_result(result, count)


@FactorRegistry.register("davol_10", aliases=["DAVOL10", "davol10"])
class DAVOL10Factor(FactorBase):
    name = "davol_10"
    category = "volume"
    description = "10日换手率/成交量偏离度"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 短期均量：MA₁₀ = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₉) / 10\n"
        "2. 长期均量：MA₁₂₀ = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₁₁₉) / 120\n"
        "3. DAVOL10 = MA₁₀ / MA₁₂₀\n"
        "注：衡量中期成交量相对于长期均量的偏离程度\n"
        "经济含义：衡量中期成交量相对于长期均值的偏离程度，反映成交量的相对变化\n"
        "符号处理/解读：大于1表示中期成交量高于长期均值，放量；小于1表示缩量；值越大偏离越显著\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：识别成交量异常放量或缩量，辅助判断趋势转折；分母为零时以NaN处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        vol_ma_long = ma(series, 120).replace(0, np.nan)
        result = ma(series, 10) / vol_ma_long
        return _trim_result(result, count)


@FactorRegistry.register("davol_20", aliases=["DAVOL20", "davol20"])
class DAVOL20Factor(FactorBase):
    name = "davol_20"
    category = "volume"
    description = "20日换手率/成交量偏离度"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 短期均量：MA₂₀ = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₁₉) / 20\n"
        "2. 长期均量：MA₁₂₀ = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₁₁₉) / 120\n"
        "3. DAVOL20 = MA₂₀ / MA₁₂₀\n"
        "注：衡量中长期成交量相对于长期均量的偏离程度\n"
        "经济含义：衡量中长期成交量相对于长期均值的偏离程度，反映成交量的相对变化\n"
        "符号处理/解读：大于1表示中长期成交量高于长期均值，放量；小于1表示缩量；值越大偏离越显著\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：识别成交量异常放量或缩量，辅助判断趋势转折；分母为零时以NaN处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        vol_ma_long = ma(series, 120).replace(0, np.nan)
        result = ma(series, 20) / vol_ma_long
        return _trim_result(result, count)


@FactorRegistry.register("a_vstd_10", aliases=["VSTD10", "vstd10", "vstd_10"])
class VSTD10Factor(FactorBase):
    name = "a_vstd_10"
    category = "volume"
    description = "10日成交量标准差"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取窗口为10的成交量序列 [Vₜ, Vₜ₋₁, ..., Vₜ₋₉]\n"
        "2. 计算均值：μ = ΣVᵢ / 10\n"
        "3. 计算标准差：σ = √(Σ(Vᵢ - μ)² / 10)\n"
        "注：本实现使用 df['volume'].rolling(window=10).std()\n"
        "经济含义：衡量10日内成交量的波动/离散程度\n"
        "符号处理/解读：数值越大表示成交量波动越大，市场分歧越明显；数值小表示成交量稳定\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：判断成交量稳定性，辅助识别突破或变盘信号；仅使用原始成交量，不涉及换手率\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = df["volume"].rolling(window=10).std()
        return _trim_result(result, count)


@FactorRegistry.register("a_vstd_20", aliases=["VSTD20", "vstd20", "vstd_20"])
class VSTD20Factor(FactorBase):
    name = "a_vstd_20"
    category = "volume"
    description = "20日成交量标准差"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取窗口为20的成交量序列 [Vₜ, Vₜ₋₁, ..., Vₜ₋₁₉]\n"
        "2. 计算均值：μ = ΣVᵢ / 20\n"
        "3. 计算标准差：σ = √(Σ(Vᵢ - μ)² / 20)\n"
        "注：本实现使用 df['volume'].rolling(window=20).std()\n"
        "经济含义：衡量20日内成交量的波动/离散程度\n"
        "符号处理/解读：数值越大表示成交量波动越大，市场分歧越明显；数值小表示成交量稳定\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：判断成交量稳定性，辅助识别突破或变盘信号；仅使用原始成交量，不涉及换手率\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = df["volume"].rolling(window=20).std()
        return _trim_result(result, count)


@FactorRegistry.register("a_vroc_6", aliases=["VROC6", "vroc6", "vroc_6"])
class VROC6Factor(FactorBase):
    name = "a_vroc_6"
    category = "volume"
    description = "6日换手率/成交量变动率"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 当日成交量：VOLₜ\n"
        "2. 5日前成交量：VOLₜ₋₅\n"
        "3. VROC6 = (VOLₜ - VOLₜ₋₅) / VOLₜ₋₅ × 100\n"
        "注：衡量成交量变化的速率，实质是6日变化率（因为使用shift(5)）\n"
        "经济含义：衡量6个交易日内成交量的变化幅度\n"
        "符号处理/解读：正值表示成交量较5日前增加，放量；负值表示减少，缩量；值为百分比\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：短期量能变化监测，捕捉突然放量/缩量信号；前值接近零时可能产生极端值\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series6 = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        result = safe_divide(series6 - series6.shift(5), series6.shift(5)) * 100
        return _trim_result(result, count)


@FactorRegistry.register("vroc_12", aliases=["VROC12", "vroc12"])
class VROC12Factor(FactorBase):
    name = "vroc_12"
    category = "volume"
    description = "12日换手率/成交量变动率"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 当日成交量：VOLₜ\n"
        "2. 11日前成交量：VOLₜ₋₁₁\n"
        "3. VROC12 = (VOLₜ - VOLₜ₋₁₁) / VOLₜ₋₁₁ × 100\n"
        "注：衡量成交量变化的速率，实质是12日变化率（因为使用shift(11)）\n"
        "经济含义：衡量12个交易日内成交量的变化幅度\n"
        "符号处理/解读：正值表示成交量较11日前增加，放量；负值表示减少，缩量；值为百分比\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：中期量能变化监测，捕捉放量/缩量趋势；前值接近零时可能产生极端值\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        result = safe_divide(series - series.shift(11), series.shift(11)) * 100
        return _trim_result(result, count)


@FactorRegistry.register("vema_5", aliases=["VEMA5", "vema5"])
class VEMA5Factor(FactorBase):
    name = "vema_5"
    category = "volume"
    description = "5日换手率/成交量指数移动平均"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. EMA(VOL, span=5) = α × VOLₜ + (1-α) × EMAₜ₋₁\n"
        "2. 其中 α = 2 / (span + 1) = 2 / 6 = 1/3\n"
        "3. 递归计算直至初始EMA值（通常用SMA初始化）\n"
        "注：本实现调用 ema(series, 5)\n"
        "经济含义：反映短期成交量指数加权平均水平，对近期变化更敏感\n"
        "符号处理/解读：数值越大，表示近期成交量越大；EMA比MA更敏感于近期变化\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：短期量能趋势判断，适合捕捉快速变化的量能信号；指数加权特性使滞后性较MA更小\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        result = ema(series, 5)
        return _trim_result(result, count)


@FactorRegistry.register("vema_10", aliases=["VEMA10", "vema10"])
class VEMA10Factor(FactorBase):
    name = "vema_10"
    category = "volume"
    description = "10日换手率/成交量指数移动平均"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. EMA(VOL, span=10) = α × VOLₜ + (1-α) × EMAₜ₋₁\n"
        "2. 其中 α = 2 / (span + 1) = 2 / 11\n"
        "3. 递归计算直至初始EMA值（通常用SMA初始化）\n"
        "注：本实现调用 ema(series, 10)\n"
        "经济含义：反映中期成交量指数加权平均水平，对近期变化较敏感\n"
        "符号处理/解读：数值越大，表示近期成交量越大；EMA比MA更敏感于近期变化\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：中期量能趋势判断，适合捕捉快速变化的量能信号；指数加权特性使滞后性较MA更小\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        result = ema(series, 10)
        return _trim_result(result, count)


@FactorRegistry.register("vema_12", aliases=["VEMA12", "vema12"])
class VEMA12Factor(FactorBase):
    name = "vema_12"
    category = "volume"
    description = "12日换手率/成交量指数移动平均"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. EMA(VOL, span=12) = α × VOLₜ + (1-α) × EMAₜ₋₁\n"
        "2. 其中 α = 2 / (span + 1) = 2 / 13\n"
        "3. 递归计算直至初始EMA值（通常用SMA初始化）\n"
        "注：本实现调用 ema(series, 12)\n"
        "经济含义：反映中期成交量指数加权平均水平\n"
        "符号处理/解读：数值越大，表示近期成交量越大；EMA比MA更敏感于近期变化\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：中期量能趋势判断，常用于与26日EMA配合计算量能指标（如VOSC）\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        result = ema(series, 12)
        return _trim_result(result, count)


@FactorRegistry.register("vema_26", aliases=["VEMA26", "vema26"])
class VEMA26Factor(FactorBase):
    name = "vema_26"
    category = "volume"
    description = "26日换手率/成交量指数移动平均"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. EMA(VOL, span=26) = α × VOLₜ + (1-α) × EMAₜ₋₁\n"
        "2. 其中 α = 2 / (span + 1) = 2 / 27\n"
        "3. 递归计算直至初始EMA值（通常用SMA初始化）\n"
        "注：本实现调用 ema(series, 26)\n"
        "经济含义：反映中长期成交量指数加权平均水平\n"
        "符号处理/解读：数值越大，表示近期成交量越大；EMA比MA更敏感于近期变化\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：中长期量能趋势判断，常用于与12日EMA配合计算量能指标（如VOSC）\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        result = ema(series, 26)
        return _trim_result(result, count)


@FactorRegistry.register("vosc", aliases=["VOSC", "vosc"])
class VOSCFactor(FactorBase):
    name = "vosc"
    category = "volume"
    description = "成交量震荡指标"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. VEMA12 = EMA(VOL, span=12)，其中 α₁₂ = 2/13\n"
        "2. VEMA26 = EMA(VOL, span=26)，其中 α₂₆ = 2/27\n"
        "3. VOSC = (VEMA12 - VEMA26) / VEMA26 × 100\n"
        "注：类似于MACD的成交量版本\n"
        "经济含义：衡量短期与长期成交量指数移动平均线的偏离程度，类似MACD思想应用于成交量\n"
        "符号处理/解读：正值表示短期量能强于长期，放量趋势；负值表示短期量能弱于长期，缩量趋势；值越大趋势越强\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：判断成交量趋势方向和强度，辅助识别量能拐点；分母为零时以NaN处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        series = df["turnover_rate"] if "turnover_rate" in df.columns else df["volume"]
        vema12 = ema(series, 12)
        vema26 = ema(series, 26)
        vema26_safe = vema26.replace(0, np.nan)
        result = (vema12 - vema26) / vema26_safe * 100
        return _trim_result(result, count)


@FactorRegistry.register("tvma_6", aliases=["TVMA6", "tvma6"])
class TVMA6Factor(FactorBase):
    name = "tvma_6"
    category = "volume"
    description = "6日成交额均值"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取日线成交额序列（优先使用money列，否则使用amount列）[M₁, M₂, ..., Mₜ]\n"
        "2. MA(MONEY, 6) = (Mₜ + Mₜ₋₁ + ... + Mₜ₋₅) / 6\n"
        "3. 即过去6个交易日成交额的简单移动平均\n"
        "注：本实现调用 ma(money, 6)\n"
        "经济含义：反映短期成交额平均水平，衡量资金参与规模\n"
        "符号处理/解读：数值越大，表示近期成交额越大，资金参与度越高\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：与成交量因子互补，成交额 = 成交量 × 价格，同时反映量价信息；适合大市值股票分析\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        result = ma(money, 6)
        return _trim_result(result, count)


@FactorRegistry.register("tvma_20", aliases=["TVMA20", "tvma20"])
class TVMA20Factor(FactorBase):
    name = "tvma_20"
    category = "volume"
    description = "20日成交额均值"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取日线成交额序列（优先使用money列，否则使用amount列）[M₁, M₂, ..., Mₜ]\n"
        "2. MA(MONEY, 20) = (Mₜ + Mₜ₋₁ + ... + Mₜ₋₁₉) / 20\n"
        "3. 即过去20个交易日成交额的简单移动平均\n"
        "注：本实现调用 ma(money, 20)\n"
        "经济含义：反映中长期成交额平均水平，衡量资金参与规模\n"
        "符号处理/解读：数值越大，表示近期成交额越大，资金参与度越高\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：与成交量因子互补，成交额 = 成交量 × 价格，同时反映量价信息；适合大市值股票分析\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        result = ma(money, 20)
        return _trim_result(result, count)


@FactorRegistry.register("tvstd_6", aliases=["TVSTD6", "tvstd6"])
class TVSTD6Factor(FactorBase):
    name = "tvstd_6"
    category = "volume"
    description = "6日成交额标准差"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取窗口为6的成交额序列 [Mₜ, Mₜ₋₁, ..., Mₜ₋₅]\n"
        "2. 计算均值：μ = ΣMᵢ / 6\n"
        "3. 计算标准差：σ = √(Σ(Mᵢ - μ)² / 6)\n"
        "注：本实现使用 money.rolling(window=6).std()\n"
        "经济含义：衡量6日内成交额的波动/离散程度\n"
        "符号处理/解读：数值越大表示成交额波动越大，资金分歧越明显\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：判断资金参与稳定性，辅助识别资金异动；结合成交额均值使用效果更佳\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        result = money.rolling(window=6).std()
        return _trim_result(result, count)


@FactorRegistry.register("tvstd_20", aliases=["TVSTD20", "tvstd20"])
class TVSTD20Factor(FactorBase):
    name = "tvstd_20"
    category = "volume"
    description = "20日成交额标准差"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取窗口为20的成交额序列 [Mₜ, Mₜ₋₁, ..., Mₜ₋₁₉]\n"
        "2. 计算均值：μ = ΣMᵢ / 20\n"
        "3. 计算标准差：σ = √(Σ(Mᵢ - μ)² / 20)\n"
        "注：本实现使用 money.rolling(window=20).std()\n"
        "经济含义：衡量20日内成交额的波动/离散程度\n"
        "符号处理/解读：数值越大表示成交额波动越大，资金分歧越明显\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：判断资金参与稳定性，辅助识别资金异动；结合成交额均值使用效果更佳\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        result = money.rolling(window=20).std()
        return _trim_result(result, count)


@FactorRegistry.register("money_flow_20", aliases=["MONEYFLOW20", "moneyflow20"])
class MoneyFlow20Factor(FactorBase):
    name = "money_flow_20"
    category = "volume"
    description = "20日资金流均值"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 取资金流序列（优先使用money列，否则使用amount列）[M₁, M₂, ..., Mₜ]\n"
        "2. MA(MONEY, 20) = (Mₜ + Mₜ₋₁ + ... + Mₜ₋₁₉) / 20\n"
        "3. 即过去20个交易日资金流的简单移动平均\n"
        "注：本实现调用 ma(money, 20)\n"
        "经济含义：反映20日资金流平均水平，衡量中长期资金参与规模\n"
        "符号处理/解读：数值越大表示资金流入规模越大；正负取决于资金流方向定义\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：中长期资金趋势判断，适合大资金流向分析；需注意资金流数据可能存在口径差异\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        result = ma(money, 20)
        return _trim_result(result, count)


@FactorRegistry.register("money_flow_20_trend", aliases=["MONEYFLOW20_TREND", "moneyflow20_trend"])
class MoneyFlow20TrendFactor(FactorBase):
    name = "money_flow_20_trend"
    category = "volume"
    description = "20日累计成交额×5日涨家数趋势因子（QuantGPT v19）"
    detail = (
        "数据来源：日线行情 close × volume（qfq 收盘价 × 原始 volume）\n"
        "构造/计算方法：\n"
        "1. money[i] = close[i] * volume[i]（成交额代理，非实际资金流向）\n"
        "2. total_money = sum(money[-20:])\n"
        "3. up_days = 过去5日内 close[i] > close[i-1] 的天数\n"
        "4. trend_factor = up_days / 5.0 if up_days >= 2 else 0.3\n"
        "5. score = total_money * trend_factor\n"
        "注：每个交易日滚动计算（非仅最后1日），返回完整 time series\n"
        "经济含义：高成交额配合短期上涨趋势暗示资金主动流入；\n"
        "trend_factor 在涨家数<2时退为 0.3 防止单一巨量但已转弱\n"
        "符号处理/解读：score 越大越好（正向排序）；纯横截面对比用\n"
        "缺失处理：数据不足 25 日返回空 Series\n"
        "使用场景/局限：适用于资金流驱动的选股；\n"
        "close*volume 为成交额代理，不代表净买入；CSI1000 回测验证有效\n"
    )
    min_history = 25

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        require_columns(df, "amount")
        n = len(df)
        if n < 25:
            return pd.Series(dtype=float)
        close = df["close"].values.astype(float)
        volume = df["volume"].values.astype(float)
        if "money" in df.columns:
            money_arr = df["money"].values.astype(float)
        else:
            money_arr = close * volume

        result = pd.Series(np.nan, index=df.index, dtype=float)
        for t in range(24, n):
            money_window = money_arr[t - 19 : t + 1]
            total_money = money_window.sum()
            if total_money <= 0:
                continue
            close_window = close[t - 4 : t + 1]
            up_days = 0
            for i in range(1, 5):
                if close_window[i] > close_window[i - 1]:
                    up_days += 1
            trend_factor = up_days / 5.0 if up_days >= 2 else 0.3
            result.iloc[t] = total_money * trend_factor

        if count:
            result = _trim_result(result, count)
        return _trim_result(result, count)
