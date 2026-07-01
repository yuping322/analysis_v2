"""
量价因子（扩展）—— 成交量类因子

成交量Z值、量比等成交量形态因子。
提供成交量的标准化和相对度量，用于捕捉量能异常与量价配合信号。
"""

from __future__ import annotations

import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry


@FactorRegistry.register("volume_zscore_20", aliases=["VOL_ZSCORE_20"])
class VolumeZScore20Factor(FactorBase):
    name = "volume_zscore_20"
    category = "volume"
    description = "成交量Z-Score（相对20日均量的标准差倍数）"
    detail = (
        "数据来源：日线行情 (stock_daily: volume)\n"
        "构造/计算方法：\n"
        "1. 计算20日均量：MA₂₀ = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₁₉) / 20\n"
        "2. 计算20日标准差：σ = √(Σ(Vᵢ - MA₂₀)² / 20)\n"
        "3. Z-Score = (Vₜ - MA₂₀) / (σ + 1e-12)\n"
        "注：分母加1e-12防止除零\n"
        "经济含义：衡量当前成交量偏离其20日正常水平的程度，以标准差为单位，反映量能异常程度\n"
        "符号处理/解读：正值表示放量（高于20日均量），负值表示缩量（低于20日均量）；绝对值越大异常越显著\n"
        "缺失处理：至少需要前20笔数据才能计算首个有效值，不足时返回NaN；返回时截断至请求长度\n"
        "使用场景/局限：用于量能异常检测、放量突破/缩量见底信号确认、量价配合分析；极端行情下Z值可能失真"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        vol_mean = df["volume"].rolling(window=20).mean()
        vol_std = df["volume"].rolling(window=20).std()
        result = (df["volume"] - vol_mean) / (vol_std + 1e-12)
        return _trim_result(result, count)


@FactorRegistry.register("volume_ma_ratio", aliases=["VOL_MA_RATIO"])
class VolumeMARatioFactor(FactorBase):
    name = "volume_ma_ratio"
    category = "volume"
    description = "当日量能vs近期均量（10日）"
    detail = (
        "数据来源：日线行情 (stock_daily: volume)\n"
        "构造/计算方法：\n"
        "1. 计算10日均量：MA₁₀ = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₉) / 10\n"
        "2. VOL_MA_RATIO = Vₜ / (MA₁₀ + 1e-12)\n"
        "注：分母加1e-12防止除零\n"
        "经济含义：量比，衡量当日成交量相对于近期（10日）平均水平的倍数，反映短期量能变化\n"
        "符号处理/解读：值>1表示当日放量（高于10日均量），值<1表示缩量；值越大放量越显著\n"
        "缺失处理：至少需要前10笔数据才能计算首个有效值，不足时返回NaN；返回时截断至请求长度\n"
        "使用场景/局限：适用于短期量能突变检测、日内放量异动监控；窗口较短，对噪音敏感，可配合成交量Z值使用"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        vol_ma = df["volume"].rolling(window=10).mean()
        result = df["volume"] / (vol_ma + 1e-12)
        return _trim_result(result, count)


@FactorRegistry.register("volume_ratio_20", aliases=["VOL_RATIO_20"])
class VolumeRatio20Factor(FactorBase):
    name = "volume_ratio_20"
    category = "volume"
    description = "量比: 当日成交量 / 20日均量"
    detail = (
        "数据来源：日线行情 (stock_daily: volume)\n"
        "构造/计算方法：\n"
        "1. 计算20日均量：MA₂₀ = (Vₜ + Vₜ₋₁ + ... + Vₜ₋₁₉) / 20\n"
        "2. VOL_RATIO_20 = Vₜ / (MA₂₀ + 1e-12)\n"
        "注：分母加1e-12防止除零\n"
        "经济含义：量比，衡量当日成交量相对于20日平均水平的倍数，\n"
        "反映中期量能变化，比10日量比更平滑\n"
        "符号处理/解读：值>1表示当日放量（高于20日均量），\n"
        "值<1表示缩量；>1.2通常视为显著放量\n"
        "缺失处理：至少需要前20笔数据才能计算首个有效值，不足时返回NaN\n"
        "使用场景/局限：配合突破信号确认量能；20日窗口较10日更平滑，\n"
        "对单日放量的敏感度相对较低，适合中期量价分析"
    )

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        vol_ma = df["volume"].rolling(window=20).mean()
        result = df["volume"] / (vol_ma + 1e-12)
        return _trim_result(result, count)
