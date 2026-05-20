from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.field_mapping import require_columns
from ..indicators import ma
from ..factor_batch._group_rolling import (
    pct_change,
    rolling_ewm,
    rolling_mean,
    rolling_std,
)
from .base import Factor, FactorRegistry
from .compute_fallback_factor import PHASE1_CLOSE_VOL, ComputeFallbackFactor


def _get_money_series(df, data_source, symbol, end_date, kwargs):
    require_columns(df, "amount")
    col = "money" if "money" in df.columns else "amount"
    return df[col].astype(float)


@FactorRegistry.register("vol_5", aliases=["VOL5", "vol5"])
class VOL5Factor(Factor):
    name = "vol_5"
    category = "technical"
    description = "5日成交量均值"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"window": 5}

    def evaluate(self, ctx):
        return rolling_mean(
            ctx["volume"], ctx.group_labels, self.params["window"]
        ).values


@FactorRegistry.register("vol_10", aliases=["VOL10", "vol10"])
class VOL10Factor(Factor):
    name = "vol_10"
    category = "technical"
    description = "10日成交量均值"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"window": 10}

    def evaluate(self, ctx):
        return rolling_mean(
            ctx["volume"], ctx.group_labels, self.params["window"]
        ).values


@FactorRegistry.register("vol_20", aliases=["VOL_MA20", "vol_ma20"])
class VOL20Factor(Factor):
    name = "vol_20"
    category = "technical"
    description = "20日成交量均值"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"window": 20}

    def evaluate(self, ctx):
        return rolling_mean(
            ctx["volume"], ctx.group_labels, self.params["window"]
        ).values


@FactorRegistry.register("vol_60", aliases=["VOL_MA60", "vol_ma60"])
class VOL60Factor(Factor):
    name = "vol_60"
    category = "technical"
    description = "60日成交量均值"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"window": 60}

    def evaluate(self, ctx):
        return rolling_mean(
            ctx["volume"], ctx.group_labels, self.params["window"]
        ).values


@FactorRegistry.register("vol_120", aliases=["VOL_MA120", "vol_ma120"])
class VOL120Factor(Factor):
    name = "vol_120"
    category = "technical"
    description = "120日成交量均值"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"window": 120}

    def evaluate(self, ctx):
        return rolling_mean(
            ctx["volume"], ctx.group_labels, self.params["window"]
        ).values


@FactorRegistry.register("vol_240", aliases=["VOL240", "vol240"])
class VOL240Factor(Factor):
    name = "vol_240"
    category = "technical"
    description = "240日成交量均值"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"window": 240}

    def evaluate(self, ctx):
        return rolling_mean(
            ctx["volume"], ctx.group_labels, self.params["window"]
        ).values


@FactorRegistry.register("davol_5", aliases=["DAVOL5", "davol5"])
class DAVOL5Factor(Factor):
    name = "davol_5"
    category = "technical"
    description = "5日成交量偏离度"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"short_window": 5, "long_window": 120}

    def evaluate(self, ctx):
        vol = ctx["volume"]
        vol_ma_short = rolling_mean(vol, ctx.group_labels, self.params["short_window"])
        vol_ma_long = rolling_mean(vol, ctx.group_labels, self.params["long_window"])
        long_safe = np.where(vol_ma_long.values != 0, vol_ma_long.values, np.nan)
        return vol_ma_short.values / long_safe


@FactorRegistry.register("davol_10", aliases=["DAVOL10", "davol10"])
class DAVOL10Factor(Factor):
    name = "davol_10"
    category = "technical"
    description = "10日成交量偏离度"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"short_window": 10, "long_window": 120}

    def evaluate(self, ctx):
        vol = ctx["volume"]
        vol_ma_short = rolling_mean(vol, ctx.group_labels, self.params["short_window"])
        vol_ma_long = rolling_mean(vol, ctx.group_labels, self.params["long_window"])
        long_safe = np.where(vol_ma_long.values != 0, vol_ma_long.values, np.nan)
        return vol_ma_short.values / long_safe


@FactorRegistry.register("davol_20", aliases=["DAVOL20", "davol20"])
class DAVOL20Factor(Factor):
    name = "davol_20"
    category = "technical"
    description = "20日成交量偏离度"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"short_window": 20, "long_window": 120}

    def evaluate(self, ctx):
        vol = ctx["volume"]
        vol_ma_short = rolling_mean(vol, ctx.group_labels, self.params["short_window"])
        vol_ma_long = rolling_mean(vol, ctx.group_labels, self.params["long_window"])
        long_safe = np.where(vol_ma_long.values != 0, vol_ma_long.values, np.nan)
        return vol_ma_short.values / long_safe


@FactorRegistry.register("a_vstd_10", aliases=["VSTD10", "vstd10", "vstd_10"])
class VSTD10Factor(Factor):
    name = "a_vstd_10"
    category = "technical"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"window": 10}

    def evaluate(self, ctx):
        return rolling_std(
            ctx["volume"], ctx.group_labels, self.params["window"]
        ).values


@FactorRegistry.register("a_vstd_20", aliases=["VSTD20", "vstd20", "vstd_20"])
class VSTD20Factor(Factor):
    name = "a_vstd_20"
    category = "technical"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"window": 20}

    def evaluate(self, ctx):
        return rolling_std(
            ctx["volume"], ctx.group_labels, self.params["window"]
        ).values


@FactorRegistry.register("a_vroc_6", aliases=["VROC6", "vroc6", "vroc_6"])
class VROC6Factor(Factor):
    name = "a_vroc_6"
    category = "technical"
    description = "6日成交量变动率"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"periods": 5}

    def evaluate(self, ctx):
        return (
            pct_change(ctx["volume"], ctx.group_labels, self.params["periods"]).values
            * 100
        )


@FactorRegistry.register("vroc_12", aliases=["VROC12", "vroc12"])
class VROC12Factor(Factor):
    name = "vroc_12"
    category = "technical"
    description = "12日成交量变动率"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"periods": 11}

    def evaluate(self, ctx):
        return (
            pct_change(ctx["volume"], ctx.group_labels, self.params["periods"]).values
            * 100
        )


@FactorRegistry.register("vema_5", aliases=["VEMA5", "vema5"])
class VEMA5Factor(Factor):
    name = "vema_5"
    category = "technical"
    description = "5日成交量指数移动平均"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"span": 5}

    def evaluate(self, ctx):
        return rolling_ewm(ctx["volume"], ctx.group_labels, self.params["span"]).values


@FactorRegistry.register("vema_10", aliases=["VEMA10", "vema10"])
class VEMA10Factor(Factor):
    name = "vema_10"
    category = "technical"
    description = "10日成交量指数移动平均"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"span": 10}

    def evaluate(self, ctx):
        return rolling_ewm(ctx["volume"], ctx.group_labels, self.params["span"]).values


@FactorRegistry.register("vema_12", aliases=["VEMA12", "vema12"])
class VEMA12Factor(Factor):
    name = "vema_12"
    category = "technical"
    description = "12日成交量指数移动平均"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"span": 12}

    def evaluate(self, ctx):
        return rolling_ewm(ctx["volume"], ctx.group_labels, self.params["span"]).values


@FactorRegistry.register("vema_26", aliases=["VEMA26", "vema26"])
class VEMA26Factor(Factor):
    name = "vema_26"
    category = "technical"
    description = "26日成交量指数移动平均"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"span": 26}

    def evaluate(self, ctx):
        return rolling_ewm(ctx["volume"], ctx.group_labels, self.params["span"]).values


@FactorRegistry.register("vosc", aliases=["VOSC", "vosc"])
class VOSCFactor(Factor):
    name = "vosc"
    category = "technical"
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
    inputs = PHASE1_CLOSE_VOL
    params = {"short_span": 12, "long_span": 26}

    def evaluate(self, ctx):
        vol = ctx["volume"]
        vema12 = rolling_ewm(vol, ctx.group_labels, self.params["short_span"])
        vema26 = rolling_ewm(vol, ctx.group_labels, self.params["long_span"])
        vema26_safe = np.where(vema26.values != 0, vema26.values, np.nan)
        return (vema12.values - vema26.values) / vema26_safe * 100


@FactorRegistry.register("tvma_6", aliases=["TVMA6", "tvma6"])
class TVMA6Factor(ComputeFallbackFactor):
    name = "tvma_6"
    category = "technical"
    inputs = PHASE1_CLOSE_VOL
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
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=250, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        return ma(money, 6)


@FactorRegistry.register("tvma_20", aliases=["TVMA20", "tvma20"])
class TVMA20Factor(ComputeFallbackFactor):
    name = "tvma_20"
    category = "technical"
    inputs = PHASE1_CLOSE_VOL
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
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=250, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        return ma(money, 20)


@FactorRegistry.register("tvstd_6", aliases=["TVSTD6", "tvstd6"])
class TVSTD6Factor(ComputeFallbackFactor):
    name = "tvstd_6"
    category = "technical"
    inputs = PHASE1_CLOSE_VOL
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
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=250, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        return money.rolling(window=6).std()


@FactorRegistry.register("tvstd_20", aliases=["TVSTD20", "tvstd20"])
class TVSTD20Factor(ComputeFallbackFactor):
    name = "tvstd_20"
    category = "technical"
    inputs = PHASE1_CLOSE_VOL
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
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=250, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        return money.rolling(window=20).std()


@FactorRegistry.register("money_flow_20", aliases=["MONEYFLOW20", "moneyflow20"])
class MoneyFlow20Factor(ComputeFallbackFactor):
    name = "money_flow_20"
    category = "technical"
    inputs = PHASE1_CLOSE_VOL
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
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=250, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        return ma(money, 20)
