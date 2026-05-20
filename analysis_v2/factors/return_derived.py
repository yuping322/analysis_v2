"""
收益衍生因子

对数收益率、涨跌幅、变化率、反转等
"""

from __future__ import annotations

import numpy as np

from analysis_v2.factor_batch._group_rolling import pct_change, shift

from .base import Factor, FactorRegistry
from .compute_fallback_factor import PHASE1_ANCHOR_CLOSE


@FactorRegistry.register("log_return_1", aliases=["LOG_RET_1"])
class LogReturn1Factor(Factor):
    name = "log_return_1"
    category = "return_derived"
    description = "日对数收益率"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "1. 对数收益：ln(Closeₜ / Closeₜ₋₁)\n"
        "2. 价格变化：Closeₜ / Closeₜ₋₁ - 1\n"
        "3. 反转：-过去N日累计收益（取负因为均值回归）\n"
        "4. 动量：过去N日累计收益（趋势延续）\n"
        "注：连续复合收益率，可加性好，适合时间序列分析\n"
        "经济含义：连续复合收益率，可加性好，适合时间序列分析\n"
        "符号处理/解读：正值表示上涨，负值表示下跌，幅度表示变化率\n"
        "缺失处理：前日收盘价缺失时返回NaN\n"
        "使用场景/局限：用于需要收益率可加性的分析和统计建模"
    )
    inputs = PHASE1_ANCHOR_CLOSE
    params = {"periods": 1}

    def evaluate(self, ctx):
        close = ctx["close"]
        grp = ctx.group_labels
        prev_close = shift(close, grp, 1)
        ratio = np.where(np.abs(prev_close) > 1e-10, close / prev_close, np.nan)
        ratio = np.clip(ratio, 1e-10, 1e10)
        return np.log(ratio)


@FactorRegistry.register("log_return_5", aliases=["LOG_RET_5"])
class LogReturn5Factor(Factor):
    name = "log_return_5"
    category = "return_derived"
    description = "5日对数收益率"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "1. 对数收益：ln(Closeₜ / Closeₜ₋₁)\n"
        "2. 价格变化：Closeₜ / Closeₜ₋₁ - 1\n"
        "3. 反转：-过去N日累计收益（取负因为均值回归）\n"
        "4. 动量：过去N日累计收益（趋势延续）\n"
        "注：5个交易日的连续复合收益率，反映短期价格趋势\n"
        "经济含义：5个交易日的连续复合收益率，反映短期价格趋势\n"
        "符号处理/解读：正值表示5日上涨，负值表示5日下跌\n"
        "缺失处理：5日前收盘价缺失时返回NaN\n"
        "使用场景/局限：用于捕捉周度级别价格动量或反转"
    )
    inputs = PHASE1_ANCHOR_CLOSE
    params = {"periods": 5}

    def evaluate(self, ctx):
        close = ctx["close"]
        grp = ctx.group_labels
        prev_close = shift(close, grp, 5)
        ratio = np.where(np.abs(prev_close) > 1e-10, close / prev_close, np.nan)
        ratio = np.clip(ratio, 1e-10, 1e10)
        return np.log(ratio)


@FactorRegistry.register("price_change_1", aliases=["PCT_CHANGE_1"])
class PriceChange1Factor(Factor):
    name = "price_change_1"
    category = "return_derived"
    description = "1日涨跌幅"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "1. 对数收益：ln(Closeₜ / Closeₜ₋₁)\n"
        "2. 价格变化：Closeₜ / Closeₜ₋₁ - 1\n"
        "3. 反转：-过去N日累计收益（取负因为均值回归）\n"
        "4. 动量：过去N日累计收益（趋势延续）\n"
        "注：最简单的日收益率，直观反映每日价格变动百分比\n"
        "经济含义：最简单的日收益率，直观反映每日价格变动百分比\n"
        "符号处理/解读：正值表示上涨，负值表示下跌，对应涨跌幅百分比\n"
        "缺失处理：前日收盘价缺失时返回NaN\n"
        "使用场景/局限：通用日收益率指标，广泛用于各类因子计算的基础组件"
    )
    inputs = PHASE1_ANCHOR_CLOSE
    params = {"periods": 1}

    def evaluate(self, ctx):
        return pct_change(ctx["close"], ctx.group_labels, 1)


@FactorRegistry.register("price_change_5", aliases=["PCT_CHANGE_5"])
class PriceChange5Factor(Factor):
    name = "price_change_5"
    category = "return_derived"
    description = "5日涨跌幅"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "1. 对数收益：ln(Closeₜ / Closeₜ₋₁)\n"
        "2. 价格变化：Closeₜ / Closeₜ₋₁ - 1\n"
        "3. 反转：-过去N日累计收益（取负因为均值回归）\n"
        "4. 动量：过去N日累计收益（趋势延续）\n"
        "注：5个交易日的简单收益率，反映周度价格变化\n"
        "经济含义：5个交易日的简单收益率，反映周度价格变化\n"
        "符号处理/解读：正值表示5日上涨，负值表示5日下跌\n"
        "缺失处理：5日前收盘价缺失时返回NaN\n"
        "使用场景/局限：用于短期动量/反转策略和周度绩效评估"
    )
    inputs = PHASE1_ANCHOR_CLOSE
    params = {"periods": 5}

    def evaluate(self, ctx):
        return pct_change(ctx["close"], ctx.group_labels, 5)


@FactorRegistry.register("reversal_10", aliases=["REVERSAL_10"])
class Reversal10Factor(Factor):
    name = "reversal_10"
    category = "return_derived"
    description = "10日反转信号（过去10日涨幅的反向）"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "1. 对数收益：ln(Closeₜ / Closeₜ₋₁)\n"
        "2. 价格变化：Closeₜ / Closeₜ₋₁ - 1\n"
        "3. 反转：-过去N日累计收益（取负因为均值回归）\n"
        "4. 动量：过去N日累计收益（趋势延续）\n"
        "注：捕捉短期反转效应，过去10日涨幅大的股票未来可能回调\n"
        "经济含义：捕捉短期反转效应，过去10日涨幅大的股票未来可能回调\n"
        "符号处理/解读：正值表示过去10日下跌（预期反转上涨），负值表示过去10日上涨（预期反转下跌）\n"
        "缺失处理：10日前收盘价缺失时返回NaN\n"
        "使用场景/局限：用于短期反转策略（A股市场显著的短期反转效应）"
    )
    inputs = PHASE1_ANCHOR_CLOSE
    params = {"periods": 10}

    def evaluate(self, ctx):
        close = ctx["close"]
        grp = ctx.group_labels
        prev_close = shift(close, grp, 10)
        ret_10 = np.where(np.abs(prev_close) > 1e-10, close / prev_close - 1, np.nan)
        return -ret_10


@FactorRegistry.register("momentum_acceleration", aliases=["MOM_ACCEL"])
class MomentumAccelerationFactor(Factor):
    name = "momentum_acceleration"
    category = "return_derived"
    description = "短期动量与长期动量之差（5日 vs 20日）"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "1. 对数收益：ln(Closeₜ / Closeₜ₋₁)\n"
        "2. 价格变化：Closeₜ / Closeₜ₋₁ - 1\n"
        "3. 反转：-过去N日累计收益（取负因为均值回归）\n"
        "4. 动量：过去N日累计收益（趋势延续）\n"
        "注：短期动量与中长期动量的偏离，度量动量的加速度/减速\n"
        "经济含义：短期动量与中长期动量的偏离，度量动量的加速度/减速\n"
        "符号处理/解读：正值表示短期涨幅超过中期涨幅（动量加速），负值表示短期动量减弱\n"
        "缺失处理：20日前收盘价缺失时返回NaN\n"
        "使用场景/局限：用于捕捉动量趋势的变化拐点，识别趋势加速或衰减"
    )
    inputs = PHASE1_ANCHOR_CLOSE
    params = {"short_periods": 5, "long_periods": 20}

    def evaluate(self, ctx):
        close = ctx["close"]
        grp = ctx.group_labels
        prev5 = shift(close, grp, 5)
        prev20 = shift(close, grp, 20)
        mom_short = np.where(np.abs(prev5) > 1e-10, close / prev5 - 1, np.nan)
        mom_long = np.where(np.abs(prev20) > 1e-10, close / prev20 - 1, np.nan)
        return mom_short - mom_long


@FactorRegistry.register("price_momentum_strength", aliases=["MOM_STRENGTH"])
class PriceMomentumStrengthFactor(Factor):
    name = "price_momentum_strength"
    category = "return_derived"
    description = "价格动量强度（20日收益率的绝对值）"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "1. 对数收益：ln(Closeₜ / Closeₜ₋₁)\n"
        "2. 价格变化：Closeₜ / Closeₜ₋₁ - 1\n"
        "3. 反转：-过去N日累计收益（取负因为均值回归）\n"
        "4. 动量：过去N日累计收益（趋势延续）\n"
        "注：过去20日的价格趋势强度（不考虑方向），衡量趋势的确定性\n"
        "经济含义：过去20日的价格趋势强度（不考虑方向），衡量趋势的确定性\n"
        "符号处理/解读：非负值，越大表示趋势越强烈（无论上涨或下跌）\n"
        "缺失处理：20日前收盘价缺失时返回NaN\n"
        "使用场景/局限：用于筛选强势趋势股，过滤震荡横盘股票"
    )
    inputs = PHASE1_ANCHOR_CLOSE
    params = {"periods": 20}

    def evaluate(self, ctx):
        return np.abs(pct_change(ctx["close"], ctx.group_labels, 20))
