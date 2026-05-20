"""
市场情绪因子模块

包含以下因子：
    - AR / BR / ARBR: 人气指标/意愿指标系列
    - average_turnover_20d/60d/120d: 不同周期的平均换手率
    - turnover_volatility: 换手率波动率（20日标准差）
    - PSY: 心理线指标
    - VR: 成交量比率
    - WVAD / MAWVAD: 威廉变异离散量及其均线
    - VDIFF / VDEA / VMACD: 成交量MACD指标系列

用法：
    from analysis_v2.factors import compute_factor
    ar = compute_factor("ar", "000001.XSHE")
    vmacd = compute_factor("vmacd", "000001.XSHE")
"""

from __future__ import annotations

import numpy as np

from ..factor_batch._group_rolling import (
    rolling_ewm,
    rolling_mean,
    rolling_std,
    rolling_sum,
    shift,
)
from .base import Factor, FactorRegistry


@FactorRegistry.register("ar", aliases=["AR", "ar_indicator"])
class ARFactor(Factor):
    name = "ar"
    category = "sentiment"
    description = "人气指标 = N日内(最高价-开市价)之和 / N日内(开市价-最低价)之和 * 100"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. AR = Sum(High - Open) / Sum(Open - Low) x 100（26日）\n2. BR = Sum(High - Close_{-1}) / Sum(Close_{-1} - Low) x 100（26日）\n注：AR反映开盘价与最高最低的关系，BR反映昨日收盘与今日高低的关系\n"
        "经济含义：以开盘价为基准衡量多空双方力量对比\n"
        "符号处理/解读：AR>100 多方占优，AR<100 空方占优；AR>150 为超买，AR<60 为超卖\n"
        "缺失处理：行情缺失返回空 Series；通过 count+50 预留 warmup 窗口\n"
        "使用场景/局限：适用于震荡行情，单边趋势中参考价值下降；分母最小0.0001避免除零"
    )
    inputs = {
        "open": ("ohlcv", "open", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
    }
    params = {"window": 26}

    def evaluate(self, ctx):
        w = 26
        ho = ctx["high"] - ctx["open"]
        ol = np.maximum(ctx["open"] - ctx["low"], 0.0001)
        ho_sum = rolling_sum(ho, ctx.group_labels, w).values
        ol_sum = rolling_sum(ol, ctx.group_labels, w).values
        return (ho_sum / ol_sum * 100).astype(np.float32)


@FactorRegistry.register("a_arbr", aliases=["ARBR"])
class ARBRFactor(Factor):
    name = "a_arbr"
    category = "sentiment"
    description = "ARBR = AR - BR"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. AR = Sum(High - Open) / Sum(Open - Low) x 100（26日）\n2. BR = Sum(High - Close_{-1}) / Sum(Close_{-1} - Low) x 100（26日）\n3. ARBR = AR - BR\n注：AR反映开盘价与最高最低的关系，BR反映昨日收盘与今日高低的关系\n"
        "经济含义：AR衡量多方气势(以开盘价为锚)，BR衡量市场主动买入意愿(以昨收为锚)；差值反映情绪偏差\n"
        "符号处理/解读：AR-BR为正表示多方力量强于市场人气延续；为负表示人气不足\n"
        "缺失处理：行情缺失返回空 Series\n"
        "使用场景/局限：AR与BR结合使用可识别情绪背离；计算依赖前收盘价，上市首日数据不可用"
    )
    inputs = {
        "open": ("ohlcv", "open", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "close": ("ohlcv", "close", "qfq"),
    }
    params = {"window": 26}

    def evaluate(self, ctx):
        w = 26
        # AR
        ho = ctx["high"] - ctx["open"]
        ol = np.maximum(ctx["open"] - ctx["low"], 0.0001)
        ar = (
            rolling_sum(ho, ctx.group_labels, w).values
            / rolling_sum(ol, ctx.group_labels, w).values
            * 100
        )
        # BR
        prev_close = shift(ctx["close"], ctx.group_labels, 1).values
        hc = np.maximum(ctx["high"] - prev_close, 0)
        cl = np.maximum(prev_close - ctx["low"], 0)
        cl_safe = np.where(cl < 1e-12, 1e-12, cl)
        br = (
            rolling_sum(hc, ctx.group_labels, w).values
            / rolling_sum(cl_safe, ctx.group_labels, w).values
            * 100
        )
        return (ar - br).astype(np.float32)


@FactorRegistry.register(
    "average_turnover_120d", aliases=["AVERAGE_TURNOVER_120D", "avg_turnover_120d"]
)
class AverageTurnover120dFactor(Factor):
    name = "average_turnover_120d"
    category = "sentiment"
    description = "120日平均换手率"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 turnover_rate\n"
        "构造/计算方法：换手率(turnover_rate)的120日简单移动平均\n"
        "经济含义：衡量个股长期交投活跃程度\n"
        "符号处理/解读：值越大表示长期换手越活跃；无量纲百分比\n"
        "缺失处理：缺少 turnover_rate 列时返回空 Series；窗口初期返回 NaN\n"
        "使用场景/局限：长期平均对短期活跃度变化不敏感；适合作为风格因子或风险因子使用"
    )
    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "turnover_rate": ("ohlcv", "turnover_rate", "qfq"),
    }
    params = {"window": 120}

    def evaluate(self, ctx):
        return rolling_mean(ctx["turnover_rate"], ctx.group_labels, 120).values.astype(
            np.float32
        )


@FactorRegistry.register(
    "average_turnover_20d", aliases=["AVERAGE_TURNOVER_20D", "avg_turnover_20d"]
)
class AverageTurnover20dFactor(Factor):
    name = "average_turnover_20d"
    category = "sentiment"
    description = "20日平均换手率"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 turnover_rate\n"
        "构造/计算方法：换手率(turnover_rate)的20日简单移动平均\n"
        "经济含义：衡量个股短期交投活跃程度\n"
        "符号处理/解读：值越大表示短期换手越活跃；无量纲百分比\n"
        "缺失处理：缺少 turnover_rate 列时返回空 Series；窗口初期返回 NaN\n"
        "使用场景/局限：短期指标对事件驱动型放量敏感，可用于捕捉短期热度变化"
    )
    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "turnover_rate": ("ohlcv", "turnover_rate", "qfq"),
    }
    params = {"window": 20}

    def evaluate(self, ctx):
        return rolling_mean(ctx["turnover_rate"], ctx.group_labels, 20).values.astype(
            np.float32
        )


@FactorRegistry.register(
    "average_turnover_60d", aliases=["AVERAGE_TURNOVER_60D", "avg_turnover_60d"]
)
class AverageTurnover60dFactor(Factor):
    name = "average_turnover_60d"
    category = "sentiment"
    description = "60日平均换手率"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 turnover_rate\n"
        "构造/计算方法：换手率(turnover_rate)的60日简单移动平均\n"
        "经济含义：衡量个股中期交投活跃程度\n"
        "符号处理/解读：值越大表示中期换手越活跃；无量纲百分比\n"
        "缺失处理：缺少 turnover_rate 列时返回空 Series；窗口初期返回 NaN\n"
        "使用场景/局限：介于20日和120日之间，适合中期交易活跃度评估"
    )
    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "turnover_rate": ("ohlcv", "turnover_rate", "qfq"),
    }
    params = {"window": 60}

    def evaluate(self, ctx):
        return rolling_mean(ctx["turnover_rate"], ctx.group_labels, 60).values.astype(
            np.float32
        )


@FactorRegistry.register("br", aliases=["BR", "br_indicator"])
class BRFactor(Factor):
    name = "br"
    category = "sentiment"
    description = (
        "意愿指标 = N日内(最高价-昨日收盘价)之和 / N日内(昨日收盘价-最低价)之和 * 100"
    )
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. BR = Sum(High - Close_{-1}) / Sum(Close_{-1} - Low) x 100（26日）\n注：BR反映昨日收盘与今日高低的关系\n"
        "经济含义：以昨日收盘价为基准衡量市场主动买入意愿\n"
        "符号处理/解读：BR>100 买入意愿强，BR<100 买入意愿弱；BR>300 为超买，BR<50 为超卖\n"
        "缺失处理：行情缺失返回空 Series；分母最小值限1e-12避免除零\n"
        "使用场景/局限：与AR配合使用(ARBR)；依赖前收盘价，新股首个交易日不可用"
    )
    inputs = {
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "close": ("ohlcv", "close", "qfq"),
    }
    params = {"window": 26}

    def evaluate(self, ctx):
        w = 26
        prev_close = shift(ctx["close"], ctx.group_labels, 1).values
        hc = np.maximum(ctx["high"] - prev_close, 0)
        cl = np.maximum(prev_close - ctx["low"], 0)
        cl_safe = np.where(cl < 1e-12, 1e-12, cl)
        hc_sum = rolling_sum(hc, ctx.group_labels, w).values
        cl_sum = rolling_sum(cl_safe, ctx.group_labels, w).values
        return (hc_sum / cl_sum * 100).astype(np.float32)


@FactorRegistry.register("turnover_volatility", aliases=["TURNOVER_VOLATILITY"])
class TurnoverVolatilityFactor(Factor):
    name = "turnover_volatility"
    category = "sentiment"
    description = "换手率相对波动率 = 20个交易日个股换手率的标准差"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 turnover_rate\n"
        "构造/计算方法：换手率(turnover_rate)的20日滚动标准差\n"
        "经济含义：衡量换手率的波动程度，反映交投活跃度的稳定性\n"
        "符号处理/解读：值越大表示换手率波动越大，市场分歧或不确定性增加\n"
        "缺失处理：缺少 turnover_rate 列时返回空 Series；窗口初期返回 NaN\n"
        "使用场景/局限：可用于识别资金进出异常放量/缩量的时期；不反映换手率方向"
    )
    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "turnover_rate": ("ohlcv", "turnover_rate", "qfq"),
    }
    params = {"window": 20}

    def evaluate(self, ctx):
        return rolling_std(ctx["turnover_rate"], ctx.group_labels, 20).values.astype(
            np.float32
        )


@FactorRegistry.register("psy", aliases=["PSY", "psy_indicator"])
class PSYFactor(Factor):
    name = "psy"
    category = "sentiment"
    description = "心理线指标 = 12日内上涨的天数 / 12 * 100"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：\n1. 上涨日 = Close_t > Close_{t-1}\n2. PSY = 上涨日数 / 总日数 x 100（通常26日）\n"
        "经济含义：反映市场投资者的心理倾向，衡量上涨天数占比\n"
        "符号处理/解读：PSY>75 为超买区域，PSY<25 为超卖区域；极端值预示反转\n"
        "缺失处理：行情缺失返回空 Series；窗口初期返回 NaN\n"
        "使用场景/局限：简单直观的情绪指标，适合与其他技术指标结合使用；周期可调整"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 12}

    def evaluate(self, ctx):
        w = 12
        prev_close = shift(ctx["close"], ctx.group_labels, 1).values
        up_days = (ctx["close"] > prev_close).astype(np.float32)
        return (rolling_sum(up_days, ctx.group_labels, w).values / w * 100).astype(
            np.float32
        )


@FactorRegistry.register("vr", aliases=["VR", "volume_ratio"])
class VRFactor(Factor):
    name = "vr"
    category = "sentiment"
    description = "成交量比率"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：(26日内上涨日成交量之和+0.5x平盘日成交量之和)/(26日内下跌日成交量之和+0.5x平盘日成交量之和)x100\n"
        "经济含义：以量能变化衡量市场热度，区分上涨放量与下跌放量\n"
        "符号处理/解读：VR>150 市场过热，VR<70 市场低迷；高位宜谨慎，低位可关注\n"
        "缺失处理：行情或成交量缺失返回空 Series；分母为零时返回 NaN\n"
        "使用场景/局限：适合中期趋势判断；平盘日成交量折半处理"
    )
    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq"),
    }
    params = {"window": 26}

    def evaluate(self, ctx):
        w = 26
        prev_close = shift(ctx["close"], ctx.group_labels, 1).values
        vol = ctx["volume"]
        c = ctx["close"]
        avs = np.where(c > prev_close, vol, 0.0).astype(np.float64)
        bvs = np.where(c < prev_close, vol, 0.0).astype(np.float64)
        cvs = np.where(c == prev_close, vol, 0.0).astype(np.float64)
        cvs_half = cvs * 0.5
        num = (
            rolling_sum(avs, ctx.group_labels, w).values
            + rolling_sum(cvs_half, ctx.group_labels, w).values
        )
        den = (
            rolling_sum(bvs, ctx.group_labels, w).values
            + rolling_sum(cvs_half, ctx.group_labels, w).values
        )
        den_safe = np.where(den == 0, np.nan, den)
        return (num / den_safe * 100).astype(np.float32)


@FactorRegistry.register("wvad", aliases=["WVAD"])
class WVADFactor(Factor):
    name = "wvad"
    category = "sentiment"
    description = "威廉变异离散量"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：(收盘价-开盘价)/(最高价-最低价)x成交量，6日滚动求和\n"
        "经济含义：将收盘价在当日区间的位置与成交量结合，衡量资金累积/派发\n"
        "符号处理/解读：正值=资金累积(收盘偏高价)，负值=资金派发(收盘偏低价)\n"
        "缺失处理：行情缺失返回空 Series；最高-最低为零时返回 NaN\n"
        "使用场景/局限：综合价格与成交量的离散指标；需避免极低波动日导致的异常值"
    )
    inputs = {
        "open": ("ohlcv", "open", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq"),
    }
    params = {"window": 6}

    def evaluate(self, ctx):
        w = 6
        hl = ctx["high"] - ctx["low"]
        hl_safe = np.where(hl == 0, np.nan, hl)
        co_vol = (ctx["close"] - ctx["open"]) / hl_safe * ctx["volume"]
        return rolling_sum(co_vol, ctx.group_labels, w).values.astype(np.float32)


@FactorRegistry.register("mawvad", aliases=["MAWVAD"])
class MAWVADFactor(Factor):
    name = "mawvad"
    category = "sentiment"
    description = "因子WVAD的6日均值"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)\n"
        "构造/计算方法：先计算 WVAD(6日滚动求和)，再对其取6日简单移动平均\n"
        "经济含义：WVAD的平滑版本，消除短期噪音，反映资金累积/派发的中期趋势\n"
        "符号处理/解读：正值=中期资金累积趋势，负值=中期资金派发趋势\n"
        "缺失处理：行情缺失返回空 Series\n"
        "使用场景/局限：双平滑导致信号滞后；适合识别中期资金流向趋势而非短期拐点"
    )
    inputs = {
        "open": ("ohlcv", "open", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq"),
    }
    params = {"window": 6}

    def evaluate(self, ctx):
        w = 6
        hl = ctx["high"] - ctx["low"]
        hl_safe = np.where(hl == 0, np.nan, hl)
        co_vol = (ctx["close"] - ctx["open"]) / hl_safe * ctx["volume"]
        wvad = rolling_sum(co_vol, ctx.group_labels, w).values
        return rolling_mean(wvad, ctx.group_labels, w).values.astype(np.float32)


@FactorRegistry.register("vdiff", aliases=["VDIFF"])
class VDIFFFactor(Factor):
    name = "vdiff"
    category = "sentiment"
    description = "VMACD中间变量(成交量快慢线差值)"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 volume\n"
        "构造/计算方法：成交量12日EMA - 成交量26日EMA\n"
        "经济含义：VMACD的快慢线差值，反映成交量短期与长期趋势的偏离\n"
        "符号处理/解读：正值=成交量短期趋势高于长期趋势(放量)，负值=缩量\n"
        "缺失处理：行情或成交量缺失返回空 Series\n"
        "使用场景/局限：VMACD的中间变量，通常与VDEA、VMACD配合使用；不宜单独作为交易信号"
    )
    inputs = {"close": ("ohlcv", "close", "qfq"), "volume": ("ohlcv", "volume", "qfq")}
    params = {}

    def evaluate(self, ctx):
        vema12 = rolling_ewm(ctx["volume"], ctx.group_labels, 12).values
        vema26 = rolling_ewm(ctx["volume"], ctx.group_labels, 26).values
        return (vema12 - vema26).astype(np.float32)


@FactorRegistry.register("vdea", aliases=["VDEA"])
class VDEAFactor(Factor):
    name = "vdea"
    category = "sentiment"
    description = "VMACD中间变量(成交量信号线)"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 volume\n"
        "构造/计算方法：VDIFF(成交量12日EMA-26日EMA)的9日EMA\n"
        "经济含义：VDIFF的均线(信号线)，反映成交量差值平滑趋势\n"
        "符号处理/解读：正值维持上升表示成交量扩张趋势持续\n"
        "缺失处理：行情或成交量缺失返回空 Series\n"
        "使用场景/局限：VMACD的中间变量，用于与VDIFF交叉判断成交量变化趋势"
    )
    inputs = {"close": ("ohlcv", "close", "qfq"), "volume": ("ohlcv", "volume", "qfq")}
    params = {}

    def evaluate(self, ctx):
        vema12 = rolling_ewm(ctx["volume"], ctx.group_labels, 12).values
        vema26 = rolling_ewm(ctx["volume"], ctx.group_labels, 26).values
        vdiff = vema12 - vema26
        return rolling_ewm(vdiff, ctx.group_labels, 9).values.astype(np.float32)


@FactorRegistry.register("vmacd", aliases=["VMACD"])
class VMACDFactor(Factor):
    name = "vmacd"
    category = "sentiment"
    description = "成交量指数平滑异同移动平均线(柱状线)"
    detail = (
        "数据来源：OHLCV 日线行情(前复权)，字段 volume\n"
        "构造/计算方法：VDIFF - VDEA = (成交量12日EMA-26日EMA) - 差值9日EMA\n"
        "经济含义：成交量MACD柱状线，反映成交量短期趋势相对于长期趋势的偏离程度\n"
        "符号处理/解读：柱状线为正且扩大=放量加速；柱状线为负且缩小=缩量改善\n"
        "缺失处理：行情或成交量缺失返回空 Series\n"
        "使用场景/局限：与价格MACD结合使用可判断量价配合情况；EMA参数固定(12,26,9)"
    )
    inputs = {"close": ("ohlcv", "close", "qfq"), "volume": ("ohlcv", "volume", "qfq")}
    params = {}

    def evaluate(self, ctx):
        vema12 = rolling_ewm(ctx["volume"], ctx.group_labels, 12).values
        vema26 = rolling_ewm(ctx["volume"], ctx.group_labels, 26).values
        vdiff = vema12 - vema26
        vdea = rolling_ewm(vdiff, ctx.group_labels, 9).values
        return (vdiff - vdea).astype(np.float32)


__all__ = [
    "ARBRFactor",
    "ARFactor",
    "AverageTurnover20dFactor",
    "AverageTurnover60dFactor",
    "AverageTurnover120dFactor",
    "BRFactor",
    "MAWVADFactor",
    "TurnoverVolatilityFactor",
    "VDEAFactor",
    "VDIFFFactor",
    "VMACDFactor",
    "VRFactor",
    "WVADFactor",
]
