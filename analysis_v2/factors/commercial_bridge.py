"""
商业源因子桥接 — 将商业源的因子名称映射到现有因子系统

加载后，查询 "ATR14" 即得 talib ATR(14) 的结果
查询 "kurtosis20" 即得 gs_kurtosis 的 20日窗口结果
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _register_all():
    from ..indicators.talib_wrapper import _TALIB_AVAILABLE
    from .base import ExpressionFactor, FactorRegistry

    if _TALIB_AVAILABLE:
        _register_talib(FactorRegistry)

    _register_moving_avg_bridge(FactorRegistry, ExpressionFactor)
    _register_tech_bridge(FactorRegistry, ExpressionFactor)
    _register_stats_bridge(FactorRegistry, ExpressionFactor)
    _register_data_bridge(FactorRegistry, ExpressionFactor)


# ================================================================
# TA-Lib 新参数
# ================================================================
def _register_talib(FactorRegistry):
    from ..indicators import (
        talib_ATR,
        talib_CCI,
        talib_EMA,
        talib_LINEARREG_SLOPE,
        talib_MFI,
        talib_MOM,
        talib_ROC,
        talib_SMA,
        talib_STDDEV,
        talib_TRIX,
        talib_WILLR,
    )

    atr_detail = {
        "data_source": "talib AT RT",
        "formula": "max(max(high-low, abs(high-close.shift(1))), abs(low-close.shift(1))) 的 N 日简单移动平均",
        "economic_meaning": "衡量价格波动幅度，反映市场恐慌程度或波动率",
        "interpretation": "值越大表示波动越剧烈，通常在趋势行情中走高，在盘整中走低",
        "missing_handling": "talib 内部处理，窗口期数据不足时返回 NaN",
        "usage": "用于止损设置、波动率策略、趋势确认；不适合作为唯一决策依据",
    }
    for p in (6, 14):
        _r(
            FactorRegistry,
            f"ATR{p}",
            talib_ATR,
            inputs=["close", "high", "low"],
            params={"timeperiod": p},
            detail=atr_detail,
        )

    cci_detail = {
        "data_source": "talib CCI",
        "formula": "(Typical Price - SMA(Typical Price, N)) / (0.015 * Mean Deviation)，Typical Price = (high+low+close)/3",
        "economic_meaning": "衡量价格相对于其统计平均价的偏离程度，判断超买超卖",
        "interpretation": "+100 以上超买，-100 以下超卖；均值回归特性明显",
        "missing_handling": "talib 内部处理，数据不足时返回 NaN",
        "usage": "均值回归策略、短线超买超卖判断；配合趋势指标使用效果更佳",
    }
    for p in (5, 10, 15, 20, 88):
        _r(
            FactorRegistry,
            f"CCI{p}",
            talib_CCI,
            inputs=["close", "high", "low"],
            params={"timeperiod": p},
            detail=cci_detail,
        )

    roc_detail = {
        "data_source": "talib ROC",
        "formula": "(close - close.shift(N)) / close.shift(N) * 100",
        "economic_meaning": "衡量 N 日内价格变化率，反映价格动量",
        "interpretation": "正值表示上涨动量，负值表示下跌动量；绝对值越大动量越强",
        "missing_handling": "talib 内部处理，N 日内数据不足时返回 NaN",
        "usage": "动量策略、趋势强度判断；可作为入场信号辅助确认",
    }
    for p in (6, 12, 20, 60, 120):
        _r(
            FactorRegistry,
            f"ROC{p}",
            talib_ROC,
            inputs=["close"],
            params={"timeperiod": p},
            detail=roc_detail,
        )

    mom_detail = {
        "data_source": "talib MOM",
        "formula": "close - close.shift(N)",
        "economic_meaning": "衡量 N 日价格动量，反映价格变化的速度和幅度",
        "interpretation": "正值表示正向动量，负值表示负向动量",
        "missing_handling": "talib 内部处理，N 日内数据不足时返回 NaN",
        "usage": "动量交易策略；常与其他动量指标配合使用",
    }
    for p in (5, 10, 20, 60, 120):
        _r(
            FactorRegistry,
            f"MOM{p}",
            talib_MOM,
            inputs=["close"],
            params={"timeperiod": p},
            detail=mom_detail,
        )

    trix_detail = {
        "data_source": "talib TRIX",
        "formula": "三重指数平滑移动平均的变化率，即 EMA(EMA(EMA(close))) 的一阶差分",
        "economic_meaning": "趋势跟踪指标，过滤掉市场噪音，捕捉中长期趋势",
        "interpretation": "TRIX>0 且上升表示上升趋势，TRIX<0 且下降表示下降趋势；信号线交叉可作为交易信号",
        "missing_handling": "talib 内部处理，数据不足时返回 NaN",
        "usage": "趋势跟踪、长线策略；参数越大越平滑，信号滞后越严重",
    }
    for p in (5, 10, 15, 20):
        _r(
            FactorRegistry,
            f"TRIX{p}",
            talib_TRIX,
            inputs=["close"],
            params={"timeperiod": p},
            detail=trix_detail,
        )

    willr_detail = {
        "data_source": "talib WILLR",
        "formula": "(Highest High - Close) / (Highest High - Lowest Low) * -100",
        "economic_meaning": "威廉指标，衡量收盘价相对于最近 N 日高低区间的位置",
        "interpretation": "-0 到 -20 超买区，-80 到 -100 超卖区；均值回归特性",
        "missing_handling": "talib 内部处理，N 日内数据不足时返回 NaN",
        "usage": "短线超买超卖判断、均值回归策略；常配合趋势指标使用",
    }
    _r(
        FactorRegistry,
        "WILLR14",
        talib_WILLR,
        inputs=["close", "high", "low"],
        params={"timeperiod": 14},
        detail=willr_detail,
    )

    mfi_detail = {
        "data_source": "talib MFI",
        "formula": "100 - 100/(1 + 典型价增量之和/典型价减量之和)，典型价 = (high+low+close)/3 * volume",
        "economic_meaning": "资金流量指标，结合价格和成交量衡量资金流入流出",
        "interpretation": ">80 超买可能反转，<20 超卖可能反弹；与价格背离时信号更强",
        "missing_handling": "talib 内部处理，数据不足时返回 NaN",
        "usage": "短线交易、资金流向分析；volume 数据质量影响较大",
    }
    _r(
        FactorRegistry,
        "MFI14",
        talib_MFI,
        inputs=["close", "high", "low", "volume"],
        params={"timeperiod": 14},
        detail=mfi_detail,
    )

    ema_detail = {
        "data_source": "talib EMA",
        "formula": "EMA_t = alpha * close + (1-alpha) * EMA_{t-1}，alpha = 2/(N+1)",
        "economic_meaning": "指数移动平均，对近期数据赋予更大权重，更快反映价格变化",
        "interpretation": "价格上穿 EMA 做多，下穿 EMA 做空；多根 EMA 排列判断趋势",
        "missing_handling": "talib 内部处理，窗口期数据不足时返回 NaN",
        "usage": "趋势跟踪、均线交叉策略；参数越大越平滑，信号滞后越大",
    }
    for p in (5, 10, 12, 20, 26, 120):
        _r(
            FactorRegistry,
            f"EMA{p}",
            talib_EMA,
            inputs=["close"],
            params={"timeperiod": p},
            detail=ema_detail,
        )

    plrc_detail = {
        "data_source": "talib LINEARREG_SLOPE",
        "formula": "N 日线性回归线的斜率（最小二乘法）",
        "economic_meaning": "衡量价格变化的线性趋势强度和方向",
        "interpretation": "正值表示上升趋势，负值表示下降趋势；斜率大小表示趋势强度",
        "missing_handling": "talib 内部处理，N 日内数据不足时返回 NaN",
        "usage": "趋势强度分析、线性趋势策略；相比简单动量更稳定",
    }
    for p in (6, 12, 24):
        _r(
            FactorRegistry,
            f"PLRC{p}",
            talib_LINEARREG_SLOPE,
            inputs=["close"],
            params={"timeperiod": p},
            detail=plrc_detail,
        )

    mac_detail = {
        "data_source": "talib SMA",
        "formula": "N 日简单移动平均 close",
        "economic_meaning": "移动平均线，平滑价格噪音，反映市场平均成本",
        "interpretation": "价格在 MA 上方表示偏多，下方表示偏空；MA 角度表示趋势强度",
        "missing_handling": "talib 内部处理，N 日内数据不足时返回 NaN",
        "usage": "均线交叉策略、支撑阻力判断；参数选择需结合交易周期",
    }
    for p in (5, 10, 20, 60, 120):
        _r(
            FactorRegistry,
            f"MAC{p}",
            talib_SMA,
            inputs=["close"],
            params={"timeperiod": p},
            detail=mac_detail,
        )

    for p in (5, 10, 12, 20, 26, 120):
        _r(
            FactorRegistry,
            f"EMAC{p}",
            talib_EMA,
            inputs=["close"],
            params={"timeperiod": p},
            detail=ema_detail,
        )

    vstd_detail = {
        "data_source": "talib STDDEV",
        "formula": "volume 的 N 日滚动标准差",
        "economic_meaning": "衡量成交量波动程度，反映市场活跃度的变化",
        "interpretation": "VSTD 放大表示成交量波动加剧（可能预示趋势启动或反转），缩小表示市场观望",
        "missing_handling": "talib 内部处理，数据不足时返回 NaN",
        "usage": "趋势确认、波动率策略；通常与其他量价指标配合使用",
    }
    for p in (10, 20):
        _r(
            FactorRegistry,
            f"VSTD{p}",
            talib_STDDEV,
            inputs=["volume"],
            params={"timeperiod": p},
            detail=vstd_detail,
        )


def _r(FactorRegistry, name, func, inputs, params, detail=""):
    try:
        FactorRegistry.register(
            name,
            func,
            inputs=inputs,
            params=params,
            aliases=[name.lower()],
            description=f"Bridge: {name}",
            detail=detail,
        )
    except ValueError:
        pass


# ================================================================
# 均线类 (BIAS, DAVOL, VROC, VR etc.)
# ================================================================
def _register_moving_avg_bridge(FactorRegistry, ExpressionFactor):
    """均线偏离、成交量比等"""
    expressions = {
        "BIAS5": {
            "expr": "(close - ts_mean(close, 5)) / ts_mean(close, 5) * 100",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "BIAS = (close - MA(close, N)) / MA(close, N) * 100",
                "economic_meaning": "乖离率，衡量价格偏离均线的程度",
                "interpretation": "正乖离过大可能均值回归，负乖离过大可能反弹；需结合趋势判断",
                "missing_handling": "均线窗口数据不足时返回 NaN；使用 ts_mean 保证足够数据",
                "usage": "均值回归策略、短线超买超卖判断；不建议单独使用",
            },
        },
        "BIAS10": {
            "expr": "(close - ts_mean(close, 10)) / ts_mean(close, 10) * 100",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "BIAS = (close - MA(close, N)) / MA(close, N) * 100",
                "economic_meaning": "乖离率，衡量价格偏离均线的程度",
                "interpretation": "正乖离过大可能均值回归，负乖离过大可能反弹；需结合趋势判断",
                "missing_handling": "均线窗口数据不足时返回 NaN；使用 ts_mean 保证足够数据",
                "usage": "均值回归策略、短线超买超卖判断；不建议单独使用",
            },
        },
        "BIAS20": {
            "expr": "(close - ts_mean(close, 20)) / ts_mean(close, 20) * 100",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "BIAS = (close - MA(close, N)) / MA(close, N) * 100",
                "economic_meaning": "乖离率，衡量价格偏离均线的程度",
                "interpretation": "正乖离过大可能均值回归，负乖离过大可能反弹；需结合趋势判断",
                "missing_handling": "均线窗口数据不足时返回 NaN；使用 ts_mean 保证足够数据",
                "usage": "均值回归策略、短线超买超卖判断；不建议单独使用",
            },
        },
        "BIAS60": {
            "expr": "(close - ts_mean(close, 60)) / ts_mean(close, 60) * 100",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "BIAS = (close - MA(close, N)) / MA(close, N) * 100",
                "economic_meaning": "乖离率，衡量价格偏离均线的程度",
                "interpretation": "正乖离过大可能均值回归，负乖离过大可能反弹；需结合趋势判断",
                "missing_handling": "均线窗口数据不足时返回 NaN；使用 ts_mean 保证足够数据",
                "usage": "均值回归策略、短线超买超卖判断；不建议单独使用",
            },
        },
        "DAVOL5": {
            "expr": "volume / ts_mean(volume, 5) - 1",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算",
                "formula": "DAVOL = volume / MA(volume, N) - 1",
                "economic_meaning": "成交量偏离度，衡量当日成交量相对于均量的偏离",
                "interpretation": "正值表示放量，负值表示缩量；异常放大可能预示趋势启动",
                "missing_handling": "均线窗口数据不足时返回 NaN",
                "usage": "趋势确认、成交量异常检测；配合价格趋势使用效果更佳",
            },
        },
        "DAVOL10": {
            "expr": "volume / ts_mean(volume, 10) - 1",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算",
                "formula": "DAVOL = volume / MA(volume, N) - 1",
                "economic_meaning": "成交量偏离度，衡量当日成交量相对于均量的偏离",
                "interpretation": "正值表示放量，负值表示缩量；异常放大可能预示趋势启动",
                "missing_handling": "均线窗口数据不足时返回 NaN",
                "usage": "趋势确认、成交量异常检测；配合价格趋势使用效果更佳",
            },
        },
        "DAVOL20": {
            "expr": "volume / ts_mean(volume, 20) - 1",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算",
                "formula": "DAVOL = volume / MA(volume, N) - 1",
                "economic_meaning": "成交量偏离度，衡量当日成交量相对于均量的偏离",
                "interpretation": "正值表示放量，负值表示缩量；异常放大可能预示趋势启动",
                "missing_handling": "均线窗口数据不足时返回 NaN",
                "usage": "趋势确认、成交量异常检测；配合价格趋势使用效果更佳",
            },
        },
        "VEMA5": {
            "expr": "ts_mean(volume, 5)",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算",
                "formula": "VEMA = MA(volume, N)",
                "economic_meaning": "成交量简单移动平均，反映市场平均活跃度",
                "interpretation": "VEMA 上升表示市场活跃度提升，下降表示观望情绪加重",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "成交量平滑、趋势确认；与其他量价指标配合使用",
            },
        },
        "VEMA10": {
            "expr": "ts_mean(volume, 10)",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算",
                "formula": "VEMA = MA(volume, N)",
                "economic_meaning": "成交量简单移动平均，反映市场平均活跃度",
                "interpretation": "VEMA 上升表示市场活跃度提升，下降表示观望情绪加重",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "成交量平滑、趋势确认；与其他量价指标配合使用",
            },
        },
        "VEMA12": {
            "expr": "ts_mean(volume, 12)",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算",
                "formula": "VEMA = MA(volume, N)",
                "economic_meaning": "成交量简单移动平均，反映市场平均活跃度",
                "interpretation": "VEMA 上升表示市场活跃度提升，下降表示观望情绪加重",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "成交量平滑、趋势确认；与其他量价指标配合使用",
            },
        },
        "VEMA26": {
            "expr": "ts_mean(volume, 26)",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算",
                "formula": "VEMA = MA(volume, N)",
                "economic_meaning": "成交量简单移动平均，反映市场平均活跃度",
                "interpretation": "VEMA 上升表示市场活跃度提升，下降表示观望情绪加重",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "成交量平滑、趋势确认；与其他量价指标配合使用",
            },
        },
        "VDIFF": {
            "expr": "ts_mean(volume, 12) - ts_mean(volume, 26)",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算（类 MACD 量能指标）",
                "formula": "VDIFF = EMA(volume, 12) - EMA(volume, 26)",
                "economic_meaning": "量能差值，反映短期与中期市场活跃度差异",
                "interpretation": "VDIFF 上穿零轴表示短期活跃度超过中期，下穿表示相反",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "量能趋势分析、交叉信号；常与 VMACD 配合使用",
            },
        },
        "VDEA": {
            "expr": "ts_mean(ts_mean(volume, 12) - ts_mean(volume, 26), 9)",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算（类 MACD 信号线）",
                "formula": "VDEA = MA(VDIFF, 9)",
                "economic_meaning": "量能差值的移动平均，提供交易信号线",
                "interpretation": "VDIFF 上穿 VDEA 形成金叉，看多；下穿形成死叉，看空",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "量能交叉策略；需配合 VDIFF 和 VMACD 使用",
            },
        },
        "VMACD": {
            "expr": "(ts_mean(volume, 12) - ts_mean(volume, 26)) - ts_mean(ts_mean(volume, 12) - ts_mean(volume, 26), 9)",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算（类 MACD 柱状图）",
                "formula": "VMACD = VDIFF - VDEA",
                "economic_meaning": "量能 MACD，衡量短期与中期量能差的强度和方向",
                "interpretation": "正值表示多头量能占优，负值表示空头量能占优；绝对值越大趋势越强",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "量能趋势策略、趋势强度判断；柱状图收缩可能预示反转",
            },
        },
        "VOSC": {
            "expr": "(ts_mean(volume, 12) - ts_mean(volume, 26)) / ts_mean(volume, 26) * 100",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算",
                "formula": "VOSC = (短期量能均 - 长期量能均) / 长期量能均 * 100",
                "economic_meaning": "成交量振荡器，反映量能变化的百分比",
                "interpretation": "正值表示短期量能强于长期，负值相反；绝对值大小表示差异程度",
                "missing_handling": "窗口数据不足时返回 NaN；分母为零时返回 NaN",
                "usage": "量能相对强弱分析；可作为趋势确认的辅助指标",
            },
        },
        "VROC12": {
            "expr": "(volume - volume.shift(11)) / volume.shift(11) * 100",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算",
                "formula": "VROC = (volume - volume.shift(N)) / volume.shift(N) * 100",
                "economic_meaning": "成交量变化率，衡量成交量变化的动量",
                "interpretation": "正值表示成交量增加，负值表示成交量减少",
                "missing_handling": "N 日前数据不足时返回 NaN",
                "usage": "成交量动量分析；放量上涨/缩量下跌的确认信号",
            },
        },
        "SVMA": {
            "expr": "close / VWMA(close, volume, 5)",
            "detail": {
                "data_source": "行情数据 close/volume，通过表达式计算",
                "formula": "SVMA = close / WMA(close, volume, N)，以成交量为权重的收盘价均线",
                "economic_meaning": "量价加权移动平均的比值，反映价格与量价加权成本的关系",
                "interpretation": "SVMA>1 表示当前价高于量价成本，SVMA<1 表示当前价低于量价成本",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "量价策略、资金流向分析；可作为持仓成本参考",
            },
        },
        "single_day_VPT": {
            "expr": "(close - close.shift(1)) / close.shift(1) * volume",
            "detail": {
                "data_source": "行情数据 close/volume，通过表达式计算",
                "formula": "VPT = (close - close.shift(1)) / close.shift(1) * volume",
                "economic_meaning": "价量趋势指标，衡量当日价格变化带来的成交量累积",
                "interpretation": "VPT 上升表示资金流入，下降表示资金流出；可辅助判断趋势持续性",
                "missing_handling": "前一日数据不足时返回 NaN",
                "usage": "资金流向分析、趋势确认；需结合价格趋势解读",
            },
        },
        "single_day_VPT_6": {
            "expr": "(close - close.shift(6)) / close.shift(6) * volume",
            "detail": {
                "data_source": "行情数据 close/volume，通过表达式计算",
                "formula": "VPT_N = (close - close.shift(N)) / close.shift(N) * volume",
                "economic_meaning": "N 日价量趋势指标，衡量 N 日价格变化带来的成交量累积",
                "interpretation": "VPT 上升表示资金流入，下降表示资金流出；可辅助判断趋势持续性",
                "missing_handling": "N 日前数据不足时返回 NaN",
                "usage": "资金流向分析、趋势确认；需结合价格趋势解读",
            },
        },
        "single_day_VPT_12": {
            "expr": "(close - close.shift(12)) / close.shift(12) * volume",
            "detail": {
                "data_source": "行情数据 close/volume，通过表达式计算",
                "formula": "VPT_N = (close - close.shift(N)) / close.shift(N) * volume",
                "economic_meaning": "N 日价量趋势指标，衡量 N 日价格变化带来的成交量累积",
                "interpretation": "VPT 上升表示资金流入，下降表示资金流出；可辅助判断趋势持续性",
                "missing_handling": "N 日前数据不足时返回 NaN",
                "usage": "资金流向分析、趋势确认；需结合价格趋势解读",
            },
        },
        "WVAD": {
            "expr": "(close - open) / (high - low) * volume where high != low",
            "detail": {
                "data_source": "行情数据 close/open/high/low/volume，通过表达式计算",
                "formula": "WVAD = (close - open) / (high - low) * volume（high != low）",
                "economic_meaning": "威廉变异离散量，衡量日内价格变化与波幅的成交量加权",
                "interpretation": "WVAD 为正表示日内多方占优，为负表示空方占优；累积值可判断资金流向",
                "missing_handling": "high == low 时返回 NaN（无意义）；其他情况正常计算",
                "usage": "日内多空判断、资金流向分析；适合短线交易",
            },
        },
        "MAWVAD": {
            "expr": "ts_mean((close - open) / (high - low) * volume, 14) where high != low",
            "detail": {
                "data_source": "行情数据 close/open/high/low/volume，通过表达式计算",
                "formula": "MAWVAD = MA(WVAD, 14)",
                "economic_meaning": "WVAD 的移动平均，平滑后的多空力量对比",
                "interpretation": "MAWVAD 在零轴上方表示中长期多方占优，下方表示空方占优",
                "missing_handling": "high == low 时该日返回 NaN；窗口数据不足时返回 NaN",
                "usage": "多空趋势判断、资金流向分析；适合中短线结合使用",
            },
        },
        "MASS": {
            "expr": "ts_sum(ts_mean(high - low, 9) / ts_mean(ts_mean(high - low, 9), 9), 25)",
            "detail": {
                "data_source": "行情数据 high/low，通过表达式计算",
                "formula": "MASS = SUM(MA(H-L, 9) / MA(MA(H-L, 9), 9), 25)",
                "economic_meaning": "质量指标，衡量价格波幅的变化，用于识别趋势即将反转的时机",
                "interpretation": "MASS > 27 通常表示波幅扩大（趋势可能启动），MASS < 27 表示波幅收窄（可能盘整）",
                "missing_handling": "窗口数据不足时返回 NaN；内部除法使用平滑均值避免极端值",
                "usage": "趋势反转预警、波动率策略；需配合其他指标确认信号",
            },
        },
        "AR": {
            "expr": "(high - open) / (open - low) * 100",
            "detail": {
                "data_source": "行情数据 high/open/low，通过表达式计算",
                "formula": "AR = (high - open) / (open - low) * 100",
                "economic_meaning": "人气指标，衡量开盘后多方相对空方的强势程度",
                "interpretation": "AR > 100 表示开盘后多方占优，AR < 100 表示空方占优；极端值可能预示反转",
                "missing_handling": "open == low 时分母为零返回 NaN；实际市场极少出现",
                "usage": "开盘情绪分析、短线交易；常与 BR 配合使用（ARBR 指标）",
            },
        },
        "BR": {
            "expr": "(close - ts_min(close, 26)) / (ts_max(close, 26) - close) * 100",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "BR = (close - MIN(close, 26)) / (MAX(close, 26) - close) * 100",
                "economic_meaning": "意愿指标，衡量收盘价相对于26日高低区间的位置",
                "interpretation": "BR > 100 表示收盘价偏高，BR < 100 表示收盘价偏低；配合 AR 使用",
                "missing_handling": "ts_max == ts_min 时分母为零返回 NaN；实际市场极少出现",
                "usage": "多空意愿分析、情绪判断；常与 AR 配合使用（ARBR 指标）",
            },
        },
        "ARBR": {
            "expr": "(high - open) / (open - low) * 100 + (close - ts_min(close, 26)) / (ts_max(close, 26) - close) * 100",
            "detail": {
                "data_source": "行情数据 high/open/low/close，通过表达式计算",
                "formula": "ARBR = AR + BR",
                "economic_meaning": "人气意愿组合指标，综合衡量市场多空情绪",
                "interpretation": "ARBR > 200 表示市场过热（可能调整），ARBR < 50 可能表示超卖（可能反弹）",
                "missing_handling": "继承 AR 和 BR 的缺失处理逻辑",
                "usage": "综合多空分析、情绪顶底判断；需结合趋势使用",
            },
        },
        "TVMA6": {
            "expr": "close * volume * ts_mean(close, 6) / ts_mean(volume, 6)",
            "detail": {
                "data_source": "行情数据 close/volume，通过表达式计算",
                "formula": "TVMA = close * volume * MA(close, 6) / MA(volume, 6)",
                "economic_meaning": "能量指标，衡量价格、成交量与均线的综合关系",
                "interpretation": "TVMA 上升表示量价配合良好，下降可能表示动能减弱",
                "missing_handling": "窗口数据不足时返回 NaN；成交量为零时返回 NaN",
                "usage": "量价配合分析、趋势确认；适合短线交易",
            },
        },
        "TVMA20": {
            "expr": "close * volume * ts_mean(close, 20) / ts_mean(volume, 20)",
            "detail": {
                "data_source": "行情数据 close/volume，通过表达式计算",
                "formula": "TVMA = close * volume * MA(close, N) / MA(volume, N)",
                "economic_meaning": "能量指标，衡量价格、成交量与均线的综合关系",
                "interpretation": "TVMA 上升表示量价配合良好，下降可能表示动能减弱",
                "missing_handling": "窗口数据不足时返回 NaN；成交量为零时返回 NaN",
                "usage": "量价配合分析、趋势确认；适合中线交易",
            },
        },
    }

    for name, data in expressions.items():
        expr = data["expr"]
        detail = data["detail"]
        try:
            inst = ExpressionFactor(name=name, expression=expr, detail=detail)
            FactorRegistry.register(
                name,
                inst,
                aliases=[name.lower()],
                description=f"Bridge: {name} = {expr[:40]}...",
                detail=detail,
            )
        except ValueError:
            pass


# ================================================================
# 技术指标类 (CR, BBIC, Bollinger limits, PSY etc.)
# ================================================================
def _register_tech_bridge(FactorRegistry, ExpressionFactor):
    expressions = {
        "BBIC": {
            "expr": "(ts_mean(close, 3) + ts_mean(close, 6) + ts_mean(close, 12) + ts_mean(close, 24)) / 4 / close",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "BBIC = BBI / close，BBI = (MA3 + MA6 + MA12 + MA24) / 4",
                "economic_meaning": "BBI 多空指标与收盘价的比值，衡量价格在多空均线的相对位置",
                "interpretation": "BBIC > 1 表示偏多，BBIC < 1 表示偏空；偏离程度表示多空强度",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "多空趋势判断、趋势跟踪；适合中线操作",
            },
        },
        "CR20": {
            "expr": "(close - ts_mean(close, 20)) / ts_mean(close, 20) * 100",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "CR = (close - MA(close, 20)) / MA(close, 20) * 100",
                "economic_meaning": "价格相对于20日均线的偏离程度",
                "interpretation": "正值表示价格在均线上方，负值表示在均线下方；极端值可能均值回归",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "均线偏离分析、均值回归策略；配合趋势指标使用",
            },
        },
        "PSY": {
            "expr": "ts_mean(close > close.shift(1), 12) * 100",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "PSY = COUNT(close > close.shift(1), 12) / 12 * 100",
                "economic_meaning": "心理线指标，衡量近 N 日上涨家数的比例，反映市场情绪",
                "interpretation": "PSY > 75 表示市场过于乐观（可能调整），PSY < 25 表示过于悲观（可能反弹）",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "情绪分析、反转信号辅助；需结合其他指标使用",
            },
        },
        "Price1M": {
            "expr": "(close - close.shift(20)) / close.shift(20)",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "Price1M = (close - close.shift(20)) / close.shift(20)",
                "economic_meaning": "近1月价格收益率，衡量短期价格变化",
                "interpretation": "正值表示近1月上涨，负值表示近1月下跌",
                "missing_handling": "20交易日前数据不足时返回 NaN",
                "usage": "短期收益分析、动量策略；可作为入场辅助信号",
            },
        },
        "Price3M": {
            "expr": "(close - close.shift(60)) / close.shift(60)",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "Price3M = (close - close.shift(60)) / close.shift(60)",
                "economic_meaning": "近3月价格收益率，衡量中期价格变化",
                "interpretation": "正值表示近3月上涨，负值表示近3月下跌",
                "missing_handling": "60交易日前数据不足时返回 NaN",
                "usage": "中期收益分析、趋势策略；适合中线操作",
            },
        },
        "Price1Y": {
            "expr": "(close - close.shift(250)) / close.shift(250)",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "Price1Y = (close - close.shift(250)) / close.shift(250)",
                "economic_meaning": "近1年价格收益率，衡量长期价格变化",
                "interpretation": "正值表示近1年上涨，负值表示近1年下跌",
                "missing_handling": "250交易日前数据不足时返回 NaN",
                "usage": "长期收益分析、趋势策略；适合长线操作",
            },
        },
        "Rank1M": {
            "expr": "ts_mean(close > close.shift(1), 20)",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "Rank1M = MEAN(close > close.shift(1), 20)",
                "economic_meaning": "近20日上涨概率，衡量短期上涨家数占比",
                "interpretation": "值接近1表示持续上涨，接近0表示持续下跌，接近0.5表示震荡",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "趋势强度分析、动量确认；可辅助判断趋势持续性",
            },
        },
        "Volume1M": {
            "expr": "ts_mean(volume, 20)",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算",
                "formula": "Volume1M = MA(volume, 20)",
                "economic_meaning": "近20日平均成交量，反映市场平均活跃度",
                "interpretation": "Volume1M 上升表示市场活跃度提升，下降表示观望情绪加重",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "成交量分析、趋势确认；与其他量价指标配合使用",
            },
        },
        "money_flow_20": {
            "expr": "ts_mean((close - low) - (high - close) * volume, 20)",
            "detail": {
                "data_source": "行情数据 close/high/low/volume，通过表达式计算",
                "formula": "money_flow = (close - low) - (high - close) * volume 的 N 日均值",
                "economic_meaning": "资金流指标，衡量资金净流入的强度",
                "interpretation": "正值表示资金净流入，负值表示资金净流出；累积值可判断趋势",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "资金流向分析、短线交易；可配合价格趋势使用",
            },
        },
        "TVSTD6": {
            "expr": "ts_std(volume, 6)",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算",
                "formula": "TVSTD = STD(volume, N)",
                "economic_meaning": "成交量标准差，衡量成交量波动的剧烈程度",
                "interpretation": "TVSTD 放大表示成交量波动加剧（可能预示趋势启动），缩小表示市场观望",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "成交量波动分析、趋势确认；通常与其他量价指标配合使用",
            },
        },
        "TVSTD20": {
            "expr": "ts_std(volume, 20)",
            "detail": {
                "data_source": "行情数据 volume，通过表达式计算",
                "formula": "TVSTD = STD(volume, N)",
                "economic_meaning": "成交量标准差，衡量成交量波动的剧烈程度",
                "interpretation": "TVSTD 放大表示成交量波动加剧（可能预示趋势启动），缩小表示市场观望",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "成交量波动分析、趋势确认；通常与其他量价指标配合使用",
            },
        },
    }

    for name, data in expressions.items():
        expr = data["expr"]
        detail = data["detail"]
        try:
            inst = ExpressionFactor(name=name, expression=expr, detail=detail)
            FactorRegistry.register(
                name,
                inst,
                aliases=[name.lower()],
                description=f"Bridge: {name}",
                detail=detail,
            )
        except ValueError:
            pass


# ================================================================
# 统计量类 (kurtosis, skewness, variance, sharpe)
# ================================================================
def _register_stats_bridge(FactorRegistry, ExpressionFactor):
    """Kurtosis/Skewness/Variance/Sharpe 不同窗口

    NOTE: Skewness20/60/120, Kurtosis20/60/120, sharpe_ratio_20/60/120
    are correctly computed by batch computation in computer.py with proper
    window-size differentiation (rolling(window=w).skew() etc.).
    Do NOT register them as ExpressionFactor aliases that would collapse
    all windows to a single gs_* value.
    """
    expressions = {}

    variance_detail = {
        "data_source": "行情数据，通过表达式 volatility_N ** 2 计算",
        "formula": "VarianceN = volatility_N ** 2 = STD(close, N) ** 2",
        "economic_meaning": "收益率方差，衡量价格的波动幅度",
        "interpretation": "方差越大表示波动越剧烈；是风险衡量指标",
        "missing_handling": "窗口数据不足时返回 NaN",
        "usage": "波动率策略、风险管理；方差与波动率指标可互相验证",
    }
    for p in (20, 60, 120):
        expressions[f"Variance{p}"] = {
            "expr": f"volatility_{p} ** 2",
            "detail": variance_detail,
        }

    for name, data in expressions.items():
        expr = data["expr"]
        detail = data["detail"]
        try:
            inst = ExpressionFactor(name=name, expression=expr, detail=detail)
            FactorRegistry.register(
                name,
                inst,
                aliases=[name.lower()],
                description=f"Bridge: {name} ≈ {expr}",
                detail=detail,
            )
        except ValueError:
            pass


# ================================================================
# 行情/元数据/标记
# ================================================================
def _register_data_bridge(FactorRegistry, ExpressionFactor):
    """直接行情数据 / 标记因子"""
    raw = {
        "close": {
            "expr": "close",
            "detail": {
                "data_source": "行情数据 close（收盘价）",
                "formula": "直接取值",
                "economic_meaning": "代表当日收盘价格",
                "interpretation": "是技术分析最常用的价格数据",
                "missing_handling": "数据库缺失时返回 NaN",
                "usage": "几乎所有因子计算的基础；使用时需注意复权处理",
            },
        },
        "open": {
            "expr": "open",
            "detail": {
                "data_source": "行情数据 open（开盘价）",
                "formula": "直接取值",
                "economic_meaning": "代表当日开盘价格",
                "interpretation": "可用于计算跳空、开盘涨跌幅等",
                "missing_handling": "数据库缺失时返回 NaN",
                "usage": "开盘相关策略、跳空分析；需注意停牌股处理",
            },
        },
        "high": {
            "expr": "high",
            "detail": {
                "data_source": "行情数据 high（最高价）",
                "formula": "直接取值",
                "economic_meaning": "代表当日最高价格",
                "interpretation": "反映当日买盘最强时刻",
                "missing_handling": "数据库缺失时返回 NaN",
                "usage": "突破策略、支撑阻力计算；需注意是否为真实最高价",
            },
        },
        "low": {
            "expr": "low",
            "detail": {
                "data_source": "行情数据 low（最低价）",
                "formula": "直接取值",
                "economic_meaning": "代表当日最低价格",
                "interpretation": "反映当日卖盘最强时刻",
                "missing_handling": "数据库缺失时返回 NaN",
                "usage": "止损设置、支撑阻力计算；需注意是否为真实最低价",
            },
        },
        "volume": {
            "expr": "volume",
            "detail": {
                "data_source": "行情数据 volume（成交量）",
                "formula": "直接取值",
                "economic_meaning": "代表当日成交数量，反映市场活跃度",
                "interpretation": "放量通常伴随趋势启动，缩量表示观望",
                "missing_handling": "数据库缺失时返回 NaN；部分行情数据 volume 可能为零",
                "usage": "量价分析、趋势确认；需注意单位统一（股/手/额）",
            },
        },
        "amount": {
            "expr": "amount",
            "detail": {
                "data_source": "行情数据 amount（成交额）",
                "formula": "直接取值",
                "economic_meaning": "代表当日成交金额",
                "interpretation": "金额比数量更能反映真实资金流动",
                "missing_handling": "数据库缺失时返回 NaN",
                "usage": "资金流向分析、大盘指数计算；单位通常为元或万元",
            },
        },
    }
    derived = {
        "future_return_1d": {
            "expr": "close.shift(-1) / close - 1",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "future_return_1d = close_{t+1} / close_t - 1",
                "economic_meaning": "未来1日收益率，用于因子回测的标签生成",
                "interpretation": "正值表示上涨，负值表示下跌",
                "missing_handling": "最后一日或数据不足时返回 NaN（无法获取未来数据）",
                "usage": "因子回测标签、收益预测；使用时需注意未来函数偏差",
            },
        },
        "fifty_two_week_close_rank": {
            "expr": "(close - ts_min(close, 250)) / (ts_max(close, 250) - ts_min(close, 250))",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "rank = (close - MIN(close, 250)) / (MAX(close, 250) - MIN(close, 250))",
                "economic_meaning": "收盘价在52周高低区间的位置，衡量当前价格的相对高低",
                "interpretation": "接近1表示价格接近52周高点，接近0表示接近52周低点",
                "missing_handling": "250交易日前数据不足时返回 NaN；ts_max == ts_min 时返回 NaN",
                "usage": "趋势位置判断、均值回归辅助；适合中线操作",
            },
        },
        "daily_standard_deviation": {
            "expr": "STD(close, 20) / AVE(close, 20)",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "daily_standard_deviation = STD(close, 20) / MEAN(close, 20)",
                "economic_meaning": "日收益率标准差（年化），衡量价格波动风险",
                "interpretation": "波动率越高表示风险越大；可用于风险控制",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "波动率策略、风险管理；常与收益指标配合使用",
            },
        },
        "historical_sigma": {
            "expr": "STD(close, 20) / AVE(close, 20)",
            "detail": {
                "data_source": "行情数据 close，通过表达式计算",
                "formula": "historical_sigma = STD(close, 20) / MEAN(close, 20)",
                "economic_meaning": "历史波动率（年化），衡量价格波动风险",
                "interpretation": "波动率越高表示风险越大；可用于风险控制",
                "missing_handling": "窗口数据不足时返回 NaN",
                "usage": "波动率策略、风险管理；常与收益指标配合使用",
            },
        },
        "bear_power": {
            "expr": "(low - EMA(close, 13)) / close",
            "detail": {
                "data_source": "行情数据 close/low，通过表达式计算",
                "formula": "bear_power = (low - EMA(close, 13)) / close",
                "economic_meaning": "熊方力量指标，衡量最低价相对于EMA的偏离程度",
                "interpretation": "负值越大表示下探力量越强；接近零时可能企稳",
                "missing_handling": "EMA 窗口数据不足时返回 NaN",
                "usage": "短线交易、抄底策略；需配合其他指标使用",
            },
        },
        "bull_power": {
            "expr": "(high - EMA(close, 13)) / close",
            "detail": {
                "data_source": "行情数据 close/high，通过表达式计算",
                "formula": "bull_power = (high - EMA(close, 13)) / close",
                "economic_meaning": "牛方力量指标，衡量最高价相对于EMA的偏离程度",
                "interpretation": "正值越大表示上攻力量越强；接近零时可能回落",
                "missing_handling": "EMA 窗口数据不足时返回 NaN",
                "usage": "短线交易、逃顶策略；需配合其他指标使用",
            },
        },
    }

    for name, data in {**raw, **derived}.items():
        expr = data["expr"]
        detail = data["detail"]
        try:
            inst = ExpressionFactor(name=name, expression=expr, detail=detail)
            FactorRegistry.register(
                name,
                inst,
                aliases=[name.lower()],
                description=f"Bridge: {name} = {expr}",
                detail=detail,
            )
        except ValueError:
            pass


_register_all()
