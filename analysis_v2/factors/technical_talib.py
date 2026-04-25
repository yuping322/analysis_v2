"""
TA-Lib 因子注册

将 talib 常用指标注册为因子，一行一个，零手写类。

用法:
    from analysis_v2.factors import compute_factor

    # 直接使用
    rsi = compute_factor("talib_RSI_14", "000001.XSHE")
    macd_df = compute_factor("talib_MACD", "000001.XSHE")
"""

from ..indicators import (
    talib_RSI, talib_SMA, talib_EMA, talib_WMA, talib_DEMA, talib_TEMA,
    talib_TRIMA,
    talib_MACD, talib_MACDEXT, talib_MACDFIX,
    talib_BBANDS, talib_ATR, talib_NATR,
    talib_STOCH, talib_STOCHF, talib_STOCHRSI,
    talib_ADX, talib_ADXR, talib_DX,
    talib_PLUS_DI, talib_MINUS_DI,
    talib_PLUS_DM, talib_MINUS_DM,
    talib_WILLR, talib_CCI, talib_CMO,
    talib_ROC, talib_ROCP, talib_ROCR, talib_ROCR100,
    talib_MOM, talib_TRIX,
    talib_OBV, talib_AD, talib_ADOSC, talib_MFI,
    talib_AROON, talib_AROONOSC,
    talib_HT_DCPERIOD, talib_HT_DCPHASE,
    talib_HT_PHASOR, talib_HT_SINE, talib_HT_TRENDMODE,
    talib_AVGPRICE, talib_MEDPRICE, talib_TYPPRICE, talib_WCLPRICE,
    talib_MIDPOINT, talib_MIDPRICE,
    talib_LINEARREG, talib_LINEARREG_ANGLE,
    talib_LINEARREG_INTERCEPT, talib_LINEARREG_SLOPE,
    talib_TSF, talib_VAR, talib_STDDEV,
    talib_BETA, talib_CORREL,
    talib_KAMA, talib_MAMA, talib_T3,
    talib_PPO, talib_APO,
    talib_TRANGE, talib_IMI, talib_ACCBANDS,
)

from .base import FactorRegistry

# ── 移动平均 ────────────────────────────────────────────────────

FactorRegistry.register("talib_SMA_5", talib_SMA, inputs=["close"],
                params={"timeperiod": 5}, aliases=["SMA5"])

FactorRegistry.register("talib_SMA_10", talib_SMA, inputs=["close"],
                params={"timeperiod": 10}, aliases=["SMA10"])

FactorRegistry.register("talib_SMA_20", talib_SMA, inputs=["close"],
                params={"timeperiod": 20}, aliases=["SMA20"])

FactorRegistry.register("talib_SMA_60", talib_SMA, inputs=["close"],
                params={"timeperiod": 60}, aliases=["SMA60"])

FactorRegistry.register("talib_EMA_12", talib_EMA, inputs=["close"],
                params={"timeperiod": 12}, aliases=["EMA12"])

FactorRegistry.register("talib_EMA_26", talib_EMA, inputs=["close"],
                params={"timeperiod": 26}, aliases=["EMA26"])

# ── MACD ────────────────────────────────────────────────────────

FactorRegistry.register("talib_MACD", talib_MACD, inputs=["close"],
                params={"fastperiod": 12, "slowperiod": 26, "signalperiod": 9},
                output_names=["dif", "dea", "hist"], aliases=["MACD_TALIB"])

# ── RSI ─────────────────────────────────────────────────────────

FactorRegistry.register("talib_RSI_6", talib_RSI, inputs=["close"],
                params={"timeperiod": 6}, aliases=["RSI6_TALIB"])

FactorRegistry.register("talib_RSI_14", talib_RSI, inputs=["close"],
                params={"timeperiod": 14}, aliases=["RSI14_TALIB", "RSI_TALIB"])

FactorRegistry.register("talib_RSI_21", talib_RSI, inputs=["close"],
                params={"timeperiod": 21}, aliases=["RSI21_TALIB"])

# ── 布林带 ──────────────────────────────────────────────────────

FactorRegistry.register("talib_BBANDS_20", talib_BBANDS, inputs=["close"],
                params={"timeperiod": 20, "nbdevup": 2.0, "nbdevdn": 2.0},
                output_names=["upper", "mid", "lower"], aliases=["BBANDS_TALIB"])

# ── ATR ─────────────────────────────────────────────────────────

FactorRegistry.register("talib_ATR_14", talib_ATR, inputs=["high", "low", "close"],
                params={"timeperiod": 14}, aliases=["ATR14_TALIB"])

FactorRegistry.register("talib_ATR_21", talib_ATR, inputs=["high", "low", "close"],
                params={"timeperiod": 21}, aliases=["ATR21_TALIB"])

# ── 随机指标 ────────────────────────────────────────────────────

FactorRegistry.register("talib_STOCH", talib_STOCH, inputs=["high", "low", "close"],
                params={"fastk_period": 14, "slowk_period": 3, "slowd_period": 3},
                output_names=["k", "d"], aliases=["STOCH_TALIB"])

FactorRegistry.register("talib_STOCHF", talib_STOCHF, inputs=["high", "low", "close"],
                params={"fastk_period": 14, "fastd_period": 3},
                output_names=["k", "d"], aliases=["STOCHF_TALIB"])

# ── 趋向指标 ────────────────────────────────────────────────────

FactorRegistry.register("talib_ADX_14", talib_ADX, inputs=["high", "low", "close"],
                params={"timeperiod": 14}, aliases=["ADX14_TALIB"])

FactorRegistry.register("talib_PLUS_DI_14", talib_PLUS_DI, inputs=["high", "low", "close"],
                params={"timeperiod": 14})

FactorRegistry.register("talib_MINUS_DI_14", talib_MINUS_DI, inputs=["high", "low", "close"],
                params={"timeperiod": 14})

# ── 动量 ────────────────────────────────────────────────────────

FactorRegistry.register("talib_MOM_10", talib_MOM, inputs=["close"],
                params={"timeperiod": 10}, aliases=["MOM10_TALIB"])

FactorRegistry.register("talib_ROC_12", talib_ROC, inputs=["close"],
                params={"timeperiod": 12}, aliases=["ROC12_TALIB"])

FactorRegistry.register("talib_CCI_20", talib_CCI, inputs=["high", "low", "close"],
                params={"timeperiod": 20}, aliases=["CCI20_TALIB"])

FactorRegistry.register("talib_WILLR_14", talib_WILLR, inputs=["high", "low", "close"],
                params={"timeperiod": 14}, aliases=["WILLR14_TALIB"])

# ── 成交量 ──────────────────────────────────────────────────────

FactorRegistry.register("talib_OBV", talib_OBV, inputs=["close", "volume"],
                aliases=["OBV_TALIB"])

FactorRegistry.register("talib_MFI_14", talib_MFI, inputs=["high", "low", "close", "volume"],
                params={"timeperiod": 14}, aliases=["MFI14_TALIB"])

FactorRegistry.register("talib_AD", talib_AD, inputs=["high", "low", "close", "volume"],
                aliases=["AD_TALIB"])

# ── 阿隆 ────────────────────────────────────────────────────────

FactorRegistry.register("talib_AROON_14", talib_AROON, inputs=["high", "low"],
                params={"timeperiod": 14},
                output_names=["down", "up"], aliases=["AROON_TALIB"])

FactorRegistry.register("talib_AROONOSC_14", talib_AROONOSC, inputs=["high", "low"],
                params={"timeperiod": 14})

# ── 统计 ────────────────────────────────────────────────────────

FactorRegistry.register("talib_STDDEV_20", talib_STDDEV, inputs=["close"],
                params={"timeperiod": 20, "nbdev": 1.0},
                aliases=["STDDEV_TALIB"])

FactorRegistry.register("talib_VAR_20", talib_VAR, inputs=["close"],
                params={"timeperiod": 20, "nbdev": 1.0})

FactorRegistry.register("talib_LINEARREG_14", talib_LINEARREG, inputs=["close"],
                params={"timeperiod": 14})

FactorRegistry.register("talib_LINEARREG_SLOPE_14", talib_LINEARREG_SLOPE, inputs=["close"],
                params={"timeperiod": 14})

FactorRegistry.register("talib_TSF_14", talib_TSF, inputs=["close"],
                params={"timeperiod": 14}, aliases=["TSF_TALIB"])

# ── 价格变换 ────────────────────────────────────────────────────

FactorRegistry.register("talib_MEDPRICE", talib_MEDPRICE, inputs=["high", "low"])
FactorRegistry.register("talib_TYPPRICE", talib_TYPPRICE, inputs=["high", "low", "close"])
FactorRegistry.register("talib_WCLPRICE", talib_WCLPRICE, inputs=["high", "low", "close"])
FactorRegistry.register("talib_AVGPRICE", talib_AVGPRICE, inputs=["open", "high", "low", "close"])

# ── 扩展移动平均 ────────────────────────────────────────────────

for _p in [5, 10, 14, 20, 21, 26, 30, 50, 60]:
    FactorRegistry.register(f"talib_DEMA_{_p}", talib_DEMA, inputs=["close"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_TEMA_{_p}", talib_TEMA, inputs=["close"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_TRIMA_{_p}", talib_TRIMA, inputs=["close"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_KAMA_{_p}", talib_KAMA, inputs=["close"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_T3_{_p}", talib_T3, inputs=["close"],
                    params={"timeperiod": _p, "vfactor": 0.7}, category="talib")

FactorRegistry.register("talib_MAMA", talib_MAMA, inputs=["close"],
                params={"fastlimit": 0.5, "slowlimit": 0.05}, category="talib")

# ── 扩展动量 ────────────────────────────────────────────────────

for _p in [5, 10, 14, 20, 21, 26, 30, 50, 60]:
    FactorRegistry.register(f"talib_CMO_{_p}", talib_CMO, inputs=["close"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_ROCP_{_p}", talib_ROCP, inputs=["close"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_ROCR_{_p}", talib_ROCR, inputs=["close"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_ROCR100_{_p}", talib_ROCR100, inputs=["close"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_TRIX_{_p}", talib_TRIX, inputs=["close"],
                    params={"timeperiod": _p}, category="talib")

# ── MACD 变体 ──────────────────────────────────────────────────

FactorRegistry.register("talib_MACDEXT", talib_MACDEXT, inputs=["close"],
                params={"fastperiod": 12, "slowperiod": 26, "signalperiod": 9,
                        "fastmatype": 0, "slowmatype": 0, "signalmatype": 0},
                output_names=["macd", "signal", "hist"], category="talib")

FactorRegistry.register("talib_MACDFIX", talib_MACDFIX, inputs=["close"],
                params={"signalperiod": 9},
                output_names=["macd", "signal", "hist"], category="talib")

# ── 随机指标扩展 ────────────────────────────────────────────────

FactorRegistry.register("talib_STOCHRSI", talib_STOCHRSI, inputs=["close"],
                params={"timeperiod": 14, "fastk_period": 14, "fastd_period": 3, "fastd_matype": 0},
                output_names=["k", "d"], category="talib")

# ── 波动率扩展 ──────────────────────────────────────────────────

FactorRegistry.register("talib_NATR_14", talib_NATR, inputs=["high", "low", "close"],
                params={"timeperiod": 14}, category="talib")
FactorRegistry.register("talib_NATR_21", talib_NATR, inputs=["high", "low", "close"],
                params={"timeperiod": 21}, category="talib")

FactorRegistry.register("talib_TRANGE", talib_TRANGE, inputs=["high", "low", "close"],
                category="talib")

# ── 趋向指标扩展 ────────────────────────────────────────────────

for _p in [14, 21]:
    FactorRegistry.register(f"talib_ADXR_{_p}", talib_ADXR, inputs=["high", "low", "close"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_DX_{_p}", talib_DX, inputs=["high", "low", "close"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_PLUS_DM_{_p}", talib_PLUS_DM, inputs=["high", "low"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_MINUS_DM_{_p}", talib_MINUS_DM, inputs=["high", "low"],
                    params={"timeperiod": _p}, category="talib")

# ── MACD 衍生 ──────────────────────────────────────────────────

FactorRegistry.register("talib_PPO", talib_PPO, inputs=["close"],
                params={"fastperiod": 12, "slowperiod": 26, "matype": 0},
                category="talib")

FactorRegistry.register("talib_APO", talib_APO, inputs=["close"],
                params={"fastperiod": 12, "slowperiod": 26, "matype": 0},
                category="talib")

# ── Hilbert 变换 ────────────────────────────────────────────────

FactorRegistry.register("talib_HT_DCPERIOD", talib_HT_DCPERIOD, inputs=["close"],
                category="talib")

FactorRegistry.register("talib_HT_DCPHASE", talib_HT_DCPHASE, inputs=["close"],
                category="talib")

FactorRegistry.register("talib_HT_PHASOR", talib_HT_PHASOR, inputs=["close"],
                output_names=["inphase", "quadrature"], category="talib")

FactorRegistry.register("talib_HT_SINE", talib_HT_SINE, inputs=["close"],
                output_names=["sine", "leadsine"], category="talib")

FactorRegistry.register("talib_HT_TRENDMODE", talib_HT_TRENDMODE, inputs=["close"],
                category="talib")

# ── 线性回归扩展 ────────────────────────────────────────────────

FactorRegistry.register("talib_LINEARREG_ANGLE_14", talib_LINEARREG_ANGLE, inputs=["close"],
                params={"timeperiod": 14}, category="talib")

FactorRegistry.register("talib_LINEARREG_INTERCEPT_14", talib_LINEARREG_INTERCEPT, inputs=["close"],
                params={"timeperiod": 14}, category="talib")

# ── 统计扩展 ────────────────────────────────────────────────────

for _p in [5, 10, 20]:
    FactorRegistry.register(f"talib_BETA_{_p}", talib_BETA, inputs=["close"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_CORREL_{_p}", talib_CORREL, inputs=["close"],
                    params={"timeperiod": _p}, category="talib")

# ── 价格变换扩展 ────────────────────────────────────────────────

for _p in [14, 20, 30]:
    FactorRegistry.register(f"talib_MIDPOINT_{_p}", talib_MIDPOINT, inputs=["close"],
                    params={"timeperiod": _p}, category="talib")
    FactorRegistry.register(f"talib_MIDPRICE_{_p}", talib_MIDPRICE, inputs=["high", "low"],
                    params={"timeperiod": _p}, category="talib")

# ── 成交量扩展 ──────────────────────────────────────────────────

FactorRegistry.register("talib_ADOSC", talib_ADOSC, inputs=["high", "low", "close", "volume"],
                params={"fastperiod": 3, "slowperiod": 10}, category="talib")

# ── 其他 ────────────────────────────────────────────────────────

FactorRegistry.register("talib_IMI_14", talib_IMI, inputs=["open", "close"],
                params={"timeperiod": 14}, category="talib")

FactorRegistry.register("talib_ACCBANDS_20", talib_ACCBANDS, inputs=["high", "low", "close"],
                params={"timeperiod": 20},
                output_names=["upper", "mid", "lower"], category="talib")
