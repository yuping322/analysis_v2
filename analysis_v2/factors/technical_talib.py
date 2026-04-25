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
)

from .factory import register_factor

# ── 移动平均 ────────────────────────────────────────────────────

register_factor("talib_SMA_5", talib_SMA, inputs=["close"],
                params={"timeperiod": 5}, aliases=["SMA5"])

register_factor("talib_SMA_10", talib_SMA, inputs=["close"],
                params={"timeperiod": 10}, aliases=["SMA10"])

register_factor("talib_SMA_20", talib_SMA, inputs=["close"],
                params={"timeperiod": 20}, aliases=["SMA20"])

register_factor("talib_SMA_60", talib_SMA, inputs=["close"],
                params={"timeperiod": 60}, aliases=["SMA60"])

register_factor("talib_EMA_12", talib_EMA, inputs=["close"],
                params={"timeperiod": 12}, aliases=["EMA12"])

register_factor("talib_EMA_26", talib_EMA, inputs=["close"],
                params={"timeperiod": 26}, aliases=["EMA26"])

# ── MACD ────────────────────────────────────────────────────────

register_factor("talib_MACD", talib_MACD, inputs=["close"],
                params={"fastperiod": 12, "slowperiod": 26, "signalperiod": 9},
                output_names=["dif", "dea", "hist"], aliases=["MACD_TALIB"])

# ── RSI ─────────────────────────────────────────────────────────

register_factor("talib_RSI_6", talib_RSI, inputs=["close"],
                params={"timeperiod": 6}, aliases=["RSI6_TALIB"])

register_factor("talib_RSI_14", talib_RSI, inputs=["close"],
                params={"timeperiod": 14}, aliases=["RSI14_TALIB", "RSI_TALIB"])

register_factor("talib_RSI_21", talib_RSI, inputs=["close"],
                params={"timeperiod": 21}, aliases=["RSI21_TALIB"])

# ── 布林带 ──────────────────────────────────────────────────────

register_factor("talib_BBANDS_20", talib_BBANDS, inputs=["close"],
                params={"timeperiod": 20, "nbdevup": 2, "nbdevdn": 2},
                output_names=["upper", "mid", "lower"], aliases=["BBANDS_TALIB"])

# ── ATR ─────────────────────────────────────────────────────────

register_factor("talib_ATR_14", talib_ATR, inputs=["high", "low", "close"],
                params={"timeperiod": 14}, aliases=["ATR14_TALIB"])

register_factor("talib_ATR_21", talib_ATR, inputs=["high", "low", "close"],
                params={"timeperiod": 21}, aliases=["ATR21_TALIB"])

# ── 随机指标 ────────────────────────────────────────────────────

register_factor("talib_STOCH", talib_STOCH, inputs=["high", "low", "close"],
                params={"fastk_period": 14, "slowk_period": 3, "slowd_period": 3},
                output_names=["k", "d"], aliases=["STOCH_TALIB"])

register_factor("talib_STOCHF", talib_STOCHF, inputs=["high", "low", "close"],
                params={"fastk_period": 14, "fastd_period": 3},
                output_names=["k", "d"], aliases=["STOCHF_TALIB"])

# ── 趋向指标 ────────────────────────────────────────────────────

register_factor("talib_ADX_14", talib_ADX, inputs=["high", "low", "close"],
                params={"timeperiod": 14}, aliases=["ADX14_TALIB"])

register_factor("talib_PLUS_DI_14", talib_PLUS_DI, inputs=["high", "low", "close"],
                params={"timeperiod": 14})

register_factor("talib_MINUS_DI_14", talib_MINUS_DI, inputs=["high", "low", "close"],
                params={"timeperiod": 14})

# ── 动量 ────────────────────────────────────────────────────────

register_factor("talib_MOM_10", talib_MOM, inputs=["close"],
                params={"timeperiod": 10}, aliases=["MOM10_TALIB"])

register_factor("talib_ROC_12", talib_ROC, inputs=["close"],
                params={"timeperiod": 12}, aliases=["ROC12_TALIB"])

register_factor("talib_CCI_20", talib_CCI, inputs=["high", "low", "close"],
                params={"timeperiod": 20}, aliases=["CCI20_TALIB"])

register_factor("talib_WILLR_14", talib_WILLR, inputs=["high", "low", "close"],
                params={"timeperiod": 14}, aliases=["WILLR14_TALIB"])

# ── 成交量 ──────────────────────────────────────────────────────

register_factor("talib_OBV", talib_OBV, inputs=["close", "volume"],
                aliases=["OBV_TALIB"])

register_factor("talib_MFI_14", talib_MFI, inputs=["high", "low", "close", "volume"],
                params={"timeperiod": 14}, aliases=["MFI14_TALIB"])

register_factor("talib_AD", talib_AD, inputs=["high", "low", "close", "volume"],
                aliases=["AD_TALIB"])

# ── 阿隆 ────────────────────────────────────────────────────────

register_factor("talib_AROON_14", talib_AROON, inputs=["high", "low"],
                params={"timeperiod": 14},
                output_names=["down", "up"], aliases=["AROON_TALIB"])

register_factor("talib_AROONOSC_14", talib_AROONOSC, inputs=["high", "low"],
                params={"timeperiod": 14})

# ── 统计 ────────────────────────────────────────────────────────

register_factor("talib_STDDEV_20", talib_STDDEV, inputs=["close"],
                params={"timeperiod": 20, "nbdev": 1},
                aliases=["STDDEV_TALIB"])

register_factor("talib_VAR_20", talib_VAR, inputs=["close"],
                params={"timeperiod": 20, "nbdev": 1})

register_factor("talib_LINEARREG_14", talib_LINEARREG, inputs=["close"],
                params={"timeperiod": 14})

register_factor("talib_LINEARREG_SLOPE_14", talib_LINEARREG_SLOPE, inputs=["close"],
                params={"timeperiod": 14})

register_factor("talib_TSF_14", talib_TSF, inputs=["close"],
                params={"timeperiod": 14}, aliases=["TSF_TALIB"])

# ── 价格变换 ────────────────────────────────────────────────────

register_factor("talib_MEDPRICE", talib_MEDPRICE, inputs=["high", "low"])
register_factor("talib_TYPPRICE", talib_TYPPRICE, inputs=["high", "low", "close"])
register_factor("talib_WCLPRICE", talib_WCLPRICE, inputs=["high", "low", "close"])
register_factor("talib_AVGPRICE", talib_AVGPRICE, inputs=["open", "high", "low", "close"])
