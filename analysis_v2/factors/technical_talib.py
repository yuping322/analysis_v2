"""
TA-Lib 因子注册（零手写类）

将 talib 常用指标通过 FactorRegistry.register() 注册为 IndicatorFactor 实例。

已注册因子分类：
    - 移动平均：SMA_5/10/20/60, EMA_12/26, T3_*, MAMA, KAMA, DEMA, TEMA, TRIMA, WMA
    - MACD系列：MACD, MACDEXT, MACDFIX
    - 动量：RSI_6/14/21, MOM_10, ROC_12, ROCP_*, ROCR_*, ROCR100_*, TRIX_*, CMO_*
    - 摆动：STOCH, STOCHF, STOCHRSI, WILLR_14, CCI_20
    - 趋向：ADX_14/21, ADXR_14/21, DX_14/21, PLUS_DI_14, MINUS_DI_14, PLUS_DM_*, MINUS_DM_*, AROON_14
    - 成交量：OBV, AD, ADOSC, MFI_14
    - 波动率：ATR_14/21, NATR_14/21, TRANGE
    - 布林带：BBANDS_20
    - 统计：STDDEV_20, VAR_20, BETA_*, CORREL_*
    - 价格变换：AVGPRICE, MEDPRICE, TYPPRICE, WCLPRICE, MIDPOINT_*, MIDPRICE_*
    - 线性回归：LINEARREG_14, LINEARREG_ANGLE_14, LINEARREG_INTERCEPT_14, LINEARREG_SLOPE_14, TSF_14
    - Hilbert变换：HT_DCPERIOD, HT_DCPHASE, HT_PHASOR, HT_SINE, HT_TRENDMODE
    - 其他：PPO, APO

注意事项：
    - TA-Lib 为可选依赖，不可用时跳过注册，不影响其他因子
    - 均通过 IndicatorFactor 包装，共享 compute 逻辑
    - 部分因子(T3, TRIX)需更长的 warmup 期以保证有效值

用法:
    from analysis_v2.factors import compute_factor

    # 直接使用
    rsi = compute_factor("talib_RSI_14", "000001.XSHE")
    macd_df = compute_factor("talib_MACD", "000001.XSHE")
"""
from __future__ import annotations


from ..indicators.talib_wrapper import _TALIB_AVAILABLE

if not _TALIB_AVAILABLE:
    import logging
    logging.getLogger(__name__).info(
        "TA-Lib not available, skipping talib factor registration"
    )
else:
    try:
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
            talib_TRANGE,
        )
    except ImportError:
        import logging
        logging.getLogger(__name__).info(
            "TA-Lib functions not exported, skipping talib factor registration"
        )
        talib_RSI = None

    if talib_RSI is not None:

        from .base import FactorRegistry

        # ── 移动平均 ────────────────────────────────────────────────────

        FactorRegistry.register("talib_SMA_5", talib_SMA, inputs=["close"],
                        params={"timeperiod": 5}, aliases=["SMA5"], description="TA-Lib SMA 简单移动平均线")

        FactorRegistry.register("talib_SMA_10", talib_SMA, inputs=["close"],
                        params={"timeperiod": 10}, aliases=["SMA10"], description="TA-Lib SMA 简单移动平均线")

        FactorRegistry.register("talib_SMA_20", talib_SMA, inputs=["close"],
                        params={"timeperiod": 20}, aliases=["SMA20"], description="TA-Lib SMA 简单移动平均线")

        FactorRegistry.register("talib_SMA_60", talib_SMA, inputs=["close"],
                        params={"timeperiod": 60}, aliases=["SMA60"], description="TA-Lib SMA 简单移动平均线")

        FactorRegistry.register("talib_EMA_12", talib_EMA, inputs=["close"],
                        params={"timeperiod": 12}, description="TA-Lib EMA 指数移动平均线")

        FactorRegistry.register("talib_EMA_26", talib_EMA, inputs=["close"],
                        params={"timeperiod": 26}, description="TA-Lib EMA 指数移动平均线")

        # ── MACD ────────────────────────────────────────────────────────

        FactorRegistry.register("talib_MACD", talib_MACD, inputs=["close"],
                        params={"fastperiod": 12, "slowperiod": 26, "signalperiod": 9},
                        output_names=["dif", "dea", "hist"], aliases=["MACD_TALIB"], description="TA-Lib MACD 指数平滑异同移动平均线")

        # ── RSI ─────────────────────────────────────────────────────────

        FactorRegistry.register("talib_RSI_6", talib_RSI, inputs=["close"],
                        params={"timeperiod": 6}, aliases=["RSI6_TALIB"], description="TA-Lib RSI 相对强弱指标")

        FactorRegistry.register("talib_RSI_14", talib_RSI, inputs=["close"],
                        params={"timeperiod": 14}, aliases=["RSI14_TALIB", "RSI_TALIB"], description="TA-Lib RSI 相对强弱指标")

        FactorRegistry.register("talib_RSI_21", talib_RSI, inputs=["close"],
                        params={"timeperiod": 21}, aliases=["RSI21_TALIB"], description="TA-Lib RSI 相对强弱指标")

        # ── 布林带 ──────────────────────────────────────────────────────

        FactorRegistry.register("talib_BBANDS_20", talib_BBANDS, inputs=["close"],
                        params={"timeperiod": 20, "nbdevup": 2.0, "nbdevdn": 2.0},
                        output_names=["upper", "mid", "lower"], aliases=["BBANDS_TALIB"], description="TA-Lib BOLL 布林带")

        # ── ATR ─────────────────────────────────────────────────────────

        FactorRegistry.register("talib_ATR_14", talib_ATR, inputs=["high", "low", "close"],
                        params={"timeperiod": 14}, aliases=["ATR14_TALIB"], description="TA-Lib ATR 平均真实波幅")

        FactorRegistry.register("talib_ATR_21", talib_ATR, inputs=["high", "low", "close"],
                        params={"timeperiod": 21}, aliases=["ATR21_TALIB"], description="TA-Lib ATR 平均真实波幅")

        # ── 随机指标 ────────────────────────────────────────────────────

        FactorRegistry.register("talib_STOCH", talib_STOCH, inputs=["high", "low", "close"],
                        params={"fastk_period": 14, "slowk_period": 3, "slowd_period": 3},
                        output_names=["k", "d"], aliases=["STOCH_TALIB"], description="TA-Lib Stochastic 慢速随机指标KDJ")

        FactorRegistry.register("talib_STOCHF", talib_STOCHF, inputs=["high", "low", "close"],
                        params={"fastk_period": 14, "fastd_period": 3},
                        output_names=["k", "d"], aliases=["STOCHF_TALIB"], description="TA-Lib Stochastic Fast 快速随机指标")

        # ── 趋向指标 ────────────────────────────────────────────────────

        FactorRegistry.register("talib_ADX_14", talib_ADX, inputs=["high", "low", "close"],
                        params={"timeperiod": 14}, aliases=["ADX14_TALIB"], description="TA-Lib ADX 趋向平均值")

        FactorRegistry.register("talib_PLUS_DI_14", talib_PLUS_DI, inputs=["high", "low", "close"],
                        params={"timeperiod": 14}, description="TA-Lib +DI 正趋向指标")

        FactorRegistry.register("talib_MINUS_DI_14", talib_MINUS_DI, inputs=["high", "low", "close"],
                        params={"timeperiod": 14}, description="TA-Lib -DI 负趋向指标")

        # ── 动量 ────────────────────────────────────────────────────────

        FactorRegistry.register("talib_MOM_10", talib_MOM, inputs=["close"],
                        params={"timeperiod": 10}, aliases=["MOM10_TALIB"], description="TA-Lib MOM 动量线")

        FactorRegistry.register("talib_ROC_12", talib_ROC, inputs=["close"],
                        params={"timeperiod": 12}, aliases=["ROC12_TALIB"], description="TA-Lib ROC 变动率")

        FactorRegistry.register("talib_CCI_20", talib_CCI, inputs=["high", "low", "close"],
                        params={"timeperiod": 20}, aliases=["CCI20_TALIB"], description="TA-Lib CCI 商品通道指数")

        FactorRegistry.register("talib_WILLR_14", talib_WILLR, inputs=["high", "low", "close"],
                        params={"timeperiod": 14}, aliases=["WILLR14_TALIB"], description="TA-Lib Williams %R 威廉指标")

        # ── 成交量 ──────────────────────────────────────────────────────

        FactorRegistry.register("talib_OBV", talib_OBV, inputs=["close", "volume"],
                        aliases=["OBV_TALIB"], description="TA-Lib OBV 能量潮")

        FactorRegistry.register("talib_MFI_14", talib_MFI, inputs=["high", "low", "close", "volume"],
                        params={"timeperiod": 14}, aliases=["MFI14_TALIB"], description="TA-Lib MFI 资金流量指标")

        FactorRegistry.register("talib_AD", talib_AD, inputs=["high", "low", "close", "volume"],
                        aliases=["AD_TALIB"], description="TA-Lib A/D 累积派发线")

        # ── 阿隆 ────────────────────────────────────────────────────────

        FactorRegistry.register("talib_AROON_14", talib_AROON, inputs=["high", "low"],
                        params={"timeperiod": 14},
                        output_names=["down", "up"], aliases=["AROON_TALIB"], description="TA-Lib Aroon 阿隆指标")

        FactorRegistry.register("talib_AROONOSC_14", talib_AROONOSC, inputs=["high", "low"],
                        params={"timeperiod": 14}, description="TA-Lib Aroon Oscillator 阿隆振荡器")

        # ── 统计 ────────────────────────────────────────────────────────

        FactorRegistry.register("talib_STDDEV_20", talib_STDDEV, inputs=["close"],
                        params={"timeperiod": 20, "nbdev": 1.0},
                        aliases=["STDDEV_TALIB"], description="TA-Lib Standard Deviation 标准差")

        FactorRegistry.register("talib_VAR_20", talib_VAR, inputs=["close"],
                        params={"timeperiod": 20, "nbdev": 1.0}, description="TA-Lib Variance 方差")

        FactorRegistry.register("talib_LINEARREG_14", talib_LINEARREG, inputs=["close"],
                        params={"timeperiod": 14}, description="TA-Lib Linear Regression 线性回归")

        FactorRegistry.register("talib_LINEARREG_SLOPE_14", talib_LINEARREG_SLOPE, inputs=["close"],
                        params={"timeperiod": 14}, description="TA-Lib Linear Regression Slope 线性回归斜率")

        FactorRegistry.register("talib_TSF_14", talib_TSF, inputs=["close"],
                        params={"timeperiod": 14}, aliases=["TSF_TALIB"], description="TA-Lib Time Series Forecast 时间序列预测")

        # ── 价格变换 ────────────────────────────────────────────────────

        FactorRegistry.register("talib_MEDPRICE", talib_MEDPRICE, inputs=["high", "low"], description="TA-Lib Median Price 中位数价格")
        FactorRegistry.register("talib_TYPPRICE", talib_TYPPRICE, inputs=["high", "low", "close"], description="TA-Lib Typical Price 典型价格")
        FactorRegistry.register("talib_WCLPRICE", talib_WCLPRICE, inputs=["high", "low", "close"], description="TA-Lib Weighted Close Price 加权收盘价")
        FactorRegistry.register("talib_AVGPRICE", talib_AVGPRICE, inputs=["open", "high", "low", "close"], description="TA-Lib Average Price 平均价格")

        # ── 扩展移动平均 ────────────────────────────────────────────────

        for _p in [5, 10, 14, 20, 21, 26, 30, 50, 60]:
            # T3需要更多历史数据，warmup期约为timeperiod的6倍
            # 为了返回250个有效值，需要额外获取warmup数据
            t3_warmup = _p * 6  # T3的warmup期
            t3_default_count = 250 + t3_warmup if _p >= 50 else None
            FactorRegistry.register(f"talib_T3_{_p}", talib_T3, inputs=["close"],
                            params={"timeperiod": _p, "vfactor": 0.7}, category="talib",
                            description=f"TA-Lib T3 三重指数平滑 ({_p})",
                            default_count=t3_default_count)

        FactorRegistry.register("talib_MAMA", talib_MAMA, inputs=["close"],
                        params={"fastlimit": 0.5, "slowlimit": 0.05}, category="talib", description="TA-Lib MAMA MESA自适应移动平均")

        # ── 扩展动量 ────────────────────────────────────────────────────

        for _p in [5, 10, 14, 20, 21, 26, 30, 50, 60]:
            FactorRegistry.register(f"talib_CMO_{_p}", talib_CMO, inputs=["close"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib CMO 钱德动量振荡器 ({_p})")
            FactorRegistry.register(f"talib_ROCP_{_p}", talib_ROCP, inputs=["close"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib ROCP 变动率百分比 ({_p})")
            FactorRegistry.register(f"talib_ROCR_{_p}", talib_ROCR, inputs=["close"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib ROCR 变动率比值 ({_p})")
            FactorRegistry.register(f"talib_ROCR100_{_p}", talib_ROCR100, inputs=["close"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib ROCR100 变动率比值百分比 ({_p})")
            FactorRegistry.register(f"talib_TRIX_{_p}", talib_TRIX, inputs=["close"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib TRIX 三重指数平滑 ({_p})",
                            default_count=250 + _p * 3 if _p >= 50 else None)

        # ── MACD 变体 ──────────────────────────────────────────────────

        FactorRegistry.register("talib_MACDEXT", talib_MACDEXT, inputs=["close"],
                        params={"fastperiod": 12, "slowperiod": 26, "signalperiod": 9,
                                "fastmatype": 0, "slowmatype": 0, "signalmatype": 0},
                        output_names=["macd", "signal", "hist"], category="talib", description="TA-Lib MACDEXT 扩展MACD")

        FactorRegistry.register("talib_MACDFIX", talib_MACDFIX, inputs=["close"],
                        params={"signalperiod": 9},
                        output_names=["macd", "signal", "hist"], category="talib", description="TA-Lib MACDFIX 固定参数MACD")

        # ── 随机指标扩展 ────────────────────────────────────────────────

        FactorRegistry.register("talib_STOCHRSI", talib_STOCHRSI, inputs=["close"],
                        params={"timeperiod": 14, "fastk_period": 14, "fastd_period": 3, "fastd_matype": 0},
                        output_names=["k", "d"], category="talib", description="TA-Lib Stochastic RSI 随机相对强弱指标")

        # ── 波动率扩展 ──────────────────────────────────────────────────

        FactorRegistry.register("talib_NATR_14", talib_NATR, inputs=["high", "low", "close"],
                        params={"timeperiod": 14}, category="talib", description="TA-Lib NATR 归一化波动率")
        FactorRegistry.register("talib_NATR_21", talib_NATR, inputs=["high", "low", "close"],
                        params={"timeperiod": 21}, category="talib", description="TA-Lib NATR 归一化波动率")

        FactorRegistry.register("talib_TRANGE", talib_TRANGE, inputs=["high", "low", "close"],
                        category="talib", description="TA-Lib True Range 真实波幅")

        # ── 趋向指标扩展 ────────────────────────────────────────────────

        for _p in [14, 21]:
            FactorRegistry.register(f"talib_ADXR_{_p}", talib_ADXR, inputs=["high", "low", "close"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib ADXR 趋向平均值评级 ({_p})")
            FactorRegistry.register(f"talib_DX_{_p}", talib_DX, inputs=["high", "low", "close"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib DX 趋向变动值 ({_p})")
            FactorRegistry.register(f"talib_PLUS_DM_{_p}", talib_PLUS_DM, inputs=["high", "low"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib +DM 正向趋向变动 ({_p})")
            FactorRegistry.register(f"talib_MINUS_DM_{_p}", talib_MINUS_DM, inputs=["high", "low"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib -DM 负向趋向变动 ({_p})")

        # ── MACD 衍生 ──────────────────────────────────────────────────

        FactorRegistry.register("talib_PPO", talib_PPO, inputs=["close"],
                        params={"fastperiod": 12, "slowperiod": 26, "matype": 0},
                        category="talib", description="TA-Lib PPO 价格振动率")

        FactorRegistry.register("talib_APO", talib_APO, inputs=["close"],
                        params={"fastperiod": 12, "slowperiod": 26, "matype": 0},
                        category="talib", description="TA-Lib APO 绝对价格振动率")

        # ── Hilbert 变换 ────────────────────────────────────────────────

        FactorRegistry.register("talib_HT_DCPERIOD", talib_HT_DCPERIOD, inputs=["close"],
                        category="talib", description="TA-Lib Hilbert Transform Dominant Cycle Period")

        FactorRegistry.register("talib_HT_DCPHASE", talib_HT_DCPHASE, inputs=["close"],
                        category="talib", description="TA-Lib Hilbert Transform Dominant Cycle Phase")

        FactorRegistry.register("talib_HT_PHASOR", talib_HT_PHASOR, inputs=["close"],
                        output_names=["inphase", "quadrature"], category="talib", description="TA-Lib Hilbert Transform Phasor")

        FactorRegistry.register("talib_HT_SINE", talib_HT_SINE, inputs=["close"],
                        output_names=["sine", "leadsine"], category="talib", description="TA-Lib Hilbert Transform Sine Wave")

        FactorRegistry.register("talib_HT_TRENDMODE", talib_HT_TRENDMODE, inputs=["close"],
                        category="talib", description="TA-Lib Hilbert Transform Trend Mode")

        # ── 线性回归扩展 ────────────────────────────────────────────────

        FactorRegistry.register("talib_LINEARREG_ANGLE_14", talib_LINEARREG_ANGLE, inputs=["close"],
                        params={"timeperiod": 14}, category="talib", description="TA-Lib Linear Regression Angle 线性回归角度")

        FactorRegistry.register("talib_LINEARREG_INTERCEPT_14", talib_LINEARREG_INTERCEPT, inputs=["close"],
                        params={"timeperiod": 14}, category="talib", description="TA-Lib Linear Regression Intercept 线性回归截距")

        # ── 统计扩展 ────────────────────────────────────────────────────

        for _p in [5, 10, 20]:
            FactorRegistry.register(f"talib_BETA_{_p}", talib_BETA, inputs=["close"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib Beta 贝塔系数 ({_p})")
            FactorRegistry.register(f"talib_CORREL_{_p}", talib_CORREL, inputs=["close"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib Correlation 皮尔逊相关系数 ({_p})")

        # ── 价格变换扩展 ────────────────────────────────────────────────

        for _p in [14, 20, 30]:
            FactorRegistry.register(f"talib_MIDPOINT_{_p}", talib_MIDPOINT, inputs=["close"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib Midpoint 中值 ({_p})")
            FactorRegistry.register(f"talib_MIDPRICE_{_p}", talib_MIDPRICE, inputs=["high", "low"],
                            params={"timeperiod": _p}, category="talib",
                            description=f"TA-Lib Midprice 中位价格 ({_p})")

        # ── 成交量扩展 ──────────────────────────────────────────────────

        FactorRegistry.register("talib_ADOSC", talib_ADOSC, inputs=["high", "low", "close", "volume"],
                        params={"fastperiod": 3, "slowperiod": 10}, category="talib", description="TA-Lib ADOSC 振荡器")
