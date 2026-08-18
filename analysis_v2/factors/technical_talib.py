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
        from ..indicators import (  # type: ignore[attr-defined]  # talib_* 由 talib_wrapper 在运行时 globals() 注入（名字来自 TA-Lib 的函数表），静态不可见
            talib_AD,
            talib_ADOSC,
            talib_ADX,
            talib_ADXR,
            talib_APO,
            talib_AROON,
            talib_AROONOSC,
            talib_ATR,
            talib_AVGPRICE,
            talib_BBANDS,
            talib_BETA,
            talib_CCI,
            talib_CMO,
            talib_CORREL,
            talib_DEMA,
            talib_DX,
            talib_EMA,
            talib_HT_DCPERIOD,
            talib_HT_DCPHASE,
            talib_HT_PHASOR,
            talib_HT_SINE,
            talib_HT_TRENDMODE,
            talib_KAMA,
            talib_LINEARREG,
            talib_LINEARREG_ANGLE,
            talib_LINEARREG_INTERCEPT,
            talib_LINEARREG_SLOPE,
            talib_MACD,
            talib_MACDEXT,
            talib_MACDFIX,
            talib_MAMA,
            talib_MEDPRICE,
            talib_MFI,
            talib_MIDPOINT,
            talib_MIDPRICE,
            talib_MINUS_DI,
            talib_MINUS_DM,
            talib_MOM,
            talib_NATR,
            talib_OBV,
            talib_PLUS_DI,
            talib_PLUS_DM,
            talib_PPO,
            talib_ROC,
            talib_ROCP,
            talib_ROCR,
            talib_ROCR100,
            talib_RSI,
            talib_SMA,
            talib_STDDEV,
            talib_STOCH,
            talib_STOCHF,
            talib_STOCHRSI,
            talib_T3,
            talib_TEMA,
            talib_TRANGE,
            talib_TRIMA,
            talib_TRIX,
            talib_TSF,
            talib_TYPPRICE,
            talib_VAR,
            talib_WCLPRICE,
            talib_WILLR,
            talib_WMA,
        )
    except ImportError:
        import logging

        logging.getLogger(__name__).info(
            "TA-Lib functions not exported, skipping talib factor registration"
        )
        talib_RSI = None

    if talib_RSI is not None:
        from .base import FactorRegistry

        _SMA_DETAIL = (
            "数据来源：TA-Lib SMA 函数\n"
            "构造/计算方法：SMA = Σ(Closeᵢ) / n (n=timeperiod)，对指定周期内收盘价求简单算术平均\n"
            "经济含义：衡量股票价格的平均成本/趋势方向。SMA将每日的收盘价等权重处理，适合捕捉中长期趋势\n"
            "符号处理/解读：数值跟随价格波动金叉/死叉提供交易信号；向上交叉买入，向下交叉卖出\n"
            "缺失处理：前timeperiod-1个数据点返回NaN，需要足够的历史数据 warmup\n"
            "使用场景/局限：滞后性强，不适合短期交易；参数越大滞后越明显；适合趋势确认而非预测"
        )

        _EMA_DETAIL = (
            "数据来源：TA-Lib EMA 函数\n"
            "构造/计算方法：EMAₜ = α × Closeₜ + (1-α) × EMAₜ₋₁，其中α = 2/(timeperiod+1)\n"
            "经济含义：指数加权移动平均，近期数据权重更大，比SMA更快反映价格变化\n"
            "符号处理/解读：EMA线向上穿过价格或短期EMA上穿长期EMA为买入信号；反向为卖出信号\n"
            "缺失处理：需要至少timeperiod个历史数据点；前timeperiod个值逐步形成\n"
            "使用场景/局限：适合短期和中期趋势捕捉；参数过小则噪声敏感；参数过大则滞后增加"
        )

        _MACD_DETAIL = (
            "数据来源：TA-Lib MACD 函数\n"
            "构造/计算方法：DIF = EMA(close, 12) - EMA(close, 26)；DEA = EMA(DIF, 9)；HIST = 2×(DIF-DEA)\n"
            "经济含义：MACD通过快速与慢速均线的差值捕捉价格动量变化，是趋势追踪与动量指标的综合体\n"
            "符号处理/解读：DIF>0多头排列；DIF<0空头排列；DIF上穿DEA金叉买入，下穿死叉卖出；HIST柱状图反映动能强度\n"
            "缺失处理：需要约26+9个数据点预热；前26+9个数据点内HIST可能不稳定\n"
            "使用场景/局限：适合趋势行情，在震荡市中容易产生假信号；应结合其他指标使用"
        )

        _RSI_DETAIL = (
            "数据来源：TA-Lib RSI 函数\n"
            "构造/计算方法：RSI = 100 - 100/(1+RS)，其中RS = avg(涨幅)/avg(跌幅)，timeperiod默认为14\n"
            "经济含义：衡量价格涨跌的相对强度，取值0-100。RSI>70超买，RSI<30超卖\n"
            "符号处理/解读：70以上可能反转下跌，30以下可能反弹上涨；50为多空平衡点\n"
            "缺失处理：需要timeperiod+1个数据点才能计算；前timeperiod个数据返回NaN\n"
            "使用场景/局限：适合震荡市的区间交易；趋势行情中可能长期处于超买/超卖区域而失效"
        )

        _BBANDS_DETAIL = (
            "数据来源：TA-Lib BBANDS 函数\n"
            "构造/计算方法：中轨=SMA(close, timeperiod)；上轨=中轨+nbdevup×STDDEV；下轨=中轨-nbdevdn×STDDEV\n"
            "经济含义：布林带通过统计学的标准差衡量价格波动区间，正常情况下价格应在带内波动\n"
            "符号处理/解读：价格触及上轨可能回调，触及下轨可能反弹；带宽反映波动率，宽度收缩后可能放大\n"
            "缺失处理：需要timeperiod个周期预热；前timeperiod-1个点返回NaN\n"
            "使用场景/局限：适合均值回归策略；不适合趋势明确时；应结合趋势指标使用"
        )

        _ATR_DETAIL = (
            "数据来源：TA-Lib ATR 函数\n"
            "构造/计算方法：ATR = SMA(TR, timeperiod)，其中TR = max(H-L, |H-PC|, |L-PC|)，PC为前收盘\n"
            "经济含义：衡量价格波动幅度的大小，排除跳空影响。是波动率的经典度量\n"
            "符号处理/解读：ATR数值越大表示波动越剧烈；可用于止损设置和仓位管理\n"
            "缺失处理：第一个bar的TR=H-L；需要timeperiod个周期形成有效均值\n"
            "使用场景/局限：适合波动率交易和风险控制；不直接提供方向信号；常与其他指标组合使用"
        )

        _STOCH_DETAIL = (
            "数据来源：TA-Lib STOCH 函数\n"
            "构造/计算方法：%K = 100×(C-L14)/(H14-L14)；%D = SMA(%K, slowd_period)，快慢速平滑\n"
            "经济含义：随机指标通过比较收盘价与一定周期内价格区间的关系判断当前价格的位置\n"
            "符号处理/解读：%K>%D且两者在20以下金叉买入；%K<%D且在80以上死叉卖出\n"
            "缺失处理：需要至少14个周期预热；前14个数据点可能不稳定\n"
            "使用场景/局限：适合震荡市；趋势行情中容易失效；应配合趋势指标使用"
        )

        _STOCHF_DETAIL = (
            "数据来源：TA-Lib STOCHF 函数（快速随机指标）\n"
            "构造/计算方法：%K = 100×(C-L14)/(H14-L14)；%D = SMA(%K, fastd_period)，无额外平滑\n"
            "经济含义：快速版本的随机指标，比慢速版本对价格变化更敏感\n"
            "符号处理/解读：%K>%D金叉买入，%K<%D死叉卖出；80以上超买，20以下超卖\n"
            "缺失处理：需要14个周期预热；信号比STOCH更频繁\n"
            "使用场景/局限：适合短期交易；噪声较大；建议配合其他指标过滤假信号"
        )

        _ADX_DETAIL = (
            "数据来源：TA-Lib ADX 函数\n"
            "构造/计算方法：先计算+DI、-DI和DX（趋向指数），DX = 100×|+DI--DI|/（+DI+-DI），ADX为DX的平滑均值\n"
            "经济含义：衡量趋势强度的指标，ADX越高表示趋势越强（不区分方向）\n"
            "符号处理/解读：ADX>25表示存在趋势；ADX<20表示趋势不明显（震荡）；+DI上穿-DI可能多头\n"
            "缺失处理：需要约timeperiod×2个数据点预热以形成有效均值\n"
            "使用场景/局限：只衡量趋势强度，不判断方向；适合趋势跟踪策略；不适合震荡市"
        )

        _PLUS_DI_DETAIL = (
            "数据来源：TA-Lib PLUS_DI 函数\n"
            "构造/计算方法：+DI = 100×DM+/TR，其中DM+在价格上涨时计算（取+DM和-DM的较大值）\n"
            "经济含义：正向趋向指标，衡量价格向上的变动强度\n"
            "符号处理/解读：+DI上升表示多头力量增强；常与-DI配合使用判断方向\n"
            "缺失处理：需要timeperiod个周期预热\n"
            "使用场景/局限：不单独使用，需结合-DI、ADX综合判断"
        )

        _MINUS_DI_DETAIL = (
            "数据来源：TA-Lib MINUS_DI 函数\n"
            "构造/计算方法：-DI = 100×DM-/TR，其中DM-在价格下跌时计算\n"
            "经济含义：负向趋向指标，衡量价格向下的变动强度\n"
            "符号处理/解读：-DI上升表示空头力量增强；与+DI结合判断多空方向\n"
            "缺失处理：需要timeperiod个周期预热\n"
            "使用场景/局限：不单独使用，需结合+DI、ADX综合判断"
        )

        _MOM_DETAIL = (
            "数据来源：TA-Lib MOM 函数\n"
            "构造/计算方法：MOM = Closeₜ - Closeₜ₋timeperiod，即当前价格与n日前价格的差值\n"
            "经济含义：动量指标，衡量价格在一定期间内的变化速度。正值表示价格上涨动量\n"
            "符号处理/解读：MOM>0且上升表示上涨动量增强；MOM<0且下降表示下跌动量增强\n"
            "缺失处理：前timeperiod个数据点返回NaN\n"
            "使用场景/局限：适合短期动量策略；对参数选择敏感；可能出现钝化现象"
        )

        _ROC_DETAIL = (
            "数据来源：TA-Lib ROC 函数\n"
            "构造/计算方法：ROC = (Closeₜ - Closeₜ₋timeperiod) / Closeₜ₋timeperiod × 100\n"
            "经济含义：变动率指标，衡量价格在一定期间内变化的百分比，更易于跨品种比较\n"
            "符号处理/解读：ROC>0表示正收益；ROC<0表示负收益；ROC由负转正可能买入\n"
            "缺失处理：前timeperiod个数据点返回NaN\n"
            "使用场景/局限：适合跨品种比较；参数越大趋势越平滑；对突变不敏感"
        )

        _CCI_DETAIL = (
            "数据来源：TA-Lib CCI 函数\n"
            "构造/计算方法：CCI = (TP - SMA(TP)) / (0.015 × MeanDeviation)，TP=(H+L+C)/3\n"
            "经济含义：商品通道指数，衡量价格相对于其统计均值的偏离程度\n"
            "符号处理/解读：CCI>100可能超买有回调风险；CCI<-100可能超卖有反弹机会\n"
            "缺失处理：需要timeperiod个周期形成有效SMA和MeanDeviation\n"
            "使用场景/局限：适合均值回归策略；在趋势行情中可能持续超买/超卖"
        )

        _WILLR_DETAIL = (
            "数据来源：TA-Lib WILLR 函数\n"
            "构造/计算方法：%R = (Hₙ-Cₜ)/(Hₙ-Lₙ) × -100，n=timeperiod\n"
            "经济含义：威廉指标，衡量收盘价在周期内最高价与最低价区间的位置\n"
            "符号处理/解读：%R在-20以上超买可能反转；%R在-80以下超卖可能反弹\n"
            "缺失处理：需要timeperiod个周期预热\n"
            "使用场景/局限：适合震荡市区间交易；与CCI类似但计算方式不同"
        )

        _OBV_DETAIL = (
            "数据来源：TA-Lib OBV 函数\n"
            "构造/计算方法：OBV = Σ(Volₜ × sign(Closeₜ-Closeₜ₋₁))，当日上涨加成交量，下跌减成交量\n"
            "经济含义：能量潮，量价配合的理论是成交量的变化先于价格变化\n"
            "符号处理/解读：OBV上升表示资金流入（量增价涨或缩量调整）；OBV下降表示资金流出\n"
            "缺失处理：无历史依赖，第一个bar即有值；通常需要一定周期观察趋势\n"
            "使用场景/局限：适合量价配合分析；对成交量数据质量敏感；不提供具体买卖点"
        )

        _MFI_DETAIL = (
            "数据来源：TA-Lib MFI 函数\n"
            "构造/计算方法：MFI = 100 - 100/(1+MFRatio)，MFRatio = Σ(正MF)/Σ(负MF)，MF=TP×Vol\n"
            "经济含义：资金流量指标，衡量资金流入流出的强度，是RSI的成交量版本\n"
            "符号处理/解读：MFI>80可能超买；MFI<20可能超卖；MFI与价格背离提供反转信号\n"
            "缺失处理：需要timeperiod个周期预热；价格未变化时MF=0\n"
            "使用场景/局限：适合成交量配合分析；与RSI类似但加入了成交量权重"
        )

        _AD_DETAIL = (
            "数据来源：TA-Lib AD 函数\n"
            "构造/计算方法：AD = AD₋₁ + (C-L)/(H-L)×Vol，反映累计资金流动方向\n"
            "经济含义：累积派发线，衡量资金在价格区间的累积流入流出情况\n"
            "符号处理/解读：AD上升表示资金流入（收盘价偏高价为主）；AD下降表示资金流出\n"
            "缺失处理：第一个bar从0开始累积；无预热期但需一定周期形成趋势\n"
            "使用场景/局限：适合机构资金流向分析；不提供买卖点信号；需配合其他指标"
        )

        _AROON_DETAIL = (
            "数据来源：TA-Lib AROON 函数\n"
            "构造/计算方法：AroonUp = (timeperiod-回溯天数)/timeperiod×100；AroonDown计算方式相同\n"
            "经济含义：阿隆指标，衡量上一个周期内最高价/最低价距今天数，揭示趋势起点\n"
            "符号处理/解读：AroonUp>50且上升表示上升趋势形成；AroonDown>50表示下降趋势\n"
            "缺失处理：需要timeperiod个周期才能完整计算\n"
            "使用场景/局限：适合趋势确认和转换识别；参数越大趋势越平滑"
        )

        _AROONOSC_DETAIL = (
            "数据来源：TA-Lib AROONOSC 函数\n"
            "构造/计算方法：AroonOsc = AroonUp - AroonDown，取值范围-100到100\n"
            "经济含义：阿隆振荡器，零轴以上表示多头趋势，以下表示空头趋势\n"
            "符号处理/解读：上穿零轴买入；下穿零轴卖出；数值越大趋势越强\n"
            "缺失处理：需要timeperiod个周期预热\n"
            "使用场景/局限：与AROON配合使用效果更好；参数敏感度与AROON相同"
        )

        _STDDEV_DETAIL = (
            "数据来源：TA-Lib STDDEV 函数\n"
            "构造/计算方法：STDDEV = √(Σ(Closeᵢ-Mean)²/(timeperiod))，标准差的统计定义\n"
            "经济含义：衡量价格波动的离散程度，是波动率的直接度量\n"
            "符号处理/解读：STDDEV上升表示波动加剧；下降表示波动收窄；可辅助布林带使用\n"
            "缺失处理：需要timeperiod个周期计算均值和偏差\n"
            "使用场景/局限：常作为其他指标的输入；适合波动率交易策略"
        )

        _VAR_DETAIL = (
            "数据来源：TA-Lib VAR 函数\n"
            "构造/计算方法：VAR = Σ(Closeᵢ-Mean)²/(timeperiod)，方差（标准差的平方）\n"
            "经济含义：衡量价格收益率的方差，是波动率的另一种度量\n"
            "符号处理/解读：数值越高表示波动越剧烈；方差本身不反映方向\n"
            "缺失处理：需要timeperiod个周期计算\n"
            "使用场景/局限：与STDDEV同源但量纲不同；常用于统计检验和风险模型"
        )

        _LINEARREG_DETAIL = (
            "数据来源：TA-Lib LINEARREG 函数\n"
            "构造/计算方法：通过最小二乘法拟合直线：y = a×x + b，返回截距a\n"
            "经济含义：线性回归拟合价格序列，捕捉线性趋势成分\n"
            "符号处理/解读：正值表示上升趋势；负值表示下降趋势；数值大小表示趋势强度\n"
            "缺失处理：前timeperiod-1个点可能无法充分拟合\n"
            "使用场景/局限：适合线性趋势明显的品种；对异常值敏感；参数越大趋势越平滑"
        )

        _LINEARREG_SLOPE_DETAIL = (
            "数据来源：TA-Lib LINEARREG_SLOPE 函数\n"
            "构造/计算方法：通过最小二乘法拟合直线，返回斜率b（每日变化量）\n"
            "经济含义：捕捉价格的线性趋势斜率，表示每日平均涨跌幅度\n"
            "符号处理/解读：正值表示上涨趋势；负值表示下跌趋势；斜率越大趋势越陡\n"
            "缺失处理：需要timeperiod个周期数据拟合\n"
            "使用场景/局限：与LINEARREG配合使用；参数越大对短期波动越不敏感"
        )

        _TSF_DETAIL = (
            "数据来源：TA-Lib TSF 函数\n"
            "构造/计算方法：基于timeperiod期线性回归的未来1期预测值\n"
            "经济含义：时间序列预测，使用历史线性趋势预测下一期价格\n"
            "符号处理/解读：预测值作为交易参考；高于当前价可能上涨，低于可能下跌\n"
            "缺失处理：需要timeperiod个周期拟合后才能预测\n"
            "使用场景/局限：假设趋势延续，适合趋势明确的品种；趋势反转时失效"
        )

        _MEDPRICE_DETAIL = (
            "数据来源：TA-Lib MEDPRICE 函数\n"
            "构造/计算方法：Median Price = (High + Low) / 2，即最高价与最低价的均值\n"
            "经济含义：中位数价格，排除极端值影响的价格中心估计\n"
            "符号处理/解读：用于计算其他指标的输入；本身不直接提供交易信号\n"
            "缺失处理：无预热期，直接计算\n"
            "使用场景/局限：适合价格过滤；常作为STOCH等指标的中间变量"
        )

        _TYPPRICE_DETAIL = (
            "数据来源：TA-Lib TYPPRICE 函数\n"
            "构造/计算方法：Typical Price = (High + Low + Close) / 3，即典型价格\n"
            "经济含义：综合考虑高低价和收盘的价格度量，比单纯收盘价更全面\n"
            "符号处理/解读：用于计算其他指标的输入；本身不直接提供交易信号\n"
            "缺失处理：无预热期，第一个bar即可计算\n"
            "使用场景/局限：常用于MFI等指标的计算基础；适合构建价格过滤器"
        )

        _WCLPRICE_DETAIL = (
            "数据来源：TA-Lib WCLPRICE 函数\n"
            "构造/计算方法：Weighted Close = (High + Low + 2×Close) / 4，收盘价权重更大\n"
            "经济含义：加权收盘价，更强调收盘价的价格中心估计\n"
            "符号处理/解读：用于计算其他指标的输入；收盘价权重为2倍\n"
            "缺失处理：无预热期，第一个bar即可计算\n"
            "使用场景/局限：适合短期分析；收盘价权重更高对短线更敏感"
        )

        _AVGPRICE_DETAIL = (
            "数据来源：TA-Lib AVGPRICE 函数\n"
            "构造/计算方法：Average Price = (Open + High + Low + Close) / 4，开盘价也纳入计算\n"
            "经济含义：平均价格，纳入开盘价的信息，比典型价格更完整\n"
            "符号处理/解读：用于计算其他指标的输入；包含开盘价信息\n"
            "缺失处理：无预热期，第一个bar即可计算\n"
            "使用场景/局限：适合需要完整价格信息的分析；纳入了开盘价的跳空信息"
        )

        _T3_DETAIL = (
            "数据来源：TA-Lib T3 函数\n"
            "构造/计算方法：T3是基于DMA(不同平滑MA)的复合平滑算法，vfactor控制平滑深度\n"
            "经济含义：三重指数平滑移动平均，比普通EMA更平滑同时保持一定响应速度\n"
            "符号处理/解读：用法类似EMA但信号更少假象；适合中长期趋势判断\n"
            "缺失处理：需要timeperiod×6个周期预热（比其他MA更长）\n"
            "使用场景/局限：预热期长不适合短期；vfactor=0.7为默认；参数越大越平滑"
        )

        _MAMA_DETAIL = (
            "数据来源：TA-Lib MAMA 函数\n"
            "构造/计算方法：MESA自适应移动平均，根据价格周期特性自适应调整参数\n"
            "经济含义：自适应均线，能根据市场状态自动调整平滑程度\n"
            "符号处理/解读：MAMA上穿FAMA买入，下穿FAMA卖出；反映市场周期变化\n"
            "缺失处理：需要一定历史数据形成 Hilbert 变换周期\n"
            "使用场景/局限：适合自适应交易系统；对参数 fastlimit/slowlimit 敏感"
        )

        _CMO_DETAIL = (
            "数据来源：TA-Lib CMO 函数\n"
            "构造/计算方法：CMO = 100×(Σ正变化 - Σ负变化)/(Σ正变化 + Σ负变化)\n"
            "经济含义：钱德动量振荡器，类似RSI但不使用RS的倒数形式，直接计算净变化\n"
            "符号处理/解读：CMO>0多头；CMO<0空头；数值越大动量越强\n"
            "缺失处理：需要timeperiod个周期计算\n"
            "使用场景/局限：与RSI类似但对变化的计算方式不同；可用于趋势确认"
        )

        _ROCP_DETAIL = (
            "数据来源：TA-Lib ROCP 函数\n"
            "构造/计算方法：ROCP = (Closeₜ - Closeₜ₋timeperiod) / Closeₜ₋timeperiod\n"
            "经济含义：变动率百分比，与ROC类似但返回比例而非百分比数值\n"
            "符号处理/解读：正值表示正收益；负值表示负收益；动量信号类似ROC\n"
            "缺失处理：前timeperiod个数据点返回NaN\n"
            "使用场景/局限：与ROC类似，但返回值更适合某些统计模型"
        )

        _ROCR_DETAIL = (
            "数据来源：TA-Lib ROCR 函数\n"
            "构造/计算方法：ROCR = Closeₜ / Closeₜ₋timeperiod\n"
            "经济含义：变动率比值，表示n日前价格到现在价格的变化倍数\n"
            "符号处理/解读：>1表示正收益；<1表示负收益；与ROCP可以互相转换\n"
            "缺失处理：前timeperiod个数据点返回NaN\n"
            "使用场景/局限：适合计算累计收益；不关注方向只关注幅度"
        )

        _ROCR100_DETAIL = (
            "数据来源：TA-Lib ROCR100 函数\n"
            "构造/计算方法：ROCR100 = Closeₜ / Closeₜ₋timeperiod × 100\n"
            "经济含义：变动率百分比（×100形式），与ROCR关系为ROCR100=ROCR×100\n"
            "符号处理/解读：100以上表示正收益；100以下表示负收益；数值越大收益越高\n"
            "缺失处理：前timeperiod个数据点返回NaN\n"
            "使用场景/局限：适合与历史均值比较；跨品种收益比较"
        )

        _TRIX_DETAIL = (
            "数据来源：TA-Lib TRIX 函数\n"
            "构造/计算方法：TRIX = EMA(EMA(EMA(close)))的三次指数平滑后取一阶变化率\n"
            "经济含义：三重指数平滑指标，过滤掉小幅波动，关注主要趋势变化\n"
            "符号处理/解读：TRIX>0表示上升趋势；TRIX<0表示下降趋势；与MACD类似但更平滑\n"
            "缺失处理：需要timeperiod×3+1个周期预热；参数越大预热越长\n"
            "使用场景/局限：适合中长期趋势；比MACD滞后更大但更稳定；参数>=50需额外预热"
        )

        _MACDEXT_DETAIL = (
            "数据来源：TA-Lib MACDEXT 函数\n"
            "构造/计算方法：与MACD类似，但可自定义快慢EMA的类型（matype）和参数\n"
            "经济含义：扩展版MACD，允许使用不同类型的移动平均线\n"
            "符号处理/解读：用法同MACD；金叉买入死叉卖出；可自定义均线类型增加灵活性\n"
            "缺失处理：需要约slowperiod+signalperiod个周期预热\n"
            "使用场景/局限：与MACD类似但更灵活；适合研究不同均线组合"
        )

        _MACDFIX_DETAIL = (
            "数据来源：TA-Lib MACDFIX 函数\n"
            "构造/计算方法：MACDFIX = EMA(close, n) - EMA(close, 2n)，固定12/26为n和2n\n"
            "经济含义：固定参数MACD，简化版MACD，去除快速/慢速周期的配置\n"
            "符号处理/解读：用法同MACD；信号周期可通过signalperiod调整\n"
            "缺失处理：需要约26个周期预热\n"
            "使用场景/局限：适合标准MACD用户；参数固定更简单"
        )

        _STOCHRSI_DETAIL = (
            "数据来源：TA-Lib STOCHRSI 函数\n"
            "构造/计算方法：先计算RSI，再对RSI序列计算随机指标%K、%D\n"
            "经济含义：随机相对强弱指标，将RSI的值域0-100作为随机指标的输入\n"
            "符号处理/解读：STOCHRSI>80超买可能反转；STOCHRSI<20超卖可能反弹\n"
            "缺失处理：需要timeperiod+fastd_period个周期预热\n"
            "使用场景/局限：比普通RSI对价格变化更敏感；适合短期交易但噪声较大"
        )

        _NATR_DETAIL = (
            "数据来源：TA-Lib NATR 函数\n"
            "构造/计算方法：NATR = ATR / Close × 100，将ATR归一化为百分比形式\n"
            "经济含义：归一化波动率，便于不同价格水平的品种进行波动率比较\n"
            "符号处理/解读：NATR数值越大表示波动越剧烈；可用于跨品种波动率比较\n"
            "缺失处理：需要timeperiod个周期预热\n"
            "使用场景/局限：适合波动率排序和风险管理；不提供方向信号"
        )

        _TRANGE_DETAIL = (
            "数据来源：TA-Lib TRANGE 函数\n"
            "构造/计算方法：TR = max(H-L, |H-PC|, |L-PC|)，真实波幅\n"
            "经济含义：衡量日内最大波动范围，排除前收盘影响\n"
            "符号处理/解读：TR数值越大表示日内波动越大；不反映方向\n"
            "缺失处理：第一个bar的TR=H-L，无预热要求\n"
            "使用场景/局限：常用于ATR计算的基础；适合日内波动分析"
        )

        _ADXR_DETAIL = (
            "数据来源：TA-Lib ADXR 函数\n"
            "构造/计算方法：ADXR = (ADXₜ + ADXₜ₋timeperiod) / 2，当前ADX与n日前ADX的均值\n"
            "经济含义：趋向平均值评级，通过平滑ADX减少噪声\n"
            "符号处理/解读：ADXR>25表示趋势明确；与ADX结合使用更稳定\n"
            "缺失处理：需要timeperiod×2个周期预热\n"
            "使用场景/局限：比ADX更稳定；适合中长线趋势确认"
        )

        _DX_DETAIL = (
            "数据来源：TA-Lib DX 函数\n"
            "构造/计算方法：DX = 100×|+DI--DI|/（+DI+-DI），趋向变动值\n"
            "经济含义：衡量正向与负向趋向的相对强度，取值0-100\n"
            "符号处理/解读：DX越高表示多空分歧越大；常与ADX配合判断趋势强度\n"
            "缺失处理：需要timeperiod个周期预热\n"
            "使用场景/局限：不单独使用，需结合ADX、ADXR综合判断"
        )

        _PLUS_DM_DETAIL = (
            "数据来源：TA-Lib PLUS_DM 函数\n"
            "构造/计算方法：+DM = max(H-H₋₁, L₋₁-L)，仅在H-H₋₁>L₋₁-L时计算\n"
            "经济含义：正向趋向变动，衡量价格向上的变动幅度\n"
            "符号处理/解读：单独使用意义有限，需结合+DI、ADX综合判断\n"
            "缺失处理：需要timeperiod个周期预热\n"
            "使用场景/局限：不单独作为交易信号；是计算+DI的中间变量"
        )

        _MINUS_DM_DETAIL = (
            "数据来源：TA-Lib MINUS_DM 函数\n"
            "构造/计算方法：-DM = max(L₋₁-L, H-H₋₁)，仅在L₋₁-L>H-H₋₁时计算\n"
            "经济含义：负向趋向变动，衡量价格向下的变动幅度\n"
            "符号处理/解读：单独使用意义有限，需结合-DI、ADX综合判断\n"
            "缺失处理：需要timeperiod个周期预热\n"
            "使用场景/局限：不单独作为交易信号；是计算-DI的中间变量"
        )

        _PPO_DETAIL = (
            "数据来源：TA-Lib PPO 函数\n"
            "构造/计算方法：PPO = (EMA(close,12) - EMA(close,26)) / EMA(close,12) × 100\n"
            "经济含义：价格振动率指标，与MACD类似但以百分比形式表示\n"
            "符号处理/解读：PPO上穿0轴买入，下穿0轴卖出；类似MACD用法\n"
            "缺失处理：需要约26个周期预热\n"
            "使用场景/局限：与MACD类似但更易于跨品种比较（百分比形式）"
        )

        _APO_DETAIL = (
            "数据来源：TA-Lib APO 函数\n"
            "构造/计算方法：APO = EMA(close,12) - EMA(close,26)，绝对价格振动率\n"
            "经济含义：绝对价格振动率，与PPO类似但返回绝对值差而非百分比\n"
            "符号处理/解读：APO>0多头；APO<0空头；与PPO的区别是返回值是绝对差值\n"
            "缺失处理：需要约26个周期预热\n"
            "使用场景/局限：适合不需要百分比归一化的场景；数值大小与价格水平相关"
        )

        _HT_DCPERIOD_DETAIL = (
            "数据来源：TA-Lib HT_DCPERIOD 函数\n"
            "构造/计算方法：基于Hilbert变换的Dominant Cycle Period计算\n"
            "经济含义：识别市场的主导周期长度，用于自适应指标参数调整\n"
            "符号处理/解读：周期数值本身即为分析结果；数值大小表示市场周期长度\n"
            "缺失处理：需要一定数据量才能形成有效Hilbert变换\n"
            "使用场景/局限：适合自适应交易系统；参数自动调整；计算复杂需专业理解"
        )

        _HT_DCPHASE_DETAIL = (
            "数据来源：TA-Lib HT_DCPHASE 函数\n"
            "构造/计算方法：基于Hilbert变换计算Dominant Cycle的相位\n"
            "经济含义：识别当前周期所处的相位位置（如起始、顶部、中间、底部）\n"
            "符号处理/解读：相位值0-360度，反映周期内的当前位置\n"
            "缺失处理：需要一定数据量形成有效Hilbert变换\n"
            "使用场景/局限：适合周期分析；与其他HT指标配合使用效果更好"
        )

        _HT_PHASOR_DETAIL = (
            "数据来源：TA-Lib HT_PHASOR 函数\n"
            "构造/计算方法：基于Hilbert变换的Inphase和Quadrature分量\n"
            "经济含义：提供周期分析的复数分量，用于更精确的周期/相位判断\n"
            "符号处理/解读：Inphase和Quadrature配合可计算相位的正切值判断方向\n"
            "缺失处理：需要一定数据量形成有效Hilbert变换\n"
            "使用场景/局限：适合高级周期分析；需要一定的信号处理知识"
        )

        _HT_SINE_DETAIL = (
            "数据来源：TA-Lib HT_SINE 函数\n"
            "构造/计算方法：基于Hilbert变换的正弦波和超前正弦波\n"
            "经济含义：提供类似正弦波的周期信号，用于识别周期转折点\n"
            "符号处理/解读：Sine上穿LeadSine买入；Sine下穿LeadSine卖出\n"
            "缺失处理：需要一定数据量形成有效Hilbert变换\n"
            "使用场景/局限：适合识别周期性的买卖点；参数敏感"
        )

        _HT_TRENDMODE_DETAIL = (
            "数据来源：TA-Lib HT_TRENDMODE 函数\n"
            "构造/计算方法：基于Hilbert变换判断当前是趋势还是区间震荡\n"
            "经济含义：识别市场状态（趋势/震荡），帮助选择策略类型\n"
            "符号处理/解读：返回值0表示趋势，1表示震荡（或反之）；用于策略切换\n"
            "缺失处理：需要一定数据量形成有效Hilbert变换\n"
            "使用场景/局限：适合自适应策略系统；根据市场状态选择趋势/均值回归策略"
        )

        _LINEARREG_ANGLE_DETAIL = (
            "数据来源：TA-Lib LINEARREG_ANGLE 函数\n"
            "构造/计算方法：通过最小二乘法拟合直线，返回角度（度）\n"
            "经济含义：捕捉价格变化的线性趋势角度，直观反映涨跌速度\n"
            "符号处理/解读：角度>0上升趋势；<0下降趋势；0度附近无明显趋势\n"
            "缺失处理：需要timeperiod个周期拟合\n"
            "使用场景/局限：适合趋势强度分析；参数越大趋势越平滑"
        )

        _LINEARREG_INTERCEPT_DETAIL = (
            "数据来源：TA-Lib LINEARREG_INTERCEPT 函数\n"
            "构造/计算方法：通过最小二乘法拟合直线，返回截距\n"
            "经济含义：线性回归的截距项，表示回归直线与y轴的交点\n"
            "符号处理/解读：单独使用意义有限，常与SLOPE配合分析趋势\n"
            "缺失处理：需要timeperiod个周期拟合\n"
            "使用场景/局限：适合回归分析；参数越大对噪声越不敏感"
        )

        _BETA_DETAIL = (
            "数据来源：TA-Lib BETA 函数\n"
            "构造/计算方法：Beta = Cov(close, X) / Var(X)，两只股票的beta系数\n"
            "经济含义：衡量股票相对于市场的波动程度；Beta>1波动大于市场\n"
            "符号处理/解读：Beta>1进攻型；Beta<1防御型；Beta<0负相关\n"
            "缺失处理：需要timeperiod个周期计算协方差和方差\n"
            "使用场景/局限：适合选股和风险管理；需要比较基准（如指数）"
        )

        _CORREL_DETAIL = (
            "数据来源：TA-Lib CORREL 函数\n"
            "构造/计算方法：Pearson相关系数 = Cov(X,Y) / (σx × σy)\n"
            "经济含义：衡量两个序列的线性相关程度，取值-1到1\n"
            "符号处理/解读：>0正相关；<0负相关；绝对值越大相关性越强\n"
            "缺失处理：需要timeperiod个周期计算\n"
            "使用场景/局限：适合配对交易和因子分析；对异常值敏感"
        )

        _MIDPOINT_DETAIL = (
            "数据来源：TA-Lib MIDPOINT 函数\n"
            "构造/计算方法：Midpoint = (Highest + Lowest) / 2，即timeperiod内最高价和最低价的均值\n"
            "经济含义：中点价格，类似于价格的中枢位置\n"
            "符号处理/解读：价格在Midpoint上方偏多；下方偏空\n"
            "缺失处理：需要timeperiod个周期找到最高/最低价\n"
            "使用场景/局限：适合区间震荡策略；参数越大区间越宽"
        )

        _MIDPRICE_DETAIL = (
            "数据来源：TA-Lib MIDPRICE 函数\n"
            "构造/计算方法：Midprice = (Highest High + Lowest Low) / 2，使用最高价和最低价的均值\n"
            "经济含义：中位价格，排除收盘价影响的价格中枢\n"
            "符号处理/解读：当前价格在Midprice上方偏多；下方偏空\n"
            "缺失处理：需要timeperiod个周期确定最高/最低价\n"
            "使用场景/局限：适合作为价格中轴参考；参数越大区间越宽"
        )

        _ADOSC_DETAIL = (
            "数据来源：TA-Lib ADOSC 函数\n"
            "构造/计算方法：ADOSC = SMA(AD, fastperiod) - SMA(AD, slowperiod)，Chaikin's AO改进版\n"
            "经济含义：累积派发振荡器，通过差分均线捕捉资金流向的短期变化\n"
            "符号处理/解读：上穿0买入；下穿0卖出；反映资金流向的边际变化\n"
            "缺失处理：需要slowperiod个周期预热\n"
            "使用场景/局限：与AD类似但加入了均线平滑；适合短期资金流向分析"
        )

        # ── 移动平均 ────────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_SMA_5",
            talib_SMA,
            inputs=["close"],
            params={"timeperiod": 5},
            category="talib",
            aliases=["SMA5"],
            description="TA-Lib SMA 简单移动平均线",
            detail=_SMA_DETAIL,
        )

        FactorRegistry.register(
            "talib_SMA_10",
            talib_SMA,
            inputs=["close"],
            params={"timeperiod": 10},
            category="talib",
            aliases=["SMA10"],
            description="TA-Lib SMA 简单移动平均线",
            detail=_SMA_DETAIL,
        )

        FactorRegistry.register(
            "talib_SMA_20",
            talib_SMA,
            inputs=["close"],
            params={"timeperiod": 20},
            category="talib",
            aliases=["SMA20"],
            description="TA-Lib SMA 简单移动平均线",
            detail=_SMA_DETAIL,
        )

        FactorRegistry.register(
            "talib_SMA_60",
            talib_SMA,
            inputs=["close"],
            params={"timeperiod": 60},
            category="talib",
            aliases=["SMA60"],
            description="TA-Lib SMA 简单移动平均线",
            detail=_SMA_DETAIL,
        )

        FactorRegistry.register(
            "talib_EMA_12",
            talib_EMA,
            inputs=["close"],
            params={"timeperiod": 12},
            category="talib",
            description="TA-Lib EMA 指数移动平均线",
            detail=_EMA_DETAIL,
        )

        FactorRegistry.register(
            "talib_EMA_26",
            talib_EMA,
            inputs=["close"],
            params={"timeperiod": 26},
            category="talib",
            description="TA-Lib EMA 指数移动平均线",
            detail=_EMA_DETAIL,
        )

        # ── MACD ────────────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_MACD",
            talib_MACD,
            inputs=["close"],
            params={"fastperiod": 12, "slowperiod": 26, "signalperiod": 9},
            category="talib",
            output_names=["dif", "dea", "hist"],
            aliases=["MACD_TALIB"],
            description="TA-Lib MACD 指数平滑异同移动平均线",
            detail=_MACD_DETAIL,
        )

        # ── RSI ─────────────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_RSI_6",
            talib_RSI,
            inputs=["close"],
            params={"timeperiod": 6},
            category="talib",
            aliases=["RSI6_TALIB"],
            description="TA-Lib RSI 相对强弱指标",
            detail=_RSI_DETAIL,
        )

        FactorRegistry.register(
            "talib_RSI_14",
            talib_RSI,
            inputs=["close"],
            params={"timeperiod": 14},
            category="talib",
            aliases=["RSI14_TALIB", "RSI_TALIB"],
            description="TA-Lib RSI 相对强弱指标",
            detail=_RSI_DETAIL,
        )

        FactorRegistry.register(
            "talib_RSI_21",
            talib_RSI,
            inputs=["close"],
            params={"timeperiod": 21},
            category="talib",
            aliases=["RSI21_TALIB"],
            description="TA-Lib RSI 相对强弱指标",
            detail=_RSI_DETAIL,
        )

        # ── 布林带 ──────────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_BBANDS_20",
            talib_BBANDS,
            inputs=["close"],
            params={"timeperiod": 20, "nbdevup": 2.0, "nbdevdn": 2.0},
            category="talib",
            output_names=["upper", "mid", "lower"],
            aliases=["BBANDS_TALIB"],
            description="TA-Lib BOLL 布林带",
            detail=_BBANDS_DETAIL,
        )

        # ── ATR ─────────────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_ATR_14",
            talib_ATR,
            inputs=["high", "low", "close"],
            params={"timeperiod": 14},
            category="talib",
            aliases=["ATR14_TALIB"],
            description="TA-Lib ATR 平均真实波幅",
            detail=_ATR_DETAIL,
        )

        FactorRegistry.register(
            "talib_ATR_21",
            talib_ATR,
            inputs=["high", "low", "close"],
            params={"timeperiod": 21},
            category="talib",
            aliases=["ATR21_TALIB"],
            description="TA-Lib ATR 平均真实波幅",
            detail=_ATR_DETAIL,
        )

        # ── 随机指标 ────────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_STOCH",
            talib_STOCH,
            inputs=["high", "low", "close"],
            params={"fastk_period": 14, "slowk_period": 3, "slowd_period": 3},
            category="talib",
            output_names=["k", "d"],
            aliases=["STOCH_TALIB"],
            description="TA-Lib Stochastic 慢速随机指标KDJ",
            detail=_STOCH_DETAIL,
        )

        FactorRegistry.register(
            "talib_STOCHF",
            talib_STOCHF,
            inputs=["high", "low", "close"],
            params={"fastk_period": 14, "fastd_period": 3},
            category="talib",
            output_names=["k", "d"],
            aliases=["STOCHF_TALIB"],
            description="TA-Lib Stochastic Fast 快速随机指标",
            detail=_STOCHF_DETAIL,
        )

        # ── 趋向指标 ────────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_ADX_14",
            talib_ADX,
            inputs=["high", "low", "close"],
            params={"timeperiod": 14},
            category="talib",
            aliases=["ADX14_TALIB"],
            description="TA-Lib ADX 趋向平均值",
            detail=_ADX_DETAIL,
        )

        FactorRegistry.register(
            "talib_PLUS_DI_14",
            talib_PLUS_DI,
            inputs=["high", "low", "close"],
            params={"timeperiod": 14},
            category="talib",
            description="TA-Lib +DI 正趋向指标",
            detail=_PLUS_DI_DETAIL,
        )

        FactorRegistry.register(
            "talib_MINUS_DI_14",
            talib_MINUS_DI,
            inputs=["high", "low", "close"],
            params={"timeperiod": 14},
            category="talib",
            description="TA-Lib -DI 负趋向指标",
            detail=_MINUS_DI_DETAIL,
        )

        # ── 动量 ────────────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_MOM_10",
            talib_MOM,
            inputs=["close"],
            params={"timeperiod": 10},
            category="talib",
            aliases=["MOM10_TALIB"],
            description="TA-Lib MOM 动量线",
            detail=_MOM_DETAIL,
        )

        FactorRegistry.register(
            "talib_ROC_12",
            talib_ROC,
            inputs=["close"],
            params={"timeperiod": 12},
            category="talib",
            aliases=["ROC12_TALIB"],
            description="TA-Lib ROC 变动率",
            detail=_ROC_DETAIL,
        )

        FactorRegistry.register(
            "talib_CCI_20",
            talib_CCI,
            inputs=["high", "low", "close"],
            params={"timeperiod": 20},
            category="talib",
            aliases=["CCI20_TALIB"],
            description="TA-Lib CCI 商品通道指数",
            detail=_CCI_DETAIL,
        )

        FactorRegistry.register(
            "talib_WILLR_14",
            talib_WILLR,
            inputs=["high", "low", "close"],
            params={"timeperiod": 14},
            category="talib",
            aliases=["WILLR14_TALIB"],
            description="TA-Lib Williams %R 威廉指标",
            detail=_WILLR_DETAIL,
        )

        # ── 成交量 ──────────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_OBV",
            talib_OBV,
            inputs=["close", "volume"],
            category="talib",
            aliases=["OBV_TALIB"],
            description="TA-Lib OBV 能量潮",
            detail=_OBV_DETAIL,
        )

        FactorRegistry.register(
            "talib_MFI_14",
            talib_MFI,
            inputs=["high", "low", "close", "volume"],
            params={"timeperiod": 14},
            category="talib",
            aliases=["MFI14_TALIB"],
            description="TA-Lib MFI 资金流量指标",
            detail=_MFI_DETAIL,
        )

        FactorRegistry.register(
            "talib_AD",
            talib_AD,
            inputs=["high", "low", "close", "volume"],
            category="talib",
            aliases=["AD_TALIB"],
            description="TA-Lib A/D 累积派发线",
            detail=_AD_DETAIL,
        )

        # ── 阿隆 ────────────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_AROON_14",
            talib_AROON,
            inputs=["high", "low"],
            params={"timeperiod": 14},
            category="talib",
            output_names=["down", "up"],
            aliases=["AROON_TALIB"],
            description="TA-Lib Aroon 阿隆指标",
            detail=_AROON_DETAIL,
        )

        FactorRegistry.register(
            "talib_AROONOSC_14",
            talib_AROONOSC,
            inputs=["high", "low"],
            params={"timeperiod": 14},
            category="talib",
            description="TA-Lib Aroon Oscillator 阿隆振荡器",
            detail=_AROONOSC_DETAIL,
        )

        # ── 统计 ────────────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_STDDEV_20",
            talib_STDDEV,
            inputs=["close"],
            params={"timeperiod": 20, "nbdev": 1.0},
            category="talib",
            aliases=["STDDEV_TALIB"],
            description="TA-Lib Standard Deviation 标准差",
            detail=_STDDEV_DETAIL,
        )

        FactorRegistry.register(
            "talib_VAR_20",
            talib_VAR,
            inputs=["close"],
            params={"timeperiod": 20, "nbdev": 1.0},
            category="talib",
            description="TA-Lib Variance 方差",
            detail=_VAR_DETAIL,
        )

        FactorRegistry.register(
            "talib_LINEARREG_14",
            talib_LINEARREG,
            inputs=["close"],
            params={"timeperiod": 14},
            category="talib",
            description="TA-Lib Linear Regression 线性回归",
            detail=_LINEARREG_DETAIL,
        )

        FactorRegistry.register(
            "talib_LINEARREG_SLOPE_14",
            talib_LINEARREG_SLOPE,
            inputs=["close"],
            params={"timeperiod": 14},
            category="talib",
            description="TA-Lib Linear Regression Slope 线性回归斜率",
            detail=_LINEARREG_SLOPE_DETAIL,
        )

        FactorRegistry.register(
            "talib_TSF_14",
            talib_TSF,
            inputs=["close"],
            params={"timeperiod": 14},
            category="talib",
            aliases=["TSF_TALIB"],
            description="TA-Lib Time Series Forecast 时间序列预测",
            detail=_TSF_DETAIL,
        )

        # ── 价格变换 ────────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_MEDPRICE",
            talib_MEDPRICE,
            inputs=["high", "low"],
            category="talib",
            description="TA-Lib Median Price 中位数价格",
            detail=_MEDPRICE_DETAIL,
        )
        FactorRegistry.register(
            "talib_TYPPRICE",
            talib_TYPPRICE,
            inputs=["high", "low", "close"],
            category="talib",
            description="TA-Lib Typical Price 典型价格",
            detail=_TYPPRICE_DETAIL,
        )
        FactorRegistry.register(
            "talib_WCLPRICE",
            talib_WCLPRICE,
            inputs=["high", "low", "close"],
            category="talib",
            description="TA-Lib Weighted Close Price 加权收盘价",
            detail=_WCLPRICE_DETAIL,
        )
        FactorRegistry.register(
            "talib_AVGPRICE",
            talib_AVGPRICE,
            inputs=["open", "high", "low", "close"],
            category="talib",
            description="TA-Lib Average Price 平均价格",
            detail=_AVGPRICE_DETAIL,
        )

        # ── 扩展移动平均 ────────────────────────────────────────────────

        for _p in [5, 10, 14, 20, 21, 26, 30, 50, 60]:
            t3_warmup = _p * 6
            t3_default_count = 250 + t3_warmup if _p >= 50 else None
            FactorRegistry.register(
                f"talib_T3_{_p}",
                talib_T3,
                inputs=["close"],
                params={"timeperiod": _p, "vfactor": 0.7},
                category="talib",
                description=f"TA-Lib T3 三重指数平滑 ({_p})",
                default_count=t3_default_count,
                detail=_T3_DETAIL,
            )

        FactorRegistry.register(
            "talib_MAMA",
            talib_MAMA,
            inputs=["close"],
            params={"fastlimit": 0.5, "slowlimit": 0.05},
            category="talib",
            description="TA-Lib MAMA MESA自适应移动平均",
            detail=_MAMA_DETAIL,
        )

        # ── 扩展动量 ────────────────────────────────────────────────────

        for _p in [5, 10, 14, 20, 21, 26, 30, 50, 60]:
            FactorRegistry.register(
                f"talib_CMO_{_p}",
                talib_CMO,
                inputs=["close"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib CMO 钱德动量振荡器 ({_p})",
                detail=_CMO_DETAIL,
            )
            FactorRegistry.register(
                f"talib_ROCP_{_p}",
                talib_ROCP,
                inputs=["close"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib ROCP 变动率百分比 ({_p})",
                detail=_ROCP_DETAIL,
            )
            FactorRegistry.register(
                f"talib_ROCR_{_p}",
                talib_ROCR,
                inputs=["close"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib ROCR 变动率比值 ({_p})",
                detail=_ROCR_DETAIL,
            )
            FactorRegistry.register(
                f"talib_ROCR100_{_p}",
                talib_ROCR100,
                inputs=["close"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib ROCR100 变动率比值百分比 ({_p})",
                detail=_ROCR100_DETAIL,
            )
            FactorRegistry.register(
                f"talib_TRIX_{_p}",
                talib_TRIX,
                inputs=["close"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib TRIX 三重指数平滑 ({_p})",
                default_count=250 + _p * 3 if _p >= 50 else None,
                detail=_TRIX_DETAIL,
            )

        # ── MACD 变体 ──────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_MACDEXT",
            talib_MACDEXT,
            inputs=["close"],
            params={
                "fastperiod": 12,
                "slowperiod": 26,
                "signalperiod": 9,
                "fastmatype": 0,
                "slowmatype": 0,
                "signalmatype": 0,
            },
            output_names=["macd", "signal", "hist"],
            category="talib",
            description="TA-Lib MACDEXT 扩展MACD",
            detail=_MACDEXT_DETAIL,
        )

        FactorRegistry.register(
            "talib_MACDFIX",
            talib_MACDFIX,
            inputs=["close"],
            params={"signalperiod": 9},
            output_names=["macd", "signal", "hist"],
            category="talib",
            description="TA-Lib MACDFIX 固定参数MACD",
            detail=_MACDFIX_DETAIL,
        )

        # ── 随机指标扩展 ────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_STOCHRSI",
            talib_STOCHRSI,
            inputs=["close"],
            params={
                "timeperiod": 14,
                "fastk_period": 14,
                "fastd_period": 3,
                "fastd_matype": 0,
            },
            output_names=["k", "d"],
            category="talib",
            description="TA-Lib Stochastic RSI 随机相对强弱指标",
            detail=_STOCHRSI_DETAIL,
        )

        # ── 波动率扩展 ──────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_NATR_14",
            talib_NATR,
            inputs=["high", "low", "close"],
            params={"timeperiod": 14},
            category="talib",
            description="TA-Lib NATR 归一化波动率",
            detail=_NATR_DETAIL,
        )
        FactorRegistry.register(
            "talib_NATR_21",
            talib_NATR,
            inputs=["high", "low", "close"],
            params={"timeperiod": 21},
            category="talib",
            description="TA-Lib NATR 归一化波动率",
            detail=_NATR_DETAIL,
        )

        FactorRegistry.register(
            "talib_TRANGE",
            talib_TRANGE,
            inputs=["high", "low", "close"],
            category="talib",
            description="TA-Lib True Range 真实波幅",
            detail=_TRANGE_DETAIL,
        )

        # ── 趋向指标扩展 ────────────────────────────────────────────────

        for _p in [14, 21]:
            FactorRegistry.register(
                f"talib_ADXR_{_p}",
                talib_ADXR,
                inputs=["high", "low", "close"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib ADXR 趋向平均值评级 ({_p})",
                detail=_ADXR_DETAIL,
            )
            FactorRegistry.register(
                f"talib_DX_{_p}",
                talib_DX,
                inputs=["high", "low", "close"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib DX 趋向变动值 ({_p})",
                detail=_DX_DETAIL,
            )
            FactorRegistry.register(
                f"talib_PLUS_DM_{_p}",
                talib_PLUS_DM,
                inputs=["high", "low"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib +DM 正向趋向变动 ({_p})",
                detail=_PLUS_DM_DETAIL,
            )
            FactorRegistry.register(
                f"talib_MINUS_DM_{_p}",
                talib_MINUS_DM,
                inputs=["high", "low"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib -DM 负向趋向变动 ({_p})",
                detail=_MINUS_DM_DETAIL,
            )

        # ── MACD 衍生 ──────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_PPO",
            talib_PPO,
            inputs=["close"],
            params={"fastperiod": 12, "slowperiod": 26, "matype": 0},
            category="talib",
            description="TA-Lib PPO 价格振动率",
            detail=_PPO_DETAIL,
        )

        FactorRegistry.register(
            "talib_APO",
            talib_APO,
            inputs=["close"],
            params={"fastperiod": 12, "slowperiod": 26, "matype": 0},
            category="talib",
            description="TA-Lib APO 绝对价格振动率",
            detail=_APO_DETAIL,
        )

        # ── Hilbert 变换 ────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_HT_DCPERIOD",
            talib_HT_DCPERIOD,
            inputs=["close"],
            category="talib",
            description="TA-Lib Hilbert Transform Dominant Cycle Period",
            detail=_HT_DCPERIOD_DETAIL,
        )

        FactorRegistry.register(
            "talib_HT_DCPHASE",
            talib_HT_DCPHASE,
            inputs=["close"],
            category="talib",
            description="TA-Lib Hilbert Transform Dominant Cycle Phase",
            detail=_HT_DCPHASE_DETAIL,
        )

        FactorRegistry.register(
            "talib_HT_PHASOR",
            talib_HT_PHASOR,
            inputs=["close"],
            output_names=["inphase", "quadrature"],
            category="talib",
            description="TA-Lib Hilbert Transform Phasor",
            detail=_HT_PHASOR_DETAIL,
        )

        FactorRegistry.register(
            "talib_HT_SINE",
            talib_HT_SINE,
            inputs=["close"],
            output_names=["sine", "leadsine"],
            category="talib",
            description="TA-Lib Hilbert Transform Sine Wave",
            detail=_HT_SINE_DETAIL,
        )

        FactorRegistry.register(
            "talib_HT_TRENDMODE",
            talib_HT_TRENDMODE,
            inputs=["close"],
            category="talib",
            description="TA-Lib Hilbert Transform Trend Mode",
            detail=_HT_TRENDMODE_DETAIL,
        )

        # ── 线性回归扩展 ────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_LINEARREG_ANGLE_14",
            talib_LINEARREG_ANGLE,
            inputs=["close"],
            params={"timeperiod": 14},
            category="talib",
            description="TA-Lib Linear Regression Angle 线性回归角度",
            detail=_LINEARREG_ANGLE_DETAIL,
        )

        FactorRegistry.register(
            "talib_LINEARREG_INTERCEPT_14",
            talib_LINEARREG_INTERCEPT,
            inputs=["close"],
            params={"timeperiod": 14},
            category="talib",
            description="TA-Lib Linear Regression Intercept 线性回归截距",
            detail=_LINEARREG_INTERCEPT_DETAIL,
        )

        # ── 统计扩展 ────────────────────────────────────────────────────

        for _p in [5, 10, 20]:
            FactorRegistry.register(
                f"talib_BETA_{_p}",
                talib_BETA,
                inputs=["close"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib Beta 贝塔系数 ({_p})",
                detail=_BETA_DETAIL,
            )
            FactorRegistry.register(
                f"talib_CORREL_{_p}",
                talib_CORREL,
                inputs=["close"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib Correlation 皮尔逊相关系数 ({_p})",
                detail=_CORREL_DETAIL,
            )

        # ── 价格变换扩展 ────────────────────────────────────────────────

        for _p in [14, 20, 30]:
            FactorRegistry.register(
                f"talib_MIDPOINT_{_p}",
                talib_MIDPOINT,
                inputs=["close"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib Midpoint 中值 ({_p})",
                detail=_MIDPOINT_DETAIL,
            )
            FactorRegistry.register(
                f"talib_MIDPRICE_{_p}",
                talib_MIDPRICE,
                inputs=["high", "low"],
                params={"timeperiod": _p},
                category="talib",
                description=f"TA-Lib Midprice 中位价格 ({_p})",
                detail=_MIDPRICE_DETAIL,
            )

        # ── 成交量扩展 ──────────────────────────────────────────────────

        FactorRegistry.register(
            "talib_ADOSC",
            talib_ADOSC,
            inputs=["high", "low", "close", "volume"],
            params={"fastperiod": 3, "slowperiod": 10},
            category="talib",
            description="TA-Lib ADOSC 振荡器",
            detail=_ADOSC_DETAIL,
        )
