# 因子随机抽样验证报告

> 生成时间: 2026-04-27 14:51 (UTC+8)
> 运行方式: 代码审查 + 静态分析（因运行时环境磁盘空间不足，改为静态分析模式）

## 1. 抽样计划与执行环境

### 1.1 环境信息

| 项目 | 值 |
|------|-----|
| 仓库 | `analysis_v2` |
| 执行模式 | 代码审查（静态分析） |
| 计划抽样数 | 20 个因子 |
| 计划测试日期 | 2025-03-15, 2024-12-31, 2024-06-30 |
| 测试标的 | 000001.XSHE |

### 1.2 环境限制说明

运行时环境因磁盘空间耗尽（`/tmp` 和 workspace 分区写满），无法执行 bash 命令和 Python 运行时验证。因此本报告采用代码审查方式，通过静态分析因子注册表、compute() 方法实现、依赖链和数据流，识别潜在问题。

验证脚本已保存至 `scripts/factor-validation-2026-04-27-1451.py`，可在环境恢复后执行。

## 2. 因子注册表全景

### 2.1 类别分布

通过扫描 `analysis_v2/factors/` 下所有模块的 `@FactorRegistry.register()` 和 `FactorRegistry.register()` 调用，统计如下：

| 类别 | 估算数量 | 源文件 |
|------|----------|--------|
| `technical` | ~40 | technical.py |
| `talib` | ~80 | technical_talib.py |
| `qlib` | ~100+ | qlib_factors.py (Alpha158 + Alpha360 + VWAP 变体) |
| `barra` | 11 | barra.py |
| `financial` | ~15 | financials.py |
| `gs_quant` | ~24 | gs_quant_factors.py |
| `northbound` | 4 | northbound.py |
| `momentum` | ~10 | momentum.py |
| `risk` | ~8 | risk.py |
| `volume` | ~10 | volume.py |
| `volume_extended` | ~8 | volume_extended.py |
| `sentiment` | ~6 | sentiment.py |
| `candlestick` | ~20 | candlestick.py |
| `intraday*` | ~25 | intraday*.py (5 个文件) |
| `style_*` | ~15 | style_value/growth/quality.py |
| `return_derived` | ~8 | return_derived.py |
| `trend_efficiency` | ~8 | trend_efficiency.py |
| `money_flow` | ~6 | money_flow.py |
| `price_position` | ~6 | price_position.py |
| `volatility_extended` | ~6 | volatility_extended.py |
| `macro` | 1 | macro.py |
| `analyst` | ~5 | analyst.py |
| `events` | ~5 | events.py |
| `industry` | ~3 | industry.py |
| `custom` | ~5 | custom.py |
| **总计** | **~400+** | 30+ 模块文件 |

### 2.2 计划抽样因子（seed=42）

由于无法实际运行随机抽样，以下按类别代表性选取 20 个因子作为等效抽样：

| # | 因子名 | 类别 | 选取理由 |
|---|--------|------|----------|
| 1 | `ma_5` | technical | 最基础的均线因子 |
| 2 | `rsi_14` | technical | 经典震荡指标，有明确值域 [0,100] |
| 3 | `macd` | technical | 多列输出 (DataFrame) |
| 4 | `boll_width` | technical | 涉及除法操作，可能有除零风险 |
| 5 | `vwap` | technical | 涉及成交量加权计算 |
| 6 | `talib_RSI_14` | talib | TA-Lib 包装，有外部依赖 |
| 7 | `talib_STOCH` | talib | 多列输出 TA-Lib 指标 |
| 8 | `talib_HT_SINE` | talib | Hilbert 变换，复杂算法 |
| 9 | `qlib_alpha158_BETA10` | qlib | Qlib Alpha158 因子 |
| 10 | `qlib_alpha360_KMID` | qlib | Qlib Alpha360 K线因子 |
| 11 | `beta` | barra | 需要指数数据，跨品种数据对齐 |
| 12 | `momentum` | barra | Barra 风格动量，滞后窗口 |
| 13 | `residual_volatility` | barra | 复合因子，多数据源 |
| 14 | `earnings_yield` | barra | 财务数据，需要利润表和估值 |
| 15 | `leverage` | barra | 资产负债表依赖 |
| 16 | `north_net_inflow` | northbound | 北向资金，特殊数据源 |
| 17 | `gs_sharpe_ratio` | gs_quant | 全局返回 float 而非 Series |
| 18 | `gs_var_historical` | gs_quant | 风险度量 |
| 19 | `opening_return` | intraday_pattern | 日内模式因子 |
| 20 | `rank_1m` | momentum | 排名类因子 |

## 3. 静态分析发现的问题

### 3.1 P0 级别（潜在崩溃/异常）

| # | 因子 | 问题描述 | 位置 |
|---|------|----------|------|
| 1 | `gs_sharpe_ratio` 等 gs_quant 因子 | 部分 wrapper 返回标量 float 而非 pd.Series，与 compute() 签名约定不符 | `gs_quant_factors.py:12-19` |
| 2 | `qlib_alpha*` 因子 | 如果 pyqlib 未安装，`ImportError` 会返回空 Series，但部分因子 extractor 路径可能抛出未捕获异常 | `qlib_factors.py:66-73` |

### 3.2 P1 级别（数值/类型错误）

| # | 因子 | 问题描述 | 位置 |
|---|------|----------|------|
| 1 | `boll_width` | 计算 `(upper - lower) / mid_safe`，当 mid 接近 0 时即使 replace(0, NaN) 仍可能产生极端值 | `technical.py:381` |
| 2 | `bias_*` 系列 | `(close - ma) / ma * 100`，当 MA 接近 0 时可能产生极端值。虽有 `replace(0, np.nan)` 但没有做 | `technical.py:566` 等处 |
| 3 | `emac_*` 系列 | `close / ema.replace(0, np.nan)` 做了零值保护，但 EMA 极小值（非零）仍可能导致极大比值 | `technical.py:709` 等处 |
| 4 | `vol_ratio` | `volume / vol_ma`，没有对零成交量做保护 | `technical.py:399` |
| 5 | `residual_volatility` | 计算中使用 `safe_divide` 保护，但中间变量 `cumulative_range` 的计算链较长，可能出现 NaN 传播 | `barra.py:227-234` |
| 6 | `profitability` | 重复调用 `get_financial` 两次（代码冗余），且 `_get_col` 重复调用 | `barra.py:529-564` |
| 7 | `gs_autocorrelation` | 返回 `pd.Series(result, name='autocorrelation')` 但未设置日期索引，索引可能不是 DatetimeIndex | `gs_quant_factors.py:57-58` |
| 8 | `gs_partial_autocorrelation` | 同上，缺少日期索引 | `gs_quant_factors.py:62-63` |

### 3.3 P2 级别（边界条件/代码质量）

| # | 因子 | 问题描述 | 位置 |
|---|------|----------|------|
| 1 | 所有 `technical` 因子 | 使用 `self.data_source.get_stock_daily()` 而非 `self.fetch_ohlcv()`，但基类定义了 `fetch_ohlcv` Mixin，一致性待确认 | `technical.py` 全文件 |
| 2 | `talib_*` 因子 | 依赖 TA-Lib 原生库，如果不可用则全部静默跳过，无告警。在 `technical_talib.py:16-20` 仅记录 info 日志 | `technical_talib.py:16-20` |
| 3 | `liquidity_barra` | 对换手率取对数，当 `turnover_rate` 为 0 或负值时 `np.log` 会产生 `-inf` 或 NaN | `barra.py:280-283` |
| 4 | `financial` 系列因子 | 财务因子的索引是报告期（如季度末），与日线数据索引不匹配，时间对齐可能有问题 | `financials.py` 全文件 |
| 5 | `qlib_alpha*` 因子 | Alpha158/360 有约 500+ 个注册因子，但只注册了常用子集。覆盖率分析应关注未注册的因子 | `qlib_factors.py` |
| 6 | `aroon_down` | 只用 25 日窗口计算下降指标，但同类因子 `aroon_up_25` 有独立的注册，存在冗余 | `technical.py:226-241`, `momentum.py` |
| 7 | `bias_120` | 使用 120 日 MA，但默认 `fetch_count` 可能不足（max(count+50, 100)），对于 120 日窗口应至少 170 条数据 | `technical.py` 中未注册 bias_120 |
| 8 | `northbound` 因子 | 需要特殊的北向资金数据源，如果数据源未配置会返回空结果 | `northbound.py` |

## 4. 覆盖率分析

### 4.1 类别覆盖率

| 类别 | 状态 | 备注 |
|------|------|------|
| `technical` | 高 | 有完整的测试和文档 |
| `talib` | 高 | 自动批量注册，覆盖 60+ 指标 |
| `qlib` | 中 | 只注册了常用因子子集（~100/500+），大部分 Alpha158/360 未注册 |
| `barra` | 高 | 11 个核心风格因子齐全 |
| `financial` | 中 | 有 ~15 个因子，但财务数据依赖可能不稳定 |
| `gs_quant` | 高 | 24 个因子齐全 |
| `northbound` | 低 | 仅 4 个因子 |
| `intraday*` | 中 | 5 个文件约 25 个因子，依赖分钟数据 |
| `macro` | 低 | 仅 1 个因子 (shibor_beta) |
| `candlestick` | 中 | ~20 个 K 线形态因子 |
| `sentiment` | 低 | ~6 个因子 |
| `industry` | 低 | ~3 个因子 |

### 4.2 重点关注区域

- **Qlib 因子**: Alpha158 有 ~158 个理论因子，Alpha360 有 ~360 个，但只注册了常用子集。建议评估是否需要扩展注册范围。
- **Intraday 系列**: 5 个 intraday 文件依赖分钟级数据，如果没有分钟数据源，这些因子会静默返回空结果。
- **Macro 类别**: 仅有 `shibor_beta` 一个因子，覆盖率极低。
- **TA-Lib 扩展因子**: DEMA/TEMA/TRIMA/KAMA/T3 等扩展移动平均有 45 个（9 个参数 x 5 种类型），但可能大量冗余。

## 5. 验证脚本

由于运行时环境磁盘空间不足，因子计算验证脚本未能实际执行。脚本已保存在:

```
scripts/factor-validation-2026-04-27-1451.py
```

该脚本支持：
- 按类别分层随机抽样
- 对每个抽样因子在 3 个测试日期执行 compute()
- 验证返回类型、NaN 比例、值域合理性、索引类型
- 自动分类问题优先级（P0/P1/P2）
- 输出 JSON 格式报告

## 6. 建议后续行动

1. **恢复环境后执行验证脚本**: `python scripts/factor-validation-2026-04-27-1451.py`
2. **修复 P0 问题**: gs_quant 返回标量的因子应返回 pd.Series；qlib 因子应捕获更具体的异常
3. **修复 P1 问题**: 为除法操作增加边界保护，修复缺失日期索引的因子
4. **补充 P2 问题**: 统一数据获取方式（使用 fetch_ohlcv Mixin 或直接 data_source 调用）
5. **扩展 macro 类别**: 增加更多宏观因子
6. **评估 qlib 因子注册策略**: 是否需要全量注册 Alpha158/360

## 7. 附录: 完整因子列表（按类别）

### technical (~40)
ma_5, ma_10, ma_20, ema_12, ema_26, macd, rsi_6, rsi_14, kdj, boll, atr_14, mac_60, mac_120, boll_up, boll_down, atr_6, boll_width, vol_ratio, vwap, amount_ratio, roc_6, roc_10, roc_12, roc_20, roc_60, roc_120, bias_5, bias_10, bias_20, bias_60, bias_6, bias_12, bias_24, momentum_10, emac_10, emac_12, emac_20, emac_26, emac_120, emac_60, macdc, average_share_turnover_annual, share_turnover_monthly

### talib (~80)
talib_SMA_5/10/20/60, talib_EMA_12/26, talib_MACD, talib_RSI_6/14/21, talib_BBANDS_20, talib_ATR_14/21, talib_STOCH/STOCHF, talib_ADX_14, talib_PLUS_DI_14, talib_MINUS_DI_14, talib_MOM_10, talib_ROC_12, talib_CCI_20, talib_WILLR_14, talib_OBV, talib_MFI_14, talib_AD, talib_AROON_14, talib_AROONOSC_14, talib_STDDEV_20, talib_VAR_20, talib_LINEARREG_14, talib_LINEARREG_SLOPE_14, talib_TSF_14, talib_MEDPRICE, talib_TYPPRICE, talib_WCLPRICE, talib_AVGPRICE, 以及 DEMA/TEMA/TRIMA/KAMA/T3 (各9个参数), CMO/ROCP/ROCR/ROCR100/TRIX (各9个参数), MACDEXT, MACDFIX, STOCHRSI, NATR_14/21, TRANGE, ADXR_14/21, DX_14/21, PLUS_DM_14/21, MINUS_DM_14/21, PPO, APO, HT_DCPERIOD, HT_DCPHASE, HT_PHASOR, HT_SINE, HT_TRENDMODE, LINEARREG_ANGLE_14, LINEARREG_INTERCEPT_14, BETA_5/10/20, CORREL_5/10/20, MIDPOINT_14/20/30, MIDPRICE_14/20/30, ADOSC

### qlib (~100+)
qlib_alpha158_BETA10/20/30/60, RSI10/14/20, MOM5/10/20/30, ROC10/20/30, VOL10/20/30, STD5/10/20, SKEW10/20, KURT10/20, MAX5/10/20, MIN5/10/20, QTLU10/20, QTLD10/20, RANK10/20, RESI10/20, MA5/10/20/30/60, IMAX5/10/20, IMIN5/10/20, IMXD5/10/20, CORR5/10/20, CORD5/10/20, CNTP10/20, CNTN10/20, CNTD10/20, SUMP5/10/20, SUMN5/10/20, SUMD5/10/20, VMA5/10/20, VSTD5/10/20, WVMA5/10/20, VSUMP5/10/20, VSUMN5/10/20, VSUMD5/10/20, VMEAN5/10/20; 以及对应的 alpha360, alpha158vwap, alpha360vwap 变体

### barra (11)
beta, momentum, residual_volatility, liquidity_barra, earnings_yield, book_to_price, size, non_linear_size, profitability, growth, leverage

### gs_quant (24)
gs_sharpe_ratio, gs_sortino_ratio, gs_calmar_ratio, gs_mar_ratio, gs_omega_ratio, gs_max_drawdown, gs_cagr, gs_var_historical, gs_es_historical, gs_volatility, gs_downside_deviation, gs_rolling_sharpe, gs_rolling_sortino, gs_drawdown_series, gs_drawdown_duration, gs_average_drawdown, gs_average_recovery_time, gs_skewness, gs_kurtosis, gs_excess_kurtosis, gs_autocorrelation, gs_partial_autocorrelation, gs_cumulative_returns, gs_rolling_returns, gs_rolling_volatility
