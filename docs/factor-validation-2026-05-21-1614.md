# 因子随机抽样验证报告

生成时间: 2026-05-21-1614
随机种子: 42
验证方法: 静态分析（不执行运行时导入）

## 执行环境

- Python: 3.10.12
- 工作目录: /sessions/bold-friendly-pasteur/mnt/analysis_v2
- 分析框架: analysis_v2

## 因子统计

- 总因子数: 754
- 文件数: 40

## 因子类别分布

| 类别 | 因子数 | 占比 |
|------|--------|------|
| ai_gen | 1 | 0.1% |
| financials | 86 | 11.4% |
| guosheng | 35 | 4.6% |
| intraday | 28 | 3.7% |
| macro | 1 | 0.1% |
| momentum | 32 | 4.2% |
| money_flow | 6 | 0.8% |
| news | 32 | 4.2% |
| northbound | 4 | 0.5% |
| other | 323 | 42.8% |
| risk | 15 | 2.0% |
| signal | 1 | 0.1% |
| style_growth | 3 | 0.4% |
| style_quality | 71 | 9.4% |
| style_value | 11 | 1.5% |
| technical | 59 | 7.8% |
| volatility | 21 | 2.8% |
| volume | 25 | 3.3% |

## 抽样计划

- 抽样方法: 分层随机抽样
- 抽样数量: 20 个因子
- 测试标的: 000001.XSHE
- 测试日期: 2024-11-29, 2024-11-22, 2024-11-15

## 抽样因子列表

| # | 因子名称 | 类别 | 源文件 |
|---|----------|------|--------|
| 1 | `VolumeSkewnessFactor` | intraday | intraday_price_volume.py |
| 2 | `AroonUp25Factor` | momentum | momentum.py |
| 3 | `MarketCapFactor` | style_value | style_value.py |
| 4 | `Alpha191_023` | other | qlib_alpha.py |
| 5 | `_YoYroeFactor` | guosheng | guosheng.py |
| 6 | `VDEAFactor` | news | sentiment.py |
| 7 | `GrossIncomeRatioFactor` | financials | financials.py |
| 8 | `EMAC12Factor` | technical | technical.py |
| 9 | `AiGenFactor` | ai_gen | ai_gen_factors.py |
| 10 | `CMF20Factor` | money_flow | money_flow.py |
| 11 | `TVSTD20Factor` | volume | volume.py |
| 12 | `ProfitabilityFactor` | risk | barra.py |
| 13 | `SignalStrengthFactor` | signal | signal_factors.py |
| 14 | `Skewness120RiskFactor` | volatility | risk.py |
| 15 | `AccountReceivableTurnoverDaysFactor` | style_quality | style_quality.py |
| 16 | `EarningsGrowthFactor` | style_growth | style_growth.py |
| 17 | `ShiborBetaFactor` | macro | macro.py |
| 18 | `NorthStockFlowFactor` | northbound | northbound.py |
| 19 | `VolatilityClusteringFactor` | intraday | intraday_autocorr.py |
| 20 | `ReturnAutocorrFactor` | intraday | intraday_autocorr.py |

## 因子文件统计

| 文件 | 代码行 | 注册因子 | 类数 | 依赖库 |
|------|--------|----------|------|--------|
| ai_gen_factors.py | 370 | 0 | 1 | pd |
| analyst.py | 133 | 0 | 2 | pd, np |
| barra.py | 1187 | 0 | 15 | pd, np |
| base.py | 1261 | 0 | 8 | pd, np, TA |
| candlestick.py | 214 | 0 | 6 | pd |
| custom.py | 523 | 0 | 5 | pd, np |
| events.py | 294 | 0 | 7 | pd |
| factory.py | 421 | 0 | 1 | pd, TA |
| financials.py | 4953 | 0 | 89 | pd, np |
| guosheng.py | 1834 | 0 | 55 | pd, np |
| industry.py | 429 | 0 | 1 | pd, np |
| intraday.py | 115 | 0 | 2 | pd, np |
| intraday_autocorr.py | 356 | 0 | 6 | pd, np |
| intraday_distribution.py | 244 | 0 | 4 | pd, np |
| intraday_pattern.py | 253 | 0 | 4 | pd, np |
| intraday_price_volume.py | 315 | 0 | 6 | pd |
| intraday_volatility.py | 342 | 0 | 6 | pd, np |
| macro.py | 708 | 0 | 6 | pd, np |
| macro_base.py | 184 | 0 | 2 | pd |
| momentum.py | 1021 | 0 | 25 | pd, np |
| money_flow.py | 205 | 0 | 6 | pd, np |
| news_factors.py | 465 | 0 | 14 | pd, np |
| news_sentiment_factor.py | 177 | 0 | 2 | pd, np |
| northbound.py | 182 | 0 | 4 | pd, np, TA |
| price_position.py | 223 | 0 | 6 | pd, np |
| qlib_alpha.py | 12741 | 0 | 292 | pd, np |
| qlib_factors.py | 488 | 0 | 1 | pd |
| return_derived.py | 250 | 0 | 7 | pd, np |
| risk.py | 1275 | 0 | 12 | pd, np |
| sentiment.py | 512 | 0 | 16 | pd, np |
| signal_factors.py | 253 | 0 | 1 | pd |
| size_derived.py | 128 | 0 | 2 | pd, np |
| style_growth.py | 192 | 0 | 3 | pd |
| style_quality.py | 3887 | 0 | 71 | pd, np |
| style_value.py | 575 | 0 | 11 | pd, np |
| technical.py | 1822 | 0 | 53 | pd, np |
| trend_efficiency.py | 222 | 0 | 3 | pd, np |
| volatility_extended.py | 361 | 0 | 9 | pd, np |
| volume.py | 746 | 0 | 23 | pd, np |
| volume_extended.py | 79 | 0 | 2 | pd |

## 抽样结果分析

本报告基于静态代码分析完成。实际因子计算验证需要安装依赖库后执行。

抽样因子覆盖了以下类别:
- **ai_gen**: AiGenFactor
- **financials**: GrossIncomeRatioFactor
- **guosheng**: _YoYroeFactor
- **intraday**: VolumeSkewnessFactor, VolatilityClusteringFactor, ReturnAutocorrFactor
- **macro**: ShiborBetaFactor
- **momentum**: AroonUp25Factor
- **money_flow**: CMF20Factor
- **news**: VDEAFactor
- **northbound**: NorthStockFlowFactor
- **other**: Alpha191_023
- **risk**: ProfitabilityFactor
- **signal**: SignalStrengthFactor
- **style_growth**: EarningsGrowthFactor
- **style_quality**: AccountReceivableTurnoverDaysFactor
- **style_value**: MarketCapFactor
- **technical**: EMAC12Factor
- **volatility**: Skewness120RiskFactor
- **volume**: TVSTD20Factor

## 验证注意事项

1. 静态分析仅检查因子注册情况，不执行实际计算
2. 完整验证需要安装: duckdb, pandas, numpy, scipy, talib 等依赖
3. 财务因子可能出现高 NaN 比例（正常现象）
4. 建议在 CI 环境中运行完整验证

## 后续步骤

1. 安装依赖: `uv sync --all-extras`
2. 执行因子计算验证（运行时）
3. 检查 NaN 比例、时间对齐、数值范围
4. 生成完整验证报告
