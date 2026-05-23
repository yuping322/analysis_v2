# 因子随机抽样验证报告

生成时间: 2026-05-22-2112
随机种子: 42
验证方法: 静态分析（不执行运行时导入）

## 执行环境

- Python: 3.10.12
- 工作目录: /sessions/relaxed-amazing-hopper/mnt/analysis_v2
- 分析框架: analysis_v2

## 因子统计

- 总因子数: 751
- 文件数: 41

## 因子类别分布

| 类别 | 因子数 | 占比 |
|------|--------|------|
| ai_gen | 1 | 0.1% |
| financials | 81 | 10.8% |
| gs_quant | 2 | 0.3% |
| guosheng | 38 | 5.1% |
| intraday | 28 | 3.7% |
| macro | 1 | 0.1% |
| momentum | 32 | 4.3% |
| money_flow | 6 | 0.8% |
| news | 30 | 4.0% |
| northbound | 4 | 0.5% |
| other | 323 | 43.0% |
| risk | 15 | 2.0% |
| signal | 1 | 0.1% |
| style_growth | 3 | 0.4% |
| style_quality | 70 | 9.3% |
| style_value | 11 | 1.5% |
| technical | 59 | 7.9% |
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
| 5 | `_YoYopQFactor` | guosheng | guosheng.py |
| 6 | `PSYFactor` | news | sentiment.py |
| 7 | `GrossIncomeRatioFactor` | financials | financials.py |
| 8 | `GSRollingSharpeFactor` | gs_quant | gs_quant_factors.py |
| 9 | `BIAS24Factor` | technical | technical.py |
| 10 | `AiGenFactor` | ai_gen | ai_gen_factors.py |
| 11 | `OBVSlopeFactor` | money_flow | money_flow.py |
| 12 | `VOSCFactor` | volume | volume.py |
| 13 | `RawBetaFactor` | risk | barra.py |
| 14 | `SignalStrengthFactor` | signal | signal_factors.py |
| 15 | `Kurtosis20RiskFactor` | volatility | risk.py |
| 16 | `OperatingProfitRatioFactor` | style_quality | style_quality.py |
| 17 | `NpParentGrowthFactor` | style_growth | style_growth.py |
| 18 | `ShiborBetaFactor` | macro | macro.py |
| 19 | `NorthNetInflowFactor` | northbound | northbound.py |
| 20 | `AmihudIlliquidityFactor` | intraday | intraday_price_volume.py |

## 因子文件统计

| 文件 | 代码行 | 注册因子 | 类数 | 依赖库 |
|------|--------|----------|------|--------|
| ai_gen_factors.py | 377 | 0 | 1 | pd |
| analyst.py | 219 | 0 | 2 | pd, np |
| barra.py | 1512 | 0 | 15 | pd, np, TA |
| base.py | 1361 | 0 | 8 | pd, np, TA |
| candlestick.py | 214 | 0 | 6 | pd |
| custom.py | 625 | 0 | 5 | pd, np |
| events.py | 509 | 0 | 7 | pd, np |
| factory.py | 427 | 0 | 1 | pd, TA |
| financials.py | 7297 | 0 | 84 | pd, np |
| gs_quant_factors.py | 816 | 0 | 2 | pd, np |
| guosheng.py | 2082 | 0 | 58 | pd, np |
| industry.py | 444 | 0 | 1 | pd, np |
| intraday.py | 115 | 0 | 2 | pd, np |
| intraday_autocorr.py | 356 | 0 | 6 | pd, np |
| intraday_distribution.py | 244 | 0 | 4 | pd, np |
| intraday_pattern.py | 253 | 0 | 4 | pd, np |
| intraday_price_volume.py | 315 | 0 | 6 | pd |
| intraday_volatility.py | 342 | 0 | 6 | pd, np |
| macro.py | 753 | 0 | 6 | pd, np |
| macro_base.py | 184 | 0 | 2 | pd |
| momentum.py | 1021 | 0 | 25 | pd, np |
| money_flow.py | 205 | 0 | 6 | pd, np |
| news_factors.py | 864 | 0 | 14 | pd, np |
| news_sentiment_factor.py | 177 | 0 | 2 | pd, np |
| northbound.py | 294 | 0 | 4 | pd, np, TA |
| price_position.py | 223 | 0 | 6 | pd, np |
| qlib_alpha.py | 12739 | 0 | 292 | pd, np |
| qlib_factors.py | 506 | 0 | 1 | pd |
| return_derived.py | 250 | 0 | 7 | pd, np |
| risk.py | 1528 | 0 | 12 | pd, np |
| sentiment.py | 810 | 0 | 14 | pd, np |
| signal_factors.py | 253 | 0 | 1 | pd |
| size_derived.py | 128 | 0 | 2 | pd, np |
| style_growth.py | 256 | 0 | 3 | pd |
| style_quality.py | 5844 | 0 | 70 | pd, np |
| style_value.py | 847 | 0 | 11 | pd, np |
| technical.py | 2019 | 0 | 53 | pd, np |
| trend_efficiency.py | 223 | 0 | 3 | pd, np |
| volatility_extended.py | 391 | 0 | 9 | pd, np |
| volume.py | 746 | 0 | 23 | pd, np |
| volume_extended.py | 79 | 0 | 2 | pd |

## 抽样结果分析

本报告基于静态代码分析完成。实际因子计算验证需要安装依赖库后执行。

抽样因子覆盖了以下类别:
- **ai_gen**: AiGenFactor
- **financials**: GrossIncomeRatioFactor
- **gs_quant**: GSRollingSharpeFactor
- **guosheng**: _YoYopQFactor
- **intraday**: VolumeSkewnessFactor, AmihudIlliquidityFactor
- **macro**: ShiborBetaFactor
- **momentum**: AroonUp25Factor
- **money_flow**: OBVSlopeFactor
- **news**: PSYFactor
- **northbound**: NorthNetInflowFactor
- **other**: Alpha191_023
- **risk**: RawBetaFactor
- **signal**: SignalStrengthFactor
- **style_growth**: NpParentGrowthFactor
- **style_quality**: OperatingProfitRatioFactor
- **style_value**: MarketCapFactor
- **technical**: BIAS24Factor
- **volatility**: Kurtosis20RiskFactor
- **volume**: VOSCFactor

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
