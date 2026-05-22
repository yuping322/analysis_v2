# 因子随机抽样验证报告

生成时间: 2026-05-21-1712
随机种子: 42
验证方法: 静态代码分析

## 执行环境

- Python: 3.10.12
- 工作目录: /sessions/zen-elegant-clarke/mnt/analysis_v2
- 分析框架: analysis_v2

## 因子统计

- 总因子类: 787
- 文件数: 57

## 因子类别分布

| 类别 | 因子数 | 占比 |
|------|--------|------|
| financials | 88 | 11.2% |
| intraday | 22 | 2.8% |
| macro | 14 | 1.8% |
| momentum | 25 | 3.2% |
| news | 30 | 3.8% |
| other | 138 | 17.5% |
| qlib | 293 | 37.2% |
| risk | 12 | 1.5% |
| style | 82 | 10.4% |
| technical | 53 | 6.7% |
| volume | 30 | 3.8% |

## 抽样计划

- 抽样方法: 分层随机抽样
- 抽样数量: 20 个因子
- 测试标的: 000001.XSHE
- 测试日期: 2024-11-29, 2024-11-22, 2024-11-15

## 抽样因子列表

| # | 因子名称 | 源文件 | 静态检查 |
|---|----------|--------|----------|
| 1 | `VolumeKurtosisFactor` | intraday_price_volume.py | ✓ 通过 |
| 2 | `DSRIFactor` | style_quality.py | ✓ 通过 |
| 3 | `NewsSentimentFactor` | news_sentiment_factor.py | ✓ 通过 |
| 4 | `VROC6Factor` | volume.py | ✓ 通过 |
| 5 | `InventoryTurnoverFactor` | financials.py | ✓ 通过 |
| 6 | `Alpha191_013` | qlib_alpha.py | ✓ 通过 |
| 7 | `EMA20Factor` | technical.py | ✓ 通过 |
| 8 | `CyclePhaseFactor` | macro.py | ✗ 问题 |
| 9 | `DownsideRiskFactor` | volatility_extended.py | ✓ 通过 |
| 10 | `Plrc6Factor` | momentum.py | ✓ 通过 |
| 11 | `SingleDayVPT6Factor` | momentum.py | ✓ 通过 |
| 12 | `Alpha191_168` | qlib_alpha.py | ✓ 通过 |
| 13 | `_GsIVolFactor` | guosheng.py | ✓ 通过 |
| 14 | `BetaFactor` | barra.py | ✓ 通过 |
| 15 | `Alpha191_042` | qlib_alpha.py | ✓ 通过 |
| 16 | `AbsReturnAutocorrFactor` | intraday_autocorr.py | ✓ 通过 |
| 17 | `MAMultiAlignFactor` | trend_efficiency.py | ✓ 通过 |
| 18 | `CombinedFactor` | custom.py | ✓ 通过 |
| 19 | `KDJFactor` | technical.py | ✓ 通过 |
| 20 | `VolRatioFactor` | technical.py | ✓ 通过 |

## 问题汇总

- **P1** [CyclePhaseFactor]: 缺少 compute 方法

共发现 1 个问题。

## 验证注意事项

1. 本报告仅包含静态代码分析
2. 实际运行时验证需要安装: duckdb, pandas, numpy, scipy 等依赖
3. 财务因子可能出现高 NaN 比例（正常现象）
4. 建议在 CI 环境中运行完整运行时验证

## 后续步骤

1. 安装依赖: `uv sync --all-extras`
2. 执行因子计算验证（运行时）
3. 检查 NaN 比例、时间对齐、数值范围
4. 生成完整验证报告
