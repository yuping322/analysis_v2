# 因子随机抽样验证报告

生成时间: 2026-05-21-1713
随机种子: 42
验证方法: 静态代码分析 (AST 解析)

## 执行环境

- Python: 3.10.12
- 工作目录: /sessions/zen-elegant-clarke/mnt/analysis_v2
- 分析框架: analysis_v2

## 因子统计概览

- 总因子类: 787
- 文件数: 57

## 因子类别分布

| 类别 | 因子数 | 占比 |
|------|--------|------|
| qlib | 293 | 37.2% |
| financials | 88 | 11.2% |
| style | 82 | 10.4% |
| other | 68 | 8.6% |
| guosheng | 55 | 7.0% |
| technical | 53 | 6.7% |
| news | 30 | 3.8% |
| volume | 30 | 3.8% |
| risk | 27 | 3.4% |
| momentum | 25 | 3.2% |
| intraday | 22 | 2.8% |
| macro | 14 | 1.8% |

## 抽样计划

- 抽样方法: 分层随机抽样（每个类别至少抽取 1 个）
- 抽样数量: 20 个因子
- 测试标的: 000001.XSHE
- 测试日期: 2024-11-29, 2024-11-22, 2024-11-15

## 抽样因子列表

| # | 因子名称 | 类别 | 源文件 | 检查结果 |
|---|----------|------|--------|----------|
| 1 | `ProfitMarginTTMFactor` | style | style_quality.py | ✓ 通过 |
| 2 | `NewsVolumeFactor` | news | news_factors.py | ✓ 通过 |
| 3 | `KDJFactor` | technical | technical.py | ✓ 通过 |
| 4 | `NetAssetsPerShareFactor` | financials | financials.py | ✓ 通过 |
| 5 | `_CurrentRatioFactor` | guosheng | guosheng.py | ✓ 通过 |
| 6 | `Alpha191_015` | qlib | qlib_alpha.py | ✓ 通过 |
| 7 | `Alpha191_134` | qlib | qlib_alpha.py | ✓ 通过 |
| 8 | `OCFTORevenueFactor` | financials | financials.py | ✓ 通过 |
| 9 | `IncTotalRevenueYOYFactor` | financials | financials.py | ✓ 通过 |
| 10 | `Alpha101_047` | qlib | qlib_alpha.py | ✓ 通过 |
| 11 | `ParkinsonVol20Factor` | other | volatility_extended.py | ✓ 通过 |
| 12 | `PBRatioFactor` | style | style_value.py | ✓ 通过 |
| 13 | `Alpha101_040` | qlib | qlib_alpha.py | ✓ 通过 |
| 14 | `PriceChange5Factor` | other | return_derived.py | ✓ 通过 |
| 15 | `Alpha191_092` | qlib | qlib_alpha.py | ✓ 通过 |
| 16 | `LiquidityRegimeFactor` | macro | macro.py | ✓ 通过 |
| 17 | `VOSCFactor` | volume | volume.py | ✓ 通过 |
| 18 | `_YoYOPProxy` | guosheng | guosheng.py | ✗ 问题 |
| 19 | `UpperShadowRatioFactor` | other | candlestick.py | ✓ 通过 |
| 20 | `PSRatioFactor` | style | style_value.py | ✓ 通过 |

## 发现的问题

- **P1** [_YoYOPProxy]: No compute method found (methods: {'__init__'})

共发现问题: 1 个 (P0 崩溃 0 个, P1 问题 1 个, P2 边界 0 个)

## 覆盖率分析

| 类别 | 已抽样 | 总数 | 覆盖率 |
|------|--------|------|--------|
| qlib | 5 | 293 | 1.7% |
| financials | 3 | 88 | 3.4% |
| style | 3 | 82 | 3.7% |
| other | 3 | 68 | 4.4% |
| guosheng | 2 | 55 | 3.6% |
| technical | 1 | 53 | 1.9% |
| news | 1 | 30 | 3.3% |
| volume | 1 | 30 | 3.3% |
| risk | 0 | 27 | 0.0% |
| momentum | 0 | 25 | 0.0% |
| intraday | 0 | 22 | 0.0% |
| macro | 1 | 14 | 7.1% |

## 注意事项

1. 本报告仅包含静态代码分析 (AST 解析)
2. 实际运行时验证需要安装依赖: duckdb, pandas, numpy, scipy, talib 等
3. 财务因子可能出现高 NaN 比例（正常现象）
4. MacroFactorBase 子类使用 `_compute_macro` 方法而非 `compute`
5. 部分因子依赖外部数据源 (akshare, tushare 等)

## 后续步骤

1. 安装依赖: `uv sync --all-extras`
2. 执行因子计算验证（运行时测试）
3. 检查: NaN 比例 (≤50%)、时间对齐、数值范围合理性
4. 生成完整运行时验证报告
