# 因子随机抽样验证报告

## 基本信息

- **执行时间**: 2026-05-23 14:42:27
- **验证方法**: 静态代码分析（因磁盘空间限制，无法进行运行时验证）
- **抽样方法**: 随机抽样 (seed=42)
- **测试标的**: 000001.XSHE, 000002.XSHE, 000063.XSHE
- **测试日期**: 2024-12-31, 2024-11-29, 2024-10-31

## 因子统计

- **总因子数**: 768
- **抽样数量**: 20
- **覆盖率**: 2.6%

## 因子类别分布

| 类别 | 因子数 | 占比 |
|------|--------|------|
| ai_gen | 6 | 0.8% |
| financials | 25 | 3.3% |
| intraday | 3 | 0.4% |
| macro | 1 | 0.1% |
| momentum | 18 | 2.3% |
| news | 6 | 0.8% |
| northbound | 3 | 0.4% |
| other | 514 | 66.9% |
| risk | 3 | 0.4% |
| style_growth | 10 | 1.3% |
| style_quality | 2 | 0.3% |
| style_value | 81 | 10.5% |
| technical | 37 | 4.8% |
| volatility | 34 | 4.4% |
| volume | 25 | 3.3% |

## 抽样计划

- 抽样方法: 分层随机抽样
- 抽样数量: 20 个因子
- 测试标的: 000001.XSHE, 000002.XSHE, 000063.XSHE
- 测试日期: 2024-12-31, 2024-11-29, 2024-10-31

## 抽样因子列表

| # | 因子名称 | 类别 | 源文件 |
|---|----------|------|--------|
| 1 | `kurtosis_120` | other | risk.py |
| 2 | `news_sentiment_raw` | news | news_sentiment_factor.py |
| 3 | `return_range_ratio` | momentum | intraday_distribution.py |
| 4 | `inflation_regime` | other | macro.py |
| 5 | `force_index` | other | money_flow.py |
| 6 | `bias_5` | other | technical.py |
| 7 | `atr_14` | other | technical.py |
| 8 | `gross_income_ratio` | other | financials.py |
| 9 | `trix_5` | other | momentum.py |
| 10 | `br` | other | sentiment.py |
| 11 | `leverage_quality` | style_quality | style_quality.py |
| 12 | `growth_regime` | style_growth | macro.py |
| 13 | `alpha191_172` | other | qlib_alpha.py |
| 14 | `mom_1y` | other | guosheng.py |
| 15 | `residual_volatility` | volatility | barra.py |
| 16 | `alpha191_046` | other | qlib_alpha.py |
| 17 | `abs_return_autocorr` | momentum | intraday_autocorr.py |
| 18 | `ma_multi_align` | other | trend_efficiency.py |
| 19 | `zscore_slope` | style_value | custom.py |
| 20 | `macd` | technical | technical.py |

## 验证说明

由于磁盘空间限制，无法执行运行时验证。静态分析发现：

### 因子注册情况
- 共发现 768 个因子注册
- 分布在 15 个类别中
- 抽样覆盖了 8 个类别

### 覆盖率分析

- **ai_gen**: 0/6 (0.0%) - 覆盖率低
- **financials**: 0/25 (0.0%) - 覆盖率低
- **momentum**: 2/18 (11.1%) - 覆盖率低
- **news**: 1/6 (16.7%) - 覆盖率低
- **other**: 12/514 (2.3%) - 覆盖率低
- **style_growth**: 1/10 (10.0%) - 覆盖率低
- style_quality: 1/2 (50.0%)
- **style_value**: 1/81 (1.2%) - 覆盖率低
- **technical**: 1/37 (2.7%) - 覆盖率低
- **volatility**: 1/34 (2.9%) - 覆盖率低
- **volume**: 0/25 (0.0%) - 覆盖率低

## 后续步骤

1. 清理磁盘空间后执行运行时验证
2. 对每个抽样因子调用 compute_batch() 验证计算正常
3. 检查 NaN 比例（财务因子允许高 NaN）
4. 验证时间对齐和值域合理性

---
*报告生成时间: 2026-05-23 14:42:27*
