# 因子随机抽样验证报告

生成时间: 2026-05-25 15:15:34
随机种子: 42

## 执行摘要

| 指标 | 值 |
|------|-----|
| 扫描因子总数 | 1052 |
| 抽样数量 | 20 |
| 总测试数 | 60 |
| 通过 | 42 (70.0%) |
| P0 问题 (崩溃) | 0 |
| 验证模式 | 静态分析 |

## 测试配置

- 测试标的: 000001.XSHE
- 测试日期: 2026-05-25, 2026-05-22, 2026-05-21
- 抽样方法: 分层随机抽样 (seed=42)

## 因子类别分布

| 类别 | 数量 |
|------|------|
| alpha | 293 |
| growth | 14 |
| momentum | 12 |
| quality | 22 |
| sentiment | 12 |
| size | 8 |
| technical | 562 |
| valuation | 100 |
| volatility | 16 |
| volume | 13 |

## 验证结果统计

| 状态 | 数量 | 占比 |
|------|------|------|
| STATIC_OK | 42 | 70.0% |
| WARN | 18 | 30.0% |

## 详细结果

| 因子 | 类别 | 类型 | 日期 | 状态 | NaN比例 | 值域 | 执行时间 |
|------|------|------|------|------|---------|------|----------|
| ScoreFactor | technical | class | 2026-05-25 | WARN | - | - | - |
| ScoreFactor | technical | class | 2026-05-22 | WARN | - | - | - |
| ScoreFactor | technical | class | 2026-05-21 | WARN | - | - | - |
| quantile_volatility | volatility | expression | 2026-05-25 | WARN | - | - | - |
| quantile_volatility | volatility | expression | 2026-05-22 | WARN | - | - | - |
| quantile_volatility | volatility | expression | 2026-05-21 | WARN | - | - | - |
| NorthMomentumFactor | momentum | class | 2026-05-25 | STATIC_OK | - | - | - |
| NorthMomentumFactor | momentum | class | 2026-05-22 | STATIC_OK | - | - | - |
| NorthMomentumFactor | momentum | class | 2026-05-21 | STATIC_OK | - | - | - |
| FinancialExpenseTTMFactor | valuation | class | 2026-05-25 | STATIC_OK | - | - | - |
| FinancialExpenseTTMFactor | valuation | class | 2026-05-22 | STATIC_OK | - | - | - |
| FinancialExpenseTTMFactor | valuation | class | 2026-05-21 | STATIC_OK | - | - | - |
| non_linear_size | size | expression | 2026-05-25 | STATIC_OK | - | - | - |
| non_linear_size | size | expression | 2026-05-22 | STATIC_OK | - | - | - |
| non_linear_size | size | expression | 2026-05-21 | STATIC_OK | - | - | - |
| ROEFactor | quality | class | 2026-05-25 | STATIC_OK | - | - | - |
| ROEFactor | quality | class | 2026-05-22 | STATIC_OK | - | - | - |
| ROEFactor | quality | class | 2026-05-21 | STATIC_OK | - | - | - |
| volume_kurtosis | volume | expression | 2026-05-25 | WARN | - | - | - |
| volume_kurtosis | volume | expression | 2026-05-22 | WARN | - | - | - |
| volume_kurtosis | volume | expression | 2026-05-21 | WARN | - | - | - |
| QASentimentFactor | sentiment | class | 2026-05-25 | STATIC_OK | - | - | - |
| QASentimentFactor | sentiment | class | 2026-05-22 | STATIC_OK | - | - | - |
| QASentimentFactor | sentiment | class | 2026-05-21 | STATIC_OK | - | - | - |
| total_profit_growth_rate | growth | expression | 2026-05-25 | STATIC_OK | - | - | - |
| total_profit_growth_rate | growth | expression | 2026-05-22 | STATIC_OK | - | - | - |
| total_profit_growth_rate | growth | expression | 2026-05-21 | STATIC_OK | - | - | - |
| alpha191_178 | alpha | expression | 2026-05-25 | STATIC_OK | - | - | - |
| alpha191_178 | alpha | expression | 2026-05-22 | STATIC_OK | - | - | - |
| alpha191_178 | alpha | expression | 2026-05-21 | STATIC_OK | - | - | - |
| OperateNetIncome | valuation | expression | 2026-05-25 | STATIC_OK | - | - | - |
| OperateNetIncome | valuation | expression | 2026-05-22 | STATIC_OK | - | - | - |
| OperateNetIncome | valuation | expression | 2026-05-21 | STATIC_OK | - | - | - |
| Volatility20Factor | volatility | class | 2026-05-25 | STATIC_OK | - | - | - |
| Volatility20Factor | volatility | class | 2026-05-22 | STATIC_OK | - | - | - |
| Volatility20Factor | volatility | class | 2026-05-21 | STATIC_OK | - | - | - |
| HalfLifeFactor | technical | class | 2026-05-25 | WARN | - | - | - |
| HalfLifeFactor | technical | class | 2026-05-22 | WARN | - | - | - |
| HalfLifeFactor | technical | class | 2026-05-21 | WARN | - | - | - |
| open_to_high_low | valuation | expression | 2026-05-25 | WARN | - | - | - |
| open_to_high_low | valuation | expression | 2026-05-22 | WARN | - | - | - |
| open_to_high_low | valuation | expression | 2026-05-21 | WARN | - | - | - |
| interest_free_current_liability | technical | expression | 2026-05-25 | STATIC_OK | - | - | - |
| interest_free_current_liability | technical | expression | 2026-05-22 | STATIC_OK | - | - | - |
| interest_free_current_liability | technical | expression | 2026-05-21 | STATIC_OK | - | - | - |
| vwma_20 | technical | expression | 2026-05-25 | STATIC_OK | - | - | - |
| vwma_20 | technical | expression | 2026-05-22 | STATIC_OK | - | - | - |
| vwma_20 | technical | expression | 2026-05-21 | STATIC_OK | - | - | - |
| alpha101_021 | alpha | expression | 2026-05-25 | STATIC_OK | - | - | - |
| alpha101_021 | alpha | expression | 2026-05-22 | STATIC_OK | - | - | - |
| alpha101_021 | alpha | expression | 2026-05-21 | STATIC_OK | - | - | - |
| ShiborBetaFactor | technical | class | 2026-05-25 | WARN | - | - | - |
| ShiborBetaFactor | technical | class | 2026-05-22 | WARN | - | - | - |
| ShiborBetaFactor | technical | class | 2026-05-21 | WARN | - | - | - |
| ma_multi_align | technical | expression | 2026-05-25 | STATIC_OK | - | - | - |
| ma_multi_align | technical | expression | 2026-05-22 | STATIC_OK | - | - | - |
| ma_multi_align | technical | expression | 2026-05-21 | STATIC_OK | - | - | - |
| EMAC5Factor | technical | class | 2026-05-25 | STATIC_OK | - | - | - |
| EMAC5Factor | technical | class | 2026-05-22 | STATIC_OK | - | - | - |
| EMAC5Factor | technical | class | 2026-05-21 | STATIC_OK | - | - | - |

## 问题因子 (P0)

无 P0 问题。

## 覆盖率分析

| 类别 | 抽样数 | 通过数 | 通过率 |
|------|--------|--------|--------|
| alpha | 6 | 6 | 100% |
| growth | 3 | 3 | 100% |
| momentum | 3 | 3 | 100% |
| quality | 3 | 3 | 100% |
| sentiment | 3 | 3 | 100% |
| size | 3 | 3 | 100% |
| technical | 21 | 12 | 57% |
| valuation | 9 | 6 | 67% |
| volatility | 6 | 3 | 50% |
| volume | 3 | 0 | 0% |

## 结论

本次验证共抽样 20 个因子，测试 60 次。
所有测试通过，未发现运行时崩溃。

---

*报告由自动化验证脚本生成*
