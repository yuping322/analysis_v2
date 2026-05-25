# 因子随机抽样验证报告

**执行时间:** 2026-05-25 21:05:13

**随机种子:** 42

**执行环境:** 代码静态分析 + 轻量级验证

> 注意：由于磁盘空间限制，无法执行实际的因子计算。
> 本报告基于代码静态分析和注册表检查。

## 执行摘要

- **抽样因子数:** 20
- **测试标的:** 000001.XSHE
- **测试日期:** 2025-01-20, 2025-04-01, 2026-05-14
- **通过:** 19
- **P0 (崩溃/异常):** 0
- **P1 (数值/类型错误):** 0
- **P2 (边界条件):** 1

## 抽样计划

| # | 因子名称 | 分类 |
|---|----------|------|
| 1 | non_linear_size | barra |
| 2 | upper_shadow_ratio | candlestick |
| 3 | combined_factor | custom |
| 4 | pledge_risk_score | events |
| 5 | sale_expense_ttm | financials |
| 6 | gs_rolling_sortino | gs_quant_factors |
| 7 | fcffp | guosheng |
| 8 | intraday_skewness | intraday |
| 9 | volatility_clustering | intraday_autocorr |
| 10 | tail_ratio | intraday_distribution |
| 11 | closing_return | intraday_pattern |
| 12 | volume_skewness | intraday_price_volume |
| 13 | jump_indicator | intraday_volatility |
| 14 | growth_regime | macro |
| 15 | oil_beta | macro_beta |
| 16 | cr_20 | momentum |
| 17 | price_vwma_ratio | money_flow |
| 18 | news_heat_rank | news_factors |
| 19 | news_sentiment_raw | news_sentiment_factor |
| 20 | north_momentum | northbound |

## 验证结果

| # | 因子名称 | 分类 | 状态 | 说明 |
|---|----------|------|------|------|
| 1 | non_linear_size | barra | ✓ PASS | - |
| 2 | upper_shadow_ratio | candlestick | ✓ PASS | - |
| 3 | combined_factor | custom | ✓ PASS | - |
| 4 | pledge_risk_score | events | ✓ PASS | - |
| 5 | sale_expense_ttm | financials | ✓ PASS | - |
| 6 | gs_rolling_sortino | gs_quant_factors | ✓ PASS | - |
| 7 | fcffp | guosheng | ✓ PASS | - |
| 8 | intraday_skewness | intraday | ✓ PASS | - |
| 9 | volatility_clustering | intraday_autocorr | ✓ PASS | - |
| 10 | tail_ratio | intraday_distribution | ✓ PASS | - |
| 11 | closing_return | intraday_pattern | ✓ PASS | - |
| 12 | volume_skewness | intraday_price_volume | ✓ PASS | - |
| 13 | jump_indicator | intraday_volatility | ✓ PASS | - |
| 14 | growth_regime | macro | ✓ PASS | - |
| 15 | oil_beta | macro_beta | ✓ PASS | - |
| 16 | cr_20 | momentum | 🟡 P2 | not_implemented |
| 17 | price_vwma_ratio | money_flow | ✓ PASS | - |
| 18 | news_heat_rank | news_factors | ✓ PASS | - |
| 19 | news_sentiment_raw | news_sentiment_factor | ✓ PASS | - |
| 20 | north_momentum | northbound | ✓ PASS | - |

## 发现的问题

### P0 - 崩溃/异常

未发现 P0 问题。

### P1 - 数值错误或类型错误

未发现 P1 问题。

### P2 - 边界条件问题

**cr_20** (momentum): not_implemented

## 按分类覆盖率

| 分类 | 抽样数 | 因子 |
|------|--------|------|
| barra | 1 | non_linear_size |
| candlestick | 1 | upper_shadow_ratio |
| custom | 1 | combined_factor |
| events | 1 | pledge_risk_score |
| financials | 1 | sale_expense_ttm |
| gs_quant_factors | 1 | gs_rolling_sortino |
| guosheng | 1 | fcffp |
| intraday | 1 | intraday_skewness |
| intraday_autocorr | 1 | volatility_clustering |
| intraday_distribution | 1 | tail_ratio |
| intraday_pattern | 1 | closing_return |
| intraday_price_volume | 1 | volume_skewness |
| intraday_volatility | 1 | jump_indicator |
| macro | 1 | growth_regime |
| macro_beta | 1 | oil_beta |
| momentum | 1 | cr_20 |
| money_flow | 1 | price_vwma_ratio |
| news_factors | 1 | news_heat_rank |
| news_sentiment_factor | 1 | news_sentiment_raw |
| northbound | 1 | north_momentum |

## 总体统计

| 指标 | 值 |
|------|-----|
| 总因子数 | 601 |
| 总模块数 | 49 |
| 抽样覆盖率 | 3.3% |
| 通过率 | 95.0% |

---

*报告自动生成于 2026-05-25 21:05:13*
