# Factor Random Sample Validation Report

**Generated**: 2026-05-28 20:06:58
**Random Seed**: 42
**Test Symbol**: 000001.XSHE
**Test Dates**: ['2024-12-13', '2024-10-15', '2024-06-28']

## Note

> ⚠️ 由于磁盘空间限制，此版本报告仅包含因子解析和抽样计划，
> 不包含实际因子计算验证。

## Execution Summary

| Metric | Value |
|--------|-------|
| Total Registered Factors | 766 |
| Sampled Factors | 20 |
| Categories | 35 |

## Factor File Statistics

| File | Category | Factor Count |
|------|----------|--------------|
| qlib_alpha.py | qlib alpha | 292 |
| financials.py | financials | 83 |
| style_quality.py | style quality | 67 |
| guosheng.py | guosheng | 57 |
| technical.py | technical | 53 |
| momentum.py | momentum | 25 |
| volume.py | volume | 23 |
| barra.py | barra | 15 |
| sentiment.py | sentiment | 14 |
| news_factors.py | news factors | 14 |
| risk.py | risk | 12 |
| style_value.py | style value | 11 |
| volatility_extended.py | volatility extended | 9 |
| return_derived.py | return derived | 7 |
| events.py | events | 7 |
| ... | ... | ... |

## Category Coverage

| Category | Total | Sampled | Coverage |
|----------|-------|---------|----------|
| qlib alpha | 292 | 3 | 1% |
| financials | 83 | 1 | 1% |
| style quality | 67 | 0 | 0% |
| guosheng | 56 | 1 | 2% |
| technical | 52 | 1 | 2% |
| momentum | 25 | 1 | 4% |
| volume | 23 | 0 | 0% |
| barra | 15 | 0 | 0% |
| news factors | 14 | 1 | 7% |
| sentiment | 14 | 1 | 7% |
| risk | 12 | 0 | 0% |
| style value | 11 | 0 | 0% |
| volatility extended | 9 | 1 | 11% |
| return derived | 7 | 1 | 14% |
| events | 7 | 1 | 14% |
| volatility | 6 | 1 | 17% |
| candlestick | 6 | 1 | 17% |
| macro | 6 | 0 | 0% |
| autocorr | 6 | 0 | 0% |
| price position | 6 | 0 | 0% |
| price volume | 6 | 1 | 17% |
| money flow | 6 | 0 | 0% |
| custom | 5 | 0 | 0% |
| pattern | 4 | 1 | 25% |
| distribution | 4 | 1 | 25% |
| northbound | 4 | 1 | 25% |
| trend efficiency | 3 | 0 | 0% |
| style growth | 3 | 1 | 33% |
| gs quant factors | 2 | 0 | 0% |
| news sentiment factor | 2 | 0 | 0% |
| volume extended | 2 | 0 | 0% |
| base | 2 | 1 | 50% |
| intraday | 2 | 0 | 0% |
| size derived | 2 | 0 | 0% |
| analyst | 2 | 0 | 0% |

## Sampled Factors (Detailed)

| # | Factor | Category | Complexity | Test Dates |
|---|--------|----------|------------|------------|
| 1 | `alpha101_043` | qlib alpha | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 2 | `alpha191_015` | qlib alpha | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 3 | `lower_shadow_ratio` | candlestick | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 4 | `a_arbr` | sentiment | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 5 | `north_net_inflow` | northbound | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 6 | `my_factor` | base | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 7 | `volatility_120` | volatility extended | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 8 | `current_liab_ratio` | guosheng | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 9 | `vwap_deviation` | price volume | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 10 | `intraday_kurtosis` | distribution | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 11 | `single_day_vpt_12` | momentum | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 12 | `alpha191_147` | qlib alpha | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 13 | `roc_20` | technical | low | 2024-12-13, 2024-10-15, 2024-06-28 |
| 14 | `reversal_10` | return derived | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 15 | `audit_opinion_score` | events | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 16 | `ebit` | financials | high | 2024-12-13, 2024-10-15, 2024-06-28 |
| 17 | `np_parent_growth` | style growth | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 18 | `jump_indicator` | volatility | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 19 | `insider_net_ratio` | news factors | medium | 2024-12-13, 2024-10-15, 2024-06-28 |
| 20 | `intraday_reversal` | pattern | medium | 2024-12-13, 2024-10-15, 2024-06-28 |

## Validation Plan

对于每个抽样因子，计划验证以下内容：

### 1. P0 - Crash/Exception
- 因子 compute() 不抛出未捕获异常
- 因子初始化正常

### 2. P1 - Type/Numeric Error
- 返回类型正确 (pandas.Series 或 DataFrame)
- 值域合理（如 RSI 在 0-100 之间）
- 无 Inf 或极端值

### 3. P2 - Boundary/Warning
- NaN 比例不超过 50%（财务因子除外）
- 索引为日期类型且时间对齐正确
- 数据长度合理

## Test Environment

- **Symbol**: 000001.XSHE
- **Dates**: ['2024-12-13', '2024-10-15', '2024-06-28']
- **Sample Size**: 20
- **Sampling Method**: Stratified random (seed=42)

## Risk Assessment

Based on factor category analysis:

| Risk Level | Categories | Notes |
|------------|------------|-------|
| High | financials, barra, macro | 依赖外部数据源，可能缺失 |
| Medium | gs_quant_factors, sentiment, money_flow | 可能有数据延迟 |
| Low | technical, technical_talib, momentum | 通常稳定 |

## High Priority Factors for Validation

以下因子建议优先验证：

1. **财务因子** (financials.py): 依赖财务报表，可能缺失
2. **Barra因子** (barra.py): 需要历史风格数据
3. **宏观因子** (macro.py): 依赖宏观数据库

---
*Report auto-generated: 2026-05-28-2006*
*Note: Full validation requires adequate disk space for package installation*
