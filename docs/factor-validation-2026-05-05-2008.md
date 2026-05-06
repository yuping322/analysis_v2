# 因子随机抽样验证报告

**执行时间:** 2026-05-05T20:08:30.497167
**随机种子:** 42
**日期范围:** 2025-01-01 ~ 2026-04-25
**抽样方案:** 3 天 × 20 因子/天 = 60 个样本

## 摘要

| 指标 | 数值 |
|------|------|
| 总样本数 | 60 |
| 通过 | 45 (75.0%) |
| 警告 | 15 (25.0%) |
| 失败 | 0 (0.0%) |
| 通过率（含警告） | 100.0% |

### 交易日

- **2025-01-20**: 20 个因子, 0 个失败
- **2025-04-01**: 20 个因子, 0 个失败
- **2025-08-01**: 20 个因子, 0 个失败

### 分类别通过率

| 分类 | 总数 | 通过 | 警告 | 失败 | 通过率 |
|------|------|------|------|------|--------|
| ai_gen | 3 | 0 | 3 | 0 | 100.0% |
| analyst | 3 | 3 | 0 | 0 | 100.0% |
| barra | 3 | 3 | 0 | 0 | 100.0% |
| candlestick | 3 | 3 | 0 | 0 | 100.0% |
| custom | 3 | 3 | 0 | 0 | 100.0% |
| events | 3 | 2 | 1 | 0 | 100.0% |
| financial | 3 | 1 | 2 | 0 | 100.0% |
| growth | 3 | 0 | 3 | 0 | 100.0% |
| gs_quant | 3 | 3 | 0 | 0 | 100.0% |
| industry | 3 | 3 | 0 | 0 | 100.0% |
| intraday | 3 | 3 | 0 | 0 | 100.0% |
| macro | 3 | 0 | 3 | 0 | 100.0% |
| momentum | 3 | 3 | 0 | 0 | 100.0% |
| money_flow | 3 | 3 | 0 | 0 | 100.0% |
| multi_factor | 3 | 3 | 0 | 0 | 100.0% |
| northbound | 3 | 3 | 0 | 0 | 100.0% |
| price_position | 3 | 3 | 0 | 0 | 100.0% |
| quality | 3 | 0 | 3 | 0 | 100.0% |
| return_derived | 3 | 3 | 0 | 0 | 100.0% |
| risk_factors | 3 | 3 | 0 | 0 | 100.0% |

### 严重程度分布

| 级别 | 数量 | 含义 |
|------|------|------|
| P0 | 0 | 崩溃 - 计算抛出异常 |
| P1 | 0 | 数值错误 - 类型错误等 |
| P2 | 15 | 边界问题 - 高NaN、时间不对齐等 |
| none | 45 | 无问题 |

---

## 发现的问题

### P2 问题

| 因子 | 分类 | 描述 |
|------|------|------|
| ai_flow_regime_id | ai_gen | numerical issues: high_nan: 100.00% |
| np_parent_growth | growth | time misalignment: last date 2024-12-31, expected 2025-01-20 |
| shibor_beta | macro | numerical issues: moderate_nan: 74.68% |
| total_profit_to_cost_ratio | quality | time misalignment: last date 2024-12-31, expected 2025-01-20 |
| ai_foren_goodwill_risk | ai_gen | numerical issues: high_nan: 100.00% |
| shareholder_count_change | events | time misalignment: last date 2025-03-31, expected 2025-04-01 |
| net_operate_cashflow_growth_rate | financial | time misalignment: last date 2025-03-31, expected 2025-04-01 |
| np_parent_growth | growth | time misalignment: last date 2025-03-31, expected 2025-04-01 |
| shibor_beta | macro | numerical issues: moderate_nan: 74.68% |
| maximum_margin | quality | time misalignment: last date 2025-03-31, expected 2025-04-01 |
| ai_reg_state_id | ai_gen | numerical issues: high_nan: 100.00% |
| non_operating_net_profit_ttm | financial | time misalignment: last date 2025-06-30, expected 2025-08-01 |
| earnings_growth | growth | time misalignment: last date 2025-06-30, expected 2025-08-01 |
| shibor_beta | macro | numerical issues: moderate_nan: 74.68% |
| fixed_asset_ratio | quality | time misalignment: last date 2025-06-30, expected 2025-08-01 |

---

## 详细结果

### 日期: 2025-01-20

| 因子 | 分类 | 状态 | 严重程度 |
|------|------|------|----------|
| ai_flow_regime_id | ai_gen | warned | P2 |
| analyst_consensus_strength | analyst | passed | none |
| cumulative_range | barra | passed | none |
| upper_shadow_ratio | candlestick | passed | none |
| score | custom | passed | none |
| dividend_yield_trailing | events | passed | none |
| sales_to_price_ratio | financial | passed | none |
| np_parent_growth | growth | warned | P2 |
| gs_average_drawdown | gs_quant | passed | none |
| agriculture_forestry_fishery | industry | passed | none |
| bipower_variation | intraday | passed | none |
| shibor_beta | macro | warned | P2 |
| cci_20 | momentum | passed | none |
| price_vwma_ratio | money_flow | passed | none |
| combined_factor | multi_factor | passed | none |
| north_momentum | northbound | passed | none |
| percentile_60 | price_position | passed | none |
| total_profit_to_cost_ratio | quality | warned | P2 |
| price_change_1 | return_derived | passed | none |
| sharpe_ratio_120 | risk_factors | passed | none |

### 日期: 2025-04-01

| 因子 | 分类 | 状态 | 严重程度 |
|------|------|------|----------|
| ai_foren_goodwill_risk | ai_gen | warned | P2 |
| analyst_eps_growth | analyst | passed | none |
| size | barra | passed | none |
| body_ratio | candlestick | passed | none |
| score | custom | passed | none |
| shareholder_count_change | events | warned | P2 |
| net_operate_cashflow_growth_rate | financial | warned | P2 |
| np_parent_growth | growth | warned | P2 |
| gs_calmar_ratio | gs_quant | passed | none |
| communications | industry | passed | none |
| volume_kurtosis | intraday | passed | none |
| shibor_beta | macro | warned | P2 |
| bear_power | momentum | passed | none |
| cmf_20 | money_flow | passed | none |
| combined_factor | multi_factor | passed | none |
| north_flow_ratio | northbound | passed | none |
| distance_to_low_20 | price_position | passed | none |
| maximum_margin | quality | warned | P2 |
| price_change_5 | return_derived | passed | none |
| sharpe_ratio_20 | risk_factors | passed | none |

### 日期: 2025-08-01

| 因子 | 分类 | 状态 | 严重程度 |
|------|------|------|----------|
| ai_reg_state_id | ai_gen | warned | P2 |
| analyst_consensus_strength | analyst | passed | none |
| residual_volatility | barra | passed | none |
| high_low_ratio | candlestick | passed | none |
| zscore_slope | custom | passed | none |
| dividend_yield_trailing | events | passed | none |
| non_operating_net_profit_ttm | financial | warned | P2 |
| earnings_growth | growth | warned | P2 |
| gs_rolling_sharpe | gs_quant | passed | none |
| environmental_protection | industry | passed | none |
| vwap_deviation | intraday | passed | none |
| shibor_beta | macro | warned | P2 |
| price_3m | momentum | passed | none |
| force_index | money_flow | passed | none |
| combined_factor | multi_factor | passed | none |
| north_flow_ratio | northbound | passed | none |
| percentile_60 | price_position | passed | none |
| fixed_asset_ratio | quality | warned | P2 |
| reversal_10 | return_derived | passed | none |
| sharpe_ratio_20 | risk_factors | passed | none |

---

*报告自动生成*
*随机种子: 42 - 结果可复现*
