# Factor Random Sampling Validation Report

**Execution Time**: 2026-05-05T17:16:31.331809
**Random Seed**: 42
**Date Range**: 2025-01-01 ~ 2026-04-25
**Sampling Plan**: 3 trading days x 20 factors/day = 60 total
**Test Symbol**: 000001.XSHE
**History Length**: 120 trading days

---

## 1. Sampling Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 60 |
| Passed | 48 (80.0%) |
| Warned | 12 (20.0%) |
| Failed | 0 (0.0%) |
| Pass Rate (incl. warnings) | 100.0% |

### 1.1 Trading Day Distribution

- **2025-01-20**: 20 factors, 0 failed
- **2025-04-01**: 20 factors, 0 failed
- **2025-08-01**: 20 factors, 0 failed

### 1.2 Category Pass Rates

| Category | Total | Pass | Warn | Fail | Pass Rate |
|----------|-------|------|------|------|-----------|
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
| macro | 3 | 3 | 0 | 0 | 100.0% |
| momentum | 3 | 3 | 0 | 0 | 100.0% |
| money_flow | 3 | 3 | 0 | 0 | 100.0% |
| multi_factor | 3 | 3 | 0 | 0 | 100.0% |
| northbound | 3 | 3 | 0 | 0 | 100.0% |
| price_position | 3 | 3 | 0 | 0 | 100.0% |
| quality | 3 | 0 | 3 | 0 | 100.0% |
| return_derived | 3 | 3 | 0 | 0 | 100.0% |
| risk_factors | 3 | 3 | 0 | 0 | 100.0% |

### 1.3 Severity Distribution

| Level | Count | Meaning |
|-------|-------|---------|
| P0 | 0 | Crash - computation throws exception |
| P1 | 0 | Numerical error - wrong type, etc. |
| P2 | 12 | Boundary issues - high NaN, time alignment, etc. |
| none | 48 | No issues |

---

## 2. Issues Found

### P0 - Crash/Exception (0)

No P0 issues

### P1 - Numerical Error (0)

No P1 issues

### P2 - Boundary Issue (12)

| Factor | Category | Description |
|--------|----------|-------------|
| ai_flow_regime_id | ai_gen | numerical issues: high_nan (100.00%) |
| np_parent_growth | growth | time misalignment: last date 2024-12-31, expected 2025-01-20 |
| total_profit_to_cost_ratio | quality | time misalignment: last date 2024-12-31, expected 2025-01-20 |
| ai_foren_goodwill_risk | ai_gen | numerical issues: high_nan (100.00%) |
| shareholder_count_change | events | time misalignment: last date 2025-03-31, expected 2025-04-01 |
| net_operate_cashflow_growth_rate | financial | time misalignment: last date 2025-03-31, expected 2025-04-01 |
| np_parent_growth | growth | time misalignment: last date 2025-03-31, expected 2025-04-01 |
| maximum_margin | quality | time misalignment: last date 2025-03-31, expected 2025-04-01 |
| ai_reg_state_id | ai_gen | numerical issues: high_nan (100.00%) |
| non_operating_net_profit_ttm | financial | time misalignment: last date 2025-06-30, expected 2025-08-01 |
| earnings_growth | growth | time misalignment: last date 2025-06-30, expected 2025-08-01 |
| fixed_asset_ratio | quality | time misalignment: last date 2025-06-30, expected 2025-08-01 |

---

## 3. Detailed Results

### Day: 2025-01-20

| Factor | Category | Status | Severity |
|--------|----------|--------|----------|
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
| shibor_beta | macro | passed | none |
| cci_20 | momentum | passed | none |
| price_vwma_ratio | money_flow | passed | none |
| combined_factor | multi_factor | passed | none |
| north_momentum | northbound | passed | none |
| percentile_60 | price_position | passed | none |
| total_profit_to_cost_ratio | quality | warned | P2 |
| price_change_1 | return_derived | passed | none |
| sharpe_ratio_120 | risk_factors | passed | none |

### Day: 2025-04-01

| Factor | Category | Status | Severity |
|--------|----------|--------|----------|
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
| shibor_beta | macro | passed | none |
| bear_power | momentum | passed | none |
| cmf_20 | money_flow | passed | none |
| combined_factor | multi_factor | passed | none |
| north_flow_ratio | northbound | passed | none |
| distance_to_low_20 | price_position | passed | none |
| maximum_margin | quality | warned | P2 |
| price_change_5 | return_derived | passed | none |
| sharpe_ratio_20 | risk_factors | passed | none |

### Day: 2025-08-01

| Factor | Category | Status | Severity |
|--------|----------|--------|----------|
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
| shibor_beta | macro | passed | none |
| price_3m | momentum | passed | none |
| force_index | money_flow | passed | none |
| combined_factor | multi_factor | passed | none |
| north_flow_ratio | northbound | passed | none |
| percentile_60 | price_position | passed | none |
| fixed_asset_ratio | quality | warned | P2 |
| reversal_10 | return_derived | passed | none |
| sharpe_ratio_20 | risk_factors | passed | none |

---

*Report generated automatically by factor validation script*
*Random seed: 42 - results are reproducible*
