# Factor Random Sampling Validation Report

Generated: 2026-04-29 14:44:13
Environment: /tmp/analysis_repo

## Executive Summary

- Random seed: 42
- Test symbol: 000001.XSHE
- Test dates: ['2025-04-01', '2025-01-20', '2025-08-01']
- Sampled factors: 20
- Total runs: 3 days x 20 factors = 60

## Validation Results

| Status | Count | Pct |
|--------|-------|-----|
| PASS | 57 | 95.0% |
| P0 (crash) | 0 | 0.0% |
| P1 (error) | 0 | 0.0% |
| P2 (warning) | 3 | 5.0% |

## Factor Category Coverage

| Category | Count |
|----------|-------|
| alpha101 | 101 |
| alpha191 | 191 |
| analyst | 2 |
| barra | 13 |
| candlestick | 6 |
| custom | 3 |
| events | 2 |
| financial | 85 |
| growth | 3 |
| gs_quant | 25 |
| industry | 28 |
| intraday | 27 |
| macro | 1 |
| momentum | 26 |
| money_flow | 6 |
| multi_factor | 1 |
| northbound | 4 |
| price_position | 6 |
| qlib | 163 |
| quality | 70 |
| return_derived | 7 |
| risk_factors | 12 |
| sentiment | 14 |
| technical | 45 |
| trend_efficiency | 3 |
| valuation | 11 |
| volatility | 9 |
| volume | 25 |

## Issues Found

### P0 - Crash/Exception (0)


### P1 - Numerical/Type Error (0)


### P2 - Boundary Condition (3)

- **analyst_eps_growth** (2025-04-01): Index not DatetimeIndex: RangeIndex
- **analyst_eps_growth** (2025-01-20): Index not DatetimeIndex: RangeIndex
- **analyst_eps_growth** (2025-08-01): Index not DatetimeIndex: RangeIndex

## Detailed Results

| Factor | Status | NaN% | Range |
|--------|--------|------|-------|
| vol_5 | PASS | 1.6% | [4005749.00, 12471498.00] |
| alpha191_001 | PASS | 0.0% | [-0.64, 1.06] |
| sharpe_ratio_20 | PASS | 8.0% | [-8.62, 5.49] |
| atr_norm | PASS | 5.2% | [0.02, 0.04] |
| beta | PASS | 0.4% | [-1.09, 6.96] |
| body_ratio | PASS | 0.0% | [-1.00, 0.67] |
| ar | PASS | 10.0% | [76.12, 131.26] |
| gs_sharpe_ratio | PASS | 0.0% | [-0.83, -0.83] |
| np_parent_growth | PASS | 7.8% | [-0.09, 0.19] |
| shareholder_count_change | PASS | 0.0% | [-0.73, 0.43] |
| log_return_1 | PASS | 0.4% | [-0.01, 0.01] |
| factor_momentum | PASS | 16.7% | [-0.59, 1.19] |
| percentile_20 | PASS | 7.6% | [0.00, 1.00] |
| ACCA | PASS | 7.8% | [-0.30, -0.24] |
| agriculture_forestry_fishery | PASS | 0.0% | [1.00, 1.00] |
| analyst_eps_growth | P2 | nan% | N/A |
| combined_factor | PASS | 0.0% | [4.73, 33.35] |
| cmf_20 | PASS | 7.6% | [-0.29, 0.14] |
| alpha101_001 | PASS | 0.0% | [-0.37, 0.40] |
| north_net_inflow | PASS | 0.1% | [-249350146.00, 288284085.00] |

## Methodology

- Data source: MockDataSource
- Test symbol: 000001.XSHE
- NaN threshold: 50% (financial factors exempt)
