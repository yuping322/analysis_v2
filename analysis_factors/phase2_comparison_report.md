# Phase 2: Factor Alignment Comparison Report

**Date:** 2024-06-04  
**Common stocks compared (after symbol normalization):** 923  

## Overall Summary

| Metric | Value |
|---|---|
| Total factor pairs compared | 68 |
| Matched (≥90% within 1% tolerance) | 0 |
| Differ significantly | 7 |
| Missing in commercial CSV | 12 |
| Missing in our parquet (column not found) | 16 |
| Our values all NaN (not computed) | 33 |
| No overlapping valid data | 0 |
| **Effective comparison rate** | **0.0%** (0/7) |

## Detailed Factor Comparison

### A. Factors with Valid Comparison Data

| # | Our Factor | Commercial | Status | N Stocks | Match% | AvgRelDiff% | StdRelDiff% |
|---|---|---|---|---|---|---|---|
| 1 | roc_6 | ROC6 | DIFF | 923 | 44.5% | 2.45% | 3.97% |
| 2 | roc_12 | ROC12 | DIFF | 923 | 43.3% | 2.48% | 4.47% |
| 3 | roc_20 | ROC20 | DIFF | 923 | 42.8% | 2.62% | 4.97% |
| 4 | bias_5 | BIAS5 | DIFF | 923 | 43.3% | 2.32% | 3.38% |
| 5 | bias_10 | BIAS10 | DIFF | 923 | 43.7% | 2.43% | 4.19% |
| 6 | bias_20 | BIAS20 | DIFF | 923 | 43.8% | 2.44% | 3.53% |
| 7 | atr_14 | ATR14 | DIFF | 923 | 0.8% | 66.47% | 24.76% |

### B. Factors with All-NaN in Our Parquet (Not Computed)

These factor columns exist in our parquet but all values are NaN — the computation pipeline did not produce results:

| Our Factor | Commercial Column | Commercial Has Data |
|---|---|---|
| roc_60 | ROC60 | 923 stocks |
| roc_120 | ROC120 | 923 stocks |
| bias_60 | BIAS60 | 923 stocks |
| cci_10 | CCI10 | 923 stocks |
| cci_15 | CCI15 | 923 stocks |
| cci_20 | CCI20 | 923 stocks |
| cci_88 | CCI88 | 923 stocks |
| atr_6 | ATR6 | 923 stocks |
| vol_5 | VOL5 | 923 stocks |
| vol_10 | VOL10 | 923 stocks |
| vol_20 | VOL20 | 923 stocks |
| vol_60 | VOL60 | 923 stocks |
| vol_120 | VOL120 | 923 stocks |
| vol_240 | VOL240 | 923 stocks |
| vroc_6 | VROC6 | 923 stocks |
| vroc_12 | VROC12 | 923 stocks |
| vstd_10 | VSTD10 | 923 stocks |
| vstd_20 | VSTD20 | 923 stocks |
| price_1m | Price1M | 923 stocks |
| price_3m | Price3M | 923 stocks |
| price_1y | Price1Y | 923 stocks |
| rank_1m | Rank1M | 923 stocks |
| market_cap | market_cap | 923 stocks |
| circulating_market_cap | circulating_market_cap | 923 stocks |
| natural_log_of_market_cap | natural_log_of_market_cap | 923 stocks |
| cube_of_size | cube_of_size | 923 stocks |
| bear_power | bear_power | 923 stocks |
| bull_power | bull_power | 923 stocks |
| money_flow_20 | money_flow_20 | 923 stocks |
| fifty_two_week_close_rank | fifty_two_week_close_rank | 923 stocks |
| volume_1m | Volume1M | 923 stocks |
| average_share_turnover_annual | average_share_turnover_annual | 923 stocks |
| share_turnover_monthly | share_turnover_monthly | 923 stocks |

### C. Factors Missing in Commercial CSV

These columns exist in our parquet but have no matching column in the commercial CSV:

- `ma_5` → no commercial column `ma_5`
- `ma_10` → no commercial column `ma_10`
- `ma_20` → no commercial column `ma_20`
- `ma_60` → no commercial column `ma_60`
- `ma_120` → no commercial column `ma_120`
- `ema_5` → no commercial column `ema_5`
- `ema_12` → no commercial column `ema_12`
- `ema_26` → no commercial column `ema_26`
- `atr_norm` → no commercial column `atr_norm`
- `macd_dif` → no commercial column `macd_dif`
- `macd_dea` → no commercial column `macd_dea`
- `macd_hist` → no commercial column `macd_hist`

### D. Factors Missing in Our Parquet

These commercial factors have no corresponding column name in our parquet:

- `sharpe_ratio_20` → commercial `sharpe_ratio_20`
- `sharpe_ratio_60` → commercial `sharpe_ratio_60`
- `sharpe_ratio_120` → commercial `sharpe_ratio_120`
- `variance_20` → commercial `Variance20`
- `variance_60` → commercial `Variance60`
- `variance_120` → commercial `Variance120`
- `skewness_20` → commercial `Skewness20`
- `skewness_60` → commercial `Skewness60`
- `skewness_120` → commercial `Skewness120`
- `kurtosis_20` → commercial `Kurtosis20`
- `kurtosis_60` → commercial `Kurtosis60`
- `kurtosis_120` → commercial `Kurtosis120`
- `cumulative_range` → commercial `cumulative_range`
- `historical_sigma` → commercial `historical_sigma`
- `momentum` → commercial `momentum`
- `turnover_volatility` → commercial `turnover_volatility`

## Factors with Systematic Bias

| Factor | Match% | AvgRelDiff% | Possible Cause |
|---|---|---|---|
| atr_14 → ATR14 | 0.8% | 66.47% | Different formula or units (scale mismatch — likely raw vs normalized) |
| roc_20 → ROC20 | 42.8% | 2.62% | Slight systematic bias (adjustment factor or rounding) |
| roc_12 → ROC12 | 43.3% | 2.48% | Slight systematic bias (adjustment factor or rounding) |
| roc_6 → ROC6 | 44.5% | 2.45% | Slight systematic bias (adjustment factor or rounding) |
| bias_20 → BIAS20 | 43.8% | 2.44% | Slight systematic bias (adjustment factor or rounding) |
| bias_10 → BIAS10 | 43.7% | 2.43% | Slight systematic bias (adjustment factor or rounding) |
| bias_5 → BIAS5 | 43.3% | 2.32% | Slight systematic bias (adjustment factor or rounding) |

## Key Insights

1. **15 out of 68 factor columns** have actual computed values in our parquet
2. **37 factor computations** were not run / produced NaN (CCI, volume, price, etc.)
3. **16 factors** are completely missing from the parquet schema (statistics, risk)
4. **12 factors** use internal names that don't match commercial column names
5. For the 7 factors with data, the match rate is ~0% — indicating formula/unit differences
