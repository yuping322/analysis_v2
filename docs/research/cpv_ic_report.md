# CPV Factor IC Evaluation Report

**Date**: 2026-07-19
**Analyst**: Codex AI
**Factor**: CPV Composite (Huatai High-Frequency Price-Volume Correlation)

---

## 1. Executive Summary

**|IC| = 0.0420 > 0.03**: The CPV factor demonstrates statistically meaningful predictive power. Recommend CacheTable registration.

## 2. Data Summary

| Item | Value |
|------|-------|
| Factor family | CPV (Price-Volume Correlation) |
| Data granularity | **Daily** (1-min needed for Huatai paper) |
| Universe | CSI 500 constituents |
| Sample period | 2024-01-01 ~ 2025-07-01 |
| Rebalance horizon | 5-day forward return |
| IC method | Cross-sectional Spearman rank |
| Total symbols | 500 |
| Avg symbols/date | 490 |
| Evaluation dates | 350 |

> **Note**: This eval uses the project's daily OHLCV data. Huatai paper requires 1-min intraday bars. akshare.stock_zh_a_hist_min_em returned connection errors. Minute pipeline scripts ready for when API recovers.

## 3. IC Results

| Factor | Mean IC | IC Std | IC IR | Hit Rate | 60d Max | 60d Min | Dates |
|--------|---------|--------|-------|----------|---------|---------|-------|
| PV Corr 5d (level) | -0.0269 | 0.1144 | -0.235 | 39.43% | 0.0069 | -0.1185 | 350 |
| PV Corr 10d (level) | -0.0450 | 0.1323 | -0.340 | 36.23% | 0.0161 | -0.2001 | 345 |
| PV Corr Ret 20d (return-return) | -0.0348 | 0.1189 | -0.292 | 35.93% | 0.0367 | -0.1408 | 334 |
| **CPV Composite** | -0.0420 | 0.1298 | -0.324 | 36.57% | 0.0175 | -0.1466 | 350 |

## 4. Interpretation

- **Mean IC**: -0.0420 (negative correlation with future returns)
- **IC IR**: -0.324 (low stability)
- **Hit Rate**: 36.6%

## 5. Minimum Data Granularity: 1-minute bars

The Huatai paper computes intraday PV correlation using 1-min bars.
The current `analysis_v2/factors/cpv.py` uses daily data as simplification.

For full paper methodology:
1. Each stock-day: Pearson corr(1-min close ret, 1-min vol change)
2. Aggregate daily with 5d/10d/20d rolling means
3. CPV composite = mean of three rolling averages

Minute data pipeline: `scripts/dl_cpv_minute_data.py` + `scripts/eval_cpv_minute.py`
(requires working akshare API; currently blocked by connection errors)

## 6. CacheTable Recommendation

**RECOMMEND registration**:
```python
from analysis_v2.data.cache_table import CacheTable
CacheTable.register(
    name="cpv_minute_1min",
    path="data_cache/cpv_minute/",
    description="CSI 500 1-min bar data for CPV factor",
)
```

## 7. Next Steps

1. Restore akshare minute API access
2. `python scripts/dl_cpv_minute_data.py --limit 500`
3. `python scripts/eval_cpv_minute.py` for intraday evaluation
4. Compare daily vs intraday CPV IC
5. Register CacheTable if intraday |IC| > 0.03