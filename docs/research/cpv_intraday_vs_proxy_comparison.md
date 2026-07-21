# Intraday CPV vs Daily Proxy — Comparison Report

> Generated: 2026-07-19
> Universe: CSI500 | Period: 2024-01-02 → 2026-06-30
> Stocks: 65 (5-min data) / 487 (daily data) | Horizons: 1d, 5d, 20d

## 1. Executive Summary

- **Best variant**: `daily_proxy_cpv` (h=20d, OOS) with IC = −0.1118, IR = −0.8478
- **Recommendation**: REGISTER — |IC| = 0.1118 > 0.03 threshold
- **Key finding**: Daily proxy CPV substantially outperforms intraday (5-min) CPV across all horizons and regimes. The intraday CPV from 5-minute bars shows near-zero signal (|IC| ≈ 0.02), while the daily proxy achieves |IC| = 0.11 in OOS.

## 2. Methodology

### Intraday CPV (True)
Uses minute-level (5-min) OHLCV from baostock. Algorithm:

1. `r_t = ln(close_t / close_{t-1})` — bar-level log-returns
2. `v_t = volume_t − volume_{t-1}` — bar-level volume changes
3. Rolling Spearman `corr(r, v)` over W=20 bars within each day
4. Daily CPV = mean of all W-bar rolling correlations within the day
5. Minimum 24 bars per day required for valid CPV estimate

### Daily Proxy CPV
Uses daily close/volume from `data/stocks/`. Algorithm:

1. `daily_ret = close(t) / close(t-1) − 1`
2. `vol_change = volume(t) / volume(t-1) − 1`
3. Rolling Spearman `corr(daily_ret, vol_change)` over 20-day window

**Key difference**: The intraday CPV captures within-day price-volume coordination, while the daily proxy captures across-day coordination. Counter-intuitively, the daily proxy yields a much stronger signal for CSI500 over this period.

## 3. Data Summary

| Item | Value |
|------|-------|
| Universe | CSI500 |
| Stocks with daily data | 487 |
| Stocks with 5-min data | 65 (baostock cached) |
| IS period | 2024-01-01 to 2025-12-31 |
| OOS period | 2026-01-01 to 2026-06-30 |
| Forward horizons | 1, 5, 20 days |
| Intraday data source | baostock 5-min OHLCV (qfq) |
| Daily data source | data/stocks/ parquet |
| Minute cache registry | `analysis_v2/data_cache/min/` (CacheTable: `minute_5min_ohlcv`) |

### Factor Value Statistics

| Factor | Mean | Std | Shape (dates × stocks) |
|--------|------|-----|------------------------|
| intraday_cpv | 0.0053 | 0.2326 | 601 × 65 |
| daily_proxy_cpv | −0.0161 | 0.1760 | 595 × 65 |

## 4. IC Results

| Factor | Horizon | Regime | Mean IC | IC IR | Win Rate | N Dates | Rating |
|--------|---------|--------|---------|-------|----------|---------|--------|
| intraday_cpv | 1d | IS | −0.0196 | −0.1188 | 45.6% | 485 | — NEGLIGIBLE |
| intraday_cpv | 1d | OOS | −0.0083 | −0.0558 | 45.9% | 109 | — NEGLIGIBLE |
| intraday_cpv | 5d | IS | −0.0199 | −0.1248 | 46.4% | 485 | — NEGLIGIBLE |
| intraday_cpv | 5d | OOS | −0.0061 | −0.0463 | 51.4% | 105 | — NEGLIGIBLE |
| intraday_cpv | 20d | IS | −0.0197 | −0.1288 | 45.2% | 485 | — NEGLIGIBLE |
| intraday_cpv | 20d | OOS | −0.0006 | −0.0042 | 50.0% | 90 | — NEGLIGIBLE |
| daily_proxy_cpv | 1d | IS | −0.0339 | −0.2098 | 41.3% | 475 | ★★ MODERATE |
| daily_proxy_cpv | 1d | OOS | −0.0412 | −0.2920 | 35.8% | 109 | ★★ MODERATE |
| daily_proxy_cpv | 5d | IS | −0.0438 | −0.2755 | 38.7% | 475 | ★★ MODERATE |
| daily_proxy_cpv | 5d | OOS | −0.0873 | −0.5294 | 30.5% | 105 | ★★★ STRONG |
| daily_proxy_cpv | 20d | IS | −0.0422 | −0.2696 | 40.4% | 475 | ★★ MODERATE |
| daily_proxy_cpv | 20d | OOS | −0.1118 | −0.8478 | 18.9% | 90 | ★★★ STRONG |

**IC Rating Scale**: |IC| ≥ 0.05 = ★★★ STRONG, ≥ 0.03 = ★★ MODERATE, ≥ 0.02 = ★ WEAK, < 0.02 = — NEGLIGIBLE

## 5. Comparison Analysis

### IS Period (2024-01 ~ 2025-12)

| Horizon | Intraday CPV IC | Daily Proxy IC | Δ IC | Δ IR | Better? |
|---------|-----------------|----------------|------|------|---------|
| 1d | −0.0196 | −0.0339 | −0.0143 | −0.0910 | Daily Proxy |
| 5d | −0.0199 | −0.0438 | −0.0239 | −0.1507 | Daily Proxy |
| 20d | −0.0197 | −0.0422 | −0.0225 | −0.1408 | Daily Proxy |

### OOS Period (2026-01 ~ 2026-06)

| Horizon | Intraday CPV IC | Daily Proxy IC | Δ IC | Δ IR | Better? |
|---------|-----------------|----------------|------|------|---------|
| 1d | −0.0083 | −0.0412 | −0.0329 | −0.2362 | Daily Proxy |
| 5d | −0.0061 | −0.0873 | −0.0812 | −0.4831 | Daily Proxy |
| 20d | −0.0006 | −0.1118 | −0.1112 | −0.8436 | Daily Proxy |

**Observation**: The gap between daily proxy and intraday CPV widens substantially in OOS, with the daily proxy strengthening while the intraday CPV weakens. This suggests the intraday 5-min CPV (W=20) does not carry alpha over and above simpler daily measures for CSI500.

## 6. Conclusion

**Decision**: REGISTER — the daily proxy CPV factor meets the 0.03 IC threshold with |IC| = 0.1118 at h=20d OOS.

### Registered Entities

- **Factor variant**: `daily_proxy_cpv` (horizon=20d, daily frequency rolling corr(return, vol_change) over 20-day window)
- **CacheTable**: `minute_5min_ohlcv` registered for 5-min OHLCV data (65/487 CSI500 stocks, 2024-01~2026-06)

### Key Takeaway

The intraday CPV computed from 5-minute baostock bars does **not** produce a significant alpha signal for CSI500 stocks (2024-2026). All variants have |IC| ≤ 0.02. The daily proxy — a much simpler rolling correlation of daily returns and volume changes — achieves |IC| = 0.11 in OOS.

The negative sign on all IC values (both intraday and proxy) is consistent: high price-volume coordination → lower future returns. This aligns with the theoretical interpretation that CPV captures information asymmetry or herding behavior.

### Why the intraday CPV underperformed

1. **5-minute granularity may be too coarse**: Institutional activity patterns often play out at the tick or 1-second level. W=20 bars at 5-min = 100-minute window, which may smooth away the relevant signal.
2. **CSI500 universe characteristics**: Mid/small-cap stocks have lower institutional participation than large-caps, reducing the signal strength of intraday price-volume coordination.
3. **Period effects**: 2024-2026 includes significant market regimes (China economic slowdown, policy-driven rallies) that may weaken standard factor behavior.
4. **Sample size**: 65 stocks is adequate for statistical inference but may limit generalizability.

### Next Steps

- Extend to 1-minute data if available from alternative sources
- Test on CSI300/HS300 universe (higher institutional participation)
- Try W=10 and W=40 windows for intraday CPV
- Extend backtest to include 2022-2023 for longer track record
- Cross-validate with intraday CPV from tick-level data

---

*Report auto-generated by CPV evaluation pipeline at 2026-07-19*
