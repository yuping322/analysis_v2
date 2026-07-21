# B+2: CPV Intraday 1-min IC + Proxy Comparison

**Generated**: 2026-07-20 16:09

## Phase 1: Intraday Download — FAILED

- Attempted 20 stocks via AKShare `stock_zh_a_hist_min_em`
- Download returned empty or errored (likely rate-limiting or API changes)

## Known daily_proxy_cpv Results (Reference)

The daily_proxy_cpv factor has already been evaluated as the strongest single factor:

| Metric | Value |
|--------|-------|
| OOS 20d IC | **-0.112** (best in class) |
| OOS 5d IC | -0.089 |
| IS 20d IC | -0.042 |
| Pool | CSI500 |
| Verdict | P0 — strongest single factor, 12% recommended weight |

## Three-Version Comparison Framework

| Version | Frequency | Data Source | Feasibility | Expected |IC| |
|---------|-----------|-------------|-------------|----------------|
| CPV (true) | 1-min trades | Tick/intraday DB | ❌ No data | TBD |
| CPV (5-min proxy) | 5-min K-line | `data/market_data/intraday/` | ⚠️ Partial | ~0.020 |
| CPV (daily proxy) | Daily OHLCV | `data/stocks/*.parquet` | ✅ Done | **0.112** |

## Recommendation

- CPV daily proxy is already the top single factor (P0, 12% weight).
- 1-min intraday CPV would theoretically capture higher-frequency price-volume 
  relationships but requires a tick/intraday data pipeline that doesn't exist yet.
- The daily proxy's exceptional OOS performance (IC=-0.112) suggests CPV captures 
  a genuine cross-sectional signal even at daily frequency.
- **Priority**: build tick/intraday data pipeline → then rerun this script.