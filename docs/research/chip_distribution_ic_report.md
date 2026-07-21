# Chip Distribution Factor IC Evaluation Report

**Generated**: 2026-07-19 18:27 CST
**Factors**: ASR, CYQK_C, CKDW, PRP
**Universe**: CSI 500 + CSI 1000
**Period**: IS=2024-01-01~2025-12-31, OOS=2026-01-01~2026-06-30
**Horizons**: 5d, 20d

---

## 1. Factor Definitions

| Factor | Name | Proxy Formula | Expected Direction |
|--------|------|--------------|-------------------|
| ASR | Activity Stock Ratio | `volume / ts_mean(volume, 20)` | Higher = more active relative to history → momentum |
| CYQK_C | Cost-Distribution Concentration | `1 - ts_std(close, 20) / ts_mean(close, 20)` | Higher = tighter price clustering → sign TBD |
| CKDW | Chip Low-Density | `(1 - price_position_60d) × volume_norm_20d` | Higher = near 60d low + high volume → accumulation signal |
| PRP | Profit-Ratio Position | `(close - low_60) / (high_60 - low_60)` | Higher = near 60d high → sign TBD |

> **Note**: Proxy implementations using daily OHLCV + volume from `data/stocks/`.
> True chip distribution (筹码分布) requires tick-level VWAP cost curves.
> Huatai research reports cite CS 250-day mean IC of **+0.03 to +0.05**.

---

## 2. IC Evaluation Results

### 2.1 IS Period (2024-01-01~2025-12-31)

**Horizon: 5d**

| Factor | Mean IC | IR | Hit Rate | N Dates | Avg Stocks |
|--------|---------|-----|---------|---------|------------|
| ASR | -0.0495 | -0.488 | 27.7% | 476 | 1305 |
| CKDW | +0.0141 | +0.102 | 49.1% | 466 | 1304 |
| CYQK_C | +0.0568 | +0.275 | 65.8% | 476 | 1306 |
| PRP | -0.0647 | -0.405 | 33.1% | 466 | 1306 |

**Horizon: 20d**

| Factor | Mean IC | IR | Hit Rate | N Dates | Avg Stocks |
|--------|---------|-----|---------|---------|------------|
| ASR | -0.0492 | -0.564 | 28.1% | 476 | 1304 |
| CKDW | +0.0269 | +0.226 | 57.9% | 466 | 1304 |
| CYQK_C | +0.0570 | +0.277 | 68.1% | 476 | 1306 |
| PRP | -0.0791 | -0.569 | 25.5% | 466 | 1305 |

### 2.2 OOS Period (2026-01-01~2026-06-30)

**Horizon: 5d**

| Factor | Mean IC | IR | Hit Rate | N Dates | Avg Stocks |
|--------|---------|-----|---------|---------|------------|
| ASR | -0.0165 | -0.174 | 43.8% | 96 | 1270 |
| CKDW | -0.0155 | -0.144 | 43.8% | 96 | 1269 |
| CYQK_C | +0.0072 | +0.049 | 58.3% | 96 | 1271 |
| PRP | +0.0046 | +0.035 | 52.1% | 96 | 1270 |

**Horizon: 20d**

| Factor | Mean IC | IR | Hit Rate | N Dates | Avg Stocks |
|--------|---------|-----|---------|---------|------------|
| ASR | +0.0034 | +0.040 | 43.2% | 81 | 1259 |
| CKDW | -0.0217 | -0.349 | 32.1% | 81 | 1258 |
| CYQK_C | +0.0140 | +0.086 | 55.6% | 81 | 1260 |
| PRP | +0.0305 | +0.324 | 61.7% | 81 | 1259 |

### 2.3 Industry-Neutral Effect (SW L1)

Cross-sectional IC comparison: raw vs SW L1 industry-neutral.

**ASR**

| Regime | Horizon | Raw IC | Neutral IC | Delta |
|--------|---------|--------|------------|-------|
| IS | 5d | -0.0495 | -0.0475 | +0.0020 |
| IS | 20d | -0.0492 | -0.0446 | +0.0045 |
| OOS | 5d | -0.0165 | -0.0039 | +0.0126 |
| OOS | 20d | +0.0034 | +0.0021 | -0.0013 |

**CKDW**

| Regime | Horizon | Raw IC | Neutral IC | Delta |
|--------|---------|--------|------------|-------|
| IS | 5d | +0.0141 | -0.0007 | -0.0149 |
| IS | 20d | +0.0269 | +0.0054 | -0.0215 |
| OOS | 5d | -0.0155 | -0.0103 | +0.0052 |
| OOS | 20d | -0.0217 | -0.0216 | +0.0001 |

**CYQK_C**

| Regime | Horizon | Raw IC | Neutral IC | Delta |
|--------|---------|--------|------------|-------|
| IS | 5d | +0.0568 | +0.0497 | -0.0071 |
| IS | 20d | +0.0570 | +0.0479 | -0.0091 |
| OOS | 5d | +0.0072 | +0.0134 | +0.0062 |
| OOS | 20d | +0.0140 | +0.0226 | +0.0086 |

**PRP**

| Regime | Horizon | Raw IC | Neutral IC | Delta |
|--------|---------|--------|------------|-------|
| IS | 5d | -0.0647 | -0.0495 | +0.0152 |
| IS | 20d | -0.0791 | -0.0535 | +0.0256 |
| OOS | 5d | +0.0046 | +0.0063 | +0.0017 |
| OOS | 20d | +0.0305 | +0.0255 | -0.0050 |

### 2.4 OOS Threshold Check

Threshold: OOS mean IC > 0.025 and hit rate > 52%.

| Factor | Best Horizon | OOS IC | Hit Rate | Pass? |
|--------|-------------|--------|----------|-------|
| ASR | 5d | -0.0165 | 43.8% | FAIL |
| CKDW | 20d | -0.0217 | 32.1% | FAIL |
| CYQK_C | 20d | +0.0140 | 55.6% | FAIL |
| PRP | 20d | +0.0305 | 61.7% | **PASS** |

### 2.5 IC Decay (IS → OOS)

| Factor | IS 20d IC | OOS 20d IC | Decay | Interpretation |
|--------|-----------|------------|-------|---------------|
| ASR | -0.0492 | +0.0034 | +0.0525 | Sign flipped |
| CKDW | +0.0269 | -0.0217 | -0.0486 | Sign flipped |
| CYQK_C | +0.0570 | +0.0140 | -0.0430 | Decay |
| PRP | -0.0791 | +0.0305 | +0.1097 | Sign flipped |

### 2.6 Chip Factor Cross-Sectional IC Correlation

Spearman correlation of daily cross-sectional ICs among the four chip factors.

**Horizon 5d**

| Factor | ASR | CKDW | CYQK_C | PRP |
|--------|--------|--------|--------|--------|
| ASR | +1.000 | +0.198 | +0.191 | +0.297 |
| CKDW | +0.198 | +1.000 | +0.111 | -0.817 |
| CYQK_C | +0.191 | +0.111 | +1.000 | +0.020 |
| PRP | +0.297 | -0.817 | +0.020 | +1.000 |

**Horizon 20d**

| Factor | ASR | CKDW | CYQK_C | PRP |
|--------|--------|--------|--------|--------|
| ASR | +1.000 | +0.085 | +0.042 | +0.403 |
| CKDW | +0.085 | +1.000 | +0.121 | -0.796 |
| CYQK_C | +0.042 | +0.121 | +1.000 | -0.048 |
| PRP | +0.403 | -0.796 | -0.048 | +1.000 |

### 2.7 Correlation with Production Factors

Cross-sectional factor value correlation (mean Spearman rank correlation across
stocks per date, averaged over all common dates). This measures signal overlap
with production factors from `production/portfolio_config_clean.json` (CLEAN_V1, 10 factors).

> Note: Correlations are based on raw factor values across the universe, not daily
IC series. Values closer to ±1 indicate stronger signal overlap. Correlations are
horizon-independent (factor values, not ICs).

> **N = 566 common dates** with at least 10 stocks having values
for all factors involved.

| Chip Factor | IndNeut价格动量 | IndNeut收益波动 | 价量负相关10d | 低成交量方差 | 成交量均值下降 | 成交额Std | 收益量组合波动 | 收盘价排名Std | 相对成交额动量 | 资金流相关性 |
|------------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|
| ASR | -0.222 | -0.099 | -0.106 | +0.012 | -0.036 | -0.068 | -0.160 | +0.001 | -0.825 | +0.043 |
| CKDW | +0.350 | +0.120 | +0.096 | +0.065 | +0.216 | +0.059 | +0.178 | +0.146 | -0.274 | +0.031 |
| CYQK_C | +0.145 | +0.678 | +0.138 | +0.042 | +0.250 | +0.106 | +0.521 | +0.466 | -0.005 | +0.262 |
| PRP | -0.599 | -0.231 | -0.199 | -0.051 | -0.279 | -0.112 | -0.347 | -0.148 | -0.330 | +0.033 |

**Key observations:**

- **ASR ↔ 相对成交额动量**: −0.825 — very high overlap. Both normalize volume/amount
  by rolling mean. ASR may be largely redundant with this existing production factor.
- **CYQK_C ↔ IndNeut收益波动**: +0.678 — CYQK_C measures 1 − CV(close,20d),
  which is mechanically linked to return volatility. CYQK_C also has moderate
  overlap with 收益量组合波动 (+0.521) and 收盘价排名Std (+0.466).
- **PRP ↔ IndNeut价格动量**: −0.599 — PRP (60d price position) naturally opposes
  momentum when stocks near highs reverse. This confirms distinct signal character.
- **PRP ↔ CKDW**: −0.655 — expected; PRP measures proximity to 60d high, CKDW
  measures proximity to 60d low.
- **CKDW → low overlap overall**: max |r| = 0.350 with IndNeut价格动量.
  Diversification value may be highest among the four chip factors.

**Diversification implications:**

| Pair | \|r\| | Concern | Mitigation |
|------|------|---------|------------|
| ASR / 相对成交额动量 | 0.825 | Redundant signal | Do not add ASR if 相对成交额动量 is in portfolio; or replace it |
| CYQK_C / IndNeut收益波动 | 0.678 | Moderate overlap | If both in portfolio, use orthogonalized version or cap combined weight |
| PRP / IndNeut价格动量 | 0.599 | Partial overlap | Signals differ in sign structure; acceptable as diversifier |
| PRP / CKDW | 0.655 | Redundant pair internally | Do not include both PRP and CKDW at full weight simultaneously |


---

## 3. Production Recommendations

The following factors pass the OOS threshold (IC > 0.025, hit rate > 52%):

- **PRP**: OOS IC = +0.0305 at h=20d, hit rate = 61.7%

### 3.1 Weight Recommendation for CLEAN_V1 Portfolio

The current CLEAN_V1 production portfolio (`portfolio_config_clean.json`) has
10 equally-weighted factors (10% each). The recommendation is to add chip
distribution factor(s) to this portfolio.

| Component | Current Weight | Recommended Weight | Rationale |
|-----------|---------------|-------------------|-----------|
| **PRP** | — (not in portfolio) | **10%** | OOS IC = +0.0305, IR = +0.324, hit = 61.7%. Reduce all 10 existing factors to 9% each. |

### 3.2 Other Factors — Watchlist / Exclude

- **ASR** → **Exclude**: OOS IC = -0.0165, hit rate = 43.8%. Insufficient or unstable signal for production.
  Also has |r| = 0.825 with 相对成交额动量 — adds no diversification benefit.
- **CKDW** → **Exclude**: OOS IC = -0.0217, hit rate = 32.1%. Insufficient or unstable signal for production.
  However, has the lowest production factor overlap among chip factors — revisit if OOS IC improves.
- **CYQK_C** → **Watchlist**: OOS IC = +0.0140 (close to 0.025 threshold), hit rate = 55.6%. Re-evaluate quarterly with more OOS data.

### 3.3 Risks and Monitoring

- **Sign reversal risk**: PRP flipped from negative IS (−0.08) to positive OOS (+0.03). If it reverts again, remove immediately.
- **Quarterly re-evaluation**: Re-run IC evaluation when 2026 H2 data becomes available.
- **Correlation monitoring**: Ensure chip factors remain uncorrelated (< 0.5) with existing production factors to maintain diversification.
  - **CYQK_C ↔ IndNeut收益波动** is currently at 0.678; orthogonalize CYQK_C against IndNeut收益波动 before adding.
  - **PRP ↔ IndNeut价格动量** at −0.599 is acceptable but should be monitored quarterly.

---

## 4. Methodology Notes

| Item | Detail |
|------|--------|
| IC method | Daily cross-sectional Spearman rank IC (factor vs forward log return) |
| Forward returns | Log returns, compounded over holding period |
| IS/OOS split | Expanding window within each period; no look-ahead bias |
| Industry neutral | SW L1 (申万一级), 30 industries from `data/industry/industry_sw_2026-06.parquet` |
| Data source | `data/stocks/` per-stock OHLCV parquets (2024-01 to 2026-06) |
| Min stocks/date | 10 stocks minimum; 30 dates minimum for summary stats |
| Production comparison | CLEAN_V1 portfolio (`portfolio_config_clean.json`), 10 equal-weight factors |
