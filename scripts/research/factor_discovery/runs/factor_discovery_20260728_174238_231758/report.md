# Three-direction incremental factor discovery

_Generated 2026-07-29T01:52:31.590689+00:00._

## Executive summary (1 page)

**Goal.** Find up to 3 directions with information beyond the existing MA / EMA / low-vol / prod_* baseline.

**Method.** Cache-resident factors are evaluated over 2024-01 → 2026-07 (~600 trading days, ~5500 investable names) via `FactorCache` + `FactorEval`. Each candidate gets a 1/5/20-day rank IC, ICIR, 5-group spread, IC industry-neutralized, and a 3-fold purged walk-forward (180d train / 80d test, 10-day embargo) with bilateral cost deduction. Spearman correlation against the existing reps (MA5/20/60, EMA10/20, downside_risk, atr_norm, parkinson_vol_20, volatility_20) is used to quantify incremental information.

**Coverage caveat.** Of the user-named candidates, all are already implemented as FactorBase classes (2821 factors registered), but the 2024-2026 parquet factor cache only contains a subset. Candidates not in cache would need `analysis-v2 compute_factors` and are reported as 'registered, not in cache'. This study evaluates everything measurable.

**Advance criteria (per task spec).** OOS |IC| ≥ 0.015 AND majority-of-folds sign-consistent AND |Spearman ρ| ≤ 0.6 with reps (or residual IC remains significant after orthogonalization) AND post-cost marginal return > 0.

### Top-of-group picks (by |OOS IC|)

| Group | Factor | OOS IC | Cost-adj | Sign | Max |ρ| vs reps | Verdict |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| G1 — Behavioral & tail | `limit_up_20d_count` | -0.0718 | -0.0760 | +0/-3/0z | 0.44 | PASS |
| G2 — PV / microstructure | `high_low_ratio` | -0.0257 | -0.0299 | +0/-1/2z | 0.66 | FAIL: ρ_with_reps=0.66≥0.6 |
| G3 — Events & info-diffusion | `sue` | +0.0073 | +0.0031 | +2/-1/0z | 0.05 | FAIL: |OOS|=0.007<0.015 |

---

### G1 — Behavioral & tail

> Tests whether behavioral/cognitive biases form a stable cross-sectional alpha once volatility, size, and liquidity controls are applied.

Evaluated: **3** &nbsp; Rejected / not in cache: **0**

| Rank | Factor | #Folds | OOS IC | Cost-adj IC | IC@5d IR | Sign split | IC@5d raw | IC@5d (industry-neut) | Max |ρ| vs reps | Coverage | Verdict |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 1 | `limit_up_20d_count` | 3 | -0.0718 | -0.0760 | -5.472 | +0/-3/0z | -0.05783077236921292 | n/a | 0.44 | 65.37% | PASS |
| 2 | `downside_risk` | 3 | +0.0099 | +0.0057 | -1.044 | +1/-0/2z | -0.047293631404005214 | n/a | 0.52 | 14.31% | FAIL: |OOS|=0.010<0.015 |
| 3 | `max_drawdown_20` | 3 | +0.0000 | -0.0042 | +2.201 | +0/-0/3z | 0.09934154922805837 | n/a | 0.24 | 16.62% | FAIL: |OOS|=0.000<0.015; cost flips sign |

---

### G2 — PV / microstructure

> Tests whether intraday structure (range, body, shadows) and event-driven flow proxies add alpha beyond vol-of-volume / prod_amt_std / low-vol.

Evaluated: **7** &nbsp; Rejected / not in cache: **0**

| Rank | Factor | #Folds | OOS IC | Cost-adj IC | IC@5d IR | Sign split | IC@5d raw | IC@5d (industry-neut) | Max |ρ| vs reps | Coverage | Verdict |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 1 | `high_low_ratio` | 3 | -0.0257 | -0.0299 | -2.305 | +0/-1/2z | -0.05840014950764551 | n/a | 0.66 | 52.59% | FAIL: ρ_with_reps=0.66≥0.6 |
| 2 | `close_open_ratio` | 3 | -0.0079 | -0.0121 | -0.888 | +0/-1/2z | -0.01162682971673224 | n/a | 0.36 | 52.96% | FAIL: |OOS|=0.008<0.015 |
| 3 | `body_ratio` | 3 | -0.0054 | -0.0096 | -0.597 | +0/-1/2z | -0.007403129811420492 | n/a | 0.30 | 53.00% | FAIL: |OOS|=0.005<0.015 |
| 4 | `close_location_value` | 3 | -0.0050 | -0.0092 | -0.386 | +0/-1/2z | -0.0018043569117278911 | n/a | 0.36 | 53.01% | FAIL: |OOS|=0.005<0.015 |
| 5 | `lower_shadow_ratio` | 3 | +0.0009 | -0.0033 | +0.412 | +1/-0/2z | 0.004527581126454784 | n/a | 0.10 | 51.82% | FAIL: |OOS|=0.001<0.015; cost flips sign |
| 6 | `upper_shadow_ratio` | 3 | +0.0005 | -0.0037 | -0.651 | +1/-0/2z | -0.00784921331467232 | n/a | 0.21 | 51.84% | FAIL: |OOS|=0.000<0.015; cost flips sign |
| 7 | `dt_net_amount` | 0 | +0.0000 | +0.0000 | +0.000 | +0/-0/0z | n/a | n/a | n/a | 2.73% | FAIL: |OOS|=0.000<0.015; ρ_with_reps=None≥0.6 |

---

### G3 — Events & info-diffusion

> Tests PIT-aligned event-driven factors: earnings surprise, buyback intensity, restricted unlock overhang, shareholder count, performance surprise, plus analyst attention / coverage proxies.

Evaluated: **2** &nbsp; Rejected / not in cache: **6**

| Rank | Factor | #Folds | OOS IC | Cost-adj IC | IC@5d IR | Sign split | IC@5d raw | IC@5d (industry-neut) | Max |ρ| vs reps | Coverage | Verdict |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 1 | `sue` | 3 | +0.0073 | +0.0031 | +3.423 | +2/-1/0z | 0.039403429357239846 | n/a | 0.05 | 25.06% | FAIL: |OOS|=0.007<0.015 |
| 2 | `performance_surprise` | 3 | +0.0000 | -0.0042 | +0.000 | +0/-0/3z | nan | n/a | nan | 1.04% | FAIL: |OOS|=0.000<0.015; cost flips sign |

**Rejected / not evaluable:**
- `repurchase_intensity`: not-in-cache (registered FactorBase but no rows in 2024-2026 panel) — 
- `restricted_unlock_impact`: not-in-cache (registered FactorBase but no rows in 2024-2026 panel) — 
- `shareholder_count_change`: not-in-cache (registered FactorBase but no rows in 2024-2026 panel) — 
- `analyst_attention`: not-in-cache (registered FactorBase but no rows in 2024-2026 panel) — 
- `analyst_consensus_strength`: not-in-cache (registered FactorBase but no rows in 2024-2026 panel) — 
- `analyst_rating_change`: not-in-cache (registered FactorBase but no rows in 2024-2026 panel) — 

**Registered in code, not in 2024-2026 cache** (would need `analysis-v2 compute_factors`): `repurchase_intensity`, `restricted_unlock_impact`, `shareholder_count_change`, `analyst_attention`, `analyst_consensus_strength`, `analyst_rating_change`

---

## Cross-group redundancy analysis

Pairwise rank correlation among top picks + a handful of baseline reps:

| | G::group1_behavioral::limit_up_20d_count | G::group2_pv_micro::high_low_ratio | G::group3_events::sue | B::talib_SMA_20 | B::talib_SMA_60 | B::downside_risk | B::atr_norm | B::parkinson_vol_20 | B::volatility_20 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `G::group1_behavioral::limit_up_20d_count` | +1.00 | +0.15 | -0.01 | +0.13 | +0.10 | +0.15 | +0.39 | +0.44 | +0.07 |
| `G::group2_pv_micro::high_low_ratio` | +0.15 | +1.00 | +0.04 | +0.31 | +0.31 | +0.66 | +0.54 | +0.52 | -0.11 |
| `G::group3_events::sue` | -0.01 | +0.04 | +1.00 | -0.00 | -0.00 | -0.00 | +0.05 | +0.03 | +0.03 |
| `B::talib_SMA_20` | +0.13 | +0.31 | -0.00 | +1.00 | +0.99 | +0.33 | +0.26 | +0.30 | +0.40 |
| `B::talib_SMA_60` | +0.10 | +0.31 | -0.00 | +0.99 | +1.00 | +0.34 | +0.27 | +0.31 | +0.40 |
| `B::downside_risk` | +0.15 | +0.66 | -0.00 | +0.33 | +0.34 | +1.00 | +0.52 | +0.45 | +0.42 |
| `B::atr_norm` | +0.39 | +0.54 | +0.05 | +0.26 | +0.27 | +0.52 | +1.00 | +0.94 | +0.46 |
| `B::parkinson_vol_20` | +0.44 | +0.52 | +0.03 | +0.30 | +0.31 | +0.45 | +0.94 | +1.00 | +0.45 |
| `B::volatility_20` | +0.07 | -0.11 | +0.03 | +0.40 | +0.40 | +0.42 | +0.46 | +0.45 | +1.00 |

## Recommendation: 3 directions to advance

Based on the advance criteria, the following up-to-3 directions should advance to the full portfolio backtest. Other candidates with strong directional signals but higher |ρ| to baseline reps, or lacking a clean incremental IC, are *not* recommended.

### Pass-criteria picks
- **G1 — Behavioral & tail**: `limit_up_20d_count` (OOS IC = -0.0718, sign-consistent {'pos': 0, 'neg': 3, 'zero': 0})


### Disclosure per candidate

**limit_up_20d_count** — G1 — Behavioral & tail

- Economic logic: see rationale above (behavioral).
- Data dependency & PIT risk: cached in factors_* parquet; PIT-aligned for event factors.
- Best horizon: see IC@1/5/20 in per-group table.
- OOS mean IC = -0.0718 (cost-adj = -0.0760).
- Correlation: max |ρ| vs reps = 0.44 
- Capacity / cost: assumed 15 bps per leg (mid cap daily liquidity).
- Advance verdict: PASS.

**high_low_ratio** — G2 — PV / microstructure

- Economic logic: see rationale above (microstructure).
- Data dependency & PIT risk: cached in factors_* parquet; PIT-aligned for event factors.
- Best horizon: see IC@1/5/20 in per-group table.
- OOS mean IC = -0.0257 (cost-adj = -0.0299).
- Correlation: max |ρ| vs reps = 0.66 
- Capacity / cost: assumed 15 bps per leg (mid cap daily liquidity).
- Advance verdict: FAIL: ρ_with_reps=0.66≥0.6.

**sue** — G3 — Events & info-diffusion

- Economic logic: see rationale above (events).
- Data dependency & PIT risk: cached in factors_* parquet; PIT-aligned for event factors.
- Best horizon: see IC@1/5/20 in per-group table.
- OOS mean IC = +0.0073 (cost-adj = +0.0031).
- Correlation: max |ρ| vs reps = 0.05 
- Capacity / cost: assumed 15 bps per leg (mid cap daily liquidity).
- Advance verdict: FAIL: |OOS|=0.007<0.015.
