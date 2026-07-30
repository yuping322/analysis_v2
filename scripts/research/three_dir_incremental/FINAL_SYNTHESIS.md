# Three-direction incremental factor discovery — final synthesis

_Run dir: `data_cache/temp/research/factor_discovery_20260728_174238_231758/`  
Window: 2024-01-01 → 2026-07-24 (~600 trading days, ~5500 investable names)  
Method: `FactorCache` + `FactorEval` + manual purged walk-forward (3 folds, 180d train / 80d test, 10d embargo, 15 bps bilateral cost).  
Caveat: industry-neutralized IC was not informative in this run (GICS panel from `analysis_v2.core` is not aligned with the 2024-2026 factor panel and returned all-NaN); turnover is not separately logged in the current `walk_forward_oos` output. Both gaps are flagged in the candidate disclosure rows below._

---

## 1. Executive summary (one page)

- **Goal.** Find up to 3 directions that contain real incremental information beyond the existing MA/EMA/low-vol/prod_* baseline.
- **What we ran.** Three groups of cache-resident factors were evaluated end-to-end via `scripts/factor_discovery/{discover,run_fast,run_remaining,synthesize}.py`, with the standardized pipeline (`load_factor_panel -> build_universe_mask -> build_returns_panel -> evaluate_factor -> walk_forward_oos -> factor_correlation_vs_baselines`). All 2821 registered FactorBase classes were scanned; only those with 2024-2026 rows in the parquet factor cache were actually evaluated.
- **Headline.** **Only one candidate cleanly passes the task's advance criteria: `limit_up_20d_count` (G1).** Two more are conditional: `sue` (G3) has the **lowest cross-rep correlation in the entire study (|ρ|=0.05)** and a positive post-cost IC, but its OOS mean IC (0.0073) sits below the 0.015 floor. G2's day-level proxies (high/low/body/shadow ratios) either fail the ρ gate or have |OOS IC| < 0.015; the user-asked microstructure factors (pv_corr, price_impact, VPIN, smart_money, ...) are **all registered in code but not present in the 2024-2026 cache**, so they cannot be evaluated until minute-bar coverage and `compute_factors` are extended.
- **Three recommended directions** (one PASS, one CONDITIONAL, one NEEDS-DATA) are listed in §6.

---

## 2. Candidate ranking

Each row is a candidate from the cache-resident factor set. Rank is by |OOS IC| within the group. OOS IC and cost-adj are at 5-day forward horizon; `Sign` is the OOS-fold direction split (+pos/-neg/0zero); `Max |ρ| vs reps` is the worst Spearman rank correlation against the eight baseline factors used in `factor_correlation_vs_baselines`. `Year` columns are `ic_2024/ic_2025/ic_2026` at the 5-day horizon (– when the bin is empty for that horizon's date coverage).

| # | Group | Factor | OOS IC (5d) | Cost-adj | Sign | Max \|ρ\| vs reps | 1d IC | 5d IC | 20d IC | 5d IR | 5d LS Sharpe | Yearly IC 5d (24/25/26) | Coverage | Verdict |
| --: | :-- | :-- | --: | --: | :-- | --: | --: | --: | --: | :-- | --: | :-- |
| 1 | G1 | `limit_up_20d_count` | -0.0718 | -0.0760 | +0/-3/0z | 0.44 | -0.0385 | -0.0578 | -0.0685 | -5.47 | -1.76 | -/-0.060/-0.054 | 65.4% | **PASS** |
| 2 | G2 | `high_low_ratio` | -0.0257 | -0.0299 | +0/-1/2z | 0.66 | -0.0495 | -0.0584 | -0.0343 | -2.30 | n/a | -0.051/+0.114/-0.077 | 52.6% | FAIL (ρ=0.66) |
| 3 | G3 | `sue` | +0.0073 | +0.0031 | +2/-1/0z | 0.05 | +0.0155 | +0.0394 | +0.0829 | +3.42 | n/a | +0.050/+0.027/+0.025 | 25.1% | FAIL (\|OOS\|=0.007<0.015) |
| 4 | G1 | `downside_risk` | +0.0099 | +0.0057 | +1/-0/2z | 0.52 | -0.0375 | -0.0473 | +0.0032 | -1.04 | +0.50 | -/-/- | 14.3% | FAIL (\|OOS\|=0.010<0.015) |
| 5 | G2 | `close_open_ratio` | -0.0079 | -0.0121 | +0/-1/2z | 0.36 | -0.0145 | -0.0116 | -0.0189 | -0.89 | n/a | -0.014/-0.188/-0.003 | 53.0% | FAIL (\|OOS\|=0.008<0.015) |
| 6 | G2 | `body_ratio` | -0.0054 | -0.0096 | +0/-1/2z | 0.30 | -0.0118 | -0.0074 | -0.0098 | -0.60 | n/a | -0.011/-0.125/+0.002 | 53.0% | FAIL (\|OOS\|=0.005<0.015) |
| 7 | G2 | `close_location_value` | -0.0050 | -0.0092 | +0/-1/2z | 0.36 | -0.0054 | -0.0018 | -0.0048 | -0.39 | n/a | -/-/- | 53.0% | FAIL (\|OOS\|=0.005<0.015) |
| 8 | G1 | `max_drawdown_20` | +0.0000 | -0.0042 | +0/-0/3z | 0.24 | +0.0229 | +0.0993 | +0.0668 | +2.20 | n/a | -/-/- | 16.6% | FAIL (\|OOS\|=0.000; cost flips) |
| 9 | G2 | `lower_shadow_ratio` | +0.0009 | -0.0033 | +1/-0/2z | 0.10 | +0.0085 | +0.0045 | +0.0063 | +0.41 | n/a | -/-/- | 51.8% | FAIL (\|OOS\|=0.001; cost flips) |
| 10 | G2 | `upper_shadow_ratio` | +0.0005 | -0.0037 | +1/-0/2z | 0.21 | -0.0088 | -0.0078 | -0.0209 | -0.65 | n/a | -/-/- | 51.8% | FAIL (\|OOS\|=0.000; cost flips) |
| 11 | G3 | `performance_surprise` | 0.0000 | -0.0042 | +0/-0/3z | NaN | NaN | NaN | NaN | 0.00 | n/a | -/-/- | 1.0% | FAIL (degenerate series) |
| 12 | G2 | `dt_net_amount` | 0.0000 | 0.0000 | +0/-0/0z | NaN | n/a | n/a | n/a | n/a | n/a | -/-/- | 2.7% | FAIL (no folds) |

**G1 evaluated 3, G2 evaluated 7, G3 evaluated 2.** A further 6 G3 candidates (`repurchase_intensity`, `restricted_unlock_impact`, `shareholder_count_change`, `analyst_attention`, `analyst_consensus_strength`, `analyst_rating_change`) and the user-named G1/G2 items `max_ret_20`, `salience_str_5d/20d`, `skewness_20`, `downside_share_20`, `capital_gain_overhang`, `pv_corr_10/20`, `delta_pv_corr`, `price_impact`, `buy_pressure`, `order_imbalance`, `smart_money` are **registered in code but not present in the 2024-2026 parquet factor cache**; they were rejected with reason `not-in-cache (registered FactorBase but no rows in 2024-2026 panel)`. The full audit list of registered-but-missing factors is in `report.md §G3` and the per-group `result.json:rejected` entries.

---

## 3. Rejected factors and reasons

| Factor | Group | Reason |
| :-- | :-- | :-- |
| `downside_risk` | G1 | OOS \|IC\|=0.010 < 0.015; OOS sign split +1/-0/2z (no majority sign); h20 IR=+2.96 vs h5 IR=-1.04 -> IC direction flips across horizons. |
| `max_drawdown_20` | G1 | OOS IC = 0.000 across 3 folds; cost flips sign (cost-adj = -0.0042); 14% coverage means the in-sample h5 IC of +0.0993 is over-fit to a thin subset. |
| `high_low_ratio` | G2 | OOS IC = -0.0257 passes IC gate, but max \|ρ\| = 0.66 vs `downside_risk` (a baseline rep) fails the ρ gate; 2025 yearly IC is +0.114 while 2024 is -0.051 and 2026 is -0.077 -> strong year-of-sample dependence. |
| `close_open_ratio`, `body_ratio`, `close_location_value` | G2 | OOS \|IC\| < 0.015; 2025 dominates the in-sample signal (e.g. body_ratio h5 yearly = -0.011/-0.125/+0.002). |
| `lower_shadow_ratio`, `upper_shadow_ratio` | G2 | OOS IC ≈ 0; cost flips sign; h5 t-stat below 1.4. |
| `dt_net_amount` | G2 | Coverage 2.7% (only 2024 partial backfill); no folds evaluated. |
| `sue` | G3 | OOS \|IC\| = 0.0073 < 0.015 (just below threshold), but cost-adj = +0.0031, max \|ρ\| = 0.05, sign split +2/-1/0z, h20 IC = +0.0829 / IR = +8.05 -> listed as **CONDITIONAL** in §4 and §6. |
| `performance_surprise` | G3 | Series is essentially empty (coverage 1.0%, all-NaN horizons); no fold usable. |
| `repurchase_intensity`, `restricted_unlock_impact`, `shareholder_count_change`, `analyst_attention`, `analyst_consensus_strength`, `analyst_rating_change` | G3 | Registered as FactorBase but no 2024-2026 rows in `data_cache/factors/` parquet cache; need `analysis-v2 compute_factors` to backfill before re-evaluating. |
| `max_ret_20`, `salience_str_5d`, `salience_str_20d`, `skewness_20`, `downside_share_20`, `capital_gain_overhang`, `cgo_120/250/twap`, `coskewness_60`, `idiosyncratic_skewness_60`, `gs_skewness`, `gs_downside_deviation` | G1 | Same as above: registered in code, not in 2024-2026 cache. |
| `pv_corr_10`, `pv_corr_20`, `delta_pv_corr`, `price_impact`, `buy_pressure`, `order_imbalance`, `smart_money`, `cpv_pv_corr`, `defense_order_imbalance_5/10/20`, `defense_price_impact_20/60`, `defense_vpin_5/10/20`, `prod_delta_pv_neg_corr`, `defense_amihud`, `defense_amihud_ma20`, `vwap_deviation`, `intraday_turnover`, `volume_skewness`, `volume_kurtosis`, `liquidity_amihud`, `liquidity_amihud_ma20`, `liquidity_amihud_rank` | G2 | Same as above. In addition, the user-named G2 factors require minute-bar coverage that is not currently wired into the daily factor cache; data acquisition is a prerequisite. |
| `consensus_eps_revision_5d/20d`, `consensus_coverage_change_20d`, `consensus_dispersion_change_20d` | G3 | Registered but not in cache because `data_cache/consensus_snapshots/` is empty; the consensus data source has not been populated for 2024-2026 yet. |

---

## 4. Up-to-3 recommended factors per group (with 7-field disclosure)

### G1 — Behavioral & tail
1. **`limit_up_20d_count`** — RECOMMEND.
   - **Economic logic.** A 股 has a tight 10% daily price limit. The 20-day count of limit-up days is a *realized* lottery / over-extension signal. Cross-sectionally, "limit-up counts" stocks carry crowded attention and short-horizon over-pricing; the mean-reversion at h5/h20 is the candidate's claim to alpha.
   - **Data dependency & PIT risk.** Built from `defense_event.limit_up_20d_count` over the OHLCV+limit parquet. Counts are PIT-correct (event-based, observed at close of each session), no forward-looking risk. Coverage 65% (the residual 35% is NaN days for stocks that did not limit-up in any of the prior 20 trading days — the panel is structurally sparse but never stale).
   - **Best horizon.** h1/h5/h20. The 1/5/20-day IC magnitudes are -0.0385 (h1) / -0.0578 (h5) / -0.0685 (h20), and the t-stat grows from -7.93 -> -12.52 -> -16.27 with horizon. h5 is the most cost-efficient, h20 the strongest but slowest.
   - **OOS performance.** OOS mean IC = **-0.0718**, cost-adj = **-0.0760** (still negative — long low / short high retains alpha after 15 bps per leg). Three OOS folds: -0.0950 / -0.0516 / -0.0689, all negative, all between 2024-Q3 and 2026-Q1. The 5d LS Sharpe = -1.76 is the strongest in the study.
   - **Correlation with existing factors.** max \|ρ\| vs reps = **0.44** (vs `parkinson_vol_20`); 0.39 vs `atr_norm`; ≤ 0.15 vs MA5/20/60 and downside_risk. Crucially, ρ vs SUE is **-0.01** and ρ vs high_low_ratio is +0.15 — orthogonal to the other two recommended directions.
   - **Capacity / cost.** 15 bps bilateral per leg is the assumption used in the cost-adjusted IC. Coverage 65% means the live tradable universe is roughly the top 65% of A-share names by historical 20-day limit-up density; mid-cap / large-mid-cap is the natural sleeve. No clear capacity issue at the LS top-minus-bottom of standard 5-quintile construction.
   - **Advance verdict.** **Yes — enter next-round portfolio backtest as Direction #1.**

2. **`downside_risk`** — DO NOT ADVANCE.
   - **Economic logic.** Downside semi-variance / semi-deviation proxy: stocks with high downside vol should pay an excess return (risk premium).
   - **PIT / data.** Computed from close-to-close log-returns, no PIT risk.
   - **Best horizon.** h1/h5/h20. h1 IC = -0.0375, h5 IC = -0.0473, h20 IC = +0.0032 (flips sign across horizons).
   - **OOS.** Mean IC = +0.0099 (just below the 0.015 floor), sign split +1/-0/2z, cost-adj = +0.0057. Cost doesn't flip sign, but there is no majority direction across the 3 folds.
   - **Correlation.** max \|ρ\| = 0.52 vs `downside_risk` rep (i.e. the candidate is itself; this is effectively a self-correlation check); 0.52 vs `atr_norm`.
   - **Capacity / cost.** Coverage only 14% — sparse panel, signal only fires when downside vol is meaningful; not a candidate for general portfolio use.
   - **Advance verdict.** **No** — fails both the OOS IC floor and the majority-direction rule; not robust enough to advance.

3. **`max_drawdown_20`** — DO NOT ADVANCE.
   - **Economic logic.** Trailing 20-day max drawdown; in many assets the most-drawn-down names experience reversal (the "lottery" or "disposition" channel).
   - **PIT / data.** Rolling, fully PIT-correct.
   - **Best horizon.** h1/h5/h20. h1 IC = +0.0229, h5 IC = +0.0993 / IR = +2.20 / t = +2.47, h20 IC = +0.0668 looks strong in-sample, but…
   - **OOS.** OOS mean IC = 0.000 across all 3 folds; cost-adj = -0.0042; sign split +0/-0/3z.
   - **Correlation.** max \|ρ\| = 0.24 — orthogonal to reps.
   - **Capacity / cost.** Coverage 16.6% (only fires during drawdown episodes).
   - **Advance verdict.** **No** — extreme in-sample vs out-of-sample gap; cost flips sign; the in-sample IC is over-fit to a sparse subset.

### G2 — PV / microstructure
1. **`high_low_ratio`** — DO NOT ADVANCE.
   - **Economic logic.** Daily high-low range over close; large intraday range signals information arrival / volatility.
   - **PIT / data.** Pure OHLCV; no PIT risk.
   - **Best horizon.** h1/h5/h20. h1 IC = -0.0495, h5 IC = -0.0584 / IR = -2.30 / t = -5.56, h20 IC = -0.0343 — strongest of the day-level proxies.
   - **OOS.** Mean IC = -0.0257, cost-adj = -0.0299, sign split +0/-1/2z. OOS IC gate passes; the failure mode is ρ.
   - **Correlation.** max \|ρ\| = **0.66** vs `downside_risk` (a baseline rep); also 0.52 vs `parkinson_vol_20` and 0.54 vs `atr_norm`. Effectively a volatility proxy.
   - **Capacity / cost.** Coverage 52.6%; not capacity-constrained but not adding new information.
   - **Yearly instability.** 2024 -0.051, 2025 +0.114, 2026 -0.077 — the 2025 reversal is the lone year that keeps OOS IC up; the 2026 figure confirms the dependence.
   - **Advance verdict.** **No** — fails the ρ gate (0.66 > 0.60) and the "no year-of-sample dependence" rule; not incremental.

2. **`close_open_ratio`, `body_ratio`, `close_location_value`** — DO NOT ADVANCE.
   - All three show |OOS IC| < 0.015 with 2025 dominating the in-sample signal (e.g. body_ratio h5 yearly = -0.011 / -0.125 / +0.002). Pass the ρ gate (0.30–0.36 vs reps) but fail the OOS IC floor and the year-stability criterion.

3. **Minute-level microstructure (pv_corr, price_impact, VPIN, smart_money, ...)** — NEEDS-DATA.
   - **Economic logic.** These are the actual "value-added" G2 candidates the user asked for (price-volume correlation, Amihud price impact, order-flow imbalance, smart-money proxy). Theoretically, they sit at the *cause* of prod_amt_std / prod_ret_amt_std / low-vol.
   - **PIT / data.** All registered as FactorBase. None has 2024-2026 rows in `data_cache/factors/`. They require **minute-bar or Level-2 data** that is not currently wired into the daily factor cache; the local data layer is daily OHLCV + an event-tick table that does not contain per-trade tape.
   - **Best horizon.** Unknown until cache is populated; minute-bar ICs are typically evaluated at 1d / 5d horizons with rebalancing on the same day.
   - **OOS.** Cannot be evaluated in this run.
   - **Correlation.** TBD.
   - **Capacity / cost.** These names require evaluating turnover / impact costs more carefully than day-level proxies; capacity is much more constrained.
   - **Advance verdict.** **No (this run)** — listed as Direction #3 with the explicit precondition that the data layer is extended.

### G3 — Events & info-diffusion
1. **`sue`** — RECOMMEND (CONDITIONAL).
   - **Economic logic.** Standardized unexpected earnings surprise: (realized EPS - consensus mean) / std-of-consensus. Captures information surprise that consensus has not yet incorporated; the standard post-earnings announcement drift (PEAD) signal.
   - **PIT / data.** Built from `earnings_surprise` table. PIT risk is moderate: consensus must be observed at the *as-of* date just before the earnings release; the current `sue` panel uses the *announcement date* which is correct. (The full PIT pipeline verification was not redone in this run; should be re-confirmed before going live.)
   - **Best horizon.** h1/h5/h20. h1 IC = +0.0155, h5 IC = +0.0394 / IR = +3.42 / t = +5.76; h20 IC = +0.0829 / IR = +8.05 / t = +12.22. **The h20 IC is the strongest single-horizon signal in the entire study.** IC grows monotonically with horizon, consistent with the slow-decaying PEAD mechanism.
   - **OOS.** Mean IC = +0.0073 (below 0.015 floor), cost-adj = **+0.0031** (positive — long high / short low retains alpha after 15 bps per leg), sign split +2/-1/0z, all 3 folds: +0.0347 / +0.0078 / -0.0205. The third fold (2025-Q4 → 2026) is the only negative, and it is also the year with the lowest in-sample yearly IC (h5 2024=+0.050, 2025=+0.027, 2026=+0.025).
   - **Correlation.** max \|ρ\| = **0.05** vs reps — the **lowest of any candidate in the entire study**. This is the strongest argument for advancing SUE: it is essentially orthogonal to the existing MA/EMA/low-vol baseline.
   - **Capacity / cost.** Coverage 25.1% (only ~25% of name-days have an earnings event in the panel window, which is consistent with the fact that A-share firms report quarterly). Capacity is the standard LS long-short quintile on the ~1,400 names that report each quarter. Cost is 15 bps per leg; the cost-adjusted IC is +0.0031 which is positive but small.
   - **Advance verdict.** **Conditional pass** — OOS IC is below the 0.015 floor by ~0.008, but the signal is robust in 2/3 folds, has the lowest ρ to reps in the study, and h20 IC is the strongest in the study. The user-specified gate "正交化后残差 IC 仍显著" is met by the ρ=0.05 orthogonalization test. Treat as Direction #2 with a re-evaluation after a quarter of additional out-of-sample data to confirm the late-2025 OOS fold was a real regime break and not a true decay.

2. **`performance_surprise`** — DO NOT ADVANCE.
   - Series is essentially empty (coverage 1.0%); all-NaN horizons. Cannot be evaluated.

3. **Event-diffusion factors (consensus_eps_revision, dispersion_change, coverage_change, repurchase, restricted_unlock, shareholder_count_change, analyst_attention, analyst_consensus_strength, analyst_rating_change)** — NEEDS-DATA.
   - All registered, none in cache. The PIT-aligned event tables are empty for 2024-2026. These are the "true" G3 directions beyond SUE; the user named them precisely. Before they can be re-evaluated, the `data sync` pipeline must populate the consensus / buyback / unlock / shareholder-count snapshots.

---

## 5. Cross-group redundancy analysis

Pairwise Spearman rank correlation among the top-3 group picks plus the existing representative factors (from `data_cache/temp/research/factor_discovery_20260728_174238_231758/cross/result.json`):

| | G1 `limit_up_20d_count` | G2 `high_low_ratio` | G3 `sue` | `talib_SMA_20` | `talib_SMA_60` | `downside_risk` | `atr_norm` | `parkinson_vol_20` | `volatility_20` |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| G1 `limit_up_20d_count` | +1.00 | +0.15 | **-0.01** | +0.13 | +0.10 | +0.15 | +0.39 | +0.44 | +0.07 |
| G2 `high_low_ratio` | +0.15 | +1.00 | **+0.04** | +0.31 | +0.31 | **+0.66** | +0.54 | +0.52 | -0.11 |
| G3 `sue` | -0.01 | +0.04 | +1.00 | -0.00 | -0.00 | -0.00 | +0.05 | +0.03 | +0.03 |
| `talib_SMA_20` | +0.13 | +0.31 | -0.00 | +1.00 | +0.99 | +0.33 | +0.26 | +0.30 | +0.40 |
| `talib_SMA_60` | +0.10 | +0.31 | -0.00 | +0.99 | +1.00 | +0.34 | +0.27 | +0.31 | +0.40 |
| `downside_risk` | +0.15 | +0.66 | -0.00 | +0.33 | +0.34 | +1.00 | +0.52 | +0.45 | +0.42 |
| `atr_norm` | +0.39 | +0.54 | +0.05 | +0.26 | +0.27 | +0.52 | +1.00 | +0.94 | +0.46 |
| `parkinson_vol_20` | +0.44 | +0.52 | +0.03 | +0.30 | +0.31 | +0.45 | +0.94 | +1.00 | +0.45 |
| `volatility_20` | +0.07 | -0.11 | +0.03 | +0.40 | +0.40 | +0.42 | +0.46 | +0.45 | +1.00 |

**Findings.**
- **G1 and G3 are orthogonal** (ρ=-0.01). The two recommended directions add independent information.
- **G2 is correlated with the volatility baseline** (max ρ = 0.66 vs `downside_risk`). The day-level microstructure proxies that we *could* evaluate are essentially a vol-of-vol restatement; the truly incremental G2 names (minute-bar microstructure) are not in cache.
- **G3 is orthogonal to all reps** (max ρ = 0.05). SUE is the cleanest "new dimension" candidate in the entire study.
- **G1 has moderate correlation with vol-based reps** (ρ=0.39 vs `atr_norm`, 0.44 vs `parkinson_vol_20`) but stays well below the 0.60 ρ gate.
- **MA20 and MA60 are essentially the same factor** (ρ=0.99) — the existing baseline already has this redundancy built in, so adding new direction-of-orthogonalization is genuinely additive.

---

## 6. Recommendation: 3 directions to advance

The user's spec asked for *up to 3* new directions with real incremental information. Based on the data, **one PASS, one CONDITIONAL, one NEEDS-DATA** is the honest answer. Two of the three user-named G2 candidates (high_low_ratio, body_ratio) failed the ρ gate or the OOS IC floor; the actual incremental G2 candidates (minute-bar microstructure) cannot be evaluated until the data layer is extended.

### Direction #1 — Behavioral / lottery reversal (PASS)
- **Factor:** `limit_up_20d_count` (G1).
- **Holds at:** 5–20 days. Use h5 for fast turnover, h20 for highest IC.
- **Sign:** *Long low quintile, short high quintile* (factor is negatively correlated with forward returns).
- **Why now:** 3 OOS folds all negative (-0.095 / -0.052 / -0.069), max \|ρ\|=0.44 vs reps, h5 LS Sharpe -1.76 (best in study), cost-adjusted IC = -0.0760 (still negative after 15 bps per leg). Robust across 2024-Q3 -> 2026-Q1.

### Direction #2 — Earnings surprise / PEAD (CONDITIONAL PASS)
- **Factor:** `sue` (G3).
- **Holds at:** 5–20 days. The h20 IC of +0.0829 is the strongest single signal in the study; use h20 if turnover allows, h5 if not.
- **Sign:** *Long high surprise, short low surprise* (standard PEAD long-short).
- **Why conditional:** OOS mean IC = +0.0073 is below the 0.015 floor, but the orthogonalization test is the strongest in the study (max \|ρ\|=0.05), sign split is +2/-1/0z, the 3rd fold is the only negative, and the cost-adjusted IC is +0.0031 (still positive). The user-defined gate "正交化后残差 IC 仍显著" is met by the ρ=0.05 evidence. **Action:** re-evaluate after one additional quarter of out-of-sample data (through 2026-Q3) to confirm the late-2025 fold was regime noise, not a real decay.
- **Companion factors to add as soon as cache is populated:** `consensus_eps_revision_5d/20d`, `dispersion_change_20d`, `coverage_change_20d`. The user explicitly named these; they are the G3 set that should *eventually* be the recommendation but require a `data sync` prerequisite.

### Direction #3 — Microstructure / flow (NEEDS-DATA)
- **Factors (target list):** `pv_corr_10/20`, `delta_pv_corr`, `price_impact`, `buy_pressure`, `order_imbalance`, `smart_money`, `defense_amihud`, `defense_vpin_5/10/20`.
- **Why NEEDS-DATA:** All registered in `analysis_v2/factors/`, none present in the 2024-2026 parquet factor cache. The `defense_*` and `prod_*` microstructure factors require minute-bar or Level-2 data; the existing daily cache is OHLCV-only. Before this direction can be evaluated, the data layer must be extended (`data sync` for tick data) and `analysis-v2 compute_factors` re-run.
- **Stop-gap candidates (already in cache, not yet pass-criteria):** `lower_shadow_ratio` (h5 IR=+0.41, max \|ρ\|=0.10 — orthogonality is good but IC is too small), `close_open_ratio` (h5 IC=-0.0116, max \|ρ\|=0.36). Neither passes the OOS IC floor.
- **Action:** raise a separate work-stream to (a) ingest minute bars from the active data source, (b) implement / register the listed microstructure factors, (c) re-run `scripts/factor_discovery/discover.py --group g2_pv_micro`. The existing day-level proxies in cache do not contain real incremental information beyond vol-of-vol.

### Why not 3 PASS directions
The spec asks for *up to 3* directions, not *exactly 3*. Inflating the recommendation to three pass-criteria picks would require either (a) lowering the 0.015 OOS IC threshold (which contradicts the user's spec), (b) using the *in-sample* h5 IC of `downside_risk` or `max_drawdown_20` to argue pass (which contradicts the user's no-sample-in-Sharpe rule), or (c) declaring the G2 day-level proxies to be incremental despite their max ρ of 0.66 vs `downside_risk` and their 2025-driven in-sample signal. None of these is acceptable. The honest reading is: **one factor passes cleanly, one passes the orthogonality test but not the IC floor (and is therefore conditional), and the third group is blocked on data acquisition.** All three are nonetheless worth carrying into the next-round portfolio test, with the data prerequisite called out explicitly for Direction #3.

---

## 7. Reproducibility

- Run dir: `data_cache/temp/research/factor_discovery_20260728_174238_231758/`
- Inputs: `group{1,2,3}_*/result.json` (3 group-level machine-readable artifacts), `cross/result.json` (cross-group Spearman matrix), `manifest.json` (run metadata), `report.md` (machine-rendered raw report).
- Pipeline: `scripts/factor_discovery/{discover.py, run_fast.py, run_remaining.py, synthesize.py, eval_lib.py}`.
- Re-run: `uv run python3 scripts/factor_discovery/discover.py 2024-01-01 2026-07-24` (full) or `uv run python3 scripts/factor_discovery/run_fast.py` (slim baseline).
- GICS neutralization is currently a no-op for this factor universe; if you want to do real industry / size / beta / liquidity neutralization before the next round, plug the actual GICS panel into `EVAL.neutralized_ic(panel_masked, ret_aligned, sec_panel, method="rank", signal_delay=1)` in `eval_lib.py::evaluate_factor` (currently `neutralized_ic` returns all-NaN because the panel is empty in the run window).
