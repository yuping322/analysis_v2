# scripts/research/factor_discovery/

Three-direction incremental factor discovery pipeline. Self-contained: code, evaluation
library, and run results all live under this directory.

## Layout

```
scripts/research/factor_discovery/
├── __init__.py
├── eval_lib.py                            # FactorCache + FactorEval + walk_forward_oos helpers
├── discover.py                            # Master runner — runs all 3 groups, full baseline set
├── run_fast.py                            # Slim runner — fewer baselines, faster iteration
├── run_remaining.py                       # Continue runner — re-evaluates G2/G3 with slim baseline
├── synthesize.py                          # Reads <run_dir>/{groupN}/result.json, writes report.md
├── smoke.py                               # Smoke test for the eval_lib pipeline
└── runs/
    └── <run_id>/                          # One folder per run, named factor_discovery_<date>_<run6>
        ├── FINAL_SYNTHESIS.md             # Final 1-page exec summary + per-group rankings + 3-direction rec
        ├── report.md                      # Machine-rendered raw report (all 3 groups)
        ├── manifest.json                  # Run metadata
        ├── cross/result.json              # Cross-group Spearman correlation matrix
        ├── group1_behavioral/result.json  # G1 — behavioral / tail / lottery reversal
        ├── group2_pv_micro/result.json    # G2 — price-volume / microstructure
        └── group3_events/result.json      # G3 — events / info-diffusion / PEAD
```

## What this pipeline does

Searches for cache-resident factors that have incremental information beyond the
existing MA / EMA / low-vol / prod_* baseline, across three thematic groups:

- **G1 — Behavioral & tail** (`limit_up_20d_count`, `downside_risk`, `max_drawdown_20`, …)
- **G2 — PV / microstructure** (`high_low_ratio`, `body_ratio`, `close_location_value`, …)
- **G3 — Events & info-diffusion** (`sue`, `performance_surprise`, …)

For each candidate it produces:

- 1/5/20-day rank IC, ICIR, 5-group spread, long-short annualized return, coverage
- 3-fold purged walk-forward (180d train / 80d test, 10-day embargo, 15 bps bilateral cost)
- Spearman rank correlation against 8 baseline reps (MA5/20/60, EMA10/20, downside_risk, atr_norm, parkinson_vol_20, volatility_20)

A candidate "advances" if OOS |IC| ≥ 0.015, majority-of-folds sign-consistent, |ρ| ≤ 0.6
vs reps (or residual IC remains significant), and post-cost marginal return > 0.

## Usage

```bash
# Full re-run (G1+G2+G3, all baselines)
uv run python3 scripts/research/factor_discovery/discover.py 2024-01-01 2026-07-24

# Fast slim-baseline re-run
uv run python3 scripts/research/factor_discovery/run_fast.py

# Continue / refresh a previous run with slim baseline
uv run python3 scripts/research/factor_discovery/run_remaining.py <existing_run_dir>

# Synthesize the per-group result.json files into a top-level report
uv run python3 scripts/research/factor_discovery/synthesize.py <run_dir>
```

`<run_dir>` is created under `data_cache/temp/research/<run_id>/` (this is the project
convention per `AGENTS.md`); once the run finishes it is **also** mirrored under
`runs/<run_id>/` here for archival so the directory is self-contained for review.

## Inputs the pipeline reads

- `analysis_v2.core.FactorCache` — for factor panels (`get`, `get_many`, `load_market_panel`, `with_returns`)
- `analysis_v2.evaluation.unified.FactorEval` — for `ic`, `ic_summary`, `ir`, `long_short`, `group_returns`, `significance`, `quality`, `factor_correlation_matrix`, `neutralized_ic`
- `analysis_v2.evaluation.pool_filters` — for universe masks (limit up/down, has_price, history length)

## Outputs the pipeline writes (per run)

| File | What |
| :-- | :-- |
| `group{1,2,3}_*/result.json` | Per-group machine-readable evaluation (1/5/20 IC, OOS folds, correlations, verdict) |
| `cross/result.json` | Spearman matrix of top picks vs baseline reps |
| `report.md` | Machine-rendered raw report (3 sections + cross-group + recommendation) |
| `manifest.json` | Run metadata (window, top picks, verdicts) |
| `FINAL_SYNTHESIS.md` | Hand-curated final 1-page exec summary with 7-field disclosure per pick |

## Known limitations

- **Industry neutralization** (`neutralized_ic`) currently returns all-NaN because the GICS panel
  inside `analysis_v2.core` is not aligned with the 2024-2026 factor panel; logged as
  `ic_neut_industry_mean = n/a` in every result row.
- **Turnover** is not separately logged in `walk_forward_oos`; the cost adjustment uses an
  assumed 40% average turnover and 15 bps per leg.
- **Cache coverage.** Of the 2821 registered FactorBase classes, only the subset with 2024-2026
  rows in `data_cache/factors/` is evaluated. Candidates registered in code but not in cache
  are marked `registered_unevaluated` in their group result.json and as `not-in-cache` in
  the rejected list. The most important misses: `max_ret_20`, `salience_str_5d/20d`,
  `skewness_20`, `downside_share_20`, `capital_gain_overhang`, `pv_corr_10/20`,
  `price_impact`, `buy_pressure`, `order_imbalance`, `smart_money`, `defense_amihud`,
  `defense_vpin_*`, `consensus_eps_revision_*`, `repurchase_intensity`,
  `restricted_unlock_impact`, `shareholder_count_change`, `analyst_attention`,
  `analyst_consensus_strength`, `analyst_rating_change`.
