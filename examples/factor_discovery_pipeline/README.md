# Factor Discovery Pipeline

An end-to-end pipeline that discovers robust factors by analyzing 3-year IC stability across ~350 candidate factor transforms, builds a low-correlation ensemble, and backtests the results.

## What It Does

```mermaid
flowchart LR
    A[14 cached factors] --> D[Build panel<br/>3 years × 500 stocks]
    B[OHLCV data] --> C[Compute 45 tech factors<br/>MA/RSI/KDJ/ATR/CCI/vwap/...]
    C --> D
    D --> E[Apply 6 transforms<br/>raw / abs / log / sqrt / rank / zscore]
    E --> F[~350 candidates]
    F --> G[3-year rolling IC_IR]
    G --> H[Rank by stability]
    H --> I[Ensemble: low-correlation<br/>IC cluster selection]
    I --> J[Backtest: long-short<br/>quintile × 3 years]
    J --> K[Recent 3-month<br/>validation]
```

## Key Concepts

**IC (Information Coefficient):** Spearman rank correlation between factor value and next-day return, computed daily across the cross-section of stocks. Measures predictive power.

**IC_IR (IC Information Ratio):** Mean IC / Std(IC), annualized by √252. Measures signal-to-noise ratio of a factor.

**Rolling IC_IR:** IC_IR computed over 60-day rolling windows. A factor with consistent rolling IC_IR (low std, same sign) is more robust than one with high but erratic IC.

**Stability Score:** `|roll_ICIR_mean| × |IC_mean| / roll_ICIR_std`. Rewards factors that have large, consistent, and low-volatility predictive power.

**Ensemble:** Multiple low-correlation stable factors combined via equal-weight rank averaging. Reduces idiosyncratic risk and improves consistency.

## Usage

```bash
cd examples/factor_discovery_pipeline
python run.py
```

## Output

- `output/example_pipeline/ic_stability.csv` — Full ranking of all ~350 candidates
- `output/example_pipeline/ensemble.json` — Selected ensemble members
- `output/example_pipeline/backtest_results.json` — Backtest metrics

## Customization

Edit the variables at the top of `run.py`:
- `PERIOD` — date range (default: 2023-05-01 to 2026-04-30)
- `N_SYMBOLS` — number of stocks to sample (default: 500)
- `TRANSFORMS` — which mathematical transforms to apply
- `OUTPUT` — where to save results
