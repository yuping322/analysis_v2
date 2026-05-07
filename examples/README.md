# Examples

This directory contains end-to-end examples showing how to use the analysis_v2 framework for various tasks.

## Available Examples

### factor_discovery_pipeline

A complete, end-to-end genetic algorithm factor mining pipeline that:

1. Loads 14 cached value/trend factors + computes 45 technical factors from OHLCV
2. Tests 6 mathematical transforms (raw, abs, log, sqrt, rank, zscore) on each factor
3. Computes 3-year rolling IC stability to find the most robust signals
4. Builds a low-correlation ensemble from the stable factors
5. Backtests the ensemble across the full period
6. Verifies results on the most recent 3 months

**Key insight discovered:** In A-shares, the most stable signal is "high volatility/turnover/price predicts negative returns" — a unified mean-reversion effect.

```
cd factor_discovery_pipeline
python run.py
```
