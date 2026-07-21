# News Sentiment Factor IC Evaluation Report

Generated: 2026-07-19 18:35

## Data Coverage

- **Pool**: hs300 (293 stocks)
- **Date range**: 2026-05-20 ~ 2026-07-17
- **Total dates with sentiment data**: 42
- **Total rows**: 12,294

### scrd_* Column Coverage (merged parquet)

| Column | Non-null Rows | Pct | Dates w/ Data | Date Pct |
|---|---:|---:|---:|---:|

**Note**: The akshare East Money community APIs provide only the most recent ~30-60 trading days 
of sentiment data. Historical backtesting requires accumulating data over time (daily/weekly pipeline 
runs) or using alternative data sources.

## Cross-Sectional IC Results

Methodology: For each date, compute Spearman rank correlation between 
factor values and forward returns across all hs300 stocks. 
IS period: first 70% of available dates. OOS period: last 30%.

### daily_sentiment

| Horizon | Period | Mean IC | IC IR | Win Rate | N Dates |
|---|---:|---:|---:|---:|
| 5d | IS | 0.0569 | 0.446 | 57.1% | 7 |
| 5d | OOS | 0.0441 | 0.652 | 75.0% | 4 |
| 5d | Full | 0.0522 | 0.494 | 63.6% | 11 |
| 20d | IS | nan | nan | nan% | 0 |
| 20d | OOS | nan | nan | nan% | 0 |
| 20d | Full | nan | nan | nan% | 0 |

### sentiment_5d_ma

| Horizon | Period | Mean IC | IC IR | Win Rate | N Dates |
|---|---:|---:|---:|---:|
| 5d | IS | 0.0209 | 0.181 | 57.1% | 7 |
| 5d | OOS | 0.0867 | 1.292 | 100.0% | 3 |
| 5d | Full | 0.0406 | 0.390 | 70.0% | 10 |
| 20d | IS | nan | nan | nan% | 0 |
| 20d | OOS | nan | nan | nan% | 0 |
| 20d | Full | nan | nan | nan% | 0 |

### sentiment_5d_change

| Horizon | Period | Mean IC | IC IR | Win Rate | N Dates |
|---|---:|---:|---:|---:|
| 5d | IS | -0.0318 | -0.319 | 50.0% | 4 |
| 5d | OOS | -0.1205 | -1.696 | 0.0% | 2 |
| 5d | Full | -0.0613 | -0.645 | 33.3% | 6 |
| 20d | IS | nan | nan | nan% | 0 |
| 20d | OOS | nan | nan | nan% | 0 |
| 20d | Full | nan | nan | nan% | 0 |

## Summary

| Factor | 5d IC | 5d IR | 5d Win | 20d IC | 20d IR | 20d Win |
|---|---:|---:|---:|---:|---:|---:|
| daily_sentiment | 0.0522 | 0.494 | 63.6% | nan | nan | nan% |
| sentiment_5d_ma | 0.0406 | 0.390 | 70.0% | nan | nan | nan% |
| sentiment_5d_change | -0.0613 | -0.645 | 33.3% | nan | nan | nan% |

## Factor Registry Integration

The following three factors are registered in the `FactorRegistry` under the `news_sentiment` group:

- `daily_sentiment` — Composite sentiment score
- `sentiment_5d_ma` — 5-day moving average
- `sentiment_5d_change` — 5d trend (daily_sentiment change)

See `analysis_v2/evaluation/eval_news_sentiment.py` for the evaluation code and 
`analysis_v2/analysis_v2/factors/news_sentiment_registry.py` for the FactorRegistry registration.

## Data Pipeline

```bash
python -m analysis_v2.data_pipeline --pool hs300 --start 2024-01-01 --end 2026-06-30
```
