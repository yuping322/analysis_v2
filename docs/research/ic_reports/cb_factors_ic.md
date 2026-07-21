# Convertible Bond Factors — IC Evaluation Report

**Generated**: 2026-07-20 14:06
**Data**: `data/cb/cb_daily.parquet`
**IS**: 2023-01-01 → 2025-06-30 | **OOS**: 2025-07-01 → 2026-06-30
**Horizons**: 5d / 10d / 20d forward CB log returns
**IC method**: Cross-sectional Spearman rank IC per date

## Factor Definitions

| Factor | Description | Data Source |
|--------|-------------|-------------|
| `cb_underlying_momentum` | Underlying momentum 20d | CB underlying_close |
| `cb_underlying_reversal` | Underlying reversal 5d | CB underlying_close |
| `cb_premium` | Conversion premium (negated) | CB daily |
| `cb_premium_5d` | Premium 5d change (negated) | CB daily |
| `cb_delta` | Delta (conv_value/(conv_value+bond_value)) | CB daily |
| `cb_double_low` | Double-low rank (price + premium) | CB daily |
| `cb_ytm` | YTM proxy (-bond_premium) | CB daily |
| `cb_convexity` | Delta change over 20d | CB daily |
| `cb_liquidity` | Liquidity (20d avg amount) | CB daily |

## Primary Results: IS vs OOS

| Factor | Period | 5d IC | 5d IR | 5d Win | 10d IC | 10d IR | 10d Win | 20d IC | 20d IR | 20d Win | N |
|--------|--------|-------|-------|--------|--------|--------|---------|--------|--------|---------|---|
| `cb_convexity` | IS | -0.0085 | -0.058 | 50% | -0.0163 | -0.117 | 47% | -0.0236 | -0.176 | 49% | 581 |
| `cb_delta` | IS | -0.0693 | -0.324 | 38% | -0.0818 | -0.388 | 35% | -0.1042 | -0.508 | 31% | 601 |
| `cb_double_low` | IS | +0.0605 | +0.373 | 64% | +0.0744 | +0.443 | 65% | +0.0943 | +0.544 | 67% | 601 |
| `cb_liquidity` | IS | - | - | - | - | - | - | - | - | - | 0 (pending) |
| `cb_premium` | IS | -0.0253 | -0.183 | 43% | -0.0278 | -0.200 | 40% | -0.0356 | -0.264 | 38% | 601 |
| `cb_premium_5d` | IS | +0.0286 | +0.261 | 62% | +0.0254 | +0.247 | 62% | +0.0160 | +0.166 | 54% | 596 |
| `cb_underlying_momentum` | IS | -0.0236 | -0.210 | 42% | -0.0299 | -0.286 | 40% | -0.0372 | -0.337 | 39% | 581 |
| `cb_underlying_reversal` | IS | +0.0072 | +0.062 | 51% | +0.0075 | +0.066 | 53% | +0.0077 | +0.071 | 52% | 596 |
| `cb_ytm` | IS | +0.0883 | +0.313 | 63% | +0.1046 | +0.376 | 64% | +0.1316 | +0.484 | 66% | 601 |
| `cb_convexity` | OOS | +0.0012 | +0.011 | 51% | +0.0085 | +0.073 | 56% | +0.0188 | +0.202 | 60% | 242 |
| `cb_delta` | OOS | -0.0276 | -0.135 | 46% | -0.0289 | -0.130 | 48% | -0.0344 | -0.152 | 40% | 242 |
| `cb_double_low` | OOS | -0.0316 | -0.140 | 42% | -0.0377 | -0.172 | 42% | -0.0409 | -0.182 | 43% | 242 |
| `cb_liquidity` | OOS | - | - | - | - | - | - | - | - | - | 0 (pending) |
| `cb_premium` | OOS | -0.0369 | -0.374 | 37% | -0.0412 | -0.390 | 36% | -0.0449 | -0.436 | 34% | 242 |
| `cb_premium_5d` | OOS | -0.0005 | -0.005 | 50% | -0.0130 | -0.130 | 46% | +0.0133 | +0.123 | 55% | 242 |
| `cb_underlying_momentum` | OOS | -0.0289 | -0.200 | 40% | -0.0125 | -0.084 | 45% | -0.0004 | -0.003 | 45% | 242 |
| `cb_underlying_reversal` | OOS | +0.0257 | +0.197 | 60% | +0.0234 | +0.153 | 57% | +0.0022 | +0.015 | 53% | 242 |
| `cb_ytm` | OOS | -0.0029 | -0.009 | 50% | -0.0064 | -0.020 | 47% | -0.0019 | -0.006 | 56% | 242 |

## Rolling IS Evaluation (Year by Year)

> Purpose: detect overfitting by comparing each year's IS IC to the final OOS period.

| Factor | Period | 5d IC | 5d IR | 5d Win | 20d IC | 20d IR | 20d Win | N |
|--------|--------|-------|-------|--------|--------|--------|---------|---|
| `cb_convexity` | 2023 | +0.0162 | +0.158 | 55% | +0.0300 | +0.334 | 66% | 222 |
| `cb_delta` | 2023 | -0.0692 | -0.334 | 36% | -0.1520 | -0.764 | 23% | 242 |
| `cb_double_low` | 2023 | +0.0776 | +0.401 | 66% | +0.1400 | +0.713 | 76% | 242 |
| `cb_liquidity` | 2023 | - | - | - | - | - | - | - |
| `cb_premium` | 2023 | -0.0069 | -0.070 | 48% | -0.0365 | -0.376 | 37% | 242 |
| `cb_premium_5d` | 2023 | +0.0424 | +0.436 | 68% | +0.0379 | +0.434 | 65% | 237 |
| `cb_underlying_momentum` | 2023 | +0.0038 | +0.043 | 52% | +0.0175 | +0.219 | 57% | 222 |
| `cb_underlying_reversal` | 2023 | -0.0026 | -0.025 | 45% | -0.0146 | -0.154 | 41% | 237 |
| `cb_ytm` | 2023 | +0.0951 | +0.349 | 64% | +0.1973 | +0.754 | 77% | 242 |
| `cb_convexity` | 2024 | +0.0053 | +0.032 | 55% | -0.0218 | -0.166 | 49% | 242 |
| `cb_delta` | 2024 | -0.0811 | -0.385 | 37% | -0.0824 | -0.415 | 31% | 242 |
| `cb_double_low` | 2024 | +0.0670 | +0.522 | 68% | +0.0886 | +0.624 | 70% | 242 |
| `cb_liquidity` | 2024 | - | - | - | - | - | - | - |
| `cb_premium` | 2024 | -0.0372 | -0.232 | 39% | -0.0271 | -0.168 | 42% | 242 |
| `cb_premium_5d` | 2024 | +0.0279 | +0.215 | 60% | +0.0097 | +0.090 | 48% | 242 |
| `cb_underlying_momentum` | 2024 | -0.0234 | -0.202 | 41% | -0.0547 | -0.522 | 31% | 242 |
| `cb_underlying_reversal` | 2024 | +0.0029 | +0.023 | 52% | +0.0120 | +0.114 | 58% | 242 |
| `cb_ytm` | 2024 | +0.1145 | +0.422 | 67% | +0.1289 | +0.526 | 66% | 242 |
| `cb_convexity` | 2025-H1 | -0.0841 | -0.543 | 29% | -0.1289 | -0.876 | 15% | 117 |
| `cb_delta` | 2025-H1 | -0.0451 | -0.196 | 44% | -0.0504 | -0.240 | 50% | 117 |
| `cb_double_low` | 2025-H1 | +0.0119 | +0.083 | 54% | +0.0114 | +0.078 | 44% | 117 |
| `cb_liquidity` | 2025-H1 | - | - | - | - | - | - | - |
| `cb_premium` | 2025-H1 | -0.0387 | -0.249 | 39% | -0.0510 | -0.363 | 35% | 117 |
| `cb_premium_5d` | 2025-H1 | +0.0019 | +0.025 | 56% | -0.0156 | -0.211 | 44% | 117 |
| `cb_underlying_momentum` | 2025-H1 | -0.0761 | -0.606 | 24% | -0.1049 | -0.862 | 21% | 117 |
| `cb_underlying_reversal` | 2025-H1 | +0.0361 | +0.306 | 62% | +0.0439 | +0.344 | 64% | 117 |
| `cb_ytm` | 2025-H1 | +0.0197 | +0.064 | 50% | +0.0014 | +0.005 | 41% | 117 |

## Known Pitfalls (from prior research)

- **cb_double_low**: IS ICIR=+0.72 → OOS=+0.004 — classic overfit.
  Rolling IS should show declining IC by year.
- **cb_ytm**: IS ICIR=+0.53 → OOS=-0.003 — classic overfit.
  Any positive rolling IS IC may degrade in the next year.
- **cb_underlying_momentum**: prior IS ICIR=-0.13 → OOS=-0.41 — OOS stronger. Negative sign is unusual; verify direction.

## Data Caveats

- CB daily data: `/Users/fengzhi/Downloads/git2/QuantGPT/data/cb/cb_daily.parquet`
- **cb_liquidity**: `data_pending` — CB daily parquet lacks `amount`/`volume` columns.
  Requires alternate data source (AKShare bond_cb_jsl or Tushare cb_daily with turnover).
- Stock-type factors use `underlying_close` from CB data (not from separate stock parquet).
