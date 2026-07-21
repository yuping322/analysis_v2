# CB Alpha — 3 Novel Factor IC Evaluation

**Generated**: 2026-07-20 16:04
**IS**: 2023-01-01 -> 2024-12-31  |  **OOS**: 2025-01-01 -> 2025-06-30
**Method**: Cross-sectional Spearman rank IC

## Factor Definitions

| Factor | Description | Formula |
|--------|-------------|---------|
| `cb_rv_skew` | RV skew | CB 60d vol / underlying 60d vol - 1, cross-sectional rank |
| `cb_credit_spread` | Credit spread | bond_value / close - 1, cross-sectional rank |
| `cb_dist_to_conv` | Distance to conversion | underlying_close / convert_price - 1, cross-sectional rank |

## Results

| Factor | Period | 5d IC | 5d IR | 5d Win | 10d IC | 10d IR | 10d Win | 20d IC | 20d IR | 20d Win | N |
|--------|--------|-------|-------|--------|--------|--------|---------|--------|--------|---------|---|
| `cb_credit_spread` | IS | +0.1045 | +0.386 | 66% | +0.1287 | +0.483 | 70% | +0.1624 | +0.637 | 71% | 484 |
| `cb_dist_to_conv` | IS | -0.0761 | -0.392 | 35% | -0.0920 | -0.480 | 31% | -0.1161 | -0.626 | 27% | 484 |
| `cb_rv_skew` | IS | -0.0534 | -0.315 | 38% | -0.0592 | -0.359 | 35% | -0.0661 | -0.414 | 33% | 464 |
| `cb_credit_spread` | OOS | +0.0197 | +0.064 | 50% | +0.0030 | +0.010 | 42% | +0.0014 | +0.005 | 41% | 117 |
| `cb_dist_to_conv` | OOS | -0.0615 | -0.260 | 38% | -0.0698 | -0.312 | 42% | -0.0815 | -0.381 | 38% | 117 |
| `cb_rv_skew` | OOS | -0.0106 | -0.051 | 44% | -0.0084 | -0.042 | 49% | -0.0098 | -0.052 | 52% | 117 |

## IS→OOS Decay Analysis

| Factor | Horizon | IS IC | OOS IC | Decay | Verdict |
|--------|---------|-------|--------|-------|---------|
| `cb_credit_spread` | 5d | `+0.1045` | `+0.0197` | +81% | PASS |
| `cb_credit_spread` | 10d | `+0.1287` | `+0.0030` | +98% | WEAK |
| `cb_credit_spread` | 20d | `+0.1624` | `+0.0014` | +99% | WEAK |
| `cb_dist_to_conv` | 5d | `-0.0761` | `-0.0615` | -19% | PASS |
| `cb_dist_to_conv` | 10d | `-0.0920` | `-0.0698` | -24% | PASS |
| `cb_dist_to_conv` | 20d | `-0.1161` | `-0.0815` | -30% | PASS |
| `cb_rv_skew` | 5d | `-0.0534` | `-0.0106` | -80% | PASS |
| `cb_rv_skew` | 10d | `-0.0592` | `-0.0084` | -86% | WEAK |
| `cb_rv_skew` | 20d | `-0.0661` | `-0.0098` | -85% | WEAK |