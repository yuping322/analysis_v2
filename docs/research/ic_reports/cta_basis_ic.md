# CTA Cross-Asset Futures Basis — IC Evaluation (A2)

**Generated**: 2026-07-20 16:04
**IS**: 2022-01-01 -> 2024-12-31  |  **OOS**: 2025-01-01 -> 2026-06-30
**Commodities**: 15
**Method**: Cross-sectional Spearman rank IC across commodities

> ⚠️ Single-contract proxy evaluation. True roll_yield requires F1/F2 multi-contract data.

## Commodity Universe

| Symbol | Name | Rows | Avg Basis (settle-close)/settle | Direction |
|--------|------|------|-------------------------------|-----------|
| I | 铁矿石 | 1098 | -0.0005 | contango |
| CU | 沪铜 | 1098 | -0.0002 | contango |
| HC | 热轧卷板 | 1098 | +0.0001 | backwardation |
| FG | 玻璃 | 1098 | +0.0007 | backwardation |
| EB | 苯乙烯 | 1098 | -0.0002 | contango |
| SP | 纸浆 | 1098 | -0.0001 | contango |
| BU | 沥青 | 1098 | -0.0005 | contango |
| AL | 沪铝 | 1098 | -0.0001 | contango |
| AG | 沪银 | 1098 | -0.0005 | contango |
| SM | 硅锰 | 1098 | +0.0005 | backwardation |
| SF | 硅铁 | 1098 | +0.0007 | backwardation |
| PK | 花生 | 1098 | +0.0002 | backwardation |
| RM | 菜粕 | 1098 | -0.0001 | contango |
| A | 豆一 | 1098 | -0.0002 | contango |
| PB | 铅 | 1098 | -0.0002 | contango |

## Factor Definitions

| Factor | Description | Formula |
|--------|-------------|---------|
| `cta_roll_proxy` | Roll yield proxy | (settle - close) / settle daily |
| `cta_oi_signal` | OI momentum | open_interest 20d % change |
| `cta_basis_z` | Basis z-score | (close/settle-1), 60d z-score |

## IC Results (commodity-level cross-section)

| Factor | Period | 5d IC | 5d IR | 5d Win | 10d IC | 10d IR | 10d Win | 20d IC | 20d IR | 20d Win | N |
|--------|--------|-------|-------|--------|--------|--------|---------|--------|--------|---------|---|
| `cta_basis_z` | IS | -0.0010 | -0.004 | 48% | -0.0039 | -0.013 | 50% | -0.0034 | -0.012 | 49% | 706 |
| `cta_oi_signal` | IS | +0.0196 | +0.069 | 52% | +0.0277 | +0.105 | 53% | +0.0304 | +0.113 | 53% | 706 |
| `cta_roll_proxy` | IS | +0.0009 | +0.003 | 50% | +0.0118 | +0.038 | 50% | +0.0127 | +0.041 | 52% | 725 |
| `cta_basis_z` | OOS | -0.0317 | -0.103 | 44% | -0.0409 | -0.140 | 42% | -0.0287 | -0.092 | 43% | 359 |
| `cta_oi_signal` | OOS | -0.0449 | -0.176 | 43% | -0.0539 | -0.203 | 42% | -0.0532 | -0.190 | 38% | 359 |
| `cta_roll_proxy` | OOS | +0.0231 | +0.070 | 54% | +0.0312 | +0.100 | 54% | +0.0196 | +0.061 | 55% | 359 |

## IS→OOS Decay Analysis

| Factor | Horizon | IS IC | OOS IC | Decay | Verdict |
|--------|---------|-------|--------|-------|---------|
| `cta_basis_z` | 5d | `-0.0010` | `-0.0317` | +3010% | UNSTABLE |
| `cta_basis_z` | 10d | `-0.0039` | `-0.0409` | +935% | UNSTABLE |
| `cta_basis_z` | 20d | `-0.0034` | `-0.0287` | +733% | UNSTABLE |
| `cta_oi_signal` | 5d | `+0.0196` | `-0.0449` | +329% | UNSTABLE |
| `cta_oi_signal` | 10d | `+0.0277` | `-0.0539` | +295% | UNSTABLE |
| `cta_oi_signal` | 20d | `+0.0304` | `-0.0532` | +275% | UNSTABLE |
| `cta_roll_proxy` | 5d | `+0.0009` | `+0.0231` | +0% | PASS |
| `cta_roll_proxy` | 10d | `+0.0118` | `+0.0312` | -164% | UNSTABLE |
| `cta_roll_proxy` | 20d | `+0.0127` | `+0.0196` | -54% | PASS |

## Next Steps

- Download multi-contract futures data from AKShare for true roll_yield = log(F1/F2)/dte
- Map commodity signals to stock sector ETFs for cross-market prediction
- Evaluate with larger commodity universe (incl. RB=螺纹钢, SC=原油, TA=PTA, MA=甲醇)