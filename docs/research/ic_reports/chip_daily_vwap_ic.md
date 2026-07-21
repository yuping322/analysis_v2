# B+1: Chip Distribution — Daily VWAP Cost IC Evaluation

**Generated**: 2026-07-20 16:09
**IS**: 2024-01-01 -> 2025-12-31 | **OOS**: 2026-01-01 -> 2026-06-30
**Stocks**: up to 500 | **Method**: Cross-sectional Spearman rank IC

> ⚠️ Original B+1 target (tick-level CPV) blocked: no tick/intraday data on disk.
> This is the practical daily-level alternative using VWAP and turnover.

## Factor Definitions

| Factor | Description |
|--------|-------------|
| `chip_vwap_gap_20d` | (close - vwap_sma20) / vwap_sma20, ranked |
| `chip_vwap_gap_60d` | (close - vwap_sma60) / vwap_sma60, ranked |
| `chip_turnover_z` | (turnover - sma20) / std20, ranked |
| `chip_cost_depth` | (vwap - min20d) / (max20d - min20d), ranked |

## Results

| Factor | Period | 5d IC | 5d IR | 5d Win | 10d IC | 10d IR | 10d Win | 20d IC | 20d IR | 20d Win | N |
|--------|--------|-------|-------|--------|--------|--------|---------|--------|--------|---------|---|
| `chip_cost_depth` | IS | - | - | - | - | - | - | - | - | - | 0 |
| `chip_vwap_gap_20d` | IS | - | - | - | - | - | - | - | - | - | 0 |
| `chip_vwap_gap_60d` | IS | - | - | - | - | - | - | - | - | - | 0 |
| `chip_cost_depth` | OOS | -0.0598 | -0.519 | 30% | -0.0906 | -1.610 | 20% | - | - | - | 10 |
| `chip_turnover_z` | OOS | - | - | - | - | - | - | - | - | - | 0 |
| `chip_vwap_gap_20d` | OOS | +0.0708 | +1.101 | 100% | -0.0216 | - | 0% | - | - | - | 6 |
| `chip_vwap_gap_60d` | OOS | - | - | - | - | - | - | - | - | - | 0 |

## IS->OOS Decay

| Factor | Horizon | IS IC | OOS IC | Decay | Verdict |
|--------|---------|-------|--------|-------|---------|

## Comparison with PRP/CYQK_C proxy

- PRP: IS -0.079 -> OOS +0.031 (sign flip). Already in AV2 `chip_distribution`.
- CYQK_C: OOS IC +0.014 (-75% decay). Weak.
- chip_vwap_gap: daily VWAP alternative. Check whether decay < PRP.

## Next Steps

- If chip_vwap_gap OOS IC > 0.02, register as `chip_vwap` in AV2 FactorRegistry.
- True tick-level cost distribution still needs tick data pipeline.