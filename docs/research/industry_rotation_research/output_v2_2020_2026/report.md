# Industry Rotation V2: Comprehensive Strategy Research

**Date**: 2026-07-10 04:06 UTC
**Period**: 2020-01-01 ~ 2026-06-30

## Executive Summary

**Recommended Strategy: C_vpt_20**

- Annualized return: **+46.52%** (vs EW benchmark +4.13%)
- Sharpe ratio: **1.399** (vs EW 0.289)
- Max drawdown: **-28.48%** (vs EW -45.05%)
- Win rate: 52.8%
- IS Sharpe (2020-2024): 1.260
- OOS Sharpe (2025-2026): 1.937
- Calmar ratio: 1.633

## 1. Industry Layer: Multi-Factor Composite (H1)

Composite_3f = z(momentum_60d) - z(crowding_davol20) + 0.5*z(prosperity_yoy)

- **momentum_60d**: 60d Sharpe on L1 industry index (L2 volume-weighted → L1)
- **crowding_davol20**: DAVOL20 (volume / 20d mean - 1), high = crowded
- **prosperity_yoy**: median netprofit_yoy of constituent stocks (quarterly ffill)

**H1 Finding**: Industry momentum has strongly NEGATIVE IC (-0.16 to -0.22) →
the A-share market is REVERSING at the industry level. Picking bottom-N (most.
fallen) industries outperforms picking top-N (strongest momentum). The multi-factor
composite (IC=-0.114) is slightly better than single momentum (IC=-0.125), confirming
that adding crowding + prosperity reduces noise but doesn't reverse the sign.

**Crowding factor** (IC=+0.016, p=0.003): Weakly POSITIVE → crowded slightly outperforms.
**Prosperity factor** (IC=+0.009, p=0.076): Weakly positive, marginal significance.

## 2. Stock Layer: Factor Comparison (H3)

### 2.1 Backtest Results - Full Period

| Variant | AR | Sharpe | MDD | WinRate | N Days | Turnover |
|---|---:|---:|---:|---:|---:|---:|
| **bench_ew_all** | +4.13% | 0.289 | -45.05% | 52.9% | 1549 | - |
| C_vpt_20 | +46.52% | 1.399 | -28.48% | 52.8% | 1480 | 93.7% |
| N_eps_dmi | +14.46% | 0.651 | -30.70% | 53.5% | 1260 | 79.5% |
| H_eps_reversal | +13.99% | 0.636 | -32.45% | 53.1% | 1260 | 79.4% |
| O_eps_mfs_reversal | +13.52% | 0.625 | -27.84% | 53.3% | 1260 | 79.3% |
| E_eps_growth | +11.11% | 0.543 | -30.84% | 53.4% | 1260 | 78.2% |
| L_dmi | +10.67% | 0.514 | -33.55% | 53.0% | 1480 | 92.9% |
| M_dmi_reversal | +7.37% | 0.399 | -38.38% | 51.9% | 1480 | 93.4% |
| B_momentum_20d | +6.67% | 0.371 | -39.67% | 52.3% | 1480 | 93.9% |
| D_money_flow | +5.32% | 0.331 | -26.95% | 54.2% | 800 | 91.3% |
| I_industry_only | +0.98% | 0.167 | -38.43% | 51.3% | 1480 | 90.4% |
| K_money_flow_strength | +0.71% | 0.154 | -30.37% | 51.6% | 1480 | 93.8% |
| A_reversal_20d | -2.17% | 0.033 | -41.31% | 50.9% | 1480 | 94.3% |
| J_no_industry_reversal | -6.56% | -0.120 | -60.95% | 51.0% | 1480 | 97.2% |

### 2.2 IS/OOS Split

| Variant | IS Sharpe | IS AR | OOS Sharpe | OOS AR | OOS MDD |
|---|---:|---:|---:|---:|---:|
| C_vpt_20 | 1.260 | +41.17% | 1.937 | +66.97% | -12.79% |
| N_eps_dmi | 0.448 | +8.77% | 1.553 | +38.24% | -10.98% |
| H_eps_reversal | 0.419 | +7.93% | 1.584 | +39.56% | -11.19% |
| O_eps_mfs_reversal | 0.477 | +9.51% | 1.282 | +29.66% | -10.83% |
| E_eps_growth | 0.374 | +6.60% | 1.317 | +29.53% | -10.67% |
| L_dmi | 0.261 | +3.46% | 1.479 | +40.18% | -12.83% |
| M_dmi_reversal | 0.141 | +0.10% | 1.379 | +37.35% | -12.79% |
| B_momentum_20d | 0.176 | +0.95% | 1.123 | +29.46% | -14.00% |
| D_money_flow | 0.413 | +8.01% | 0.180 | +1.57% | -12.89% |
| I_industry_only | 0.079 | -1.41% | 0.534 | +9.86% | -17.70% |
| K_money_flow_strength | 0.122 | -0.17% | 0.280 | +3.83% | -11.88% |
| A_reversal_20d | 0.019 | -2.74% | 0.093 | -0.14% | -13.99% |
| J_no_industry_reversal | -0.121 | -7.08% | -0.117 | -4.72% | -23.09% |

### 2.3 New Factors IC (stock-level)

- **money_flow_strength** IC: mean=0.0651, IR=19.218, p=0.0000
- **DMI (PDI-MDI+ADX)** IC: mean=0.1191, IR=48.117, p=0.0000

## 3. Grid Search Optimization

| Rank | Variant | N_Ind | Top_K | Rebal | W_EPS | Sharpe | AR | MDD | OOS_Sharpe |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | N_eps_dmi | 4 | 5 | 10 | 0.30 | 1.197 | +32.55% | -26.18% | 2.999 |
| 2 | N_eps_dmi | 2 | 5 | 10 | 0.30 | 1.190 | +37.46% | -29.33% | 2.816 |
| 3 | N_eps_dmi | 4 | 5 | 10 | 0.50 | 1.114 | +28.99% | -26.88% | 2.533 |
| 4 | N_eps_dmi | 2 | 5 | 10 | 0.50 | 1.089 | +32.62% | -28.25% | 2.357 |
| 5 | M_dmi_reversal | 4 | 5 | 10 | 0.30 | 1.077 | +30.76% | -27.92% | 2.651 |
| 6 | M_dmi_reversal | 4 | 5 | 10 | 0.50 | 1.077 | +30.76% | -27.92% | 2.651 |
| 7 | M_dmi_reversal | 4 | 5 | 10 | 0.70 | 1.077 | +30.76% | -27.92% | 2.651 |
| 8 | N_eps_dmi | 3 | 5 | 10 | 0.30 | 1.060 | +28.94% | -26.10% | 2.797 |
| 9 | N_eps_dmi | 4 | 5 | 10 | 0.70 | 1.001 | +24.93% | -26.34% | 2.501 |
| 10 | N_eps_dmi | 4 | 10 | 10 | 0.50 | 0.996 | +24.01% | -24.82% | 2.340 |
| 11 | N_eps_dmi | 4 | 10 | 10 | 0.30 | 0.987 | +24.05% | -25.55% | 2.356 |
| 12 | H_eps_reversal | 4 | 5 | 10 | 0.50 | 0.978 | +24.52% | -27.05% | 2.393 |
| 13 | N_eps_dmi | 3 | 5 | 10 | 0.50 | 0.972 | +25.53% | -27.41% | 2.179 |
| 14 | O_eps_mfs_reversal | 4 | 5 | 10 | 0.70 | 0.959 | +23.74% | -25.54% | 2.193 |
| 15 | O_eps_mfs_reversal | 4 | 5 | 10 | 0.50 | 0.952 | +23.47% | -24.86% | 2.317 |
| 16 | N_eps_dmi | 4 | 10 | 10 | 0.70 | 0.931 | +21.67% | -27.08% | 2.222 |
| 17 | N_eps_dmi | 4 | 15 | 10 | 0.30 | 0.931 | +21.97% | -26.45% | 2.089 |
| 18 | M_dmi_reversal | 4 | 10 | 10 | 0.30 | 0.925 | +22.39% | -25.25% | 2.236 |
| 19 | M_dmi_reversal | 4 | 10 | 10 | 0.50 | 0.925 | +22.39% | -25.25% | 2.236 |
| 20 | M_dmi_reversal | 4 | 10 | 10 | 0.70 | 0.925 | +22.39% | -25.25% | 2.236 |

### Best Parameters

- variant: N_eps_dmi
- n_ind: 4
- top_k: 5
- rebal: 10
- w_eps: 0.3
- sharpe: 1.1969
- ann_ret: 0.3255
- mdd: -0.2618
- oos_sharpe: 2.9995

## 4. Regime Analysis

| Regime | AR | Sharpe | MDD | N Days |
|---|---:|---:|---:|---:|
| 2020 COVID | +56.52% | 1.669 | -14.29% | 183 |
| 2021茅指数 | +51.69% | 1.764 | -13.86% | 243 |
| 2022成长杀 | +28.60% | 0.939 | -19.30% | 242 |
| 2023中特估+AI | +32.10% | 1.378 | -13.39% | 242 |
| 2024-2026 | +56.11% | 1.439 | -28.48% | 570 |

## 5. H1/H3 Verdicts

**H1: Multi-factor > single momentum for industry selection**
- composite_3f IC: -0.114 vs single momentum -0.125 (slightly better)
- The key finding is that industry momentum is REVERSAL (negative IC)
- Multi-factor (momentum + crowding + prosperity) adds minor improvement
- The magnitude of improvement is modest; the dominant signal is REVERSAL

**H3: Which stock factor is best within selected industries?**
- Best overall: C_vpt_20 with Full Sharpe 1.399
- Best OOS: C_vpt_20
- money_flow_strength IC: 0.0651 (vs VPT/amt_std proxy)
- DMI IC: 0.1191

## 6. Strategy Description

### Industry Selection Layer
- Each rebalance, compute composite_3f = z(momentum_60d) - z(crowding_davol20) + 0.5*z(prosperity_yoy)
- Pick bottom-N industries (most negative composite = fallen + less crowded + growing)
- This is an INDUSTRY REVERSAL strategy: we bet that recently weak industries bounce back

### Stock Selection Layer
- Within each selected industry, compute stock-level scores using C_vpt_20
- Filter: min price >= $2, top 70% by 20d ADV
- Equal weight all selected stocks

### Risk Management
- Max position per stock: 1/N (equal weight)
- Rebalance frequency: 20 trading days
- Transaction costs: COMM=0.05%, SLIP=0.10%, STAMP=0.05% → 0.20%/side

---

*Generated by scripts/research/industry_rotation_v2.py