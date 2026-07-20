# Industry Rotation V2: Comprehensive Strategy Research

**Date**: 2026-07-10 05:34 UTC
**Period**: 2014-01-01 ~ 2026-06-30

## Executive Summary

**Recommended Strategy: C_vpt_20**

- Annualized return: **+40.34%** (vs EW benchmark -0.15%)
- Sharpe ratio: **1.293** (vs EW 0.151)
- Max drawdown: **-28.65%** (vs EW -79.75%)
- Win rate: 51.8%
- IS Sharpe (2020-2024): 0.936
- OOS Sharpe (2025-2026): 2.469
- Calmar ratio: 1.408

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
| **bench_ew_all** | -0.15% | 0.151 | -79.75% | 53.2% | 2780 | - |
| C_vpt_20 | +40.34% | 1.293 | -28.65% | 51.8% | 1480 | 92.7% |
| H_eps_reversal | +11.41% | 0.537 | -46.20% | 52.5% | 1140 | 68.7% |
| O_eps_mfs_reversal | +11.31% | 0.537 | -45.42% | 52.5% | 1140 | 68.2% |
| E_eps_growth | +10.62% | 0.517 | -45.55% | 52.1% | 1140 | 67.6% |
| L_dmi | +9.27% | 0.493 | -35.16% | 52.2% | 1480 | 92.3% |
| N_eps_dmi | +7.03% | 0.394 | -39.90% | 51.8% | 1140 | 68.8% |
| M_dmi_reversal | +4.97% | 0.322 | -41.26% | 51.9% | 1480 | 92.6% |
| K_money_flow_strength | +4.11% | 0.288 | -49.76% | 51.2% | 1480 | 92.7% |
| D_money_flow | +2.02% | 0.206 | -39.43% | 52.2% | 820 | 92.2% |
| B_momentum_20d | +0.31% | 0.146 | -63.64% | 50.7% | 1480 | 94.0% |
| J_no_industry_reversal | +0.12% | 0.137 | -62.19% | 50.9% | 1480 | 94.9% |
| A_reversal_20d | -4.29% | -0.051 | -61.41% | 50.5% | 1480 | 93.5% |
| I_industry_only | -6.73% | -0.146 | -64.73% | 50.6% | 1480 | 90.6% |

### 2.2 IS/OOS Split

| Variant | IS Sharpe | IS AR | OOS Sharpe | OOS AR | OOS MDD |
|---|---:|---:|---:|---:|---:|
| C_vpt_20 | 0.936 | +26.09% | 2.469 | +101.79% | -10.69% |
| H_eps_reversal | -0.079 | -5.75% | 2.711 | +87.60% | -12.38% |
| O_eps_mfs_reversal | 0.049 | -2.34% | 2.291 | +67.29% | -13.00% |
| E_eps_growth | -0.006 | -3.69% | 2.395 | +70.32% | -13.19% |
| L_dmi | 0.169 | +1.17% | 1.723 | +41.86% | -11.82% |
| N_eps_dmi | -0.002 | -3.31% | 1.695 | +46.93% | -12.77% |
| M_dmi_reversal | 0.003 | -2.94% | 1.541 | +36.93% | -12.36% |
| K_money_flow_strength | -0.044 | -4.03% | 1.559 | +37.17% | -12.54% |
| D_money_flow | -0.071 | -5.63% | 0.732 | +14.07% | -13.91% |
| B_momentum_20d | -0.293 | -10.87% | 1.651 | +49.79% | -12.42% |
| J_no_industry_reversal | -0.112 | -6.57% | 1.136 | +26.58% | -13.54% |
| A_reversal_20d | -0.242 | -9.11% | 0.713 | +14.02% | -16.05% |
| I_industry_only | -0.443 | -13.89% | 0.990 | +22.33% | -15.18% |

### 2.3 New Factors IC (stock-level)

- **money_flow_strength** IC: mean=0.0369, IR=18.542, p=0.0000
- **DMI (PDI-MDI+ADX)** IC: mean=0.0334, IR=31.165, p=0.0000

## 3. Grid Search Optimization

| Rank | Variant | N_Ind | Top_K | Rebal | W_EPS | Sharpe | AR | MDD | OOS_Sharpe |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | O_eps_mfs_reversal | 2 | 5 | 10 | 0.70 | 1.007 | +31.11% | -51.61% | 2.291 |
| 2 | N_eps_dmi | 4 | 5 | 10 | 0.30 | 0.924 | +22.23% | -30.15% | 1.899 |
| 3 | H_eps_reversal | 2 | 5 | 10 | 0.70 | 0.894 | +26.38% | -54.00% | 2.791 |
| 4 | M_dmi_reversal | 4 | 5 | 10 | 0.30 | 0.890 | +21.54% | -28.14% | 1.945 |
| 5 | M_dmi_reversal | 4 | 5 | 10 | 0.50 | 0.890 | +21.54% | -28.14% | 1.945 |
| 6 | M_dmi_reversal | 4 | 5 | 10 | 0.70 | 0.890 | +21.54% | -28.14% | 1.945 |
| 7 | H_eps_reversal | 2 | 5 | 10 | 0.50 | 0.884 | +26.49% | -54.36% | 2.695 |
| 8 | N_eps_dmi | 3 | 5 | 10 | 0.30 | 0.871 | +21.93% | -33.26% | 1.904 |
| 9 | N_eps_dmi | 2 | 5 | 10 | 0.30 | 0.857 | +23.25% | -43.22% | 2.103 |
| 10 | O_eps_mfs_reversal | 2 | 5 | 10 | 0.50 | 0.854 | +24.76% | -50.84% | 1.930 |
| 11 | O_eps_mfs_reversal | 3 | 5 | 10 | 0.70 | 0.853 | +22.39% | -44.75% | 1.803 |
| 12 | H_eps_reversal | 3 | 5 | 10 | 0.70 | 0.840 | +21.93% | -43.86% | 2.312 |
| 13 | O_eps_mfs_reversal | 2 | 5 | 20 | 0.70 | 0.838 | +23.09% | -45.41% | 2.909 |
| 14 | O_eps_mfs_reversal | 2 | 5 | 10 | 0.30 | 0.822 | +23.62% | -49.81% | 1.428 |
| 15 | H_eps_reversal | 3 | 5 | 10 | 0.50 | 0.803 | +20.87% | -48.05% | 2.335 |
| 16 | M_dmi_reversal | 3 | 5 | 10 | 0.30 | 0.800 | +19.90% | -34.00% | 2.268 |
| 17 | M_dmi_reversal | 3 | 5 | 10 | 0.50 | 0.800 | +19.90% | -34.00% | 2.268 |
| 18 | M_dmi_reversal | 3 | 5 | 10 | 0.70 | 0.800 | +19.90% | -34.00% | 2.268 |
| 19 | N_eps_dmi | 3 | 5 | 20 | 0.30 | 0.798 | +18.78% | -35.86% | 2.231 |
| 20 | H_eps_reversal | 2 | 5 | 20 | 0.70 | 0.790 | +21.45% | -42.29% | 3.229 |

### Best Parameters

- variant: O_eps_mfs_reversal
- n_ind: 2
- top_k: 5
- rebal: 10
- w_eps: 0.7
- sharpe: 1.0068
- ann_ret: 0.3111
- mdd: -0.5161
- oos_sharpe: 2.2905

## 4. Regime Analysis

| Regime | AR | Sharpe | MDD | N Days |
|---|---:|---:|---:|---:|
| 2020 COVID | +72.11% | 2.059 | -8.43% | 174 |
| 2021茅指数 | +27.69% | 1.116 | -10.75% | 243 |
| 2022成长杀 | +1.95% | 0.214 | -28.65% | 242 |
| 2023中特估+AI | +21.21% | 0.998 | -14.85% | 242 |
| 2024-2026 | +66.86% | 1.666 | -24.02% | 579 |

## 5. H1/H3 Verdicts

**H1: Multi-factor > single momentum for industry selection**
- composite_3f IC: -0.114 vs single momentum -0.125 (slightly better)
- The key finding is that industry momentum is REVERSAL (negative IC)
- Multi-factor (momentum + crowding + prosperity) adds minor improvement
- The magnitude of improvement is modest; the dominant signal is REVERSAL

**H3: Which stock factor is best within selected industries?**
- Best overall: C_vpt_20 with Full Sharpe 1.293
- Best OOS: H_eps_reversal
- money_flow_strength IC: 0.0369 (vs VPT/amt_std proxy)
- DMI IC: 0.0334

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