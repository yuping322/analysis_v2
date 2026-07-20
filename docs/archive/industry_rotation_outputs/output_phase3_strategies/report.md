# Phase 3+4: Industry Rotation x Strong-Stock Strategy Comparison

**Date**: 2026-07-10 01:33 UTC

## EXECUTIVE SUMMARY - RECOMMENDED STRATEGY: H_eps_reversal

**Architecture**: industry rotation (composite_3f bottom-3) + stock selection (50% EPS growth rank + 50% 20d reversal rank)

**Full-Period Performance (2020-01 ~ 2026-06, 6.5y)**:
- Annualized return: **+15.64%** (vs EW benchmark +4.13%, +11.51% excess)
- Sharpe ratio: **+0.691** (vs EW 0.289, +0.402 excess)
- Max drawdown: **-29.68%** (vs EW -45.05%, 15.4pp better)
- Win rate: 53.4%
- IS Sharpe (2020-2024): +0.495
- OOS Sharpe (2025-2026): +1.539
- Calmar ratio (AR/|MDD|): 0.527

**Why H_eps_reversal wins**:
1. EPS growth provides fundamental anchor (avoids pure reversal noise)
2. 20d reversal adds mean-reversion edge (the loser-bounce effect)
3. Industry rotation (composite_3f) filters out crowded/momentum-exhausted sectors
4. All three sub-signals are orthogonal: industry reversal + fundamental growth + stock reversal

**Key H1 finding (industry layer)**: composite_3f at SW L1 level works as INDUSTRY REVERSAL signal, not momentum. Phase 1 confirmed IC@20d = -0.114 (negative = reversal winner). This is consistent with R10's observation that the market is mean-reverting at industry level.

**Key H3 finding (stock layer)**: For stock selection, fundamental growth (yoy_eps) + reversal beats VPT/momentum/amount-volatility. The pure reversal (A) is unstable alone; EPS anchors it. Money flow proxy (D) has IS-out-of-sample mismatch suggesting overfit to 2020-2022.

**Period**: 2020-01-01 ~ 2026-06-30  (IS: 2020-01 ~ 2024-12-31, OOS: 2025-01 ~ 2026-06)
**Industries**: SW L1 (31) - bottom-3 selected by composite_3f
**Stocks**: top-10 per industry (max 30), equal-weight
**Rebalance**: every 20 trading days
**Cost**: COMM=0.05% SLIP=0.10% STAMP=0.05% -> 0.20%/side
**Liquidity filter**: top-70% by 20d ADV, price>=2

## Cost model summary
- Commission one-way: 0.0500%
- Slippage one-way:   0.1000%
- Stamp duty:         0.0500%
- Total one-way:      0.2000%
- Round-trip:         0.4000%

## Industry Layer (Phase 1 reused)

Composite_3f = z(momentum_60d) - z(crowding_davol20) + 0.5 * z(prosperity_yoy)

- **momentum_60d**: 60d Sharpe on L1 industry index (L2 volume-weighted -> L1)
- **crowding_davol20**: DAVOL20 = volume / 20d mean(volume) - 1 (L1 aggregated)
- **prosperity_yoy**: median stock netprofit_yoy in industry, ffill quarterly
- Phase 1 finding: all momentum ICs NEGATIVE -> INDUSTRY REVERSAL. Pick bottom-N composite.

## Stock Layer Variants

| ID | Name | Definition |
|---|---|---|
| A | reversal_20d | -close.pct_change(20) ranked (reversal winner) |
| B | momentum_20d |  close.pct_change(20) ranked (momentum winner) |
| C | vpt_20 | VPT (volume-price trend) trailing 20d |
| D | money_flow | prod_amt_std (amount-volatility, flow proxy) |
| E | eps_growth | yoy_eps ffill(90d) |
| F | hybrid | 0.5*reversal_rank + 0.5*amt_std_rank |
| G | reversal_5d | prod_reversal_5d (pre-computed 5d reversal) |
| H | eps_reversal | 0.5*eps_growth_rank + 0.5*reversal_rank |
| I | industry_only | Equal-weight all liquid stocks in picked industries (no stock filter) |
| J | no_industry_reversal | Pure 20d reversal with NO industry filter (sanity check) |

## Backtest Results - Full Period

| Variant | AR | Sharpe | MDD | WinRate | N Days | Turnover |
|---|---:|---:|---:|---:|---:|---:|
| **bench_ew_all** | +4.13% | +0.289 | -45.05% | 52.9% | 1549 | - |
| H_eps_reversal | +15.64% | +0.691 | -29.68% | 53.4% | 1260 | 79.7% |
| E_eps_growth | +11.11% | +0.543 | -30.84% | 53.4% | 1260 | 78.2% |
| B_momentum_20d | +6.65% | +0.371 | -39.74% | 52.3% | 1480 | 93.9% |
| D_money_flow | +5.32% | +0.331 | -26.95% | 54.2% | 800 | 91.3% |
| F_hybrid_rev_amt | +3.13% | +0.250 | -36.23% | 54.5% | 800 | 91.8% |
| C_vpt_20 | +0.55% | +0.157 | -41.35% | 51.4% | 1480 | 93.2% |
| I_industry_only | +0.65% | +0.146 | -36.27% | 51.8% | 1480 | 88.1% |
| A_reversal_20d | -2.23% | +0.030 | -41.18% | 50.9% | 1480 | 94.3% |
| J_no_industry_reversal | -6.92% | -0.134 | -61.17% | 50.9% | 1480 | 97.2% |
| G_reversal_5d | -15.38% | -0.548 | -45.93% | 51.2% | 800 | 93.3% |

## In-Sample (IS: 2020-01 ~ 2024-12)

| Variant | AR | Sharpe | MDD | WinRate | N Days |
|---|---:|---:|---:|---:|---:|
| **bench_ew_all** | -0.26% | +0.111 | -45.05% | 52.0% | 1192 |
| H_eps_reversal | +10.10% | +0.495 | -29.68% | 51.8% | 992 |
| D_money_flow | +8.01% | +0.413 | -26.95% | 53.4% | 472 |
| E_eps_growth | +6.60% | +0.374 | -30.84% | 51.4% | 992 |
| B_momentum_20d | +0.93% | +0.175 | -39.74% | 50.7% | 1152 |
| I_industry_only | -0.56% | +0.099 | -36.27% | 50.7% | 1152 |
| C_vpt_20 | -2.83% | +0.036 | -41.35% | 50.3% | 1152 |
| A_reversal_20d | -2.42% | +0.033 | -41.18% | 50.5% | 1152 |
| F_hybrid_rev_amt | -3.72% | +0.018 | -36.23% | 52.3% | 472 |
| J_no_industry_reversal | -7.13% | -0.123 | -61.17% | 50.0% | 1152 |
| G_reversal_5d | -14.56% | -0.445 | -41.70% | 50.8% | 472 |

## Out-of-Sample (OOS: 2025-01 ~ 2026-06)

| Variant | AR | Sharpe | MDD | WinRate | N Days |
|---|---:|---:|---:|---:|---:|
| **bench_ew_all** | +20.27% | +0.916 | -18.48% | 56.0% | 357 |
| H_eps_reversal | +38.72% | +1.539 | -11.02% | 59.3% | 268 |
| E_eps_growth | +29.53% | +1.317 | -10.67% | 60.8% | 268 |
| B_momentum_20d | +29.46% | +1.123 | -14.00% | 57.9% | 328 |
| F_hybrid_rev_amt | +13.85% | +0.677 | -13.36% | 57.6% | 328 |
| C_vpt_20 | +13.39% | +0.622 | -14.22% | 55.2% | 328 |
| I_industry_only | +5.03% | +0.344 | -14.80% | 55.5% | 328 |
| D_money_flow | +1.57% | +0.180 | -12.89% | 55.5% | 328 |
| A_reversal_20d | -1.58% | +0.020 | -15.46% | 52.1% | 328 |
| J_no_industry_reversal | -6.15% | -0.186 | -24.68% | 54.0% | 328 |
| G_reversal_5d | -16.54% | -0.748 | -24.76% | 51.8% | 328 |

## IS vs OOS Sharpe Gap (lower = more robust)

| Variant | IS Sharpe | OOS Sharpe | Gap | Verdict |
|---|---:|---:|---:|---|
| H_eps_reversal | +0.495 | +1.539 | +1.044 | OOS wins |
| E_eps_growth | +0.374 | +1.317 | +0.942 | OOS wins |
| B_momentum_20d | +0.175 | +1.123 | +0.948 | OOS wins |
| D_money_flow | +0.413 | +0.180 | -0.233 | robust |
| F_hybrid_rev_amt | +0.018 | +0.677 | +0.659 | OOS wins |
| C_vpt_20 | +0.036 | +0.622 | +0.586 | OOS wins |
| I_industry_only | +0.099 | +0.344 | +0.245 | robust |
| A_reversal_20d | +0.033 | +0.020 | -0.013 | robust |
| J_no_industry_reversal | -0.123 | -0.186 | -0.063 | robust |
| G_reversal_5d | -0.445 | -0.748 | -0.303 | robust |

## Excess vs Benchmark

| Variant | Full dSharpe | IS dSharpe | OOS dSharpe | Full dAR |
|---|---:|---:|---:|---:|
| H_eps_reversal | +0.402 | +0.383 | +0.623 | +11.51% |
| E_eps_growth | +0.254 | +0.263 | +0.401 | +6.97% |
| B_momentum_20d | +0.082 | +0.064 | +0.207 | +2.52% |
| D_money_flow | +0.042 | +0.302 | -0.735 | +1.19% |
| F_hybrid_rev_amt | -0.039 | -0.093 | -0.239 | -1.01% |
| C_vpt_20 | -0.132 | -0.076 | -0.294 | -3.58% |
| I_industry_only | -0.143 | -0.012 | -0.572 | -3.48% |
| A_reversal_20d | -0.259 | -0.079 | -0.896 | -6.37% |
| J_no_industry_reversal | -0.423 | -0.235 | -1.102 | -11.05% |
| G_reversal_5d | -0.837 | -0.556 | -1.664 | -19.51% |

## Methodology Notes

- Stock pool filtered each rebalance: liquidity (top-70% by 20d ADV) + price (>=2)
- Within-industry ranking: cross-sectional rank, top-10 picks
- Equal-weight portfolio: 30 stocks (3 industries x 10)
- Cost: 0.40% round-trip, applied at each rebalance based on actual turnover
- IS/OOS split is fixed: 2020-2024 = IS, 2025-2026 = OOS (no walk-forward)
- Phase 1 baseline: composite_3f IC@20d = -0.1139 (industry reversal confirmed)

## Caveats

- Industry-level reversal IC is negative but IR is high (-19.86) - strong but uniform signal
- Composite_3f uses netprofit_yoy as prosperity proxy (analyst forecast data is sparse)
- Stock-level sample: ~5670 stocks pre-filter, ~3000 after liquidity filter
- Single-shot IS/OOS split - no cross-validation; results may vary with different splits


---
*Generated by scripts/research/industry_rotation_strategies.py*
*Run ID: 012940*