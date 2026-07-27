# Comprehensive Factor Analysis Report v1

> **⚠️ DEPRECATED（2026-07-26）—— smoke 报告，基于 v1 同期 IC，请勿引用**
>
> 根因同上 `comprehensive_v1.md`：所有 IC / R-score / class 划分基于同年期 IC 伪影，
> 在 v2 前瞻 1 日 IC 口径下不成立（prod_ret_vol_combo IC 从 -0.88 变 +0.025）。
> Class 表 / Best Slice 列表均已失效。
>
> 权威结果：`COND_IC_V2_4DIM_FINDINGS.md` + `cond_ic_v2_4dim.csv`。

## Class Distribution

| Class | Count | Description |
|---|---|---|
| A | 21 | 全局弱信号（mean_ic≥0.02，但不抗周期） |
| B | 0 | 条件特异信号（在某切片上 FDR 显著 + lift_ir>0.2） |
| C | 63 | 抗周期（RobustScore≥0.5 且 signal_frac≥0.85） |
| D | 0 | 周期失效（max_abs_ic>0.10 但半数窗口 IC<0.02） |
| E | 11 | 余项 / GRAY |

## Class C (63 factors)

| Factor | R-score | Sig Frac | Mean IC | Best Slice | BS Mean | OOS IC | FDR#
|---|---|---|---|---|---|---|---|
| prod_ret_vol_combo | 0.904 | 1.00 | -0.8854 | nan | - | - | - |
| dt_strength | 0.893 | 1.00 | +0.2764 | market_cap_q5/Q1  IC=0.346  lift_ir=2.19  FDR=True | market_cap_q5/Q3  IC=0.191  lift_ir=-1.36  FDR=False | market_cap_q5/Q5  IC=0.204  lift_ir=-0.91  FDR=True | 0.333 | 0.346 | 4 |
| dt_net_amount | 0.885 | 1.00 | +0.2440 | market_cap_q5/Q3  IC=0.146  lift_ir=-1.31  FDR=False | market_cap_q5/Q5  IC=0.133  lift_ir=-1.24  FDR=True | market_cap_q5/Q1  IC=0.274  lift_ir=0.82  FDR=True | 0.283 | 0.274 | 3 |
| prod_rel_volume_momentum | 0.866 | 1.00 | -0.1997 | nan | - | - | - |
| volume_ratio_20 | 0.863 | 1.00 | +0.1871 | nan | - | - | - |
| cr_20 | 0.825 | 1.00 | +0.1140 | nan | - | - | - |
| distance_to_low_20 | 0.793 | 1.00 | +0.2008 | nan | - | - | - |
| boll_pct_b | 0.776 | 1.00 | +0.2681 | nan | - | - | - |
| mac60 | 0.758 | 1.00 | -0.0895 | nan | - | - | - |
| talib_minus_di_14 | 0.751 | 1.00 | -0.1255 | industry_l1/社会服务  IC=-0.165  lift_ir=-0.47  FDR=False | industry_l1/建筑材料  IC=-0.091  lift_ir=0.45  FDR=True | industry_l1/钢铁  IC=-0.099  lift_ir=0.44  FDR=True | 0.129 | 0.148 | 1 |
| talib_linearreg_slope_14 | 0.741 | 0.95 | +0.0919 | nan | - | - | - |
| factor_momentum | 0.736 | 0.95 | +0.1019 | nan | - | - | - |
| vroc_12 | 0.731 | 0.95 | +0.1063 | nan | - | - | - |
| talib_rsi_21 | 0.728 | 1.00 | +0.1426 | industry_l1/建筑材料  IC=0.086  lift_ir=-0.52  FDR=True | industry_l1/房地产  IC=0.102  lift_ir=-0.51  FDR=True | industry_l1/钢铁  IC=0.1  lift_ir=-0.51  FDR=True | 0.141 | 0.166 | 3 |
| emac_26 | 0.722 | 1.00 | -0.1053 | nan | - | - | - |
| talib_rsi_14 | 0.714 | 1.00 | +0.1804 | industry_l1/社会服务  IC=-0.178  lift_ir=-1.47  FDR=False | industry_l1/钢铁  IC=0.139  lift_ir=-0.49  FDR=True | industry_l1/建筑材料  IC=0.136  lift_ir=-0.45  FDR=True | 0.216 | 0.272 | 18 |
| emac_20 | 0.708 | 1.00 | -0.1070 | nan | - | - | - |
| bull_power | 0.698 | 1.00 | +0.1019 | nan | - | - | - |
| roc_6 | 0.696 | 1.00 | +0.2226 | nan | - | - | - |
| aroon_down_25 | 0.686 | 0.95 | -0.0706 | nan | - | - | - |

## Class A (21 factors)

| Factor | R-score | Sig Frac | Mean IC | Best Slice | BS Mean | OOS IC | FDR#
|---|---|---|---|---|---|---|---|
| gs_cagr | 0.387 | 0.68 | +0.0461 | nan | - | - | - |
| gs_omega_ratio | 0.366 | 0.68 | +0.0505 | nan | - | - | - |
| gs_sharpe_ratio | 0.363 | 0.68 | +0.0508 | nan | - | - | - |
| bbic | 0.342 | 0.90 | -0.0923 | nan | - | - | - |
| gs_sortino_ratio | 0.331 | 0.64 | +0.0493 | nan | - | - | - |
| raw_daily_volume_lag0 | 0.240 | 0.65 | +0.0235 | nan | - | - | - |
| variance120 | 0.238 | 0.64 | -0.0554 | nan | - | - | - |
| variance20 | 0.234 | 0.59 | -0.0490 | nan | - | - | - |
| prod_delta_pv_neg_corr | 0.226 | 0.50 | -0.0289 | nan | - | - | - |
| parkinson_vol_20 | 0.182 | 0.52 | -0.0266 | nan | - | - | - |
| volatility_60 | 0.175 | 0.50 | -0.0278 | nan | - | - | - |
| volatility_20 | 0.171 | 0.55 | -0.0265 | nan | - | - | - |
| vdiff | 0.147 | 0.52 | +0.0270 | nan | - | - | - |
| var_95_20 | 0.066 | 0.82 | +0.0676 | nan | - | - | - |
| mom5 | 0.048 | 0.85 | +0.0772 | nan | - | - | - |
| mom10 | 0.046 | 0.80 | +0.0654 | nan | - | - | - |
| emac_5 | 0.043 | 0.81 | -0.1042 | nan | - | - | - |
| mac5 | 0.040 | 0.81 | -0.1112 | nan | - | - | - |
| talib_mom_10 | 0.029 | 0.95 | +0.1778 | nan | - | - | - |
| cci_10 | 0.025 | 0.90 | +0.1116 | nan | - | - | - |

## Class E (11 factors)

| Factor | R-score | Sig Frac | Mean IC | Best Slice | BS Mean | OOS IC | FDR#
|---|---|---|---|---|---|---|---|
| prod_close_rank_std | 0.230 | 0.36 | +0.0267 | nan | - | - | - |
| prod_intraday_ret_std | 0.129 | 0.45 | +0.0201 | nan | - | - | - |
| defense_quality_raw | 0.106 | 0.27 | +0.0180 | nan | - | - | - |
| raw_daily_amount_lag0 | 0.092 | 0.40 | +0.0205 | nan | - | - | - |
| prod_pv_anomaly_std | 0.087 | 0.27 | +0.0179 | nan | - | - | - |
| vosc | 0.083 | 0.45 | +0.0115 | nan | - | - | - |
| davol_5 | 0.055 | 0.25 | +0.0090 | nan | - | - | - |
| gs_skewness | 0.053 | 0.09 | -0.0208 | nan | - | - | - |
| prod_low_volume_var | 0.030 | 0.09 | +0.0110 | nan | - | - | - |
| raw_money_flow_net_inflow_lag9 | 0.003 | 0.05 | +0.0025 | nan | - | - | - |
| limit_up_20d_count | 0.003 | 0.09 | +0.0015 | nan | - | - | - |

## Strategy Cluster Hints

取每个 class 的 top 5 因子，按 IC 符号和切片模式形成初始策略簇（人工分析）：

### Class C top 5
- **prod_ret_vol_combo**: IC=-0.8854; 切片特征：nan
- **dt_strength**: IC=+0.2764; 切片特征：market_cap_q5/Q1  IC=0.346  lift_ir=2.19  FDR=True | market_cap_q5/Q3  IC=0.191  lift_ir=-1.36  FDR=False | market_cap_q5/Q5  IC=0.204  lift_ir=-0.91  FDR=True
- **dt_net_amount**: IC=+0.2440; 切片特征：market_cap_q5/Q3  IC=0.146  lift_ir=-1.31  FDR=False | market_cap_q5/Q5  IC=0.133  lift_ir=-1.24  FDR=True | market_cap_q5/Q1  IC=0.274  lift_ir=0.82  FDR=True
- **prod_rel_volume_momentum**: IC=-0.1997; 切片特征：nan
- **volume_ratio_20**: IC=+0.1871; 切片特征：nan
