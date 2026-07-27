# Comprehensive Factor Analysis Report v1

> **⚠️ DEPRECATED（2026-07-26）—— 本报告所有 mean IC / R-score / lift_ir 来自 cond_ic_v1_full.csv（同期 IC），已被 v2 前瞻 1 日 IC 口径取代**
>
> 关键偏差：
> - `prod_ret_vol_combo` 文档 IC=-0.8854（v1 同期 IC）→ v2 实测 +0.025（前瞻 FC，弱正向）
> - `prod_vwap_deviation_decay` 文档 IC=-0.300 / R=0.91 → v2 实测 +0.033
> - `boll_pct_b` 文档 IC=+0.268 / R=0.78 → v2 实测 -0.024（符号完全反转）
> - `dt_strength` 文档 IC=+0.276 → v2 实测 +0.036（6× 前虚高）
> - `roc_6` 文档 IC=+0.223 → v2 实测 -0.020（符号反转）
> - `emac_5` 文档 IC=-0.104 → v2 实测 -0.063（方向 OK 但量级差 1.7×）
>
> 所有 "Best Slice" 列表（如 industry_l1/煤炭 IC=-0.259）都基于同年期 IC 伪影，
> 在 v2 中不复存在。Class A/B/C 划分同样失效。
>
> 权威分类请用 `COND_IC_V2_4DIM_FINDINGS.md` + `cond_ic_v2_4dim.csv`。

Generated for 108 factors.

## Class Distribution

| Class | Count | Description |
|---|---|---|
| A | 3 | 全局弱信号（mean_ic≥0.02，但不抗周期） |
| B | 33 | 条件特异信号（在某切片上 FDR 显著 + lift_ir>0.2） |
| C | 70 | 抗周期（RobustScore≥0.5 且 signal_frac≥0.85） |
| D | 0 | 周期失效（max_abs_ic>0.10 但半数窗口 IC<0.02） |
| E | 2 | 余项 / GRAY |

## Class C (70 factors)

| Factor | R-score | Sig Frac | Mean IC | Best Slice | BS Mean | OOS IC | FDR#
|---|---|---|---|---|---|---|---|
| prod_vwap_deviation_decay | 0.909 | 1.00 | -0.3000 | industry_l1/煤炭  IC=-0.259  lift_ir=1.38  FDR=True | industry_l1/银行  IC=-0.303  lift_ir=1.19  FDR=True | industry_l1/有色金属  IC=-0.29  lift_ir=1.11  FDR=True | - | - | 0 |
| prod_ret_vol_combo | 0.904 | 1.00 | -0.8854 | market_cap_q5/Q1  IC=-0.986  lift_ir=-22.6  FDR=True | cap_q4/Q1  IC=-0.984  lift_ir=-20.31  FDR=True | cap_q4/Q2  IC=-0.965  lift_ir=-16.35  FDR=True | - | - | 0 |
| dt_strength | 0.893 | 1.00 | +0.2764 | market_cap_q5/Q1  IC=0.346  lift_ir=2.19  FDR=True | cap_q4/Q2  IC=0.175  lift_ir=-1.43  FDR=False | market_cap_q5/Q3  IC=0.191  lift_ir=-1.36  FDR=False | - | - | 0 |
| dt_net_amount | 0.885 | 1.00 | +0.2440 | cap_q4/Q2  IC=0.128  lift_ir=-1.44  FDR=False | market_cap_q5/Q3  IC=0.146  lift_ir=-1.31  FDR=False | price_band/p_>100  IC=0.078  lift_ir=-1.26  FDR=False | - | - | 0 |
| prod_rel_volume_momentum | 0.866 | 1.00 | -0.1997 | industry_l1/银行  IC=-0.1  lift_ir=1.37  FDR=True | industry_l1/非银金融  IC=-0.125  lift_ir=1.27  FDR=True | industry_l1/农林牧渔  IC=-0.118  lift_ir=1.27  FDR=True | - | - | 0 |
| volume_ratio_20 | 0.863 | 1.00 | +0.1871 | industry_l1/银行  IC=0.096  lift_ir=-1.07  FDR=True | industry_l1/非银金融  IC=0.109  lift_ir=-1.0  FDR=True | industry_l1/钢铁  IC=0.118  lift_ir=-0.97  FDR=True | - | - | 0 |
| cr_20 | 0.825 | 1.00 | +0.1140 | industry_l1/钢铁  IC=0.101  lift_ir=-0.31  FDR=True | industry_l1/社会服务  IC=0.137  lift_ir=-0.28  FDR=False | industry_l1/房地产  IC=0.105  lift_ir=-0.28  FDR=True | - | - | 0 |
| distance_to_low_20 | 0.793 | 1.00 | +0.2008 | industry_l1/社会服务  IC=0.124  lift_ir=-0.64  FDR=False | vol_60d_q5/Q5  IC=0.098  lift_ir=-0.57  FDR=False | vol_60d_q5/Q4  IC=0.091  lift_ir=-0.55  FDR=False | - | - | 0 |
| a_vroc_6 | 0.786 | 1.00 | +0.1440 | vol_60d_q5/Q1  IC=0.157  lift_ir=1.02  FDR=False | industry_l1/非银金融  IC=-0.011  lift_ir=-0.99  FDR=False | price_band/p_30_100  IC=0.194  lift_ir=0.69  FDR=True | - | - | 0 |
| boll_pct_b | 0.776 | 1.00 | +0.2681 | industry_l1/社会服务  IC=-0.198  lift_ir=-2.07  FDR=False | vol_60d_q5/Q5  IC=0.035  lift_ir=-1.35  FDR=False | industry_l1/煤炭  IC=0.09  lift_ir=-1.2  FDR=False | - | - | 0 |
| mac60 | 0.758 | 1.00 | -0.0895 | industry_l1/社会服务  IC=-0.019  lift_ir=0.53  FDR=False | vol_60d_q5/Q5  IC=-0.024  lift_ir=0.48  FDR=False | industry_l1/钢铁  IC=-0.048  lift_ir=0.41  FDR=False | - | - | 0 |
| talib_minus_di_14 | 0.751 | 1.00 | -0.1255 | industry_l1/社会服务  IC=-0.165  lift_ir=-0.47  FDR=False | industry_l1/建筑材料  IC=-0.091  lift_ir=0.45  FDR=True | industry_l1/钢铁  IC=-0.099  lift_ir=0.44  FDR=True | - | - | 0 |
| talib_linearreg_slope_14 | 0.741 | 0.95 | +0.0919 | industry_l1/社会服务  IC=-0.182  lift_ir=-0.93  FDR=False | industry_l1/煤炭  IC=0.045  lift_ir=-0.4  FDR=False | industry_l1/农林牧渔  IC=0.047  lift_ir=-0.33  FDR=True | - | - | 0 |
| factor_momentum | 0.736 | 0.95 | +0.1019 | industry_l1/社会服务  IC=0.045  lift_ir=-0.53  FDR=False | listing_age/<2y  IC=0.072  lift_ir=-0.39  FDR=True | industry_l1/非银金融  IC=0.07  lift_ir=-0.38  FDR=True | - | - | 0 |
| vroc_12 | 0.731 | 0.95 | +0.1063 | industry_l1/非银金融  IC=-0.016  lift_ir=-0.79  FDR=False | pb_q5/Q4  IC=0.16  lift_ir=0.62  FDR=True | price_band/p_30_100  IC=0.149  lift_ir=0.54  FDR=True | - | - | 0 |
| talib_rsi_21 | 0.728 | 1.00 | +0.1426 | industry_l1/建筑材料  IC=0.086  lift_ir=-0.52  FDR=True | industry_l1/房地产  IC=0.102  lift_ir=-0.51  FDR=True | industry_l1/钢铁  IC=0.1  lift_ir=-0.51  FDR=True | - | - | 0 |
| emac_26 | 0.722 | 1.00 | -0.1053 | industry_l1/社会服务  IC=-0.017  lift_ir=0.59  FDR=False | industry_l1/钢铁  IC=-0.062  lift_ir=0.41  FDR=False | industry_l1/农林牧渔  IC=-0.067  lift_ir=0.35  FDR=True | - | - | 0 |
| talib_rsi_14 | 0.714 | 1.00 | +0.1804 | industry_l1/社会服务  IC=-0.178  lift_ir=-1.47  FDR=False | industry_l1/钢铁  IC=0.139  lift_ir=-0.49  FDR=True | industry_l1/建筑材料  IC=0.136  lift_ir=-0.45  FDR=True | - | - | 0 |
| emac_20 | 0.708 | 1.00 | -0.1070 | industry_l1/社会服务  IC=-0.035  lift_ir=0.48  FDR=False | industry_l1/钢铁  IC=-0.062  lift_ir=0.34  FDR=False | industry_l1/建筑材料  IC=-0.065  lift_ir=0.33  FDR=False | - | - | 0 |
| bull_power | 0.698 | 1.00 | +0.1019 | industry_l1/社会服务  IC=0.201  lift_ir=0.31  FDR=True | industry_l1/房地产  IC=0.064  lift_ir=-0.28  FDR=True | industry_l1/农林牧渔  IC=0.062  lift_ir=-0.25  FDR=True | - | - | 0 |

## Class B (33 factors)

| Factor | R-score | Sig Frac | Mean IC | Best Slice | BS Mean | OOS IC | FDR#
|---|---|---|---|---|---|---|---|
| gs_average_drawdown | 0.433 | 0.68 | +0.0302 | industry_l1/银行  IC=-0.039  lift_ir=-0.42  FDR=False | industry_l1/农林牧渔  IC=-0.0  lift_ir=-0.23  FDR=False | industry_l1/房地产  IC=0.002  lift_ir=-0.22  FDR=False | - | - | 0 |
| gs_cagr | 0.387 | 0.68 | +0.0461 | industry_l1/房地产  IC=-0.032  lift_ir=-0.33  FDR=False | industry_l1/农林牧渔  IC=-0.016  lift_ir=-0.32  FDR=False | industry_l1/汽车  IC=-0.018  lift_ir=-0.31  FDR=False | - | - | 0 |
| gs_omega_ratio | 0.366 | 0.68 | +0.0505 | industry_l1/农林牧渔  IC=-0.018  lift_ir=-0.36  FDR=False | industry_l1/汽车  IC=-0.018  lift_ir=-0.35  FDR=False | industry_l1/房地产  IC=-0.025  lift_ir=-0.35  FDR=False | - | - | 0 |
| gs_sharpe_ratio | 0.363 | 0.68 | +0.0508 | industry_l1/农林牧渔  IC=-0.021  lift_ir=-0.37  FDR=False | industry_l1/汽车  IC=-0.021  lift_ir=-0.35  FDR=False | industry_l1/房地产  IC=-0.025  lift_ir=-0.34  FDR=False | - | - | 0 |
| bbic | 0.342 | 0.90 | -0.0923 | industry_l1/社会服务  IC=-0.323  lift_ir=-0.4  FDR=True | pb_q5/Q5  IC=-0.017  lift_ir=0.27  FDR=False | industry_l1/煤炭  IC=-0.239  lift_ir=-0.23  FDR=True | - | - | 0 |
| mom120 | 0.333 | 0.60 | +0.0367 | vol_60d_q5/Q2  IC=0.072  lift_ir=0.5  FDR=True | industry_l1/房地产  IC=-0.016  lift_ir=-0.29  FDR=False | industry_l1/社会服务  IC=-0.002  lift_ir=-0.25  FDR=False | - | - | 0 |
| gs_sortino_ratio | 0.331 | 0.64 | +0.0493 | industry_l1/农林牧渔  IC=-0.02  lift_ir=-0.36  FDR=False | industry_l1/汽车  IC=-0.021  lift_ir=-0.34  FDR=False | industry_l1/房地产  IC=-0.024  lift_ir=-0.33  FDR=False | - | - | 0 |
| raw_daily_volume_lag0 | 0.240 | 0.65 | +0.0235 | industry_l1/房地产  IC=-0.036  lift_ir=-0.38  FDR=False | price_band/p_>100  IC=0.092  lift_ir=0.32  FDR=True | pb_q5/Q4  IC=0.075  lift_ir=0.31  FDR=True | - | - | 0 |
| prod_close_rank_std | 0.230 | 0.36 | +0.0267 | price_band/p_30_100  IC=-0.027  lift_ir=-0.62  FDR=True | price_band/p_>100  IC=-0.034  lift_ir=-0.59  FDR=True | industry_l1/煤炭  IC=-0.049  lift_ir=-0.45  FDR=False | - | - | 0 |
| prod_delta_pv_neg_corr | 0.226 | 0.50 | -0.0289 | price_band/p_>100  IC=-0.057  lift_ir=-0.3  FDR=True | industry_l1/房地产  IC=0.005  lift_ir=0.27  FDR=False | market_cap_q5/Q1  IC=0.001  lift_ir=0.26  FDR=False | - | - | 0 |
| parkinson_vol_20 | 0.182 | 0.52 | -0.0266 | industry_l1/煤炭  IC=0.049  lift_ir=0.35  FDR=False | industry_l1/房地产  IC=-0.1  lift_ir=-0.27  FDR=True | industry_l1/食品饮料  IC=-0.101  lift_ir=-0.27  FDR=True | - | - | 0 |
| volatility_60 | 0.175 | 0.50 | -0.0278 | price_band/p_>100  IC=0.034  lift_ir=0.26  FDR=False | vol_60d_q5/Q3  IC=0.01  lift_ir=0.23  FDR=False | price_band/p_<5  IC=-0.071  lift_ir=-0.22  FDR=True | - | - | 0 |
| volatility_20 | 0.171 | 0.55 | -0.0265 | price_band/p_>100  IC=0.027  lift_ir=0.25  FDR=False | vol_60d_q5/Q2  IC=0.012  lift_ir=0.24  FDR=False | vol_60d_q5/Q4  IC=0.01  lift_ir=0.23  FDR=False | - | - | 0 |
| vdiff | 0.147 | 0.52 | +0.0270 | vol_60d_q5/Q4  IC=-0.053  lift_ir=-0.78  FDR=True | industry_l1/煤炭  IC=-0.071  lift_ir=-0.64  FDR=False | vol_60d_q5/Q5  IC=-0.034  lift_ir=-0.49  FDR=False | - | - | 0 |
| prod_intraday_ret_std | 0.129 | 0.45 | +0.0201 | price_band/p_>100  IC=-0.04  lift_ir=-0.32  FDR=True | price_band/p_<5  IC=0.073  lift_ir=0.31  FDR=True | vol_60d_q5/Q4  IC=-0.019  lift_ir=-0.27  FDR=False | - | - | 0 |
| is_limit | 0.125 | 0.24 | +0.0227 | industry_l1/环保  IC=0.176  lift_ir=0.92  FDR=False | industry_l1/食品饮料  IC=-0.044  lift_ir=-0.52  FDR=False | industry_l1/农林牧渔  IC=-0.015  lift_ir=-0.35  FDR=False | - | - | 0 |
| garman_klass_vol_20 | 0.108 | 0.65 | -0.0160 | vol_60d_q5/Q4  IC=0.036  lift_ir=0.42  FDR=False | industry_l1/房地产  IC=-0.095  lift_ir=-0.27  FDR=True | market_cap_q5/Q2  IC=-0.076  lift_ir=-0.27  FDR=True | - | - | 0 |
| defense_quality_raw | 0.106 | 0.27 | +0.0180 | price_band/p_>100  IC=-0.028  lift_ir=-0.34  FDR=False | vol_60d_q5/Q1  IC=-0.02  lift_ir=-0.27  FDR=False | vol_60d_q5/Q4  IC=-0.013  lift_ir=-0.26  FDR=False | - | - | 0 |
| raw_daily_amount_lag0 | 0.092 | 0.40 | +0.0205 | price_band/p_>100  IC=0.077  lift_ir=0.34  FDR=True | industry_l1/房地产  IC=-0.043  lift_ir=-0.27  FDR=False | vol_60d_q5/Q4  IC=0.072  lift_ir=0.26  FDR=False | - | - | 0 |
| prod_pv_anomaly_std | 0.087 | 0.27 | +0.0179 | price_band/p_<5  IC=0.06  lift_ir=0.32  FDR=True | market_cap_q5/Q1  IC=0.056  lift_ir=0.3  FDR=True | price_band/p_>100  IC=-0.033  lift_ir=-0.27  FDR=False | - | - | 0 |

## Class A (3 factors)

| Factor | R-score | Sig Frac | Mean IC | Best Slice | BS Mean | OOS IC | FDR#
|---|---|---|---|---|---|---|---|
| variance120 | 0.238 | 0.64 | -0.0554 | industry_l1/通信  IC=0.017  lift_ir=0.32  FDR=False | industry_l1/煤炭  IC=0.018  lift_ir=0.32  FDR=False | price_band/p_>100  IC=0.014  lift_ir=0.31  FDR=False | - | - | 0 |
| variance20 | 0.234 | 0.59 | -0.0490 | industry_l1/煤炭  IC=0.072  lift_ir=0.67  FDR=False | price_band/p_>100  IC=0.036  lift_ir=0.38  FDR=False | vol_60d_q5/Q4  IC=0.007  lift_ir=0.3  FDR=False | - | - | 0 |
| variance60 | 0.196 | 0.55 | -0.0519 | vol_60d_q5/Q4  IC=0.022  lift_ir=0.47  FDR=False | price_band/p_>100  IC=0.033  lift_ir=0.38  FDR=False | vol_60d_q5/Q3  IC=0.014  lift_ir=0.35  FDR=False | - | - | 0 |

## Class E (2 factors)

| Factor | R-score | Sig Frac | Mean IC | Best Slice | BS Mean | OOS IC | FDR#
|---|---|---|---|---|---|---|---|
| fx_beta | 0.108 | 0.40 | -0.0192 | industry_l1/传媒  IC=-0.042  lift_ir=-5.88  FDR=False | industry_l1/纺织服饰  IC=0.085  lift_ir=4.26  FDR=False | industry_l1/钢铁  IC=-0.09  lift_ir=-4.18  FDR=False | - | - | 0 |
| raw_money_flow_net_inflow_lag9 | 0.003 | 0.05 | +0.0025 | listing_age/<2y  IC=-0.03  lift_ir=-0.18  FDR=True | market_cap_q5/Q2  IC=0.015  lift_ir=0.16  FDR=False | industry_l1/钢铁  IC=0.026  lift_ir=0.14  FDR=False | - | - | 0 |

## Strategy Cluster Hints

取每个 class 的 top 5 因子，按 IC 符号和切片模式形成初始策略簇（人工分析）：

### Class C top 5
- **prod_vwap_deviation_decay**: IC=-0.3000; 切片特征：industry_l1/煤炭  IC=-0.259  lift_ir=1.38  FDR=True | industry_l1/银行  IC=-0.303  lift_ir=1.19  FDR=True | industry_l1/有色金属  IC=-0.29  lift_ir=1.11  FDR=True
- **prod_ret_vol_combo**: IC=-0.8854; 切片特征：market_cap_q5/Q1  IC=-0.986  lift_ir=-22.6  FDR=True | cap_q4/Q1  IC=-0.984  lift_ir=-20.31  FDR=True | cap_q4/Q2  IC=-0.965  lift_ir=-16.35  FDR=True
- **dt_strength**: IC=+0.2764; 切片特征：market_cap_q5/Q1  IC=0.346  lift_ir=2.19  FDR=True | cap_q4/Q2  IC=0.175  lift_ir=-1.43  FDR=False | market_cap_q5/Q3  IC=0.191  lift_ir=-1.36  FDR=False
- **dt_net_amount**: IC=+0.2440; 切片特征：cap_q4/Q2  IC=0.128  lift_ir=-1.44  FDR=False | market_cap_q5/Q3  IC=0.146  lift_ir=-1.31  FDR=False | price_band/p_>100  IC=0.078  lift_ir=-1.26  FDR=False
- **prod_rel_volume_momentum**: IC=-0.1997; 切片特征：industry_l1/银行  IC=-0.1  lift_ir=1.37  FDR=True | industry_l1/非银金融  IC=-0.125  lift_ir=1.27  FDR=True | industry_l1/农林牧渔  IC=-0.118  lift_ir=1.27  FDR=True

### Class B top 5
- **gs_average_drawdown**: IC=+0.0302; 切片特征：industry_l1/银行  IC=-0.039  lift_ir=-0.42  FDR=False | industry_l1/农林牧渔  IC=-0.0  lift_ir=-0.23  FDR=False | industry_l1/房地产  IC=0.002  lift_ir=-0.22  FDR=False
- **gs_cagr**: IC=+0.0461; 切片特征：industry_l1/房地产  IC=-0.032  lift_ir=-0.33  FDR=False | industry_l1/农林牧渔  IC=-0.016  lift_ir=-0.32  FDR=False | industry_l1/汽车  IC=-0.018  lift_ir=-0.31  FDR=False
- **gs_omega_ratio**: IC=+0.0505; 切片特征：industry_l1/农林牧渔  IC=-0.018  lift_ir=-0.36  FDR=False | industry_l1/汽车  IC=-0.018  lift_ir=-0.35  FDR=False | industry_l1/房地产  IC=-0.025  lift_ir=-0.35  FDR=False
- **gs_sharpe_ratio**: IC=+0.0508; 切片特征：industry_l1/农林牧渔  IC=-0.021  lift_ir=-0.37  FDR=False | industry_l1/汽车  IC=-0.021  lift_ir=-0.35  FDR=False | industry_l1/房地产  IC=-0.025  lift_ir=-0.34  FDR=False
- **bbic**: IC=-0.0923; 切片特征：industry_l1/社会服务  IC=-0.323  lift_ir=-0.4  FDR=True | pb_q5/Q5  IC=-0.017  lift_ir=0.27  FDR=False | industry_l1/煤炭  IC=-0.239  lift_ir=-0.23  FDR=True
