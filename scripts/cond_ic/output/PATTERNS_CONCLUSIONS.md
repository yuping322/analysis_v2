# Conditional IC 规律综合报告

生成时间: 2026-07-27 14:41

---

## 1. 最强条件效应 Top 50


按 |v2_ic_ir| 排序, 仅含 FDR 显著组合。


 factor        slicer   slice v2_dir  v2_ic_mean  v2_ic_ir v2_fdr_sig  v2_decay  v2_year_cons class
emac_26    price_band    p_<5  short     -0.1201    -1.037       True      0.87           1.0     C
emac_20    price_band    p_<5  short     -0.1199    -0.995       True      0.86           1.0     C
emac_26        cap_q4      Q1  short     -0.0861    -0.983       True      0.84           1.0     C
emac_26 market_cap_q5      Q1  short     -0.0849    -0.976       True      0.86           1.0     C
emac_26   listing_age    >10y  short     -0.1084    -0.974       True      0.82           1.0     C
emac_26         ps_q5      Q1  short     -0.1112    -0.972        NaN      0.85           1.0     C
emac_60        cap_q4      Q1  short     -0.0748    -0.968       True      0.88           1.0     C
emac_60    amp_20d_q5      Q4  short     -0.1034    -0.961        NaN      1.05           1.0     C
emac_60    amp_20d_q5      Q3  short     -0.1066    -0.955        NaN      1.11           1.0     C
emac_60 market_cap_q5      Q1  short     -0.0737    -0.953       True      0.90           1.0     C
emac_20        cap_q4      Q1  short     -0.0863    -0.949       True      0.83           1.0     C
emac_20   listing_age    >10y  short     -0.1092    -0.948       True      0.81           1.0     C
emac_20         ps_q5      Q1  short     -0.1115    -0.948        NaN      0.84           1.0     C
emac_20 market_cap_q5      Q1  short     -0.0853    -0.947       True      0.85           1.0     C
emac_26    price_band  p_5_10  short     -0.1056    -0.947       True      0.88           1.0     C
emac_26         ps_q5      Q3  short     -0.0970    -0.946        NaN      0.81           1.0     C
emac_26         pb_q5      Q5  short     -0.0889    -0.938       True      0.88           1.0     C
emac_60    price_band    p_<5  short     -0.1052    -0.936       True      0.95           1.0     C
emac_26    price_band p_10_30  short     -0.0897    -0.926       True      0.86           1.0     C
emac_26   turn_30d_q5      Q1  short     -0.1329    -0.924       True      0.73           1.0     C


(前 20 条, 共 50 条. 完整列表见 patterns_consolidated.csv)

---

## 2. 切片维度区分度排名


| 维度 | FDR 显著率 | 均值 |IR| | 中位数 |IR| | 显著数/总数 |
|---|---|---|---|---|

| cap_q4 | 69.7% | 0.593 | 0.368 | 301/432 |

| price_band | 85.0% | 0.518 | 0.415 | 459/540 |

| listing_age | 79.3% | 0.479 | 0.365 | 341/430 |

| industry_l1 | 66.6% | 0.450 | 0.296 | 1956/2938 |

| amp_20d_q5 | nan% | 0.413 | 0.424 | 0/0 |

| ps_q5 | nan% | 0.373 | 0.298 | 0/0 |

| amount_30d_q5 | nan% | 0.356 | 0.309 | 0/0 |

| pe_q5 | nan% | 0.355 | 0.295 | 0/0 |

| dv_ttm_q5 | nan% | 0.353 | 0.296 | 0/0 |

| market_cap_q5 | 58.7% | 0.212 | 0.188 | 819/1396 |

| vol_60d_q5 | 54.3% | 0.206 | 0.166 | 746/1375 |

| turn_30d_q5 | 52.7% | 0.198 | 0.161 | 730/1386 |

| pb_q5 | 52.4% | 0.194 | 0.166 | 728/1388 |

---

## 3. C 类因子稳定性排名 (跨切片 FDR 率排序)


| 因子 | 切片器数 | FDR 率 | 均值 |IR| | 均值 decay | 年一致性 | RobustScore |
|---|---|---|---|---|---|---|

| volume_1m | 8 | 100% | 0.531 | 1.00 | nan | 0.687 |

| price_3m | 8 | 100% | 0.463 | 0.68 | nan | 0.727 |

| bear_power | 13 | 100% | 0.436 | -0.91 | nan | 0.915 |

| cci_20 | 13 | 100% | 0.406 | 0.64 | nan | 0.916 |

| cci_15 | 13 | 100% | 0.367 | 0.54 | nan | 0.916 |

| plrc_12 | 4 | 100% | 0.365 | 0.09 | nan | 0.638 |

| cci_88 | 13 | 100% | 0.358 | 0.91 | nan | 0.916 |

| fifty_two_week_close_rank | 13 | 100% | 0.314 | 0.94 | nan | 0.954 |

| raw_daily_amount_lag1 | 4 | 100% | 0.305 | 0.37 | nan | 0.470 |

| raw_daily_volume_lag1 | 4 | 100% | 0.295 | 0.46 | nan | 0.516 |

| raw_daily_amount_lag2 | 4 | 100% | 0.270 | 0.36 | nan | 0.425 |

| prod_reversal_5d | 4 | 100% | 0.217 | 0.73 | 0.95 | 0.937 |

| prod_rel_volume_momentum | 8 | 98% | 0.775 | 0.92 | 1.00 | 0.817 |

| talib_cci_20 | 8 | 98% | 0.608 | 0.77 | nan | 0.544 |

| talib_rsi_21 | 8 | 98% | 0.575 | 0.67 | nan | 0.739 |

| price_1y | 8 | 98% | 0.427 | 0.99 | nan | 0.948 |

| trix_5 | 8 | 98% | 0.419 | 1.00 | nan | 0.728 |

| single_day_vpt_6 | 8 | 98% | 0.410 | 0.88 | nan | 0.656 |

| cr_20 | 13 | 98% | 0.388 | 0.88 | nan | 0.878 |

| cci_10 | 13 | 98% | 0.360 | 0.53 | nan | 0.917 |

| bull_power | 13 | 98% | 0.224 | 0.02 | nan | 0.804 |

| talib_rsi_14 | 8 | 97% | 0.660 | 0.68 | nan | 0.691 |

| factor_momentum | 13 | 97% | 0.144 | 4.51 | nan | 0.631 |

| talib_mom_10 | 8 | 95% | 0.601 | 0.88 | nan | 0.442 |

| talib_minus_di_14 | 8 | 95% | 0.543 | 0.69 | nan | 0.735 |

| prod_indneut_price_momentum | 4 | 95% | 0.246 | 0.58 | 0.93 | 0.822 |

| momentum_10 | 4 | 95% | 0.195 | 2.15 | 0.95 | 0.742 |

| bias_20 | 4 | 95% | 0.192 | 1.82 | 0.98 | 0.761 |

| bias_12 | 4 | 95% | 0.178 | 1.63 | 0.97 | 0.776 |

| prod_vwap_deviation_decay | 8 | 93% | 1.294 | 5.32 | 0.82 | 0.909 |

---

## 4. 需关注的噪声因子 (GRAY 类但 FDR 显著)


这些因子被 robust_score 定性为噪声, 但在某些切片上仍显著。


- davol_5: IC=-0.0120, 切片=price_band/p_>100

- defense_quality_raw: IC=+0.0309, 切片=cap_q4/Q1

- gs_cagr: IC=+0.0346, 切片=industry_l1/电子

- gs_calmar_ratio: IC=-0.0847, 切片=industry_l1/公用事业

- gs_mar_ratio: IC=-0.0847, 切片=industry_l1/公用事业

- gs_omega_ratio: IC=+0.0826, 切片=industry_l1/公用事业

- gs_sharpe_ratio: IC=+0.0770, 切片=industry_l1/公用事业

- gs_skewness: IC=-0.0185, 切片=cap_q4/Q2

- gs_sortino_ratio: IC=+0.0740, 切片=industry_l1/公用事业

- is_limit: IC=+0.0479, 切片=cap_q4/Q3

- limit_up_20d_count: IC=-0.0240, 切片=cap_q4/Q1

- prod_close_rank_std: IC=+0.0474, 切片=cap_q4/Q1

- prod_delta_pv_neg_corr: IC=-0.0295, 切片=cap_q4/Q2

- prod_low_volume_var: IC=+0.0356, 切片=cap_q4/Q1

- vosc: IC=-0.1008, 切片=industry_l1/建筑材料

---

## 5. 信号增强 (decay > 1.5)


- factor_momentum @ price_band/p_<5: IC=-0.0051, IR=-0.06, decay=244.78

- factor_momentum @ market_cap_q5/Q5: IC=-0.0051, IR=-0.04, decay=52.16

- aroon_down_25 @ industry_l1/国防军工: IC=-0.0224, IR=-0.11, decay=29.54

- davol_5 @ price_band/p_>100: IC=-0.0120, IR=-0.08, decay=24.53

- boll_up @ market_cap_q5/Q5: IC=-0.0124, IR=-0.09, decay=18.32

- factor_momentum @ industry_l1/计算机: IC=-0.0190, IR=-0.19, decay=15.19

- mom10 @ vol_60d_q5/Q5: IC=+0.0444, IR=+0.28, decay=12.69

- historical_sigma @ vol_60d_q5/Q3: IC=-0.0071, IR=-0.07, decay=11.98

- bias_6 @ pb_q5/Q5: IC=-0.0103, IR=-0.09, decay=11.61

- boll_pct_b @ price_band/p_30_100: IC=-0.0174, IR=-0.17, decay=10.37

---

## 6. 信号衰减 (decay < 0.7)


- bias_5 @ pb_q5/Q5: IC=-0.0083, IR=-0.08, decay=-2712.32

- a_vroc_6 @ turn_30d_q5/Q1: IC=-0.0111, IR=-0.09, decay=-314.44

- aroon_down_25 @ industry_l1/有色金属: IC=-0.0424, IR=-0.21, decay=-237.41

- bear_power @ industry_l1/煤炭: IC=+0.0676, IR=+0.23, decay=-178.46

- breakout_strength_20 @ pb_q5/Q5: IC=-0.0098, IR=-0.09, decay=-149.13

- market_cap @ vol_60d_q5/Q4: IC=-0.0118, IR=-0.08, decay=-69.86

- distance_to_low_20 @ industry_l1/建筑材料: IC=-0.0211, IR=-0.08, decay=-40.08

- historical_sigma @ vol_60d_q5/Q4: IC=-0.0090, IR=-0.09, decay=-37.94

- distance_to_low_20 @ industry_l1/钢铁: IC=-0.0355, IR=-0.15, decay=-33.44

- a_vroc_6 @ price_band/p_<5: IC=-0.0173, IR=-0.14, decay=-30.08

---

## 7. 方向翻转 (decay < 0)


- bias_5 @ pb_q5/Q5: IC=-0.0083, IR=-0.08, decay=-2712.32

- a_vroc_6 @ turn_30d_q5/Q1: IC=-0.0111, IR=-0.09, decay=-314.44

- aroon_down_25 @ industry_l1/有色金属: IC=-0.0424, IR=-0.21, decay=-237.41

- bear_power @ industry_l1/煤炭: IC=+0.0676, IR=+0.23, decay=-178.46

- breakout_strength_20 @ pb_q5/Q5: IC=-0.0098, IR=-0.09, decay=-149.13

- market_cap @ vol_60d_q5/Q4: IC=-0.0118, IR=-0.08, decay=-69.86

- distance_to_low_20 @ industry_l1/建筑材料: IC=-0.0211, IR=-0.08, decay=-40.08

- historical_sigma @ vol_60d_q5/Q4: IC=-0.0090, IR=-0.09, decay=-37.94

- distance_to_low_20 @ industry_l1/钢铁: IC=-0.0355, IR=-0.15, decay=-33.44

- a_vroc_6 @ price_band/p_<5: IC=-0.0173, IR=-0.14, decay=-30.08

---

## 8. 年度稳定 (consistency >= 0.9)


- adm_exp_ratio: IC=-0.0055, consistency=1.00, class=D

- amount_ratio: IC=-0.0234, consistency=1.00, class=C

- atr_14: IC=-0.0230, consistency=1.00, class=A

- atr_6: IC=-0.0244, consistency=1.00, class=A

- average_share_turnover_annual: IC=-0.0173, consistency=1.00, class=A

- bbic: IC=+0.0530, consistency=1.00, class=A

- bias_10: IC=-0.0232, consistency=1.00, class=C

- bias_12: IC=-0.0234, consistency=1.00, class=C

- bias_20: IC=-0.0230, consistency=1.00, class=C

- bias_24: IC=-0.0234, consistency=1.00, class=C

---

## 9. 年度不稳定 (consistency < 0.7)


- amount_ratio: IC=-0.0066, consistency=0.67, class=C

- average_share_turnover_annual: IC=-0.0220, consistency=0.00, class=A

- bbic: IC=+0.0302, consistency=0.67, class=A

- bias_5: IC=-0.0083, consistency=0.00, class=C

- bias_6: IC=-0.0103, consistency=0.67, class=C

- bias_60: IC=-0.0102, consistency=0.67, class=C

- body_ratio: IC=-0.0057, consistency=0.67, class=A

- boll_up: IC=-0.0127, consistency=0.60, class=A

- breakout_strength_20: IC=-0.0098, consistency=0.67, class=C

- clo_5d_60d: IC=-0.0109, consistency=0.57, class=A

---

## 10. 行业方向翻转检测


| 行业 | 因子数 | 短/长比例 | 翻转率 |
|---|---|---|---|

| 社会服务 | 108 | 50/51 | 46.3% |

| 传媒 | 108 | 44/62 | 40.7% |

| 交通运输 | 108 | 43/63 | 39.8% |

| 房地产 | 108 | 43/60 | 39.8% |

| 非银金融 | 108 | 43/62 | 39.8% |

| 银行 | 108 | 43/62 | 39.8% |

| 汽车 | 108 | 42/64 | 38.9% |

| 食品饮料 | 108 | 41/65 | 38.0% |

| 农林牧渔 | 108 | 41/65 | 38.0% |

| 国防军工 | 108 | 41/65 | 38.0% |

| 商贸零售 | 108 | 41/65 | 38.0% |

| 计算机 | 108 | 40/66 | 37.0% |

| 机械设备 | 108 | 40/66 | 37.0% |

| 医药生物 | 108 | 40/66 | 37.0% |

| 环保 | 108 | 40/66 | 37.0% |

---

## 11. 最可信规律 (C 类 + FDR 率 >= 80%)


- amount_ratio: IC=-0.0278, IR=-0.32, decay=0.98, consistency=1.00, rs=0.491

- aroon_down_25: IC=-0.0316, IR=-0.30, decay=0.74, consistency=nan, rs=0.790

- aroon_up_25: IC=+0.0489, IR=+0.42, decay=0.20, consistency=nan, rs=0.887

- bear_power: IC=+0.0853, IR=+0.44, decay=0.56, consistency=nan, rs=0.915

- bias_10: IC=-0.0232, IR=-0.21, decay=2.98, consistency=1.00, rs=0.780

- bias_12: IC=-0.0234, IR=-0.21, decay=2.68, consistency=1.00, rs=0.776

- bias_20: IC=-0.0230, IR=-0.21, decay=2.64, consistency=1.00, rs=0.761

- bias_24: IC=-0.0234, IR=-0.21, decay=2.53, consistency=1.00, rs=0.757

- bias_6: IC=-0.0177, IR=-0.17, decay=3.98, consistency=1.00, rs=0.796

- bias_60: IC=-0.0229, IR=-0.21, decay=2.14, consistency=1.00, rs=0.702

- boll_pct_b: IC=-0.0222, IR=-0.17, decay=0.88, consistency=0.80, rs=0.904

- breakout_strength_20: IC=-0.0128, IR=-0.14, decay=6.42, consistency=0.83, rs=0.740

- bull_power: IC=+0.0426, IR=+0.25, decay=-0.13, consistency=nan, rs=0.804

- cci_10: IC=+0.0693, IR=+0.36, decay=0.06, consistency=nan, rs=0.917

- cci_15: IC=+0.0705, IR=+0.38, decay=0.02, consistency=nan, rs=0.916

- cci_20: IC=+0.0761, IR=+0.41, decay=0.09, consistency=nan, rs=0.916

- cci_88: IC=+0.0708, IR=+0.49, decay=0.34, consistency=nan, rs=0.916

- close_open_ratio: IC=-0.0157, IR=-0.16, decay=2.20, consistency=0.83, rs=0.967

- cr_20: IC=+0.0755, IR=+0.50, decay=0.54, consistency=nan, rs=0.878

- distance_to_low_20: IC=-0.0202, IR=-0.16, decay=0.36, consistency=0.80, rs=0.711

---

## 数据覆盖摘要


此次运行的覆盖范围请见 patterns_consolidated.csv。
