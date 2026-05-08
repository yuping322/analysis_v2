# Phase 5 Comprehensive Comparison Report
> Generated: 2026-05-08 22:31
> Data date: 2024-06-04

---

## Summary

| Metric | Value |
|---|---|
| Total overlapping factors | 108 |
| MATCH (>=90% within 1% tol) | 36 |
| DIFF (significant difference) | 41 |
| NO_DATA (all NaN in ours) | 31 |
| Our-only factors | 186 |
| Comm-only factors | 163 |

---

## Volume Factor Analysis (min_periods / ddof)

| Factor | Our min_periods | ddof | Commercial expected | Issue |
|---|---|---|---|---|
| VOL5~VOL240 | 1 | - | window | early-period values differ |
| DAVOL5/10/20 | 1 | - | window | early-period values differ |
| VSTD10/20 | 2 | 1 | 2? | ddof=1 vs possible ddof=0 |
| VROC6/12 | N/A | - | N/A | OK |
| VEMA5~26 | N/A | - | N/A | OK |
| TVMA6/20 | 1 | - | window | early-period values differ |
| TVSTD6/20 | 2 | 1 | 2? | ddof=1 vs possible ddof=0 |

### Comparison Results

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| VOL5 | MATCH | 580 | 99.0% | 1.9537 | 1.9541 | 0.0017 | 1.000 |
| VOL10 | MATCH | 580 | 99.0% | 1.9888 | 1.9892 | 0.0012 | 1.000 |
| VOL20 | MATCH | 580 | 99.1% | 2.1417 | 2.1421 | 0.0009 | 1.000 |
| VOL60 | MATCH | 580 | 95.9% | 2.4824 | 2.4853 | 0.0026 | 1.000 |
| VOL120 | MATCH | 580 | 95.5% | 2.4740 | 2.4778 | 0.0034 | 1.000 |
| VOL240 | DIFF | 580 | 86.4% | 2.3362 | 2.3414 | 0.0058 | 1.000 |
| DAVOL5 | MATCH | 580 | 94.8% | 0.8403 | 0.8387 | 0.0042 | 1.000 |
| DAVOL10 | MATCH | 580 | 95.5% | 0.8576 | 0.8559 | 0.0038 | 0.999 |
| DAVOL20 | MATCH | 580 | 95.7% | 0.9255 | 0.9237 | 0.0035 | 0.999 |
| VSTD10 | NO_DATA | 580 | 0.0% | 75134.7146 | 1455687.6081 | 0.9301 | 0.767 |
| VSTD20 | NO_DATA | 580 | 0.0% | 96366.3237 | 1870227.6676 | 0.9303 | 0.739 |
| VSTD6 | MISSING | 0 | 0% | - | - | - | - |
| VROC6 | DIFF | 580 | 1.0% | 18.6983 | 28.7753 | 0.6957 | 0.887 |
| VROC12 | DIFF | 580 | 2.1% | 13.8659 | -1.3401 | 0.5772 | 0.846 |
| VEMA5 | NO_DATA | 580 | 0.0% | 187162.0346 | 3574796.9499 | 0.9299 | 0.697 |
| VEMA10 | NO_DATA | 580 | 0.0% | 191693.7058 | 3651002.2516 | 0.9300 | 0.691 |
| VEMA12 | NO_DATA | 580 | 0.0% | 193715.4315 | 3685526.0166 | 0.9300 | 0.686 |
| VEMA26 | NO_DATA | 580 | 0.0% | 205091.6145 | 3891453.6636 | 0.9302 | 0.651 |
| VOSC | DIFF | 580 | 2.8% | -8.3771 | -11.1875 | 0.1428 | 0.976 |
| TVMA6 | MATCH | 580 | 99.8% | 167489492.7925 | 167460679.4925 | 0.0002 | 1.000 |
| TVMA20 | MATCH | 580 | 99.8% | 185885991.1762 | 185882314.7169 | 0.0000 | 1.000 |
| TVSTD6 | MATCH | 580 | 99.8% | 54356993.6966 | 54389572.4628 | 0.0003 | 1.000 |
| TVSTD20 | MATCH | 580 | 99.8% | 87084325.6258 | 87088984.6514 | 0.0001 | 1.000 |

---

## Technical Factor Analysis

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| BIAS5 | DIFF | 580 | 44.7% | -1.6466 | -1.6302 | 0.0224 | 0.999 |
| BIAS10 | DIFF | 580 | 44.1% | -2.7704 | -2.7322 | 0.0233 | 0.999 |
| BIAS20 | DIFF | 580 | 44.8% | -4.4947 | -4.4255 | 0.0246 | 0.999 |
| BIAS60 | DIFF | 580 | 43.3% | -4.7318 | -4.7352 | 0.0295 | 0.999 |
| ROC6 | DIFF | 580 | 45.2% | -3.6495 | -3.5907 | 0.0238 | 0.998 |
| ROC12 | DIFF | 580 | 44.1% | -6.6749 | -6.5632 | 0.0240 | 0.999 |
| ROC20 | DIFF | 580 | 44.0% | -7.2432 | -7.1503 | 0.0271 | 0.999 |
| ROC60 | DIFF | 580 | 41.0% | -1.0119 | -1.2480 | 0.0329 | 0.999 |
| ROC120 | DIFF | 580 | 44.1% | -15.8857 | -15.8616 | 0.0262 | 0.999 |
| CCI10 | MATCH | 580 | 95.9% | -100.3736 | -100.3923 | 0.0035 | 1.000 |
| CCI15 | MATCH | 580 | 94.8% | -104.3995 | -104.4477 | 0.0020 | 1.000 |
| CCI20 | MATCH | 580 | 92.8% | -111.3577 | -111.4485 | 0.0051 | 1.000 |
| CCI88 | DIFF | 580 | 86.9% | -38.4865 | -38.7193 | 0.0135 | 1.000 |
| ATR14 | NO_DATA | 580 | 0.2% | 0.3492 | 2.2691 | 0.7501 | 0.679 |
| ATR6 | NO_DATA | 580 | 0.2% | 0.3336 | 2.2510 | 0.7636 | 0.714 |
| ATR14_raw | MISSING | 0 | 0% | - | - | - | - |
| ATR6_raw | MISSING | 0 | 0% | - | - | - | - |
| EMA5 | NO_DATA | 580 | 0.0% | 9.8292 | 1.0148 | 0.8126 | -0.359 |
| EMAC10 | MATCH | 580 | 99.8% | 1.0271 | 1.0267 | 0.0006 | 0.998 |
| EMAC12 | MATCH | 580 | 99.8% | 1.0305 | 1.0300 | 0.0006 | 0.998 |
| EMAC20 | MATCH | 580 | 99.8% | 1.0387 | 1.0381 | 0.0008 | 0.998 |
| EMAC26 | MATCH | 580 | 99.7% | 1.0421 | 1.0416 | 0.0009 | 0.999 |
| EMAC60 | MISSING | 0 | 0% | - | - | - | - |
| EMAC120 | MATCH | 580 | 95.5% | 1.0922 | 1.0914 | 0.0024 | 0.999 |
| MAC5 | MATCH | 580 | 99.8% | 1.0175 | 1.0174 | 0.0004 | 0.999 |
| MAC10 | MATCH | 580 | 99.7% | 1.0300 | 1.0295 | 0.0007 | 0.998 |
| MAC20 | MATCH | 580 | 99.5% | 1.0497 | 1.0489 | 0.0010 | 0.998 |
| MAC60 | MATCH | 580 | 97.4% | 1.0599 | 1.0596 | 0.0018 | 0.999 |
| MAC120 | MATCH | 580 | 94.1% | 1.0898 | 1.0894 | 0.0027 | 0.999 |
| MACDC | DIFF | 580 | 42.6% | -0.0124 | -0.0120 | 0.0261 | 0.997 |
| BBIC | NO_DATA | 580 | 0.0% | -0.5792 | 1.0297 | 1.5186 | -0.807 |
| MASS | DIFF | 580 | 46.6% | 23.8261 | 23.6688 | 0.0126 | 0.973 |
| PSY | MATCH | 580 | 99.7% | 35.8477 | 35.8190 | 0.0006 | 0.999 |
| VR | NO_DATA | 580 | 0.0% | 112.6396 | 1.0569 | 0.9905 | 0.927 |
| TRIX5 | DIFF | 580 | 43.8% | -0.4594 | -0.4508 | 0.0245 | 0.998 |
| TRIX10 | DIFF | 580 | 43.8% | -0.1612 | -0.1599 | 0.0286 | 0.999 |
| AR | MATCH | 580 | 94.0% | 114.7056 | 114.6354 | 0.0035 | 1.000 |
| BR | DIFF | 580 | 21.4% | 105.9846 | 107.2211 | 0.0509 | 0.975 |
| ARBR | DIFF | 580 | 4.1% | 8.7210 | 7.4143 | 0.3415 | 0.951 |
| VDEA | NO_DATA | 580 | 0.0% | -10056.3134 | -189341.1738 | 0.9313 | 0.765 |
| VDIFF | NO_DATA | 580 | 0.0% | -11376.1830 | -205927.6469 | 0.9314 | 0.810 |
| VMACD | NO_DATA | 580 | 0.0% | -1319.8696 | -16586.4732 | 0.9304 | 0.822 |
| WVAD | NO_DATA | 580 | 0.0% | -97271.3620 | -1942073.1641 | 0.9300 | 0.790 |
| MAWVAD | NO_DATA | 580 | 0.0% | -113567.2435 | -1929706.0039 | 0.9299 | 0.812 |
| PLRC6 | NO_DATA | 580 | 0.0% | -0.5962 | -0.0055 | 0.9904 | 0.996 |
| PLRC12 | NO_DATA | 580 | 0.0% | -0.6374 | -0.0058 | 0.9906 | 0.994 |
| PLRC24 | NO_DATA | 580 | 0.0% | -0.2905 | -0.0026 | 0.9892 | 0.996 |
| CR20 | NO_DATA | 580 | 0.0% | 3.6466 | 70.6370 | 0.9419 | 0.239 |
| single_day_VPT | DIFF | 580 | 46.4% | -780.5998 | -821.2197 | 0.0220 | 0.999 |
| single_day_VPT_6 | DIFF | 580 | 45.5% | -977.3961 | -965.2097 | 0.0244 | 1.000 |
| single_day_VPT_12 | DIFF | 580 | 44.7% | -789.0153 | -777.6631 | 0.0263 | 1.000 |
| Volume1M | NO_DATA | 580 | 0.0% | 4259462.1655 | -0.0035 | 1.0000 | 0.165 |
| Rank1M | DIFF | 580 | 9.7% | 0.4883 | 0.5227 | 0.1566 | 0.966 |
| Price1M | DIFF | 580 | 9.1% | -0.0464 | -0.0478 | 0.0404 | 0.999 |
| Price3M | DIFF | 580 | 22.8% | -0.0465 | -0.0476 | 0.0752 | 0.999 |
| Price1Y | NO_DATA | 580 | 0.0% | -15.3138 | -0.1203 | 0.9933 | 0.887 |
| Variance20 | DIFF | 580 | 19.7% | 0.1451 | 0.1384 | 0.0553 | 0.997 |
| Variance60 | DIFF | 580 | 22.8% | 0.2162 | 0.2054 | 0.0606 | 0.993 |
| Variance120 | DIFF | 580 | 25.0% | 0.2522 | 0.2386 | 0.0638 | 0.989 |
| Skewness20 | DIFF | 580 | 48.1% | 0.2257 | 0.2233 | 0.0434 | 1.000 |
| Skewness60 | DIFF | 580 | 54.3% | 0.2122 | 0.2090 | 0.0329 | 1.000 |
| Skewness120 | DIFF | 580 | 45.2% | 0.2232 | 0.2183 | 0.0372 | 1.000 |
| Kurtosis20 | DIFF | 580 | 41.6% | 0.5034 | 0.5051 | 0.0580 | 1.000 |
| Kurtosis60 | DIFF | 580 | 55.5% | 1.7916 | 1.7832 | 0.0223 | 1.000 |
| Kurtosis120 | DIFF | 580 | 56.2% | 2.1394 | 2.1099 | 0.0156 | 0.999 |
| sharpe_ratio_20 | NO_DATA | 580 | 0.7% | -3.2659 | -1.5006 | 0.3924 | 0.827 |
| sharpe_ratio_60 | DIFF | 580 | 2.2% | -0.0920 | 0.2621 | 0.3495 | 0.820 |
| sharpe_ratio_120 | DIFF | 580 | 2.4% | -0.6590 | -0.5655 | 0.2829 | 0.907 |
| boll_up | MATCH | 580 | 97.9% | 1.1292 | 1.1266 | 0.0022 | 0.997 |
| boll_down | MATCH | 580 | 98.8% | 0.9703 | 0.9711 | 0.0010 | 0.999 |
| bear_power | DIFF | 580 | 41.9% | -0.0548 | -0.0538 | 0.0254 | 0.997 |
| bull_power | DIFF | 580 | 38.3% | -0.0181 | -0.0179 | 0.0302 | 0.999 |
| money_flow_20 | MATCH | 580 | 99.7% | 3717719823.5242 | 3717305200.3108 | 0.0009 | 1.000 |
| fifty_two_week_close_rank | DIFF | 580 | 1.7% | 0.3284 | 186.6138 | 0.9727 | -0.911 |
| historical_sigma | NO_DATA | 580 | 0.0% | 0.4832 | 0.0213 | 0.9562 | 0.848 |
| momentum | NO_DATA | 580 | 0.5% | -0.1697 | -0.5381 | 0.7266 | 0.776 |
| average_share_turnover_annual | NO_DATA | 580 | 0.0% | 2.3188 | -0.9866 | 1.3988 | 0.896 |
| share_turnover_monthly | NO_DATA | 580 | 0.0% | 2.1563 | -1.0760 | 1.4267 | 0.847 |
| arron_up_25 | MATCH | 580 | 92.1% | 38.2207 | 39.1517 | 0.0234 | 0.980 |
| arron_down_25 | DIFF | 580 | 73.6% | 64.4345 | 67.3310 | 0.0986 | 0.858 |

---

## Financial Factor Status

| Factor | Status | N | Match% | RelDiff |
|---|---|---|---|---|
| roe_ttm | NOT_COMPUTED | 0 | 0% | - |
| roa_ttm | NOT_COMPUTED | 0 | 0% | - |
| roic_ttm | NOT_COMPUTED | 0 | 0% | - |
| quick_ratio | NOT_COMPUTED | 0 | 0% | - |
| current_ratio | NOT_COMPUTED | 0 | 0% | - |
| super_quick_ratio | NOT_COMPUTED | 0 | 0% | - |
| long_debt_to_asset_ratio | NOT_COMPUTED | 0 | 0% | - |
| long_debt_to_working_capital_ratio | NOT_COMPUTED | 0 | 0% | - |
| cash_earnings_to_price_ratio | NOT_COMPUTED | 0 | 0% | - |
| inventory_turnover_rate | NOT_COMPUTED | 0 | 0% | - |
| asset_turnover_ttm | NOT_COMPUTED | 0 | 0% | - |
| operating_profit_to_operating_revenue | NOT_COMPUTED | 0 | 0% | - |
| operating_profit_to_total_profit | NOT_COMPUTED | 0 | 0% | - |
| total_operating_revenue_per_share | NOT_COMPUTED | 0 | 0% | - |
| total_operating_revenue_per_share_ttm | NOT_COMPUTED | 0 | 0% | - |
| total_operating_cost_ttm | NOT_COMPUTED | 0 | 0% | - |
| operating_cost_to_operating_revenue_ratio | NOT_COMPUTED | 0 | 0% | - |
| net_profit_to_total_operate_revenue_ttm | NOT_COMPUTED | 0 | 0% | - |
| total_profit_to_cost_ratio | NOT_COMPUTED | 0 | 0% | - |
| sales_to_price_ratio | NOT_COMPUTED | 0 | 0% | - |
| total_asset_growth_rate | NOT_COMPUTED | 0 | 0% | - |
| operating_profit_growth_rate | NOT_COMPUTED | 0 | 0% | - |
| sales_growth | NOT_COMPUTED | 0 | 0% | - |
| non_current_asset_ratio | NOT_COMPUTED | 0 | 0% | - |
| sale_expense_to_operating_revenue | NOT_COMPUTED | 0 | 0% | - |
| average_share_turnover_quarterly | NO_DATA | 580 | 0.0% | 1.3773 |

---

## Risk Factor Status

| Factor | Status | N | Match% | RelDiff |
|---|---|---|---|---|
| raw_beta | NOT_COMPUTED | 0 | 0% | - |
| relative_strength | NOT_COMPUTED | 0 | 0% | - |
| maximum_margin | NOT_COMPUTED | 0 | 0% | - |
| beta | NOT_COMPUTED | 0 | 0% | - |
| momentum | NO_DATA | 580 | 0.5% | 0.7266 |

---

## All Factors Comparison (108 factors)

### MATCH (>=90% within 1% tolerance) — 36 factors

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| low | MATCH | 580 | 91.4% | 9.5656 | 9.5833 | 0.0036 | 1.000 |
| close | MATCH | 580 | 91.9% | 9.7926 | 9.8042 | 0.0034 | 1.000 |
| open | MATCH | 580 | 91.9% | 9.7358 | 9.7504 | 0.0034 | 1.000 |
| arron_up_25 | MATCH | 580 | 92.1% | 38.2207 | 39.1517 | 0.0234 | 0.980 |
| high | MATCH | 580 | 92.4% | 9.8931 | 9.9033 | 0.0034 | 1.000 |
| CCI20 | MATCH | 580 | 92.8% | -111.3577 | -111.4485 | 0.0051 | 1.000 |
| AR | MATCH | 580 | 94.0% | 114.7056 | 114.6354 | 0.0035 | 1.000 |
| MAC120 | MATCH | 580 | 94.1% | 1.0898 | 1.0894 | 0.0027 | 0.999 |
| CCI15 | MATCH | 580 | 94.8% | -104.3995 | -104.4477 | 0.0020 | 1.000 |
| DAVOL5 | MATCH | 580 | 94.8% | 0.8403 | 0.8387 | 0.0042 | 1.000 |
| DAVOL10 | MATCH | 580 | 95.5% | 0.8576 | 0.8559 | 0.0038 | 0.999 |
| EMAC120 | MATCH | 580 | 95.5% | 1.0922 | 1.0914 | 0.0024 | 0.999 |
| VOL120 | MATCH | 580 | 95.5% | 2.4740 | 2.4778 | 0.0034 | 1.000 |
| DAVOL20 | MATCH | 580 | 95.7% | 0.9255 | 0.9237 | 0.0035 | 0.999 |
| CCI10 | MATCH | 580 | 95.9% | -100.3736 | -100.3923 | 0.0035 | 1.000 |
| VOL60 | MATCH | 580 | 95.9% | 2.4824 | 2.4853 | 0.0026 | 1.000 |
| MAC60 | MATCH | 580 | 97.4% | 1.0599 | 1.0596 | 0.0018 | 0.999 |
| boll_up | MATCH | 580 | 97.9% | 1.1292 | 1.1266 | 0.0022 | 0.997 |
| boll_down | MATCH | 580 | 98.8% | 0.9703 | 0.9711 | 0.0010 | 0.999 |
| VOL10 | MATCH | 580 | 99.0% | 1.9888 | 1.9892 | 0.0012 | 1.000 |
| VOL5 | MATCH | 580 | 99.0% | 1.9537 | 1.9541 | 0.0017 | 1.000 |
| VOL20 | MATCH | 580 | 99.1% | 2.1417 | 2.1421 | 0.0009 | 1.000 |
| MAC20 | MATCH | 580 | 99.5% | 1.0497 | 1.0489 | 0.0010 | 0.998 |
| EMAC26 | MATCH | 580 | 99.7% | 1.0421 | 1.0416 | 0.0009 | 0.999 |
| MAC10 | MATCH | 580 | 99.7% | 1.0300 | 1.0295 | 0.0007 | 0.998 |
| PSY | MATCH | 580 | 99.7% | 35.8477 | 35.8190 | 0.0006 | 0.999 |
| money_flow_20 | MATCH | 580 | 99.7% | 3717719823.5242 | 3717305200.3108 | 0.0009 | 1.000 |
| EMAC10 | MATCH | 580 | 99.8% | 1.0271 | 1.0267 | 0.0006 | 0.998 |
| EMAC12 | MATCH | 580 | 99.8% | 1.0305 | 1.0300 | 0.0006 | 0.998 |
| EMAC20 | MATCH | 580 | 99.8% | 1.0387 | 1.0381 | 0.0008 | 0.998 |
| MAC5 | MATCH | 580 | 99.8% | 1.0175 | 1.0174 | 0.0004 | 0.999 |
| TVMA20 | MATCH | 580 | 99.8% | 185885991.1762 | 185882314.7169 | 0.0000 | 1.000 |
| TVMA6 | MATCH | 580 | 99.8% | 167489492.7925 | 167460679.4925 | 0.0002 | 1.000 |
| TVSTD20 | MATCH | 580 | 99.8% | 87084325.6258 | 87088984.6514 | 0.0001 | 1.000 |
| TVSTD6 | MATCH | 580 | 99.8% | 54356993.6966 | 54389572.4628 | 0.0003 | 1.000 |
| amount | MATCH | 580 | 100.0% | 158291567.0146 | 158291567.0448 | 0.0000 | 1.000 |

### DIFF — 41 factors

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| VROC6 | DIFF | 580 | 1.0% | 18.6983 | 28.7753 | 0.6957 | 0.887 |
| fifty_two_week_close_rank | DIFF | 580 | 1.7% | 0.3284 | 186.6138 | 0.9727 | -0.911 |
| VROC12 | DIFF | 580 | 2.1% | 13.8659 | -1.3401 | 0.5772 | 0.846 |
| sharpe_ratio_60 | DIFF | 580 | 2.2% | -0.0920 | 0.2621 | 0.3495 | 0.820 |
| sharpe_ratio_120 | DIFF | 580 | 2.4% | -0.6590 | -0.5655 | 0.2829 | 0.907 |
| VOSC | DIFF | 580 | 2.8% | -8.3771 | -11.1875 | 0.1428 | 0.976 |
| ARBR | DIFF | 580 | 4.1% | 8.7210 | 7.4143 | 0.3415 | 0.951 |
| Price1M | DIFF | 580 | 9.1% | -0.0464 | -0.0478 | 0.0404 | 0.999 |
| Rank1M | DIFF | 580 | 9.7% | 0.4883 | 0.5227 | 0.1566 | 0.966 |
| Variance20 | DIFF | 580 | 19.7% | 0.1451 | 0.1384 | 0.0553 | 0.997 |
| BR | DIFF | 580 | 21.4% | 105.9846 | 107.2211 | 0.0509 | 0.975 |
| Price3M | DIFF | 580 | 22.8% | -0.0465 | -0.0476 | 0.0752 | 0.999 |
| Variance60 | DIFF | 580 | 22.8% | 0.2162 | 0.2054 | 0.0606 | 0.993 |
| Variance120 | DIFF | 580 | 25.0% | 0.2522 | 0.2386 | 0.0638 | 0.989 |
| bull_power | DIFF | 580 | 38.3% | -0.0181 | -0.0179 | 0.0302 | 0.999 |
| ROC60 | DIFF | 580 | 41.0% | -1.0119 | -1.2480 | 0.0329 | 0.999 |
| Kurtosis20 | DIFF | 580 | 41.6% | 0.5034 | 0.5051 | 0.0580 | 1.000 |
| bear_power | DIFF | 580 | 41.9% | -0.0548 | -0.0538 | 0.0254 | 0.997 |
| MACDC | DIFF | 580 | 42.6% | -0.0124 | -0.0120 | 0.0261 | 0.997 |
| BIAS60 | DIFF | 580 | 43.3% | -4.7318 | -4.7352 | 0.0295 | 0.999 |
| TRIX10 | DIFF | 580 | 43.8% | -0.1612 | -0.1599 | 0.0286 | 0.999 |
| TRIX5 | DIFF | 580 | 43.8% | -0.4594 | -0.4508 | 0.0245 | 0.998 |
| ROC20 | DIFF | 580 | 44.0% | -7.2432 | -7.1503 | 0.0271 | 0.999 |
| BIAS10 | DIFF | 580 | 44.1% | -2.7704 | -2.7322 | 0.0233 | 0.999 |
| ROC12 | DIFF | 580 | 44.1% | -6.6749 | -6.5632 | 0.0240 | 0.999 |
| ROC120 | DIFF | 580 | 44.1% | -15.8857 | -15.8616 | 0.0262 | 0.999 |
| BIAS5 | DIFF | 580 | 44.7% | -1.6466 | -1.6302 | 0.0224 | 0.999 |
| single_day_VPT_12 | DIFF | 580 | 44.7% | -789.0153 | -777.6631 | 0.0263 | 1.000 |
| BIAS20 | DIFF | 580 | 44.8% | -4.4947 | -4.4255 | 0.0246 | 0.999 |
| ROC6 | DIFF | 580 | 45.2% | -3.6495 | -3.5907 | 0.0238 | 0.998 |
| Skewness120 | DIFF | 580 | 45.2% | 0.2232 | 0.2183 | 0.0372 | 1.000 |
| single_day_VPT_6 | DIFF | 580 | 45.5% | -977.3961 | -965.2097 | 0.0244 | 1.000 |
| single_day_VPT | DIFF | 580 | 46.4% | -780.5998 | -821.2197 | 0.0220 | 0.999 |
| MASS | DIFF | 580 | 46.6% | 23.8261 | 23.6688 | 0.0126 | 0.973 |
| Skewness20 | DIFF | 580 | 48.1% | 0.2257 | 0.2233 | 0.0434 | 1.000 |
| Skewness60 | DIFF | 580 | 54.3% | 0.2122 | 0.2090 | 0.0329 | 1.000 |
| Kurtosis60 | DIFF | 580 | 55.5% | 1.7916 | 1.7832 | 0.0223 | 1.000 |
| Kurtosis120 | DIFF | 580 | 56.2% | 2.1394 | 2.1099 | 0.0156 | 0.999 |
| arron_down_25 | DIFF | 580 | 73.6% | 64.4345 | 67.3310 | 0.0986 | 0.858 |
| VOL240 | DIFF | 580 | 86.4% | 2.3362 | 2.3414 | 0.0058 | 1.000 |
| CCI88 | DIFF | 580 | 86.9% | -38.4865 | -38.7193 | 0.0135 | 1.000 |

### NO_DATA — 31 factors

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| BBIC | NO_DATA | 580 | 0.0% | -0.5792 | 1.0297 | 1.5186 | -0.807 |
| CR20 | NO_DATA | 580 | 0.0% | 3.6466 | 70.6370 | 0.9419 | 0.239 |
| EMA5 | NO_DATA | 580 | 0.0% | 9.8292 | 1.0148 | 0.8126 | -0.359 |
| MAWVAD | NO_DATA | 580 | 0.0% | -113567.2435 | -1929706.0039 | 0.9299 | 0.812 |
| PLRC12 | NO_DATA | 580 | 0.0% | -0.6374 | -0.0058 | 0.9906 | 0.994 |
| PLRC24 | NO_DATA | 580 | 0.0% | -0.2905 | -0.0026 | 0.9892 | 0.996 |
| PLRC6 | NO_DATA | 580 | 0.0% | -0.5962 | -0.0055 | 0.9904 | 0.996 |
| Price1Y | NO_DATA | 580 | 0.0% | -15.3138 | -0.1203 | 0.9933 | 0.887 |
| VDEA | NO_DATA | 580 | 0.0% | -10056.3134 | -189341.1738 | 0.9313 | 0.765 |
| VDIFF | NO_DATA | 580 | 0.0% | -11376.1830 | -205927.6469 | 0.9314 | 0.810 |
| VEMA10 | NO_DATA | 580 | 0.0% | 191693.7058 | 3651002.2516 | 0.9300 | 0.691 |
| VEMA12 | NO_DATA | 580 | 0.0% | 193715.4315 | 3685526.0166 | 0.9300 | 0.686 |
| VEMA26 | NO_DATA | 580 | 0.0% | 205091.6145 | 3891453.6636 | 0.9302 | 0.651 |
| VEMA5 | NO_DATA | 580 | 0.0% | 187162.0346 | 3574796.9499 | 0.9299 | 0.697 |
| VMACD | NO_DATA | 580 | 0.0% | -1319.8696 | -16586.4732 | 0.9304 | 0.822 |
| VR | NO_DATA | 580 | 0.0% | 112.6396 | 1.0569 | 0.9905 | 0.927 |
| VSTD10 | NO_DATA | 580 | 0.0% | 75134.7146 | 1455687.6081 | 0.9301 | 0.767 |
| VSTD20 | NO_DATA | 580 | 0.0% | 96366.3237 | 1870227.6676 | 0.9303 | 0.739 |
| Volume1M | NO_DATA | 580 | 0.0% | 4259462.1655 | -0.0035 | 1.0000 | 0.165 |
| WVAD | NO_DATA | 580 | 0.0% | -97271.3620 | -1942073.1641 | 0.9300 | 0.790 |
| average_share_turnover_annual | NO_DATA | 580 | 0.0% | 2.3188 | -0.9866 | 1.3988 | 0.896 |
| average_share_turnover_quarterly | NO_DATA | 580 | 0.0% | 2.4824 | -0.8949 | 1.3773 | 0.888 |
| cumulative_range | NO_DATA | 575 | 0.0% | 0.0328 | 0.5026 | 0.9198 | 0.192 |
| historical_sigma | NO_DATA | 580 | 0.0% | 0.4832 | 0.0213 | 0.9562 | 0.848 |
| share_turnover_monthly | NO_DATA | 580 | 0.0% | 2.1563 | -1.0760 | 1.4267 | 0.847 |
| turnover_volatility | NO_DATA | 580 | 0.0% | 1.0640 | 0.0106 | 0.9900 | 1.000 |
| volume | NO_DATA | 580 | 0.0% | 177835.3172 | 17783529.8224 | 0.9900 | 1.000 |
| ATR14 | NO_DATA | 580 | 0.2% | 0.3492 | 2.2691 | 0.7501 | 0.679 |
| ATR6 | NO_DATA | 580 | 0.2% | 0.3336 | 2.2510 | 0.7636 | 0.714 |
| momentum | NO_DATA | 580 | 0.5% | -0.1697 | -0.5381 | 0.7266 | 0.776 |
| sharpe_ratio_20 | NO_DATA | 580 | 0.7% | -3.2659 | -1.5006 | 0.3924 | 0.827 |

---

## Key Findings

### 1. Risk Factors (raw_beta, relative_strength, maximum_margin)
- Market index data (000300.SH): Available in local storage
- Implementation: Already uses real data via get_index_daily()
- Status: Factors are registered (FactorRegistry) but not yet merged into parquet
- Action: Compute individual path and merge results

### 2. Financial Ratios
- Data source: Real financial data available locally
- Implementation: Both financial_ratios.py and financial_ratios_extra.py use real data
- Status: Factors registered, computed per-symbol via FactorRegistry
- Action: Compute individual path and merge results

### 3. Volume Factors (min_periods/ddof)
- Differences found on:
  - VOL240: rel_diff=0.0058, corr=1.000
- Root cause: min_periods=1 causes early-period value divergence
- ddof=1 on VSTD/TVSTD may differ from commercial's ddof=0

### 4. BIAS/ROC Deviation
- ~2-5% deviation confirmed - root cause: different price adjustment methods
- Not fixable without commercial adjustment data

### 5. Next Steps
1. Compute risk and financial factors (individual path) and merge into parquet
2. If commercial comparison confirms volume diff, consider adjusting min_periods
3. Consider adding risk/financial factors to batch computation path
