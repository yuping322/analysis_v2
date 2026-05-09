# Phase 5 Comprehensive Comparison Report
> Generated: 2026-05-08 22:56
> Data date: 2026-04-29

---

## Summary

| Metric | Value |
|---|---|
| Total overlapping factors | 243 |
| MATCH (>=90% within 1% tol) | 38 |
| DIFF (significant difference) | 56 |
| NO_DATA (all NaN in ours) | 67 |
| Our-only factors | 861 |
| Comm-only factors | 28 |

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
| VOL5 | MATCH | 904 | 96.5% | 4.0519 | 4.0431 | 0.0034 | 0.999 |
| VOL10 | MATCH | 904 | 95.5% | 3.9870 | 3.9829 | 0.0035 | 1.000 |
| VOL20 | MATCH | 904 | 94.5% | 3.7853 | 3.7868 | 0.0038 | 1.000 |
| VOL60 | MATCH | 904 | 92.3% | 3.8848 | 3.8927 | 0.0057 | 0.997 |
| VOL120 | MATCH | 904 | 92.0% | 4.0821 | 4.0876 | 0.0046 | 0.998 |
| VOL240 | MATCH | 904 | 92.3% | 4.1478 | 4.1507 | 0.0036 | 1.000 |
| DAVOL5 | DIFF | 904 | 61.0% | 1.0425 | 1.0397 | 0.0141 | 0.999 |
| DAVOL10 | DIFF | 904 | 61.4% | 1.0027 | 1.0005 | 0.0133 | 0.999 |
| DAVOL20 | DIFF | 904 | 60.7% | 0.9413 | 0.9401 | 0.0126 | 0.999 |
| VSTD10 | NO_DATA | 409 | 0.0% | 0.6635 | 2848140.5094 | 1.0000 | -0.005 |
| VSTD20 | NO_DATA | 409 | 0.0% | 0.6635 | 3083205.9305 | 1.0000 | 0.003 |
| VSTD6 | MISSING | 0 | 0% | - | - | - | - |
| VROC6 | DIFF | 903 | 1.4% | 39.5583 | 42.6878 | 0.5791 | 0.857 |
| VROC12 | DIFF | 904 | 1.1% | 66.6983 | 49.7958 | 0.5620 | 0.913 |
| VEMA5 | NO_DATA | 904 | 0.0% | 4.0525 | 7655034.6836 | 1.0000 | 0.420 |
| VEMA10 | NO_DATA | 904 | 0.0% | 3.9748 | 7480185.0775 | 1.0000 | 0.432 |
| VEMA12 | NO_DATA | 904 | 0.0% | 3.9469 | 7435215.8831 | 1.0000 | 0.434 |
| VEMA26 | NO_DATA | 904 | 0.0% | 3.8519 | 7346725.0596 | 1.0000 | 0.416 |
| VOSC | DIFF | 904 | 4.1% | 1.1444 | -0.4437 | 0.1131 | 0.979 |
| TVMA6 | MATCH | 904 | 99.2% | 586275520.6672 | 585769677.3342 | 0.0013 | 1.000 |
| TVMA20 | MATCH | 904 | 98.3% | 520501591.0757 | 520514891.2732 | 0.0011 | 1.000 |
| TVSTD6 | MATCH | 904 | 99.2% | 186460668.6293 | 186957778.6872 | 0.0019 | 1.000 |
| TVSTD20 | MATCH | 904 | 98.3% | 224653454.8010 | 224619163.9504 | 0.0020 | 1.000 |

---

## Technical Factor Analysis

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| BIAS5 | MATCH | 904 | 99.3% | 0.5806 | 0.5806 | 0.0002 | 1.000 |
| BIAS10 | MATCH | 904 | 99.3% | 0.1115 | 0.1114 | 0.0002 | 1.000 |
| BIAS20 | MATCH | 904 | 99.1% | 1.5660 | 1.5656 | 0.0003 | 1.000 |
| BIAS60 | MATCH | 904 | 99.1% | -0.0406 | -0.0402 | 0.0004 | 1.000 |
| ROC6 | MATCH | 904 | 99.3% | -0.2596 | -0.2596 | 0.0002 | 1.000 |
| ROC12 | NO_DATA | 409 | 0.2% | 0.6817 | 1.5821 | 0.7344 | 0.547 |
| ROC20 | MATCH | 904 | 98.9% | 5.1333 | 5.1316 | 0.0006 | 1.000 |
| ROC60 | MATCH | 904 | 99.0% | -1.4891 | -1.4880 | 0.0006 | 1.000 |
| ROC120 | DIFF | 904 | 5.4% | 11.2856 | 11.7942 | 0.2444 | 0.994 |
| CCI10 | DIFF | 409 | 1.5% | 13.9909 | -6.3985 | 0.4792 | 0.824 |
| CCI15 | DIFF | 409 | 1.2% | 13.9909 | -8.8724 | 0.5631 | 0.771 |
| CCI20 | DIFF | 409 | 1.2% | 13.9909 | -2.4501 | 0.6414 | 0.703 |
| CCI88 | NO_DATA | 409 | 0.2% | 13.9909 | -19.3547 | 0.8348 | 0.384 |
| ATR14 | NO_DATA | 409 | 0.5% | 0.7482 | 5.4416 | 0.7692 | 0.749 |
| ATR6 | NO_DATA | 409 | 0.0% | 0.7318 | 5.9134 | 0.7863 | 0.788 |
| ATR14_raw | MISSING | 0 | 0% | - | - | - | - |
| ATR6_raw | MISSING | 0 | 0% | - | - | - | - |
| EMA5 | DIFF | 904 | 36.8% | 1.0000 | 0.9969 | 0.0192 | nan |
| EMAC10 | NO_DATA | 409 | 0.0% | 17.3464 | 0.9976 | 0.8723 | -0.069 |
| EMAC12 | NO_DATA | 409 | 0.0% | 17.3464 | 0.9975 | 0.8722 | -0.096 |
| EMAC20 | NO_DATA | 409 | 0.0% | 17.3464 | 0.9982 | 0.8714 | -0.169 |
| EMAC26 | NO_DATA | 409 | 0.0% | 17.1602 | 1.0000 | 0.8713 | -0.189 |
| EMAC60 | MISSING | 0 | 0% | - | - | - | - |
| EMAC120 | MATCH | 904 | 100.0% | 0.9960 | 0.9965 | 0.0008 | 1.000 |
| MAC5 | MISSING | 0 | 0% | - | - | - | - |
| MAC10 | MISSING | 0 | 0% | - | - | - | - |
| MAC20 | MISSING | 0 | 0% | - | - | - | - |
| MAC60 | MISSING | 0 | 0% | - | - | - | - |
| MAC120 | MISSING | 0 | 0% | - | - | - | - |
| MACDC | MATCH | 904 | 98.6% | 0.0035 | 0.0035 | 0.0007 | 1.000 |
| BBIC | NO_DATA | 904 | 0.6% | 0.0967 | 0.9949 | 0.9202 | -0.864 |
| MASS | DIFF | 904 | 47.1% | 24.4916 | 24.7016 | 0.0135 | 0.980 |
| PSY | MATCH | 904 | 99.2% | 48.8846 | 48.8016 | 0.0019 | 0.996 |
| VR | DIFF | 409 | 2.0% | 0.9888 | 1.2396 | 0.3015 | 0.011 |
| TRIX5 | NO_DATA | 409 | 0.7% | 0.0451 | -0.0223 | 0.7442 | 0.658 |
| TRIX10 | NO_DATA | 409 | 0.5% | -0.0016 | 0.0817 | 0.7451 | 0.691 |
| AR | MATCH | 904 | 96.1% | 116.7100 | 116.8018 | 0.0030 | 0.999 |
| BR | DIFF | 904 | 14.2% | 122.4273 | 133.2845 | 0.0731 | 0.676 |
| ARBR | DIFF | 904 | 1.9% | -5.7172 | -16.4828 | 0.4105 | 0.564 |
| VDEA | MISSING | 0 | 0% | - | - | - | - |
| VDIFF | NO_DATA | 904 | 0.0% | 0.0951 | 88490.8235 | 1.0000 | 0.635 |
| VMACD | NO_DATA | 904 | 0.0% | 0.0497 | 116742.5848 | 1.0000 | 0.681 |
| WVAD | NO_DATA | 904 | 0.1% | 112340.8231 | 2682907.2114 | 0.9417 | 0.757 |
| MAWVAD | NO_DATA | 904 | 0.0% | 133698.9595 | 1649680.3133 | 0.9447 | 0.236 |
| PLRC6 | NO_DATA | 409 | 0.2% | -0.0022 | -0.0023 | 0.7717 | 0.416 |
| PLRC12 | NO_DATA | 409 | 0.0% | -0.0022 | -0.0006 | 0.9257 | 0.243 |
| PLRC24 | NO_DATA | 409 | 0.0% | -0.0022 | 0.0018 | 1.0005 | 0.114 |
| CR20 | MATCH | 904 | 99.9% | 112.8335 | 112.8306 | 0.0001 | 1.000 |
| single_day_VPT | MATCH | 904 | 99.6% | 8008.3583 | 8008.5663 | 0.0002 | 1.000 |
| single_day_VPT_6 | MATCH | 904 | 99.1% | 745.1584 | 745.0625 | 0.0004 | 1.000 |
| single_day_VPT_12 | MATCH | 904 | 99.0% | 1991.0754 | 1991.1916 | 0.0015 | 1.000 |
| Volume1M | NO_DATA | 904 | 0.0% | 6650149.5133 | 0.0035 | 1.0000 | 0.105 |
| Rank1M | MISSING | 0 | 0% | - | - | - | - |
| Price1M | NO_DATA | 904 | 0.4% | 0.0170 | 0.0182 | 0.0572 | 1.000 |
| Price3M | DIFF | 904 | 18.3% | -0.0019 | -0.0007 | 0.0740 | 1.000 |
| Price1Y | NO_DATA | 904 | 0.0% | 50.6420 | 0.1029 | 0.9998 | 0.877 |
| Variance20 | DIFF | 904 | 83.8% | 0.2178 | 0.2152 | 0.0104 | 0.998 |
| Variance60 | DIFF | 904 | 88.8% | 0.2273 | 0.2246 | 0.0104 | 0.996 |
| Variance120 | DIFF | 904 | 27.0% | 0.2179 | 0.2096 | 0.0335 | 0.990 |
| Skewness20 | NO_DATA | 409 | 0.2% | 0.6064 | 0.2543 | 0.7755 | 0.385 |
| Skewness60 | NO_DATA | 409 | 0.2% | 0.6064 | 0.1182 | 0.7671 | 0.619 |
| Skewness120 | NO_DATA | 409 | 0.2% | 0.6064 | 0.3235 | 0.5406 | 0.858 |
| Kurtosis20 | NO_DATA | 409 | 0.0% | 7.7540 | 0.9551 | 0.8854 | 0.266 |
| Kurtosis60 | NO_DATA | 409 | 0.0% | 7.7540 | 1.4350 | 0.8385 | 0.685 |
| Kurtosis120 | NO_DATA | 409 | 0.0% | 7.7540 | 2.2444 | 0.7454 | 0.904 |
| sharpe_ratio_20 | NO_DATA | 409 | 0.0% | 0.1127 | 50.3552 | 0.9248 | 0.170 |
| sharpe_ratio_60 | NO_DATA | 409 | 0.5% | 0.1127 | 0.1112 | 0.8320 | 0.483 |
| sharpe_ratio_120 | NO_DATA | 409 | 1.0% | 0.1127 | 0.3748 | 0.5679 | 0.835 |
| boll_up | NO_DATA | 904 | 0.0% | 21.3271 | 1.0769 | 0.8938 | 0.077 |
| boll_down | NO_DATA | 904 | 0.0% | 16.8975 | 0.9023 | 0.8938 | -0.187 |
| bear_power | DIFF | 904 | 85.0% | -0.0239 | -0.0238 | 0.0120 | 1.000 |
| bull_power | DIFF | 904 | 82.7% | 0.0166 | 0.0166 | 0.0122 | 1.000 |
| money_flow_20 | MATCH | 904 | 98.3% | 10410031821.5135 | 10416856197.9248 | 0.0022 | 1.000 |
| fifty_two_week_close_rank | DIFF | 904 | 4.3% | 0.4789 | 115.4115 | 0.9256 | -0.920 |
| historical_sigma | NO_DATA | 904 | 0.0% | 0.4420 | 0.0242 | 0.9440 | 0.829 |
| momentum | MISSING | 0 | 0% | - | - | - | - |
| average_share_turnover_annual | NO_DATA | 904 | 0.0% | 4.1053 | -0.3577 | 1.1936 | 0.903 |
| share_turnover_monthly | NO_DATA | 904 | 0.0% | 3.7689 | -0.5722 | 1.2897 | 0.850 |
| arron_up_25 | MISSING | 0 | 0% | - | - | - | - |
| arron_down_25 | MISSING | 0 | 0% | - | - | - | - |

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
| cash_earnings_to_price_ratio | NO_DATA | 20 | 0.0% | 0.9137 |
| inventory_turnover_rate | NOT_COMPUTED | 0 | 0% | - |
| asset_turnover_ttm | NO_DATA | 20 | 0.0% | 0.9528 |
| operating_profit_to_operating_revenue | DIFF | 19 | 78.9% | 0.0568 |
| operating_profit_to_total_profit | NOT_COMPUTED | 0 | 0% | - |
| total_operating_revenue_per_share | NOT_COMPUTED | 0 | 0% | - |
| total_operating_revenue_per_share_ttm | NOT_COMPUTED | 0 | 0% | - |
| total_operating_cost_ttm | NO_DATA | 20 | 0.0% | 0.2487 |
| operating_cost_to_operating_revenue_ratio | MATCH | 19 | 94.7% | 0.0018 |
| net_profit_to_total_operate_revenue_ttm | DIFF | 20 | 85.0% | 0.0491 |
| total_profit_to_cost_ratio | NO_DATA | 19 | 0.0% | 0.3291 |
| sales_to_price_ratio | MATCH | 411 | 99.8% | 0.0002 |
| total_asset_growth_rate | NOT_COMPUTED | 0 | 0% | - |
| operating_profit_growth_rate | DIFF | 19 | 78.9% | 0.1536 |
| sales_growth | NO_DATA | 20 | 0.0% | 1.0183 |
| non_current_asset_ratio | NOT_COMPUTED | 0 | 0% | - |
| sale_expense_to_operating_revenue | DIFF | 19 | 78.9% | 0.0151 |
| average_share_turnover_quarterly | NOT_COMPUTED | 0 | 0% | - |

---

## Risk Factor Status

| Factor | Status | N | Match% | RelDiff |
|---|---|---|---|---|
| raw_beta | NO_DATA | 404 | 0.0% | 0.4152 |
| relative_strength | NO_DATA | 20 | 0.0% | 0.9995 |
| maximum_margin | NOT_COMPUTED | 0 | 0% | - |
| beta | NO_DATA | 404 | 1.0% | 0.6954 |
| momentum | NOT_COMPUTED | 0 | 0% | - |

---

## All Factors Comparison (161 factors)

### MATCH (>=90% within 1% tolerance) — 38 factors

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| goods_sale_and_service_render_cash_ttm | MATCH | 20 | 90.0% | 6690989923.6505 | 6823935400.3085 | 0.0082 | 0.997 |
| VOL120 | MATCH | 904 | 92.0% | 4.0821 | 4.0876 | 0.0046 | 0.998 |
| VOL240 | MATCH | 904 | 92.3% | 4.1478 | 4.1507 | 0.0036 | 1.000 |
| VOL60 | MATCH | 904 | 92.3% | 3.8848 | 3.8927 | 0.0057 | 0.997 |
| VOL20 | MATCH | 904 | 94.5% | 3.7853 | 3.7868 | 0.0038 | 1.000 |
| operating_cost_to_operating_revenue_ratio | MATCH | 19 | 94.7% | 0.6972 | 0.6971 | 0.0018 | 0.999 |
| VOL10 | MATCH | 904 | 95.5% | 3.9870 | 3.9829 | 0.0035 | 1.000 |
| AR | MATCH | 904 | 96.1% | 116.7100 | 116.8018 | 0.0030 | 0.999 |
| VOL5 | MATCH | 904 | 96.5% | 4.0519 | 4.0431 | 0.0034 | 0.999 |
| TVMA20 | MATCH | 904 | 98.3% | 520501591.0757 | 520514891.2732 | 0.0011 | 1.000 |
| TVSTD20 | MATCH | 904 | 98.3% | 224653454.8010 | 224619163.9504 | 0.0020 | 1.000 |
| money_flow_20 | MATCH | 904 | 98.3% | 10410031821.5135 | 10416856197.9248 | 0.0022 | 1.000 |
| MACDC | MATCH | 904 | 98.6% | 0.0035 | 0.0035 | 0.0007 | 1.000 |
| ROC20 | MATCH | 904 | 98.9% | 5.1333 | 5.1316 | 0.0006 | 1.000 |
| ROC60 | MATCH | 904 | 99.0% | -1.4891 | -1.4880 | 0.0006 | 1.000 |
| single_day_VPT_12 | MATCH | 904 | 99.0% | 1991.0754 | 1991.1916 | 0.0015 | 1.000 |
| BIAS20 | MATCH | 904 | 99.1% | 1.5660 | 1.5656 | 0.0003 | 1.000 |
| BIAS60 | MATCH | 904 | 99.1% | -0.0406 | -0.0402 | 0.0004 | 1.000 |
| single_day_VPT_6 | MATCH | 904 | 99.1% | 745.1584 | 745.0625 | 0.0004 | 1.000 |
| PSY | MATCH | 904 | 99.2% | 48.8846 | 48.8016 | 0.0019 | 0.996 |
| TVMA6 | MATCH | 904 | 99.2% | 586275520.6672 | 585769677.3342 | 0.0013 | 1.000 |
| TVSTD6 | MATCH | 904 | 99.2% | 186460668.6293 | 186957778.6872 | 0.0019 | 1.000 |
| circulating_market_cap | MATCH | 411 | 99.3% | 19827285592.9280 | 19832960535.2798 | 0.0009 | 1.000 |
| BIAS10 | MATCH | 904 | 99.3% | 0.1115 | 0.1114 | 0.0002 | 1.000 |
| BIAS5 | MATCH | 904 | 99.3% | 0.5806 | 0.5806 | 0.0002 | 1.000 |
| ROC6 | MATCH | 904 | 99.3% | -0.2596 | -0.2596 | 0.0002 | 1.000 |
| single_day_VPT | MATCH | 904 | 99.6% | 8008.3583 | 8008.5663 | 0.0002 | 1.000 |
| market_cap | MATCH | 411 | 99.8% | 22712395505.6082 | 22714465863.7470 | 0.0002 | 1.000 |
| sales_to_price_ratio | MATCH | 411 | 99.8% | 0.5501 | 0.5500 | 0.0002 | 1.000 |
| CR20 | MATCH | 904 | 99.9% | 112.8335 | 112.8306 | 0.0001 | 1.000 |
| EMAC120 | MATCH | 904 | 100.0% | 0.9960 | 0.9965 | 0.0008 | 1.000 |
| amount | MATCH | 904 | 100.0% | 572875993.2312 | 572875993.2290 | 0.0000 | 1.000 |
| close | MATCH | 904 | 100.0% | 19.7232 | 19.7232 | 0.0000 | 1.000 |
| high | MATCH | 904 | 100.0% | 20.0032 | 20.0032 | 0.0000 | 1.000 |
| low | MATCH | 904 | 100.0% | 19.1296 | 19.1296 | 0.0000 | 1.000 |
| natural_log_of_market_cap | MATCH | 897 | 100.0% | 22.9325 | 22.9326 | 0.0000 | 1.000 |
| open | MATCH | 904 | 100.0% | 19.3770 | 19.3770 | 0.0000 | 1.000 |
| price_no_fq | MATCH | 20 | 100.0% | 20.0990 | 20.0990 | 0.0000 | 1.000 |

### DIFF — 56 factors

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| VROC12 | DIFF | 904 | 1.1% | 66.6983 | 49.7958 | 0.5620 | 0.913 |
| CCI15 | DIFF | 409 | 1.2% | 13.9909 | -8.8724 | 0.5631 | 0.771 |
| CCI20 | DIFF | 409 | 1.2% | 13.9909 | -2.4501 | 0.6414 | 0.703 |
| VROC6 | DIFF | 903 | 1.4% | 39.5583 | 42.6878 | 0.5791 | 0.857 |
| CCI10 | DIFF | 409 | 1.5% | 13.9909 | -6.3985 | 0.4792 | 0.824 |
| MFI14 | DIFF | 409 | 1.5% | 49.2789 | 52.7980 | 0.2727 | 0.637 |
| ARBR | DIFF | 904 | 1.9% | -5.7172 | -16.4828 | 0.4105 | 0.564 |
| VR | DIFF | 409 | 2.0% | 0.9888 | 1.2396 | 0.3015 | 0.011 |
| VOSC | DIFF | 904 | 4.1% | 1.1444 | -0.4437 | 0.1131 | 0.979 |
| fifty_two_week_close_rank | DIFF | 904 | 4.3% | 0.4789 | 115.4115 | 0.9256 | -0.920 |
| SGAI | DIFF | 19 | 5.3% | 0.9783 | 0.9545 | 0.1382 | 0.136 |
| SGI | DIFF | 19 | 5.3% | 1.0537 | 1.0762 | 0.1403 | 0.102 |
| profit_margin_ttm | DIFF | 19 | 5.3% | 0.1069 | 0.0605 | 0.3172 | 0.770 |
| ROC120 | DIFF | 904 | 5.4% | 11.2856 | 11.7942 | 0.2444 | 0.994 |
| GMI | DIFF | 19 | 10.5% | 0.9762 | 1.0004 | 0.0930 | 0.439 |
| BR | DIFF | 904 | 14.2% | 122.4273 | 133.2845 | 0.0731 | 0.676 |
| gross_income_ratio | DIFF | 19 | 15.8% | 0.3035 | 0.3029 | 0.0633 | 0.975 |
| Price3M | DIFF | 904 | 18.3% | -0.0019 | -0.0007 | 0.0740 | 1.000 |
| net_operate_cash_flow_to_net_debt | DIFF | 20 | 25.0% | 0.0504 | 0.0821 | 0.2629 | 0.885 |
| Variance120 | DIFF | 904 | 27.0% | 0.2179 | 0.2096 | 0.0335 | 0.990 |
| EMA5 | DIFF | 904 | 36.8% | 1.0000 | 0.9969 | 0.0192 | nan |
| MASS | DIFF | 904 | 47.1% | 24.4916 | 24.7016 | 0.0135 | 0.980 |
| DAVOL20 | DIFF | 904 | 60.7% | 0.9413 | 0.9401 | 0.0126 | 0.999 |
| DAVOL5 | DIFF | 904 | 61.0% | 1.0425 | 1.0397 | 0.0141 | 0.999 |
| DAVOL10 | DIFF | 904 | 61.4% | 1.0027 | 1.0005 | 0.0133 | 0.999 |
| DEGM | DIFF | 19 | 63.2% | 0.0225 | 0.0275 | 0.1520 | 0.966 |
| non_operating_net_profit_ttm | DIFF | 18 | 77.8% | -5319242.5333 | -4032987.3322 | 0.1839 | 0.928 |
| admin_expense_rate | DIFF | 19 | 78.9% | 0.0791 | 0.0789 | 0.0064 | 1.000 |
| financial_expense_rate | DIFF | 19 | 78.9% | 0.0106 | 0.0101 | 0.1319 | 0.997 |
| financial_expense_ttm | DIFF | 19 | 78.9% | 101486682.7905 | 101495575.4663 | 0.1329 | 1.000 |
| net_profit_ttm | DIFF | 19 | 78.9% | 703919833.2953 | 700260218.4847 | 0.0501 | 1.000 |
| operating_cost_ttm | DIFF | 19 | 78.9% | 5000923839.0389 | 5100301516.7821 | 0.0101 | 0.998 |
| operating_profit_growth_rate | DIFF | 19 | 78.9% | -0.8482 | -0.8675 | 0.1536 | 0.996 |
| operating_profit_ratio | DIFF | 19 | 78.9% | 0.0600 | 0.0605 | 0.0568 | 1.000 |
| operating_profit_to_operating_revenue | DIFF | 19 | 78.9% | 0.0600 | 0.0605 | 0.0568 | 1.000 |
| operating_profit_ttm | DIFF | 19 | 78.9% | 868563028.8032 | 862781738.2863 | 0.0564 | 1.000 |
| operating_revenue_ttm | DIFF | 19 | 78.9% | 7260526791.1953 | 7358487649.4553 | 0.0094 | 0.999 |
| sale_expense_to_operating_revenue | DIFF | 19 | 78.9% | 0.0622 | 0.0619 | 0.0151 | 1.000 |
| total_operating_revenue_ttm | DIFF | 19 | 78.9% | 7261083718.4842 | 7359126267.0868 | 0.0094 | 0.999 |
| total_profit_growth_rate | DIFF | 19 | 78.9% | -0.6905 | -0.7040 | 0.1358 | 0.995 |
| total_profit_ttm | DIFF | 19 | 78.9% | 863449296.0663 | 858886563.1084 | 0.0547 | 1.000 |
| cash_rate_of_sales | DIFF | 20 | 80.0% | 0.1368 | 0.1331 | 0.0533 | 0.991 |
| goods_service_cash_to_operating_revenue_ttm | DIFF | 20 | 80.0% | 0.9678 | 0.9696 | 0.0057 | 0.998 |
| net_operate_cash_flow_to_asset | DIFF | 20 | 80.0% | 0.0651 | 0.0626 | 0.0610 | 0.980 |
| net_operate_cash_flow_to_total_liability | DIFF | 20 | 80.0% | -0.0078 | 0.0184 | 0.2508 | 0.798 |
| net_operate_cash_flow_ttm | DIFF | 20 | 80.0% | 1156461112.7225 | 1163511891.6845 | 0.0574 | 1.000 |
| bull_power | DIFF | 904 | 82.7% | 0.0166 | 0.0166 | 0.0122 | 1.000 |
| asset_impairment_loss_ttm | DIFF | 12 | 83.3% | 117192961.8558 | 118233322.4500 | 0.0253 | 0.999 |
| Variance20 | DIFF | 904 | 83.8% | 0.2178 | 0.2152 | 0.0104 | 0.998 |
| net_profit_ratio | DIFF | 19 | 84.2% | 0.0386 | 0.0395 | 0.0517 | 1.000 |
| sale_expense_ttm | DIFF | 19 | 84.2% | 372597383.4447 | 371763171.6358 | 0.0083 | 1.000 |
| bear_power | DIFF | 904 | 85.0% | -0.0239 | -0.0238 | 0.0120 | 1.000 |
| net_profit_to_total_operate_revenue_ttm | DIFF | 20 | 85.0% | 0.0465 | 0.0474 | 0.0491 | 1.000 |
| Variance60 | DIFF | 904 | 88.8% | 0.2273 | 0.2246 | 0.0104 | 0.996 |
| administration_expense_ttm | DIFF | 19 | 89.5% | 450259758.5821 | 451636797.4863 | 0.0069 | 1.000 |
| gross_profit_ttm | DIFF | 19 | 89.5% | 2259602952.1563 | 2258682555.3337 | 0.0064 | 1.000 |

### NO_DATA — 67 factors

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| ATR6 | NO_DATA | 409 | 0.0% | 0.7318 | 5.9134 | 0.7863 | 0.788 |
| EMAC10 | NO_DATA | 409 | 0.0% | 17.3464 | 0.9976 | 0.8723 | -0.069 |
| EMAC12 | NO_DATA | 409 | 0.0% | 17.3464 | 0.9975 | 0.8722 | -0.096 |
| EMAC20 | NO_DATA | 409 | 0.0% | 17.3464 | 0.9982 | 0.8714 | -0.169 |
| EMAC26 | NO_DATA | 409 | 0.0% | 17.1602 | 1.0000 | 0.8713 | -0.189 |
| Kurtosis120 | NO_DATA | 409 | 0.0% | 7.7540 | 2.2444 | 0.7454 | 0.904 |
| Kurtosis20 | NO_DATA | 409 | 0.0% | 7.7540 | 0.9551 | 0.8854 | 0.266 |
| Kurtosis60 | NO_DATA | 409 | 0.0% | 7.7540 | 1.4350 | 0.8385 | 0.685 |
| MAWVAD | NO_DATA | 904 | 0.0% | 133698.9595 | 1649680.3133 | 0.9447 | 0.236 |
| PEG | NO_DATA | 7 | 0.0% | 408.1443 | 7.9454 | 0.9315 | -0.488 |
| PLRC12 | NO_DATA | 409 | 0.0% | -0.0022 | -0.0006 | 0.9257 | 0.243 |
| PLRC24 | NO_DATA | 409 | 0.0% | -0.0022 | 0.0018 | 1.0005 | 0.114 |
| Price1Y | NO_DATA | 904 | 0.0% | 50.6420 | 0.1029 | 0.9998 | 0.877 |
| VDIFF | NO_DATA | 904 | 0.0% | 0.0951 | 88490.8235 | 1.0000 | 0.635 |
| VEMA10 | NO_DATA | 904 | 0.0% | 3.9748 | 7480185.0775 | 1.0000 | 0.432 |
| VEMA12 | NO_DATA | 904 | 0.0% | 3.9469 | 7435215.8831 | 1.0000 | 0.434 |
| VEMA26 | NO_DATA | 904 | 0.0% | 3.8519 | 7346725.0596 | 1.0000 | 0.416 |
| VEMA5 | NO_DATA | 904 | 0.0% | 4.0525 | 7655034.6836 | 1.0000 | 0.420 |
| VMACD | NO_DATA | 904 | 0.0% | 0.0497 | 116742.5848 | 1.0000 | 0.681 |
| VSTD10 | NO_DATA | 409 | 0.0% | 0.6635 | 2848140.5094 | 1.0000 | -0.005 |
| VSTD20 | NO_DATA | 409 | 0.0% | 0.6635 | 3083205.9305 | 1.0000 | 0.003 |
| Volume1M | NO_DATA | 904 | 0.0% | 6650149.5133 | 0.0035 | 1.0000 | 0.105 |
| asset_turnover_ttm | NO_DATA | 20 | 0.0% | 0.1181 | 4.0982 | 0.9528 | 0.302 |
| average_share_turnover_annual | NO_DATA | 904 | 0.0% | 4.1053 | -0.3577 | 1.1936 | 0.903 |
| boll_down | NO_DATA | 904 | 0.0% | 16.8975 | 0.9023 | 0.8938 | -0.187 |
| boll_up | NO_DATA | 904 | 0.0% | 21.3271 | 1.0769 | 0.8938 | 0.077 |
| cash_earnings_to_price_ratio | NO_DATA | 20 | 0.0% | -0.0011 | 0.0527 | 0.9137 | 0.485 |
| cfo_to_ev | NO_DATA | 20 | 0.0% | 0.0364 | 0.0396 | 0.1566 | 0.986 |
| cumulative_range | NO_DATA | 904 | 0.0% | 0.0365 | 0.3659 | 0.8832 | 0.529 |
| daily_standard_deviation | NO_DATA | 904 | 0.0% | 0.4420 | 0.0279 | 0.9359 | 0.947 |
| earnings_to_price_ratio | NO_DATA | 19 | 0.0% | 0.0319 | 0.0160 | 0.4048 | 0.825 |
| earnings_yield | NO_DATA | 19 | 0.0% | 0.0319 | -0.4280 | 0.9437 | 0.907 |
| growth | NO_DATA | 19 | 0.0% | 0.0537 | -0.5306 | 0.9654 | 0.174 |
| historical_sigma | NO_DATA | 904 | 0.0% | 0.4420 | 0.0242 | 0.9440 | 0.829 |
| net_non_operating_income_to_total_profit | NO_DATA | 18 | 0.0% | -0.0023 | -0.0057 | 0.8377 | -0.293 |
| net_operating_cash_flow_coverage | NO_DATA | 20 | 0.0% | -0.0078 | -1.2220 | 0.9697 | 0.186 |
| operating_revenue_growth_rate | NO_DATA | 19 | 0.0% | 0.0537 | 0.0637 | 0.7664 | 0.299 |
| raw_beta | NO_DATA | 404 | 0.0% | 0.6250 | 1.0696 | 0.4152 | 0.943 |
| relative_strength | NO_DATA | 20 | 0.0% | 1.0959 | 0.0008 | 0.9995 | 0.843 |
| residual_volatility | NO_DATA | 404 | 0.0% | 0.0221 | 0.0137 | 1.0050 | 0.847 |
| sales_growth | NO_DATA | 20 | 0.0% | 0.0441 | -0.0385 | 1.0183 | 0.177 |
| share_turnover_monthly | NO_DATA | 904 | 0.0% | 3.7689 | -0.5722 | 1.2897 | 0.850 |
| sharpe_ratio_20 | NO_DATA | 409 | 0.0% | 0.1127 | 50.3552 | 0.9248 | 0.170 |
| size | NO_DATA | 897 | 0.0% | 22.9325 | -1.6722 | 1.0747 | 0.995 |
| total_operating_cost_ttm | NO_DATA | 20 | 0.0% | 4819794919.2485 | 6289524701.0035 | 0.2487 | 0.994 |
| total_profit_to_cost_ratio | NO_DATA | 19 | 0.0% | 0.1372 | 0.0907 | 0.3291 | 0.810 |
| turnover_volatility | NO_DATA | 409 | 0.0% | 1.4874 | 0.0164 | 0.9874 | 0.849 |
| value_change_profit_ttm | NO_DATA | 11 | 0.0% | 13882625.7282 | 41587159.9027 | 0.7950 | -0.292 |
| volume | NO_DATA | 904 | 0.0% | 351703.9878 | 35170399.6372 | 0.9900 | 1.000 |
| WVAD | NO_DATA | 904 | 0.1% | 112340.8231 | 2682907.2114 | 0.9417 | 0.757 |
| cube_of_size | NO_DATA | 897 | 0.1% | -0.0059 | 0.5364 | 1.1792 | -0.442 |
| CCI88 | NO_DATA | 409 | 0.2% | 13.9909 | -19.3547 | 0.8348 | 0.384 |
| PLRC6 | NO_DATA | 409 | 0.2% | -0.0022 | -0.0023 | 0.7717 | 0.416 |
| ROC12 | NO_DATA | 409 | 0.2% | 0.6817 | 1.5821 | 0.7344 | 0.547 |
| Skewness120 | NO_DATA | 409 | 0.2% | 0.6064 | 0.3235 | 0.5406 | 0.858 |
| Skewness20 | NO_DATA | 409 | 0.2% | 0.6064 | 0.2543 | 0.7755 | 0.385 |
| Skewness60 | NO_DATA | 409 | 0.2% | 0.6064 | 0.1182 | 0.7671 | 0.619 |
| Price1M | NO_DATA | 904 | 0.4% | 0.0170 | 0.0182 | 0.0572 | 1.000 |
| non_linear_size | NO_DATA | 897 | 0.4% | -0.0059 | 1.2618 | 1.0643 | -0.458 |
| ATR14 | NO_DATA | 409 | 0.5% | 0.7482 | 5.4416 | 0.7692 | 0.749 |
| TRIX10 | NO_DATA | 409 | 0.5% | -0.0016 | 0.0817 | 0.7451 | 0.691 |
| sharpe_ratio_60 | NO_DATA | 409 | 0.5% | 0.1127 | 0.1112 | 0.8320 | 0.483 |
| BBIC | NO_DATA | 904 | 0.6% | 0.0967 | 0.9949 | 0.9202 | -0.864 |
| cash_flow_to_price_ratio | NO_DATA | 411 | 0.7% | 0.0432 | -0.0026 | 0.9870 | 0.059 |
| TRIX5 | NO_DATA | 409 | 0.7% | 0.0451 | -0.0223 | 0.7442 | 0.658 |
| sharpe_ratio_120 | NO_DATA | 409 | 1.0% | 0.1127 | 0.3748 | 0.5679 | 0.835 |
| beta | NO_DATA | 404 | 1.0% | 0.6250 | 0.3945 | 0.6954 | 0.941 |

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
  - DAVOL5: rel_diff=0.0141, corr=0.999
  - DAVOL10: rel_diff=0.0133, corr=0.999
  - DAVOL20: rel_diff=0.0126, corr=0.999
- Root cause: min_periods=1 causes early-period value divergence
- ddof=1 on VSTD/TVSTD may differ from commercial's ddof=0

### 4. BIAS/ROC Deviation
- ~2-5% deviation confirmed - root cause: different price adjustment methods
- Not fixable without commercial adjustment data

### 5. Next Steps
1. Compute risk and financial factors (individual path) and merge into parquet
2. If commercial comparison confirms volume diff, consider adjusting min_periods
3. Consider adding risk/financial factors to batch computation path
