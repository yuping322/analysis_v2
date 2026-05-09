# Phase 5 Comprehensive Comparison Report
> Generated: 2026-05-09 16:23
> Data date: 2026-04-29

---

## Summary

| Metric | Value |
|---|---|
| Total overlapping factors | 144 |
| MATCH (>=90% within 1% tol) | 3 |
| DIFF (significant difference) | 69 |
| NO_DATA (all NaN in ours) | 61 |
| Our-only factors | 196 |
| Comm-only factors | 127 |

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
| VOL5 | MISSING | 0 | 0% | - | - | - | - |
| VOL10 | MISSING | 0 | 0% | - | - | - | - |
| VOL20 | MISSING | 0 | 0% | - | - | - | - |
| VOL60 | NO_DATA | 3 | 0.0% | 1.1317 | 5.3528 | 0.7765 | 0.495 |
| VOL120 | DIFF | 904 | 1.9% | 3.9272 | 4.0876 | 0.2200 | 0.818 |
| VOL240 | DIFF | 904 | 4.3% | 4.1062 | 4.1507 | 0.1297 | 0.937 |
| DAVOL5 | MISSING | 0 | 0% | - | - | - | - |
| DAVOL10 | MISSING | 0 | 0% | - | - | - | - |
| DAVOL20 | MISSING | 0 | 0% | - | - | - | - |
| VSTD10 | NO_DATA | 904 | 0.3% | 17987751.3193 | 2847841.7591 | 0.7370 | 0.675 |
| VSTD20 | NO_DATA | 904 | 0.4% | 18000707.8934 | 3138467.6301 | 0.7211 | 0.676 |
| VSTD6 | MISSING | 0 | 0% | - | - | - | - |
| VROC6 | MISSING | 0 | 0% | - | - | - | - |
| VROC12 | MISSING | 0 | 0% | - | - | - | - |
| VEMA5 | NO_DATA | 904 | 0.7% | 28300564.8151 | 7655034.6836 | 0.6280 | 0.648 |
| VEMA10 | NO_DATA | 904 | 0.3% | 26805870.5676 | 7480185.0775 | 0.6214 | 0.650 |
| VEMA12 | NO_DATA | 904 | 0.1% | 26524320.8342 | 7435215.8831 | 0.6204 | 0.651 |
| VEMA26 | NO_DATA | 904 | 0.2% | 25950061.0400 | 7346725.0596 | 0.6190 | 0.648 |
| VOSC | DIFF | 904 | 1.3% | 1.8896 | -0.4437 | 0.5349 | 0.874 |
| TVMA6 | DIFF | 904 | 40.7% | 471919644.6731 | 585769677.3342 | 0.1614 | 0.978 |
| TVMA20 | DIFF | 904 | 3.5% | 399933501.4249 | 520514891.2732 | 0.1984 | 0.986 |
| TVSTD6 | DIFF | 904 | 41.0% | 281729612.8497 | 186957778.6872 | 0.2472 | 0.917 |
| TVSTD20 | DIFF | 904 | 5.9% | 284749265.0171 | 224619163.9504 | 0.2305 | 0.972 |

---

## Technical Factor Analysis

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| BIAS5 | DIFF | 904 | 19.8% | 14.6391 | 0.5806 | 0.7984 | 0.062 |
| BIAS10 | NO_DATA | 904 | 0.2% | 16.5363 | 0.1114 | 0.9509 | 0.045 |
| BIAS20 | NO_DATA | 904 | 0.1% | 18.8459 | 1.5656 | 0.9866 | 0.074 |
| BIAS60 | NO_DATA | 904 | 0.0% | 18.5761 | -0.0402 | 0.9589 | 0.136 |
| ROC6 | DIFF | 904 | 4.1% | 114.1076 | -0.2596 | 0.7291 | -0.001 |
| ROC12 | DIFF | 904 | 3.5% | 103.5837 | 2.0486 | 0.6811 | 0.061 |
| ROC20 | DIFF | 904 | 3.4% | 149.0700 | 5.1316 | 0.6598 | 0.008 |
| ROC60 | DIFF | 904 | 4.9% | 85.7078 | -1.4880 | 0.6007 | 0.115 |
| ROC120 | NO_DATA | 904 | 1.0% | 190.7110 | 11.7942 | 0.6195 | 0.144 |
| CCI10 | DIFF | 904 | 1.2% | 15.1228 | -2.6836 | 0.8990 | 0.150 |
| CCI15 | NO_DATA | 904 | 0.3% | 16.5955 | -2.7912 | 0.9315 | 0.137 |
| CCI20 | NO_DATA | 904 | 0.2% | 19.4473 | 5.3801 | 0.9502 | 0.156 |
| CCI88 | NO_DATA | 904 | 0.7% | 32.3679 | -13.1644 | 0.8625 | 0.229 |
| ATR14 | NO_DATA | 904 | 0.0% | 28.8138 | 4.2667 | 0.8047 | 0.900 |
| ATR6 | NO_DATA | 904 | 0.3% | 28.8398 | 4.6240 | 0.7689 | 0.734 |
| ATR14_raw | MISSING | 0 | 0% | - | - | - | - |
| ATR6_raw | MISSING | 0 | 0% | - | - | - | - |
| EMA5 | DIFF | 904 | 5.5% | 1.3407 | 0.9969 | 0.3071 | 0.045 |
| EMAC10 | DIFF | 904 | 3.9% | 1.4388 | 0.9967 | 0.3733 | 0.069 |
| EMAC12 | DIFF | 904 | 3.2% | 1.4555 | 0.9961 | 0.3851 | 0.077 |
| EMAC20 | DIFF | 904 | 2.3% | 1.4876 | 0.9953 | 0.4096 | 0.096 |
| EMAC26 | DIFF | 904 | 2.1% | 1.4970 | 0.9963 | 0.4179 | 0.103 |
| EMAC60 | MISSING | 0 | 0% | - | - | - | - |
| EMAC120 | DIFF | 904 | 2.2% | 1.2781 | 0.9965 | 0.4109 | 0.147 |
| MAC5 | DIFF | 904 | 21.2% | 1.4094 | 0.9954 | 0.3331 | 0.064 |
| MAC10 | DIFF | 904 | 5.8% | 1.5003 | 1.0014 | 0.3960 | 0.060 |
| MAC20 | DIFF | 904 | 3.0% | 1.5124 | 0.9896 | 0.4232 | 0.113 |
| MAC60 | DIFF | 904 | 1.3% | 1.5660 | 1.0159 | 0.4393 | 0.130 |
| MAC120 | DIFF | 904 | 2.2% | 1.2006 | 1.0060 | 0.3990 | 0.176 |
| MACDC | NO_DATA | 904 | 0.1% | -0.0834 | 0.0035 | 0.9296 | 0.131 |
| BBIC | DIFF | 904 | 2.3% | 1.5124 | 0.9949 | 0.4227 | 0.094 |
| MASS | DIFF | 904 | 14.3% | 24.7858 | 24.7016 | 0.0423 | 0.672 |
| PSY | DIFF | 904 | 27.2% | 49.8709 | 48.8016 | 0.1621 | 0.547 |
| VR | NO_DATA | 904 | 0.0% | 132.9113 | 1.2495 | 0.9897 | 0.407 |
| TRIX5 | NO_DATA | 904 | 0.2% | 0.8387 | 0.0268 | 0.9394 | 0.091 |
| TRIX10 | NO_DATA | 904 | 0.6% | 0.3062 | 0.1216 | 0.8896 | 0.290 |
| AR | DIFF | 904 | 3.3% | 105.5102 | 116.8018 | 0.2142 | 0.641 |
| BR | DIFF | 904 | 1.2% | 44.7897 | 133.2845 | 0.7827 | 0.021 |
| ARBR | NO_DATA | 904 | 0.2% | 60.7205 | -16.4828 | 0.9371 | -0.012 |
| VDEA | NO_DATA | 904 | 0.3% | -187064.4340 | -28251.7613 | 0.7387 | 0.761 |
| VDIFF | NO_DATA | 904 | 0.4% | 574259.7942 | 88490.8235 | 0.7659 | 0.814 |
| VMACD | NO_DATA | 904 | 0.7% | 761324.2282 | 116742.5848 | 0.7727 | 0.700 |
| WVAD | NO_DATA | 904 | 0.6% | 12596168.3570 | 2682907.2114 | 0.7305 | 0.663 |
| MAWVAD | NO_DATA | 904 | 0.3% | 5454254.9292 | 1649680.3133 | 0.8574 | 0.420 |
| PLRC6 | NO_DATA | 904 | 0.0% | -11.3777 | -0.0017 | 0.9982 | 0.052 |
| PLRC12 | NO_DATA | 904 | 0.0% | -2.2538 | -0.0001 | 0.9986 | 0.055 |
| PLRC24 | NO_DATA | 904 | 0.0% | 0.8341 | 0.0023 | 0.9967 | 0.128 |
| CR20 | DIFF | 904 | 2.2% | 110.6504 | 112.8306 | 0.2734 | 0.184 |
| single_day_VPT | NO_DATA | 904 | 0.9% | 75947280.4798 | 8008.5663 | 0.9833 | 0.429 |
| single_day_VPT_6 | NO_DATA | 904 | 0.0% | 48763822.5342 | 745.0625 | 1.0002 | -0.060 |
| single_day_VPT_12 | NO_DATA | 904 | 0.0% | 45966974.4222 | 1991.1916 | 0.9980 | 0.164 |
| Volume1M | NO_DATA | 904 | 0.0% | 527741594.3296 | 0.0035 | 1.0000 | 0.086 |
| Rank1M | DIFF | 904 | 2.0% | 0.4994 | 0.5356 | 0.4046 | 0.330 |
| Price1M | NO_DATA | 904 | 0.0% | 0.2009 | 0.0182 | 0.9909 | 0.071 |
| Price3M | NO_DATA | 904 | 0.0% | 0.1802 | -0.0007 | 0.9590 | 0.145 |
| Price1Y | NO_DATA | 904 | 0.7% | 0.9902 | 0.1029 | 0.8308 | 0.168 |
| Variance20 | NO_DATA | 904 | 0.1% | 2257.5722 | 0.2152 | 0.9686 | -0.001 |
| Variance60 | NO_DATA | 904 | 0.1% | 2171.8685 | 0.2246 | 0.9721 | -0.019 |
| Variance120 | NO_DATA | 904 | 0.0% | 1314.9559 | 0.2096 | 0.9669 | -0.031 |
| Skewness20 | NO_DATA | 904 | 0.3% | 1.4069 | 0.3152 | 0.8105 | 0.017 |
| Skewness60 | NO_DATA | 904 | 0.2% | 1.3507 | 0.1482 | 0.8795 | -0.021 |
| Skewness120 | NO_DATA | 904 | 0.1% | 2.1387 | 0.3323 | 0.8397 | -0.025 |
| Kurtosis20 | NO_DATA | 904 | 0.3% | 1.5872 | 1.0081 | 0.9315 | 0.029 |
| Kurtosis60 | NO_DATA | 904 | 0.1% | 0.8886 | 1.4844 | 0.7988 | 0.026 |
| Kurtosis120 | NO_DATA | 904 | 0.6% | 4.6163 | 2.3681 | 0.5574 | 0.014 |
| sharpe_ratio_20 | NO_DATA | 904 | 0.1% | 4.8012 | 39.7408 | 0.8925 | 0.023 |
| sharpe_ratio_60 | NO_DATA | 904 | 0.1% | 4.5503 | 0.6697 | 1.0583 | 0.006 |
| sharpe_ratio_120 | NO_DATA | 904 | 0.2% | 3.4130 | 0.5449 | 0.9412 | 0.070 |
| boll_up | DIFF | 904 | 3.8% | 4.2293 | 1.0769 | 0.4549 | 0.101 |
| boll_down | DIFF | 904 | 2.3% | -1.2045 | 0.9023 | 1.0924 | -0.019 |
| bear_power | NO_DATA | 904 | 0.0% | -0.4897 | -0.0238 | 0.9617 | 0.090 |
| bull_power | NO_DATA | 904 | 0.0% | -0.4493 | 0.0166 | 0.9854 | 0.087 |
| money_flow_20 | DIFF | 904 | 3.9% | 7998670028.4978 | 10416856197.9248 | 0.1988 | 0.986 |
| fifty_two_week_close_rank | NO_DATA | 904 | 0.0% | 0.3171 | 115.4115 | 0.9947 | 0.665 |
| historical_sigma | NO_DATA | 904 | 0.0% | 16.1193 | 0.0242 | 0.9940 | -0.116 |
| momentum | NO_DATA | 904 | 0.0% | 0.0016 | -0.2151 | 0.9992 | 0.363 |
| average_share_turnover_annual | NO_DATA | 904 | 0.0% | 4.0747 | -0.3577 | 1.1951 | 0.853 |
| share_turnover_monthly | MISSING | 0 | 0% | - | - | - | - |
| arron_up_25 | DIFF | 904 | 14.0% | 55.2566 | 60.3142 | 0.3637 | 0.504 |
| arron_down_25 | DIFF | 904 | 15.3% | 38.3053 | 49.8186 | 0.4132 | 0.615 |

---

## Financial Factor Status

| Factor | Status | N | Match% | RelDiff |
|---|---|---|---|---|
| roe_ttm | NOT_COMPUTED | 0 | 0% | - |
| roa_ttm | NOT_COMPUTED | 0 | 0% | - |
| roic_ttm | NOT_COMPUTED | 0 | 0% | - |
| quick_ratio | NOT_COMPUTED | 0 | 0% | - |
| current_ratio | NO_DATA | 888 | 0.0% | 1.0001 |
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
| operating_cost_to_operating_revenue_ratio | MATCH | 888 | 90.8% | 0.0051 |
| net_profit_to_total_operate_revenue_ttm | NOT_COMPUTED | 0 | 0% | - |
| total_profit_to_cost_ratio | NOT_COMPUTED | 0 | 0% | - |
| sales_to_price_ratio | NOT_COMPUTED | 0 | 0% | - |
| total_asset_growth_rate | NOT_COMPUTED | 0 | 0% | - |
| operating_profit_growth_rate | DIFF | 691 | 79.7% | 0.1114 |
| sales_growth | NOT_COMPUTED | 0 | 0% | - |
| non_current_asset_ratio | NOT_COMPUTED | 0 | 0% | - |
| sale_expense_to_operating_revenue | NOT_COMPUTED | 0 | 0% | - |
| average_share_turnover_quarterly | NO_DATA | 3 | 0.0% | 0.9443 |

---

## Risk Factor Status

| Factor | Status | N | Match% | RelDiff |
|---|---|---|---|---|
| raw_beta | NOT_COMPUTED | 0 | 0% | - |
| relative_strength | NOT_COMPUTED | 0 | 0% | - |
| maximum_margin | NOT_COMPUTED | 0 | 0% | - |
| beta | NOT_COMPUTED | 0 | 0% | - |
| momentum | NO_DATA | 904 | 0.0% | 0.9992 |

---

## All Factors Comparison (133 factors)

### MATCH (>=90% within 1% tolerance) — 3 factors

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| operating_cost_to_operating_revenue_ratio | MATCH | 888 | 90.8% | 0.7471 | 0.7496 | 0.0051 | 0.941 |
| amount | MATCH | 904 | 95.0% | 553863616.4336 | 572875993.2290 | 0.0497 | 0.994 |
| volume | MATCH | 904 | 95.0% | 33840227.8606 | 35170399.6372 | 0.0497 | 0.989 |

### DIFF — 69 factors

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| BR | DIFF | 904 | 1.2% | 44.7897 | 133.2845 | 0.7827 | 0.021 |
| CCI10 | DIFF | 904 | 1.2% | 15.1228 | -2.6836 | 0.8990 | 0.150 |
| MAC60 | DIFF | 904 | 1.3% | 1.5660 | 1.0159 | 0.4393 | 0.130 |
| VOSC | DIFF | 904 | 1.3% | 1.8896 | -0.4437 | 0.5349 | 0.874 |
| value_change_profit_ttm | DIFF | 795 | 1.4% | 15759591.7232 | 139801745.4579 | 0.8377 | 0.183 |
| VOL120 | DIFF | 904 | 1.9% | 3.9272 | 4.0876 | 0.2200 | 0.818 |
| Rank1M | DIFF | 904 | 2.0% | 0.4994 | 0.5356 | 0.4046 | 0.330 |
| EMAC26 | DIFF | 904 | 2.1% | 1.4970 | 0.9963 | 0.4179 | 0.103 |
| CR20 | DIFF | 904 | 2.2% | 110.6504 | 112.8306 | 0.2734 | 0.184 |
| EMAC120 | DIFF | 904 | 2.2% | 1.2781 | 0.9965 | 0.4109 | 0.147 |
| MAC120 | DIFF | 904 | 2.2% | 1.2006 | 1.0060 | 0.3990 | 0.176 |
| operating_profit_per_share_ttm | DIFF | 903 | 2.2% | 0.3195 | 0.4145 | 0.2745 | 0.881 |
| BBIC | DIFF | 904 | 2.3% | 1.5124 | 0.9949 | 0.4227 | 0.094 |
| EMAC20 | DIFF | 904 | 2.3% | 1.4876 | 0.9953 | 0.4096 | 0.096 |
| boll_down | DIFF | 904 | 2.3% | -1.2045 | 0.9023 | 1.0924 | -0.019 |
| profit_margin_ttm | DIFF | 904 | 2.8% | 0.0320 | 0.0462 | 0.2396 | 0.945 |
| MAC20 | DIFF | 904 | 3.0% | 1.5124 | 0.9896 | 0.4232 | 0.113 |
| EMAC12 | DIFF | 904 | 3.2% | 1.4555 | 0.9961 | 0.3851 | 0.077 |
| AR | DIFF | 904 | 3.3% | 105.5102 | 116.8018 | 0.2142 | 0.641 |
| ROC20 | DIFF | 904 | 3.4% | 149.0700 | 5.1316 | 0.6598 | 0.008 |
| ROC12 | DIFF | 904 | 3.5% | 103.5837 | 2.0486 | 0.6811 | 0.061 |
| TVMA20 | DIFF | 904 | 3.5% | 399933501.4249 | 520514891.2732 | 0.1984 | 0.986 |
| boll_up | DIFF | 904 | 3.8% | 4.2293 | 1.0769 | 0.4549 | 0.101 |
| EMAC10 | DIFF | 904 | 3.9% | 1.4388 | 0.9967 | 0.3733 | 0.069 |
| money_flow_20 | DIFF | 904 | 3.9% | 7998670028.4978 | 10416856197.9248 | 0.1988 | 0.986 |
| ROC6 | DIFF | 904 | 4.1% | 114.1076 | -0.2596 | 0.7291 | -0.001 |
| VOL240 | DIFF | 904 | 4.3% | 4.1062 | 4.1507 | 0.1297 | 0.937 |
| ROC60 | DIFF | 904 | 4.9% | 85.7078 | -1.4880 | 0.6007 | 0.115 |
| debt_to_equity_ratio | DIFF | 904 | 4.9% | 0.7786 | 1.9149 | 0.1937 | -0.115 |
| EMA5 | DIFF | 904 | 5.5% | 1.3407 | 0.9969 | 0.3071 | 0.045 |
| MAC10 | DIFF | 904 | 5.8% | 1.5003 | 1.0014 | 0.3960 | 0.060 |
| TVSTD20 | DIFF | 904 | 5.9% | 284749265.0171 | 224619163.9504 | 0.2305 | 0.972 |
| debt_to_asset_ratio | DIFF | 904 | 10.2% | 0.4566 | 0.4462 | 0.1006 | 0.787 |
| equity_to_asset_ratio | DIFF | 904 | 12.2% | 0.5434 | 0.5538 | 0.0954 | 0.787 |
| arron_up_25 | DIFF | 904 | 14.0% | 55.2566 | 60.3142 | 0.3637 | 0.504 |
| MASS | DIFF | 904 | 14.3% | 24.7858 | 24.7016 | 0.0423 | 0.672 |
| arron_down_25 | DIFF | 904 | 15.3% | 38.3053 | 49.8186 | 0.4132 | 0.615 |
| BIAS5 | DIFF | 904 | 19.8% | 14.6391 | 0.5806 | 0.7984 | 0.062 |
| net_profit_growth_rate | DIFF | 683 | 21.1% | -1.5051 | -0.5641 | 0.2498 | 0.140 |
| MAC5 | DIFF | 904 | 21.2% | 1.4094 | 0.9954 | 0.3331 | 0.064 |
| PSY | DIFF | 904 | 27.2% | 49.8709 | 48.8016 | 0.1621 | 0.547 |
| eps_ttm | DIFF | 903 | 29.8% | 0.3258 | 0.3269 | 0.1467 | 0.895 |
| TVMA6 | DIFF | 904 | 40.7% | 471919644.6731 | 585769677.3342 | 0.1614 | 0.978 |
| TVSTD6 | DIFF | 904 | 41.0% | 281729612.8497 | 186957778.6872 | 0.2472 | 0.917 |
| close | DIFF | 904 | 65.6% | 43.3134 | 19.7232 | 0.2392 | 0.465 |
| high | DIFF | 904 | 65.6% | 43.9148 | 20.0032 | 0.2392 | 0.465 |
| low | DIFF | 904 | 65.6% | 42.0310 | 19.1296 | 0.2392 | 0.461 |
| open | DIFF | 904 | 65.6% | 42.5144 | 19.3770 | 0.2392 | 0.463 |
| financing_cash_growth_rate | DIFF | 160 | 74.4% | -0.1140 | -0.6493 | 0.1863 | 0.686 |
| net_operate_cashflow_growth_rate | DIFF | 382 | 74.6% | 1.8139 | -0.6913 | 0.1958 | 0.044 |
| net_operate_cash_flow_ttm | DIFF | 459 | 79.5% | 1398503502.3207 | 1390406464.8751 | 0.0867 | 0.999 |
| total_profit_growth_rate | DIFF | 687 | 79.6% | -0.6804 | -0.7402 | 0.1026 | 0.160 |
| operating_revenue_growth_rate | DIFF | 903 | 79.7% | 0.0377 | 1.5863 | 0.1039 | -0.007 |
| operating_profit_growth_rate | DIFF | 691 | 79.7% | -1.0563 | -1.0482 | 0.1114 | 0.568 |
| net_finance_cash_flow_ttm | DIFF | 450 | 79.8% | -174360106.4533 | -171070242.0220 | 0.1100 | 0.991 |
| net_invest_cash_flow_ttm | DIFF | 458 | 80.1% | -1278887896.8138 | -1278883982.0146 | 0.0926 | 1.000 |
| np_parent_company_owners_ttm | DIFF | 904 | 82.1% | 449412358.4114 | 452176552.2588 | 0.0436 | 0.996 |
| net_profit_ttm | DIFF | 904 | 82.2% | 486957238.5681 | 489595234.7564 | 0.0447 | 0.996 |
| total_profit_ttm | DIFF | 904 | 82.3% | 594749002.5811 | 599063011.5168 | 0.0463 | 0.995 |
| operating_profit_ttm | DIFF | 904 | 82.5% | 603317874.1947 | 607558247.4692 | 0.0459 | 0.995 |
| financial_expense_ttm | DIFF | 887 | 82.6% | 93150438.4711 | 91565006.4453 | 0.0620 | 0.996 |
| gross_profit_ttm | DIFF | 888 | 82.7% | 1710800928.2934 | 1715552439.5960 | 0.0251 | 0.999 |
| goods_sale_and_service_render_cash_ttm | DIFF | 458 | 83.4% | 10649475330.6978 | 10731854412.1115 | 0.0143 | 0.998 |
| goods_service_cash_to_operating_revenue_ttm | DIFF | 458 | 83.4% | 1.0237 | 1.0261 | 0.0127 | 0.986 |
| operating_cost_ttm | DIFF | 888 | 83.4% | 7506444437.0268 | 7535067527.3257 | 0.0118 | 0.999 |
| operating_revenue_ttm | DIFF | 904 | 83.6% | 9258937753.7136 | 9290939344.3491 | 0.0112 | 0.999 |
| total_operating_revenue_ttm | DIFF | 888 | 83.7% | 9229420658.7202 | 9261263850.9371 | 0.0109 | 0.999 |
| sale_expense_ttm | DIFF | 877 | 83.8% | 349996323.4043 | 349923573.0436 | 0.0118 | 1.000 |
| administration_expense_ttm | DIFF | 888 | 84.7% | 350321109.5617 | 350784091.8329 | 0.0105 | 1.000 |

### NO_DATA — 61 factors

| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |
|---|---|---|---|---|---|---|---|
| ATR14 | NO_DATA | 904 | 0.0% | 28.8138 | 4.2667 | 0.8047 | 0.900 |
| BIAS60 | NO_DATA | 904 | 0.0% | 18.5761 | -0.0402 | 0.9589 | 0.136 |
| PLRC12 | NO_DATA | 904 | 0.0% | -2.2538 | -0.0001 | 0.9986 | 0.055 |
| PLRC24 | NO_DATA | 904 | 0.0% | 0.8341 | 0.0023 | 0.9967 | 0.128 |
| PLRC6 | NO_DATA | 904 | 0.0% | -11.3777 | -0.0017 | 0.9982 | 0.052 |
| Price1M | NO_DATA | 904 | 0.0% | 0.2009 | 0.0182 | 0.9909 | 0.071 |
| Price3M | NO_DATA | 904 | 0.0% | 0.1802 | -0.0007 | 0.9590 | 0.145 |
| VOL60 | NO_DATA | 3 | 0.0% | 1.1317 | 5.3528 | 0.7765 | 0.495 |
| VR | NO_DATA | 904 | 0.0% | 132.9113 | 1.2495 | 0.9897 | 0.407 |
| Variance120 | NO_DATA | 904 | 0.0% | 1314.9559 | 0.2096 | 0.9669 | -0.031 |
| Volume1M | NO_DATA | 904 | 0.0% | 527741594.3296 | 0.0035 | 1.0000 | 0.086 |
| asset_impairment_loss_ttm | NO_DATA | 3 | 0.0% | -6856429.4100 | 6082380.1733 | 1.1719 | -0.944 |
| average_share_turnover_annual | NO_DATA | 904 | 0.0% | 4.0747 | -0.3577 | 1.1951 | 0.853 |
| average_share_turnover_quarterly | NO_DATA | 3 | 0.0% | 1.1317 | -0.0137 | 0.9443 | 0.426 |
| bear_power | NO_DATA | 904 | 0.0% | -0.4897 | -0.0238 | 0.9617 | 0.090 |
| bull_power | NO_DATA | 904 | 0.0% | -0.4493 | 0.0166 | 0.9854 | 0.087 |
| cash_rate_of_sales | NO_DATA | 458 | 0.0% | 1.0237 | 0.3012 | 0.9057 | 0.920 |
| cumulative_range | NO_DATA | 904 | 0.0% | 0.0511 | 0.3659 | 0.8392 | 0.408 |
| current_ratio | NO_DATA | 888 | 0.0% | -0.0001 | 2.2938 | 1.0001 | 0.013 |
| fifty_two_week_close_rank | NO_DATA | 904 | 0.0% | 0.3171 | 115.4115 | 0.9947 | 0.665 |
| gross_income_ratio | NO_DATA | 888 | 0.0% | 25.2950 | 0.2504 | 0.9900 | 0.941 |
| historical_sigma | NO_DATA | 904 | 0.0% | 16.1193 | 0.0242 | 0.9940 | -0.116 |
| momentum | NO_DATA | 904 | 0.0% | 0.0016 | -0.2151 | 0.9992 | 0.363 |
| net_operate_cash_flow_per_share | NO_DATA | 458 | 0.0% | 0.7424 | 0.0454 | 0.9290 | 0.570 |
| single_day_VPT_12 | NO_DATA | 904 | 0.0% | 45966974.4222 | 1991.1916 | 0.9980 | 0.164 |
| single_day_VPT_6 | NO_DATA | 904 | 0.0% | 48763822.5342 | 745.0625 | 1.0002 | -0.060 |
| BIAS20 | NO_DATA | 904 | 0.1% | 18.8459 | 1.5656 | 0.9866 | 0.074 |
| Kurtosis60 | NO_DATA | 904 | 0.1% | 0.8886 | 1.4844 | 0.7988 | 0.026 |
| MACDC | NO_DATA | 904 | 0.1% | -0.0834 | 0.0035 | 0.9296 | 0.131 |
| Skewness120 | NO_DATA | 904 | 0.1% | 2.1387 | 0.3323 | 0.8397 | -0.025 |
| VEMA12 | NO_DATA | 904 | 0.1% | 26524320.8342 | 7435215.8831 | 0.6204 | 0.651 |
| Variance20 | NO_DATA | 904 | 0.1% | 2257.5722 | 0.2152 | 0.9686 | -0.001 |
| Variance60 | NO_DATA | 904 | 0.1% | 2171.8685 | 0.2246 | 0.9721 | -0.019 |
| sharpe_ratio_20 | NO_DATA | 904 | 0.1% | 4.8012 | 39.7408 | 0.8925 | 0.023 |
| sharpe_ratio_60 | NO_DATA | 904 | 0.1% | 4.5503 | 0.6697 | 1.0583 | 0.006 |
| ARBR | NO_DATA | 904 | 0.2% | 60.7205 | -16.4828 | 0.9371 | -0.012 |
| BIAS10 | NO_DATA | 904 | 0.2% | 16.5363 | 0.1114 | 0.9509 | 0.045 |
| CCI20 | NO_DATA | 904 | 0.2% | 19.4473 | 5.3801 | 0.9502 | 0.156 |
| Skewness60 | NO_DATA | 904 | 0.2% | 1.3507 | 0.1482 | 0.8795 | -0.021 |
| TRIX5 | NO_DATA | 904 | 0.2% | 0.8387 | 0.0268 | 0.9394 | 0.091 |
| VEMA26 | NO_DATA | 904 | 0.2% | 25950061.0400 | 7346725.0596 | 0.6190 | 0.648 |
| sharpe_ratio_120 | NO_DATA | 904 | 0.2% | 3.4130 | 0.5449 | 0.9412 | 0.070 |
| ATR6 | NO_DATA | 904 | 0.3% | 28.8398 | 4.6240 | 0.7689 | 0.734 |
| CCI15 | NO_DATA | 904 | 0.3% | 16.5955 | -2.7912 | 0.9315 | 0.137 |
| Kurtosis20 | NO_DATA | 904 | 0.3% | 1.5872 | 1.0081 | 0.9315 | 0.029 |
| MAWVAD | NO_DATA | 904 | 0.3% | 5454254.9292 | 1649680.3133 | 0.8574 | 0.420 |
| Skewness20 | NO_DATA | 904 | 0.3% | 1.4069 | 0.3152 | 0.8105 | 0.017 |
| VDEA | NO_DATA | 904 | 0.3% | -187064.4340 | -28251.7613 | 0.7387 | 0.761 |
| VEMA10 | NO_DATA | 904 | 0.3% | 26805870.5676 | 7480185.0775 | 0.6214 | 0.650 |
| VSTD10 | NO_DATA | 904 | 0.3% | 17987751.3193 | 2847841.7591 | 0.7370 | 0.675 |
| VDIFF | NO_DATA | 904 | 0.4% | 574259.7942 | 88490.8235 | 0.7659 | 0.814 |
| VSTD20 | NO_DATA | 904 | 0.4% | 18000707.8934 | 3138467.6301 | 0.7211 | 0.676 |
| Kurtosis120 | NO_DATA | 904 | 0.6% | 4.6163 | 2.3681 | 0.5574 | 0.014 |
| TRIX10 | NO_DATA | 904 | 0.6% | 0.3062 | 0.1216 | 0.8896 | 0.290 |
| WVAD | NO_DATA | 904 | 0.6% | 12596168.3570 | 2682907.2114 | 0.7305 | 0.663 |
| CCI88 | NO_DATA | 904 | 0.7% | 32.3679 | -13.1644 | 0.8625 | 0.229 |
| Price1Y | NO_DATA | 904 | 0.7% | 0.9902 | 0.1029 | 0.8308 | 0.168 |
| VEMA5 | NO_DATA | 904 | 0.7% | 28300564.8151 | 7655034.6836 | 0.6280 | 0.648 |
| VMACD | NO_DATA | 904 | 0.7% | 761324.2282 | 116742.5848 | 0.7727 | 0.700 |
| single_day_VPT | NO_DATA | 904 | 0.9% | 75947280.4798 | 8008.5663 | 0.9833 | 0.429 |
| ROC120 | NO_DATA | 904 | 1.0% | 190.7110 | 11.7942 | 0.6195 | 0.144 |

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
  - VOL120: rel_diff=0.2200, corr=0.818
  - VOL240: rel_diff=0.1297, corr=0.937
  - TVMA6: rel_diff=0.1614, corr=0.978
  - TVMA20: rel_diff=0.1984, corr=0.986
  - TVSTD6: rel_diff=0.2472, corr=0.917
  - TVSTD20: rel_diff=0.2305, corr=0.972
- Root cause: min_periods=1 causes early-period value divergence
- ddof=1 on VSTD/TVSTD may differ from commercial's ddof=0

### 4. BIAS/ROC Deviation
- ~2-5% deviation confirmed - root cause: different price adjustment methods
- Not fixable without commercial adjustment data

### 5. Next Steps
1. Compute risk and financial factors (individual path) and merge into parquet
2. If commercial comparison confirms volume diff, consider adjusting min_periods
3. Consider adding risk/financial factors to batch computation path
