# April 2026 Factor Comparison Report

**Generated:** 2026-05-08 20:50
**Period:** 2026-04-01 ~ 2026-04-29 (16 trading days)

## Executive Summary

| Category | Count |
|----------|------:|
| Total commercial factors compared | 322 |
| ✅ Matched (≥90% within 1%) | 34 |
| ❌ Bad (exist in both but differ) | 133 |
| ⚠️  NaN in our parquet (not computed) | 31 |
| ❌ Missing from our parquet entirely | 124 |

## ✅ Matched Factors

| Factor | Avg Match% | Avg RelDiff | Our Mean | Comm Mean |
|--------|----------:|----------:|--------:|----------:|
| EMAC120 | 100.0% | 0.0010 | 0.9962 | 0.9965 |
| MAC10 | 100.0% | 0.0000 | 0.9957 | 0.9957 |
| MAC120 | 100.0% | 0.0000 | 1.0059 | 1.0059 |
| MAC20 | 100.0% | 0.0000 | 0.9830 | 0.9830 |
| MAC5 | 100.0% | 0.0000 | 1.0021 | 1.0021 |
| MAC60 | 100.0% | 0.0000 | 1.0205 | 1.0204 |
| natural_log_of_market_cap | 100.0% | 0.0000 | 22.6391 | 22.6392 |
| market_cap | 99.9% | 0.0001 | 14906380095.5874 | 14907414598.5401 |
| PSY | 99.8% | 0.0005 | 53.2090 | 53.1887 |
| circulating_market_cap | 99.6% | 0.0004 | 13040399098.4007 | 13043236934.3066 |
| TVMA6 | 99.5% | 0.0008 | 663074090.2111 | 662850677.4266 |
| TVSTD6 | 99.5% | 0.0012 | 197647375.5968 | 197763624.8697 |
| money_flow_20 | 99.3% | 0.0017 | 9442749258.4138 | 9439587169.4895 |
| TVMA20 | 99.0% | 0.0004 | 564412106.4326 | 564324060.1500 |
| TVSTD20 | 99.0% | 0.0006 | 248581749.4615 | 248680950.3153 |
| sales_to_price_ratio | 98.9% | 0.0012 | 0.5626 | 0.5633 |
| BIAS10 | 98.8% | 0.0014 | 0.6723 | 0.6724 |
| BIAS20 | 98.8% | 0.0004 | 2.3478 | 2.3476 |
| BIAS5 | 98.8% | 0.0003 | -0.1207 | -0.1207 |
| ROC6 | 98.8% | 0.0003 | 1.2352 | 1.2353 |
| BIAS60 | 98.7% | 0.0005 | -0.4076 | -0.4063 |
| ROC20 | 98.7% | 0.0004 | 5.4494 | 5.4486 |
| ROC60 | 98.5% | 0.0007 | -0.1109 | -0.1084 |
| ROC120 | 97.3% | 0.0010 | 11.0691 | 11.0638 |
| arron_up_25 | 96.8% | 0.0118 | 45.4328 | 45.8875 |
| VOL20 | 96.1% | 0.0036 | 3.5394 | 3.5390 |
| VOL10 | 96.0% | 0.0032 | 3.7426 | 3.7424 |
| VOL5 | 95.8% | 0.0042 | 3.8613 | 3.8532 |
| VOL60 | 94.7% | 0.0044 | 3.9663 | 3.9621 |
| VOL240 | 93.8% | 0.0028 | 4.1337 | 4.1337 |
| DAVOL10 | 93.5% | 0.0030 | 0.9338 | 0.9347 |
| DAVOL5 | 93.2% | 0.0041 | 0.9702 | 0.9684 |
| VOL120 | 93.0% | 0.0038 | 4.0893 | 4.0865 |
| DAVOL20 | 92.9% | 0.0033 | 0.8877 | 0.8882 |

## ❌ Bad Factors (Significant Differences)

These factors exist in both datasets but the values differ significantly:

| Factor | Avg Match% | Avg RelDiff | Our Mean | Comm Mean |
|--------|----------:|----------:|--------:|----------:|
| asset_impairment_loss_ttm | 16.7% | 1.3972 | -71181109.7740 | 96082156.7738 |
| share_turnover_monthly | 0.0% | 1.3075 | 3.5412 | -0.6414 |
| average_share_turnover_annual | 0.0% | 1.2046 | 4.1088 | -0.3806 |
| cube_of_size | 0.1% | 1.0897 | 5601.5173 | -0.7855 |
| size | 0.0% | 1.0712 | 23.0042 | -1.5949 |
| non_linear_size | 0.1% | 1.0214 | 8193.8411 | 1.2828 |
| net_debt | 0.0% | 1.0160 | -253712386.8293 | 3349777831.4305 |
| single_day_VPT | 0.0% | 1.0080 | 644236.8805 | 1800.7438 |
| PLRC24 | 0.0% | 1.0005 | -0.0022 | 0.0018 |
| residual_volatility | 0.0% | 1.0002 | 0.0239 | 0.0363 |
| Volume1M | 0.0% | 1.0000 | 7881054.7347 | 0.0041 |
| single_day_VPT_6 | 0.0% | 0.9995 | 637085.4873 | 3268.7930 |
| Price1M | 0.0% | 0.9970 | 8.3675 | 0.0263 |
| Variance60 | 0.0% | 0.9960 | 0.0009 | 0.2261 |
| Variance20 | 0.0% | 0.9960 | 0.0008 | 0.2027 |
| Variance120 | 0.0% | 0.9960 | 0.0008 | 0.2092 |
| Price3M | 0.0% | 0.9943 | 0.2537 | -0.0040 |
| single_day_VPT_12 | 0.0% | 0.9922 | 625582.0586 | 4379.2287 |
| turnover_volatility | 0.0% | 0.9891 | 1.5458 | 0.0160 |
| earnings_yield | 0.8% | 0.9828 | 0.0452 | -0.5581 |
| Rank1M | 0.0% | 0.9796 | 8.3675 | 0.5335 |
| PEG | 0.0% | 0.9635 | 455.6819 | 9.5603 |
| net_non_operating_income_to_total_profit | 0.0% | 0.9531 | -0.0006 | 0.0210 |
| growth | 0.4% | 0.9525 | 0.0443 | -0.4455 |
| VSTD20 | 0.0% | 0.9507 | 111267.7176 | 2839337.1818 |
| VSTD10 | 0.0% | 0.9507 | 94449.3016 | 2495800.8563 |
| cash_flow_to_price_ratio | 0.6% | 0.9455 | 0.0443 | -0.0011 |
| historical_sigma | 0.0% | 0.9442 | 0.4383 | 0.0240 |
| BBIC | 0.4% | 0.9395 | 0.0732 | 0.9939 |
| VEMA26 | 0.0% | 0.9260 | 390120.0644 | 6490199.4863 |
| VEMA12 | 0.0% | 0.9260 | 391395.0719 | 6432837.9117 |
| VEMA10 | 0.0% | 0.9260 | 393419.1702 | 6455507.2026 |
| VEMA5 | 0.0% | 0.9260 | 400622.6486 | 6558002.4163 |
| PLRC12 | 0.0% | 0.9257 | -0.0022 | -0.0006 |
| fifty_two_week_close_rank | 5.0% | 0.9173 | 0.4781 | 114.4829 |
| momentum | 0.1% | 0.8959 | 0.1148 | -0.2950 |
| boll_up | 0.0% | 0.8911 | 20.3441 | 1.0900 |
| boll_down | 0.0% | 0.8911 | 16.3378 | 0.8994 |
| bull_power | 0.0% | 0.8887 | 0.7375 | 0.0225 |
| bear_power | 0.0% | 0.8882 | 0.0022 | -0.0124 |
| cumulative_range | 0.0% | 0.8839 | 0.0387 | 0.3927 |
| EMA5 | 0.0% | 0.8732 | 16.7510 | 0.9990 |
| total_asset_growth_rate | 10.0% | 0.8309 | -0.0775 | -0.0201 |
| ATR6 | 0.0% | 0.7763 | 0.7081 | 5.1453 |
| ATR14 | 0.2% | 0.7747 | 0.7059 | 4.9253 |
| PLRC6 | 0.2% | 0.7717 | -0.0022 | -0.0023 |
| VR | 0.7% | 0.7601 | 74.3252 | 1.1938 |
| liquidity | 0.0% | 0.7594 | 1.0146 | 0.2254 |
| beta | 0.9% | 0.7513 | 0.7887 | 0.3275 |
| value_change_profit_ttm | 0.0% | 0.7460 | 23101999.8797 | 89540766.6089 |
| leverage | 0.0% | 0.7442 | 0.7096 | 0.7652 |
| VROC6 | 0.9% | 0.6415 | 31.1044 | 25.3841 |
| VROC12 | 0.9% | 0.6233 | 67.1355 | 46.0380 |
| cash_to_current_liability | 0.0% | 0.6020 | 0.1979 | 0.0886 |
| cash_and_equivalents_per_share | 0.0% | 0.5984 | 1.0445 | 0.3456 |
| sharpe_ratio_20 | 0.9% | 0.5975 | 0.8287 | 62.4807 |
| rnoa_ttm | 0.0% | 0.5409 | -0.1402 | -0.0958 |
| roa_ttm | 0.0% | 0.5342 | -0.0243 | -0.0856 |
| sharpe_ratio_60 | 1.0% | 0.5054 | -0.1693 | 0.3811 |
| sharpe_ratio_120 | 1.2% | 0.4991 | 0.2409 | 0.4401 |
| financial_liability | 0.0% | 0.4979 | 3037437329.1287 | 1504374592.3177 |
| total_profit_to_cost_ratio | 0.0% | 0.4625 | 0.1085 | 0.0926 |
| DEGM | 35.9% | 0.4623 | -0.0759 | -0.0611 |
| operating_profit_per_share | 0.0% | 0.4611 | 0.0740 | 0.0484 |
| profit_margin_ttm | 2.4% | 0.4577 | 0.0752 | 0.0534 |
| long_term_debt_to_asset_ratio | 0.0% | 0.4487 | 0.1037 | 0.2341 |
| raw_beta | 0.0% | 0.4152 | 0.6250 | 1.0696 |
| financial_assets | 5.0% | 0.3878 | 700190159.4927 | 1576250580.4100 |
| Kurtosis20 | 42.6% | 0.3181 | 3.0750 | 0.8101 |
| operating_profit_growth_rate | 61.9% | 0.3028 | 0.1741 | -0.0093 |
| total_profit_growth_rate | 60.4% | 0.2956 | -0.4138 | 0.0542 |
| EMAC10 | 66.7% | 0.2908 | 6.4458 | 0.9962 |
| EMAC12 | 66.7% | 0.2907 | 6.4450 | 0.9953 |
| EMAC20 | 66.7% | 0.2905 | 6.4444 | 0.9950 |
| EMAC26 | 66.7% | 0.2904 | 6.3836 | 0.9969 |
| Kurtosis60 | 53.3% | 0.2890 | 3.5347 | 1.4317 |
| non_operating_net_profit_ttm | 45.6% | 0.2807 | -16385489.3232 | -13912683.3170 |
| CCI88 | 66.3% | 0.2784 | -1.4036 | -12.5131 |
| Skewness20 | 44.9% | 0.2750 | 0.4202 | 0.3032 |
| MFI14 | 1.5% | 0.2727 | 49.2789 | 52.7980 |
| Skewness60 | 48.2% | 0.2689 | 0.2877 | 0.1253 |
| DSRI | 0.0% | 0.2611 | 0.9018 | 1.1976 |
| operating_revenue_per_share | 0.0% | 0.2587 | 1.0868 | 1.2948 |
| total_operating_revenue_per_share | 0.0% | 0.2587 | 1.0868 | 1.2948 |
| Kurtosis120 | 58.9% | 0.2544 | 4.1065 | 2.2751 |
| operating_profit_per_share_ttm | 0.0% | 0.2518 | 0.1444 | 0.1086 |
| TRIX10 | 65.9% | 0.2492 | 0.0638 | 0.0916 |
| TRIX5 | 66.1% | 0.2483 | 0.2163 | 0.1939 |
| ROC12 | 65.9% | 0.2450 | 4.7319 | 5.0314 |
| inventory_turnover_rate | 0.0% | 0.2430 | 4.3428 | 4.0480 |
| inventory_turnover_days | 0.0% | 0.2430 | 183.4546 | 141.3117 |
| financial_expense_ttm | 44.4% | 0.2396 | 68801774.9473 | 65504081.1700 |
| financial_expense_rate | 47.5% | 0.2392 | 0.0111 | 0.0111 |
| arron_down_25 | 38.9% | 0.2309 | 33.4132 | 45.9951 |
| CCI20 | 67.0% | 0.2138 | 14.1314 | 8.6499 |
| total_profit_ttm | 43.5% | 0.2072 | 496631355.4210 | 537599020.5928 |
| operating_profit_ttm | 43.5% | 0.2063 | 511522113.4311 | 550326660.4950 |
| operating_profit_to_operating_revenue | 44.0% | 0.2054 | 0.0375 | 0.0534 |
| operating_profit_ratio | 44.0% | 0.2054 | 0.0375 | 0.0534 |
| net_profit_ttm | 44.0% | 0.2005 | 395346049.2226 | 441822393.9493 |
| net_profit_ratio | 48.2% | 0.1993 | 0.0135 | 0.0312 |
| Skewness120 | 52.5% | 0.1949 | 0.4229 | 0.3290 |
| CCI15 | 67.0% | 0.1877 | 10.1213 | 2.4994 |
| long_debt_to_asset_ratio | 12.5% | 0.1836 | 0.1037 | 0.0946 |
| SGI | 2.9% | 0.1678 | 1.0443 | 1.0357 |
| GMI | 4.8% | 0.1637 | 0.9687 | 0.9146 |
| SGAI | 2.0% | 0.1631 | 1.0250 | 1.0074 |
| CCI10 | 67.1% | 0.1598 | -3.9523 | -10.7498 |
| retained_earnings | 26.7% | 0.1408 | 1644710495.6627 | 1817089857.0245 |
| retained_earnings_per_share | 26.7% | 0.1408 | 0.3826 | 0.7274 |
| net_working_capital | 5.0% | 0.1329 | 738414357.0957 | 492769399.6277 |
| gross_income_ratio | 8.1% | 0.1208 | 0.3033 | 0.2953 |
| VOSC | 3.3% | 0.1203 | -2.8556 | -5.1078 |
| quick_ratio | 31.7% | 0.1020 | 0.8242 | 0.7881 |
| intangible_asset_ratio | 0.0% | 0.0859 | 0.0201 | 0.0190 |
| retained_profit_per_share | 31.7% | 0.0859 | 0.3826 | 0.4725 |
| operating_assets | 41.7% | 0.0808 | 6287566241.3237 | 5684098166.9160 |
| total_asset_turnover_rate | 0.0% | 0.0795 | 0.4404 | 0.4292 |
| current_ratio | 5.0% | 0.0790 | 1.0146 | 0.9628 |
| operating_revenue_per_share_ttm | 0.0% | 0.0698 | 4.9518 | 5.1801 |
| total_operating_revenue_per_share_ttm | 0.0% | 0.0698 | 4.9518 | 5.1801 |
| debt_to_asset_ratio | 31.7% | 0.0594 | 0.7096 | 0.6930 |
| gross_profit_ttm | 54.2% | 0.0558 | 1624022161.2610 | 1622783546.1222 |
| LVGI | 26.7% | 0.0462 | 1.0408 | 1.0948 |
| sale_expense_to_operating_revenue | 46.7% | 0.0446 | 0.0737 | 0.0743 |
| admin_expense_rate | 49.8% | 0.0396 | 0.0799 | 0.0793 |
| sale_expense_ttm | 50.1% | 0.0392 | 385016006.0379 | 390564232.8934 |
| administration_expense_ttm | 51.4% | 0.0324 | 321896419.5421 | 320239198.9305 |
| current_asset_turnover_rate | 25.0% | 0.0293 | 0.8616 | 0.8716 |
| operating_cost_ttm | 52.5% | 0.0284 | 4009537573.9048 | 4117101868.6700 |
| total_operating_revenue_ttm | 47.1% | 0.0261 | 5633861375.9863 | 5739965933.2689 |
| operating_revenue_ttm | 47.1% | 0.0261 | 5633559735.1658 | 5739620047.6386 |
| operating_cost_to_operating_revenue_ratio | 71.4% | 0.0111 | 0.6994 | 0.7047 |

## ⚠️ NaN in Our Parquet (Not Computed)

These columns exist in our parquet but values are all/partially NaN:

- `DEGM_8y`
- `MLEV`
- `OperateNetIncome`
- `OperatingCycle`
- `ROAEBITTTM`
- `account_receivable_turnover_days`
- `account_receivable_turnover_rate`
- `adjusted_profit_to_total_profit`
- `capital_reserve_fund_per_share`
- `debt_to_equity_ratio`
- `debt_to_tangible_equity_ratio`
- `earnings_growth`
- `eps_ttm`
- `equity_to_fixed_asset_ratio`
- `equity_turnover_rate`
- `fixed_asset_ratio`
- `fixed_assets_turnover_rate`
- `invest_income_associates_to_total_profit`
- `long_debt_to_working_capital_ratio`
- `margin_stability`
- `maximum_margin`
- `net_asset_growth_rate`
- `net_asset_per_share`
- `net_interest_expense`
- `non_current_asset_ratio`
- `non_recurring_gain_loss`
- `np_parent_company_owners_ttm`
- `operating_profit_to_total_profit`
- `roe_ttm`
- `roic_ttm`
- `surplus_reserve_fund_per_share`

## ❌ Missing From Our Parquet

These commercial factors have no corresponding column in our parquet:

- `ACCA`
- `AR`
- `ARBR`
- `BBIC`
- `BIAS10`
- `BIAS20`
- `BIAS5`
- `BIAS60`
- `BR`
- `CR20`
- `DAVOL10`
- `DAVOL20`
- `DAVOL5`
- `EBIT`
- `EBITDA`
- `EMAC120`
- `MAC10`
- `MAC120`
- `MAC20`
- `MAC5`
- `MAC60`
- `MACDC`
- `MASS`
- `MAWVAD`
- `PSY`
- `Price1M`
- `Price1Y`
- `Price3M`
- `ROC120`
- `ROC20`
- `ROC6`
- `ROC60`
- `Rank1M`
- `TVMA20`
- `TVMA6`
- `TVSTD20`
- `TVSTD6`
- `VDEA`
- `VDIFF`
- `VEMA10`
- `VEMA12`
- `VEMA26`
- `VEMA5`
- `VMACD`
- `VOL10`
- `VOL120`
- `VOL20`
- `VOL240`
- `VOL5`
- `VOL60`
- `VOSC`
- `VROC6`
- `Variance120`
- `Variance20`
- `Variance60`
- `Volume1M`
- `WVAD`
- `accounts_payable_turnover_days`
- `accounts_payable_turnover_rate`
- `amount`
- `arron_down_25`
- `arron_up_25`
- `asset_turnover_ttm`
- `average_share_turnover_annual`
- `average_share_turnover_quarterly`
- `bear_power`
- `boll_down`
- `boll_up`
- `book_leverage`
- `book_to_price_ratio`
- `bull_power`
- `cash_earnings_to_price_ratio`
- `cash_rate_of_sales`
- `cashflow_per_share_ttm`
- `cfo_to_ev`
- `close`
- `daily_standard_deviation`
- `debt_to_assets`
- `earnings_to_price_ratio`
- `equity_to_asset_ratio`
- `fifty_two_week_close_rank`
- `financing_cash_growth_rate`
- `goods_sale_and_service_render_cash_ttm`
- `goods_service_cash_to_operating_revenue_ttm`
- `high`
- `historical_sigma`
- `interest_carry_current_liability`
- `interest_free_current_liability`
- `is_limit`
- `long_term_predicted_earnings_growth`
- `low`
- `market_leverage`
- `net_finance_cash_flow_ttm`
- `net_invest_cash_flow_ttm`
- `net_operate_cash_flow_per_share`
- `net_operate_cash_flow_to_asset`
- `net_operate_cash_flow_to_net_debt`
- `net_operate_cash_flow_to_operate_income`
- `net_operate_cash_flow_to_total_current_liability`
- `net_operate_cash_flow_to_total_liability`
- `net_operate_cash_flow_ttm`
- `net_operate_cashflow_growth_rate`
- `net_operating_cash_flow_coverage`
- `net_profit_growth_rate`
- `net_profit_to_total_operate_revenue_ttm`
- `np_parent_company_owners_growth_rate`
- `open`
- `operating_liability`
- `operating_revenue_growth_rate`
- `operating_tax_to_operating_revenue_ratio_ttm`
- `predicted_earnings_to_price_ratio`
- `price_no_fq`
- `relative_strength`
- `roa_ttm_8y`
- `roe_ttm_8y`
- `sales_growth`
- `share_turnover_monthly`
- `short_term_predicted_earnings_growth`
- `single_day_VPT`
- `single_day_VPT_12`
- `single_day_VPT_6`
- `super_quick_ratio`
- `total_operating_cost_ttm`
- `volume`

## Summary by Status

- **Matched**: 34 factors — values consistent across datasets
- **Bad**: 133 factors — need formula or data source investigation
- **NaN**: 31 factors — computation pipeline didn't produce values
- **Missing**: 124 factors — not yet implemented in our system
