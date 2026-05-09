# April 2026 Factor Comparison Report

**Generated:** 2026-05-09 11:07
**Period:** 2026-04-01 ~ 2026-04-29 (16 trading days)

## Executive Summary

| Category | Count |
|----------|------:|
| Total commercial factors compared | 291 |
| ✅ Matched (≥90% within 1%) | 31 |
| ❌ Bad (exist in both but differ) | 162 |
| ⚠️  NaN in our parquet (not computed) | 34 |
| ❌ Missing from our parquet entirely | 64 |

## ✅ Matched Factors

| Factor | Avg Match% | Avg RelDiff | Our Mean | Comm Mean |
|--------|----------:|----------:|--------:|----------:|
| circulating_market_cap | 100.0% | 0.0000 | 6253512603.8733 | 6253513333.3333 |
| market_cap | 100.0% | 0.0000 | 7100364685.5667 | 7100363333.3333 |
| natural_log_of_market_cap | 100.0% | 0.0000 | 22.3458 | 22.3458 |
| CCI20 | 99.9% | 0.0000 | -9.3281 | -9.3288 |
| CCI10 | 99.9% | 0.0000 | -1.2261 | -1.2267 |
| CCI15 | 99.9% | 0.0000 | -5.8479 | -5.8483 |
| close | 99.7% | 0.0001 | 18.9553 | 18.9571 |
| high | 99.7% | 0.0001 | 19.3097 | 19.3115 |
| low | 99.7% | 0.0001 | 18.5442 | 18.5461 |
| open | 99.7% | 0.0001 | 18.8914 | 18.8932 |
| CCI88 | 99.4% | 0.0002 | -27.3472 | -27.3451 |
| BIAS5 | 98.8% | 0.0006 | 0.4546 | 0.4545 |
| ROC6 | 98.8% | 0.0005 | 1.6779 | 1.6788 |
| TRIX5 | 98.6% | 0.0004 | 0.0465 | 0.0465 |
| sales_to_price_ratio | 98.5% | 0.0017 | 0.5688 | 0.5700 |
| TRIX10 | 98.4% | 0.0008 | -0.1411 | -0.1411 |
| arron_up_25 | 96.5% | 0.0135 | 36.8570 | 37.3347 |
| EMA5 | 96.5% | 0.0017 | 0.9975 | 0.9962 |
| EMAC10 | 95.7% | 0.0028 | 0.9971 | 0.9948 |
| EMAC26 | 95.5% | 0.0042 | 1.0078 | 1.0045 |
| EMAC12 | 95.5% | 0.0032 | 0.9979 | 0.9953 |
| VOL5 | 95.2% | 0.0041 | 3.7026 | 3.7075 |
| EMAC20 | 95.1% | 0.0040 | 1.0036 | 1.0002 |
| VOL10 | 94.7% | 0.0042 | 3.6434 | 3.6498 |
| MAC10 | 94.7% | 0.0029 | 0.9929 | 0.9913 |
| VOL20 | 94.3% | 0.0046 | 3.6132 | 3.6217 |
| MAC5 | 92.7% | 0.0019 | 0.9978 | 0.9964 |
| VOL60 | 92.6% | 0.0060 | 4.0784 | 4.0893 |
| BIAS10 | 92.6% | 0.0172 | 1.0808 | 1.0966 |
| VOL120 | 92.4% | 0.0044 | 4.0697 | 4.0752 |
| VOL240 | 92.3% | 0.0037 | 4.1288 | 4.1323 |

## ❌ Bad Factors (Significant Differences)

These factors exist in both datasets but the values differ significantly:

| Factor | Avg Match% | Avg RelDiff | Our Mean | Comm Mean |
|--------|----------:|----------:|--------:|----------:|
| asset_impairment_loss_ttm | 0.0% | 1.7402 | -118274627.6815 | 90544365.3548 |
| average_share_turnover_quarterly | 0.0% | 1.2081 | 4.2577 | -0.3688 |
| share_turnover_monthly | 0.0% | 1.1469 | 35791.9984 | -0.5918 |
| average_share_turnover_annual | 0.0% | 1.0928 | 8915.4205 | -0.3599 |
| size | 0.0% | 1.0694 | 23.0400 | -1.5562 |
| net_debt | 0.0% | 1.0160 | -253712386.8293 | 3349777831.4305 |
| earnings_yield | 1.1% | 1.0024 | 0.0518 | -0.6231 |
| cube_of_size | 0.0% | 1.0002 | 11203.0406 | -2.1074 |
| Volume1M | 0.0% | 1.0000 | 19715538801.5490 | 0.0012 |
| non_linear_size | 0.0% | 0.9999 | 12290.7646 | 1.2934 |
| residual_volatility | 0.0% | 0.9989 | 0.0244 | 0.0420 |
| Price1Y | 0.0% | 0.9964 | 32.3364 | 0.0936 |
| turnover_volatility | 0.0% | 0.9952 | 15973.2069 | 0.0161 |
| PLRC24 | 0.0% | 0.9901 | -0.1386 | -0.0009 |
| PLRC6 | 0.0% | 0.9900 | 0.1016 | 0.0014 |
| PLRC12 | 0.0% | 0.9900 | -0.0047 | 0.0004 |
| VR | 0.0% | 0.9897 | 107.2079 | 1.0862 |
| net_non_operating_income_to_total_profit | 0.0% | 0.9819 | -0.0001 | 0.0277 |
| PEG | 0.0% | 0.9795 | 479.4507 | 10.3677 |
| sales_growth | 0.0% | 0.9498 | 0.0645 | -0.0243 |
| growth | 0.6% | 0.9492 | 0.0420 | -0.4242 |
| historical_sigma | 0.0% | 0.9448 | 0.4516 | 0.0244 |
| fifty_two_week_close_rank | 3.3% | 0.9400 | 0.4874 | 117.5689 |
| single_day_VPT_12 | 0.0% | 0.9383 | 4378042.5191 | 1696.0116 |
| daily_standard_deviation | 0.0% | 0.9354 | 0.4402 | 0.0281 |
| volume | 0.0% | 0.9302 | 958561979.9215 | 32032236.7334 |
| single_day_VPT_6 | 0.1% | 0.9249 | 5722616.5814 | 2027.0809 |
| cash_flow_to_price_ratio | 0.5% | 0.9248 | 0.0449 | -0.0003 |
| single_day_VPT | 1.9% | 0.9091 | 5238579.6560 | 2480.9954 |
| cumulative_range | 0.0% | 0.8861 | 0.0382 | 0.3945 |
| VMACD | 0.3% | 0.8608 | 2927171.3298 | 31040.2870 |
| momentum | 0.2% | 0.8561 | 0.1055 | -0.2028 |
| total_asset_growth_rate | 10.0% | 0.8309 | -0.0775 | -0.0201 |
| MAWVAD | 0.2% | 0.8300 | 404278891.5659 | 1964639.6768 |
| operating_revenue_growth_rate | 0.0% | 0.8263 | 0.0645 | 0.0622 |
| VDEA | 0.3% | 0.8199 | -7388739.1014 | -213780.5980 |
| WVAD | 0.4% | 0.8123 | 353001576.1586 | 1945115.8793 |
| VDIFF | 0.4% | 0.8082 | -4461567.7715 | -182740.3110 |
| earnings_to_price_ratio | 0.0% | 0.8065 | 0.0518 | 0.0150 |
| BBIC | 0.0% | 0.7898 | 0.2084 | 0.9956 |
| ARBR | 0.5% | 0.7743 | 8.8943 | -3.3211 |
| VSTD20 | 0.3% | 0.7693 | 412495809.4483 | 3125025.6488 |
| VSTD10 | 0.3% | 0.7692 | 354747332.3344 | 2552525.5425 |
| VEMA5 | 0.5% | 0.7672 | 945894446.8632 | 7075919.1807 |
| VEMA10 | 0.5% | 0.7668 | 941141052.2796 | 7086593.0820 |
| VEMA12 | 0.5% | 0.7667 | 941107579.7021 | 7104746.2290 |
| beta | 0.9% | 0.7653 | 0.8297 | 0.3108 |
| liquidity | 0.0% | 0.7594 | 1.0146 | 0.2254 |
| VEMA26 | 0.4% | 0.7521 | 945569147.4737 | 7287486.5400 |
| leverage | 0.0% | 0.7442 | 0.7096 | 0.7652 |
| book_leverage | 0.0% | 0.7422 | 0.7096 | 5.0102 |
| value_change_profit_ttm | 0.0% | 0.7337 | 25406843.4176 | 101529168.2855 |
| book_to_price_ratio | 0.0% | 0.7317 | 0.2355 | -0.7737 |
| Skewness20 | 1.1% | 0.6890 | -0.2968 | 0.1014 |
| Kurtosis20 | 1.0% | 0.6724 | 1.8171 | 0.6878 |
| ATR14 | 0.5% | 0.6647 | 0.8368 | 4.0898 |
| ATR6 | 0.5% | 0.6582 | 0.8300 | 4.0685 |
| VROC6 | 1.0% | 0.6425 | 28.5616 | 26.1829 |
| Skewness60 | 0.9% | 0.6354 | -0.0565 | 0.1444 |
| EBIT | 0.0% | 0.6131 | 163456001.9308 | 191290057.4917 |
| cash_to_current_liability | 0.0% | 0.6020 | 0.1979 | 0.0886 |
| cash_and_equivalents_per_share | 0.0% | 0.5984 | 1.0445 | 0.3456 |
| VROC12 | 1.2% | 0.5782 | 35.6658 | 32.6121 |
| sharpe_ratio_20 | 0.7% | 0.5752 | -0.3332 | 32.0174 |
| TVSTD20 | 13.6% | 0.5425 | 74006210.6230 | 207591398.3922 |
| rnoa_ttm | 0.0% | 0.5409 | -0.1402 | -0.0958 |
| DEGM | 29.0% | 0.5399 | -0.1004 | -0.0832 |
| roa_ttm | 0.0% | 0.5342 | -0.0243 | -0.0856 |
| money_flow_20 | 11.4% | 0.5283 | 3309590647.2946 | 9374435900.9271 |
| TVMA20 | 11.4% | 0.5283 | 165479532.3647 | 468718815.6470 |
| TVSTD6 | 37.2% | 0.5275 | 57174227.2462 | 155731500.0264 |
| TVMA6 | 37.5% | 0.5188 | 174223131.0551 | 495783547.0909 |
| amount | 48.8% | 0.5112 | 180396564.1120 | 517271545.4971 |
| Kurtosis60 | 1.2% | 0.5076 | 2.8499 | 1.5114 |
| sharpe_ratio_60 | 1.2% | 0.5036 | -0.0050 | 0.6244 |
| Skewness120 | 1.6% | 0.5008 | 0.1984 | 0.3230 |
| financial_liability | 0.0% | 0.4979 | 3037437329.1287 | 1504374592.3177 |
| total_profit_to_cost_ratio | 0.0% | 0.4958 | 0.1013 | 0.0930 |
| profit_margin_ttm | 1.7% | 0.4928 | 0.0673 | 0.0517 |
| operating_profit_per_share | 0.0% | 0.4611 | 0.0740 | 0.0484 |
| long_term_debt_to_asset_ratio | 0.0% | 0.4487 | 0.1037 | 0.2341 |
| sharpe_ratio_120 | 1.6% | 0.4372 | 0.1998 | 0.4507 |
| VOSC | 1.5% | 0.3948 | -9.7733 | -7.1489 |
| EBITDA | 16.7% | 0.3932 | 163456001.9308 | 407453088.1387 |
| financial_assets | 5.0% | 0.3878 | 700190159.4927 | 1576250580.4100 |
| operating_profit_growth_rate | 53.3% | 0.3774 | 0.6853 | 0.4198 |
| total_profit_growth_rate | 51.1% | 0.3754 | -0.2754 | 0.4332 |
| Kurtosis120 | 2.7% | 0.3256 | 3.4336 | 2.3944 |
| ROC60 | 20.9% | 0.3193 | 3.1324 | 0.5502 |
| non_operating_net_profit_ttm | 37.5% | 0.3049 | -19152051.0206 | -16382607.3132 |
| MACDC | 5.2% | 0.2785 | 0.0046 | 0.0062 |
| ROC120 | 21.1% | 0.2679 | 10.7895 | 10.1808 |
| financial_expense_ttm | 35.8% | 0.2663 | 60630547.9865 | 56506207.5960 |
| financial_expense_rate | 39.7% | 0.2660 | 0.0112 | 0.0114 |
| DSRI | 0.0% | 0.2611 | 0.9018 | 1.1976 |
| operating_revenue_per_share | 0.0% | 0.2587 | 1.0868 | 1.2948 |
| total_operating_revenue_per_share | 0.0% | 0.2587 | 1.0868 | 1.2948 |
| operating_profit_per_share_ttm | 0.0% | 0.2518 | 0.1444 | 0.1086 |
| bull_power | 8.3% | 0.2461 | 0.0182 | 0.0210 |
| total_profit_ttm | 34.6% | 0.2453 | 404926870.2596 | 457277134.9639 |
| Price1M | 4.2% | 0.2441 | 0.0049 | 0.0101 |
| operating_profit_ttm | 34.6% | 0.2437 | 422261884.5881 | 472212891.0472 |
| inventory_turnover_rate | 0.0% | 0.2430 | 4.3428 | 4.0480 |
| inventory_turnover_days | 0.0% | 0.2430 | 183.4546 | 141.3117 |
| ROC20 | 59.1% | 0.2425 | 1.3427 | -0.1447 |
| operating_profit_to_operating_revenue | 35.2% | 0.2425 | 0.0318 | 0.0517 |
| operating_profit_ratio | 35.2% | 0.2425 | 0.0318 | 0.0517 |
| net_profit_ttm | 35.2% | 0.2381 | 318202603.2045 | 377212937.8154 |
| net_profit_ratio | 39.2% | 0.2362 | 0.0072 | 0.0291 |
| DAVOL20 | 24.7% | 0.2154 | 1.2538 | 0.9175 |
| DAVOL10 | 25.2% | 0.2148 | 1.2507 | 0.9226 |
| DAVOL5 | 26.1% | 0.2123 | 1.2640 | 0.9380 |
| bear_power | 6.0% | 0.1983 | -0.0174 | -0.0146 |
| long_debt_to_asset_ratio | 12.5% | 0.1836 | 0.1037 | 0.0946 |
| Price3M | 6.7% | 0.1824 | -0.0170 | -0.0201 |
| GMI | 3.4% | 0.1814 | 0.9668 | 0.8932 |
| Rank1M | 6.4% | 0.1794 | 0.4995 | 0.5172 |
| SGI | 2.3% | 0.1747 | 1.0420 | 1.0255 |
| Variance20 | 4.1% | 0.1709 | 0.2820 | 0.2454 |
| SGAI | 1.1% | 0.1694 | 1.0367 | 1.0206 |
| arron_down_25 | 38.5% | 0.1583 | 51.0484 | 58.5836 |
| retained_earnings | 26.7% | 0.1408 | 1644710495.6627 | 1817089857.0245 |
| retained_earnings_per_share | 26.7% | 0.1408 | 0.3826 | 0.7274 |
| gross_income_ratio | 6.2% | 0.1352 | 0.3032 | 0.2934 |
| net_working_capital | 5.0% | 0.1329 | 738414357.0957 | 492769399.6277 |
| Variance60 | 3.8% | 0.1317 | 0.2634 | 0.2291 |
| BIAS60 | 25.6% | 0.1214 | -1.9210 | -1.9829 |
| BIAS20 | 61.2% | 0.1202 | 1.1590 | 1.0182 |
| BR | 5.3% | 0.1179 | 95.1077 | 101.4547 |
| CR20 | 5.6% | 0.1103 | 100.3935 | 99.9740 |
| quick_ratio | 31.7% | 0.1020 | 0.8242 | 0.7881 |
| AR | 5.9% | 0.0988 | 104.0019 | 98.1337 |
| ROC12 | 82.1% | 0.0895 | 2.1747 | 2.3797 |
| Variance120 | 6.0% | 0.0866 | 0.2248 | 0.2072 |
| intangible_asset_ratio | 0.0% | 0.0859 | 0.0201 | 0.0190 |
| retained_profit_per_share | 31.7% | 0.0859 | 0.3826 | 0.4725 |
| operating_assets | 41.7% | 0.0808 | 6287566241.3237 | 5684098166.9160 |
| total_asset_turnover_rate | 0.0% | 0.0795 | 0.4404 | 0.4292 |
| current_ratio | 5.0% | 0.0790 | 1.0146 | 0.9628 |
| debt_to_assets | 5.0% | 0.0724 | 0.7096 | 0.6735 |
| operating_revenue_per_share_ttm | 0.0% | 0.0698 | 4.9518 | 5.1801 |
| total_operating_revenue_per_share_ttm | 0.0% | 0.0698 | 4.9518 | 5.1801 |
| gross_profit_ttm | 45.3% | 0.0681 | 1465126963.5372 | 1463808793.8194 |
| PSY | 60.3% | 0.0633 | 49.9059 | 50.6819 |
| debt_to_asset_ratio | 31.7% | 0.0594 | 0.7096 | 0.6930 |
| sale_expense_to_operating_revenue | 38.7% | 0.0519 | 0.0766 | 0.0775 |
| admin_expense_rate | 42.6% | 0.0478 | 0.0802 | 0.0794 |
| sale_expense_ttm | 41.6% | 0.0469 | 388120661.6862 | 395264498.2078 |
| LVGI | 26.7% | 0.0462 | 1.0408 | 1.0948 |
| administration_expense_ttm | 41.9% | 0.0388 | 289805584.7821 | 287389799.2916 |
| operating_cost_ttm | 45.9% | 0.0329 | 3761691007.6213 | 3871301956.6420 |
| total_operating_revenue_ttm | 39.2% | 0.0302 | 5227055790.3619 | 5335175849.8144 |
| operating_revenue_ttm | 39.2% | 0.0302 | 5226817971.1584 | 5334903147.1844 |
| current_asset_turnover_rate | 25.0% | 0.0293 | 0.8616 | 0.8716 |
| MASS | 30.8% | 0.0215 | 24.9783 | 25.1888 |
| operating_cost_to_operating_revenue_ratio | 65.6% | 0.0134 | 0.7000 | 0.7066 |
| boll_up | 68.2% | 0.0094 | 1.0972 | 1.0888 |
| boll_down | 73.7% | 0.0078 | 0.9015 | 0.9007 |
| MAC60 | 72.8% | 0.0077 | 1.0333 | 1.0336 |
| MAC120 | 75.0% | 0.0074 | 1.0121 | 1.0143 |
| MAC20 | 79.6% | 0.0059 | 0.9993 | 0.9947 |
| EMAC120 | 87.4% | 0.0048 | 1.0050 | 1.0064 |

## ⚠️ NaN in Our Parquet (Not Computed)

These columns exist in our parquet but values are all/partially NaN:

- `DEGM_8y`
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
- `equity_to_asset_ratio`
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
- `net_operate_cash_flow_to_operate_income`
- `net_profit_growth_rate`
- `non_current_asset_ratio`
- `non_recurring_gain_loss`
- `np_parent_company_owners_growth_rate`
- `np_parent_company_owners_ttm`
- `operating_profit_to_total_profit`
- `roe_ttm`
- `roic_ttm`
- `surplus_reserve_fund_per_share`

## ❌ Missing From Our Parquet

These commercial factors have no corresponding column in our parquet:

- `ACCA`
- `CCI10`
- `CCI15`
- `CCI20`
- `CCI88`
- `MFI14`
- `MLEV`
- `PEG`
- `PLRC12`
- `PLRC24`
- `PLRC6`
- `TRIX10`
- `TRIX5`
- `accounts_payable_turnover_days`
- `accounts_payable_turnover_rate`
- `arron_down_25`
- `arron_up_25`
- `asset_turnover_ttm`
- `average_share_turnover_quarterly`
- `book_to_price_ratio`
- `cash_earnings_to_price_ratio`
- `cash_flow_to_price_ratio`
- `cash_rate_of_sales`
- `cashflow_per_share_ttm`
- `cfo_to_ev`
- `circulating_market_cap`
- `cube_of_size`
- `earnings_to_price_ratio`
- `earnings_yield`
- `financing_cash_growth_rate`
- `goods_sale_and_service_render_cash_ttm`
- `goods_service_cash_to_operating_revenue_ttm`
- `interest_carry_current_liability`
- `interest_free_current_liability`
- `is_limit`
- `long_term_predicted_earnings_growth`
- `market_cap`
- `market_leverage`
- `natural_log_of_market_cap`
- `net_finance_cash_flow_ttm`
- `net_invest_cash_flow_ttm`
- `net_operate_cash_flow_per_share`
- `net_operate_cash_flow_to_asset`
- `net_operate_cash_flow_to_net_debt`
- `net_operate_cash_flow_to_total_current_liability`
- `net_operate_cash_flow_to_total_liability`
- `net_operate_cash_flow_ttm`
- `net_operate_cashflow_growth_rate`
- `net_operating_cash_flow_coverage`
- `net_profit_to_total_operate_revenue_ttm`
- `non_linear_size`
- `operating_liability`
- `operating_tax_to_operating_revenue_ratio_ttm`
- `predicted_earnings_to_price_ratio`
- `price_no_fq`
- `raw_beta`
- `relative_strength`
- `roa_ttm_8y`
- `roe_ttm_8y`
- `sales_to_price_ratio`
- `short_term_predicted_earnings_growth`
- `size`
- `super_quick_ratio`
- `total_operating_cost_ttm`

## Summary by Status

- **Matched**: 31 factors — values consistent across datasets
- **Bad**: 162 factors — need formula or data source investigation
- **NaN**: 34 factors — computation pipeline didn't produce values
- **Missing**: 64 factors — not yet implemented in our system
