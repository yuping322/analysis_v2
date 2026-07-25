# 因子条件 IC 诊断报告

**生成时间**: 2026-07-25 13:20
**数据窗口**: 2024-01-01 ~ 2026-07-01
**总可用因子**: 1281
**已跑(v1)**: 108  **已跑(v2)**: 290  **从未测试**: 948

## 因子类别分布

| 类别 | 数量 |
|---|---|
| raw_daily | 360 |
| raw_money | 60 |
| raw_valuation | 60 |
| raw_financial | 47 |
| talib_CMO | 10 |
| talib_ROCP | 10 |
| talib_ROCR100 | 10 |
| talib_ROCR | 10 |
| talib_T3 | 10 |
| talib_TRIX | 10 |
| net_operate | 8 |
| emac | 7 |
| operating_profit | 7 |
| talib_EMA | 7 |
| talib_HT | 7 |
| boll | 5 |
| inventory_turnover | 5 |
| net_profit | 5 |
| talib_SMA | 5 |
| total_operating | 5 |
| cci | 4 |
| gs_rolling | 4 |
| prod_indneut | 4 |
| raw_performance | 4 |
| talib_LINEARREG | 4 |
| talib_sma | 4 |
| adjusted_profit | 3 |
| aroon | 3 |
| atr | 3 |
| corr_c10 | 3 |

## 短期测试结果

| 因子 | 状态 | IC | IR | 天数 | 耗时(s) |
|---|---|---|---|---|---|
| cr_20 | ERR:KeyError | N/A | N/A | N/A | 3.0 |
| bear_power | ERR:KeyError | N/A | N/A | N/A | 2.9 |
| dt_strength | ERR:KeyError | N/A | N/A | N/A | 5.4 |
| boll_pct_b | ERR:KeyError | N/A | N/A | N/A | 5.7 |
| volume_1m | ERR:KeyError | N/A | N/A | N/A | 0.0 |
| cci_88 | ERR:KeyError | N/A | N/A | N/A | 3.0 |
| price_3m | ERR:KeyError | N/A | N/A | N/A | 4.6 |
| close_location_value | ERR:KeyError | N/A | N/A | N/A | 6.1 |
| vosc | ERR:KeyError | N/A | N/A | N/A | 1.2 |
| pb_ratio | ERR:KeyError | N/A | N/A | N/A | 5.8 |
| market_cap | ERR:KeyError | N/A | N/A | N/A | 5.8 |
| pe_ratio | ERR:KeyError | N/A | N/A | N/A | 6.0 |
| cross_asset_momentum | ERR:KeyError | N/A | N/A | N/A | 4.7 |
| cycle_phase | ERR:KeyError | N/A | N/A | N/A | 4.7 |
| prod_close_std | ERR:KeyError | N/A | N/A | N/A | 6.7 |
| prod_amt_std | ERR:KeyError | N/A | N/A | N/A | 7.0 |

## 未测试因子概览

| 类别 | 数量 | 示例 |
|---|---|---|
| raw | 529 | raw_daily_amount_lag1, raw_daily_amount_lag10, raw_daily_amount_lag11 |
| net | 19 | net_finance_cash_flow_ttm, net_interest_expense, net_invest_cash_flow_ttm |
| talib | 16 | talib_AD, talib_ADOSC, talib_APO |
| operating | 15 | operating_cost_to_operating_revenue_ratio, operating_cost_ttm, operating_cycle |
| total | 11 | total_asset_growth_rate, total_asset_turnover, total_asset_turnover_rate |
| talib_CMO | 10 | talib_CMO_10, talib_CMO_120, talib_CMO_14 |
| talib_ROCP | 10 | talib_ROCP_10, talib_ROCP_120, talib_ROCP_14 |
| talib_ROCR100 | 10 | talib_ROCR100_10, talib_ROCR100_120, talib_ROCR100_14 |
| talib_ROCR | 10 | talib_ROCR_10, talib_ROCR_120, talib_ROCR_14 |
| talib_T3 | 10 | talib_T3_10, talib_T3_120, talib_T3_14 |
| talib_TRIX | 10 | talib_TRIX_10, talib_TRIX_120, talib_TRIX_14 |
| vol | 8 | vol_10, vol_120, vol_20 |
| yoy | 8 | yoy_bps, yoy_eps, yoy_np |
| roa | 7 | roa, roa_ebit_ttm, roa_parent_ttm |
| talib_EMA | 7 | talib_EMA_10, talib_EMA_12, talib_EMA_20 |
| talib_HT | 7 | talib_HT_DCPERIOD, talib_HT_DCPHASE, talib_HT_PHASOR_inphase |
| inc | 5 | inc_net_profit_yoy, inc_op_profit_yoy, inc_return |
| inventory | 5 | inventory_turnover, inventory_turnover_days, inventory_turnover_days_q |
| talib_SMA | 5 | talib_SMA_10, talib_SMA_20, talib_SMA_30 |
| gross | 4 | gross_income_ratio, gross_income_ratio_ttm, gross_profit_margin_pct |