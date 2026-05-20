# 数据字典

> Status: generated
> 自动从 schema 定义生成。运行 `python scripts/export_data_dictionary.py` 重新生成。

---

## 行情类（Market Data）

### call_auction
- 主键: symbol, date, time
- 存储层: daily, 频率: daily
- **注意**: 仅 EastMoney/Tushare 有实现

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| time | string |  |
| price | float64 |  |
| volume | float64 |  |
| amount | float64 |  |
| bid_volume | float64 |  |
| ask_volume | float64 |  |

### index_daily
- 主键: index_code, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| index_code | string |  |
| date | date |  |
| open | float64 |  |
| high | float64 |  |
| low | float64 |  |
| close | float64 |  |
| volume | float64 |  |
| amount | float64 |  |
| _source | string | 数据来源标识 |

### index_minute
- 主键: index_code, date, time, freq
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| index_code | string |  |
| date | date |  |
| time | string |  |
| open | float64 |  |
| high | float64 |  |
| low | float64 |  |
| close | float64 |  |
| volume | float64 |  |
| amount | float64 |  |
| avg_price | float64 |  |
| freq | string | 分钟线频率: 1/5/15/30/60 |

### index_monthly
- 主键: index_code, date
- 存储层: daily, 频率: monthly

| 字段 | 类型 | 备注 |
|------|------|------|
| index_code | string |  |
| date | date |  |
| open | float64 |  |
| high | float64 |  |
| low | float64 |  |
| close | float64 |  |
| volume | float64 |  |
| amount | float64 |  |

### index_spot
- 主键: index_code, date
- 存储层: snapshot, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| index_code | string |  |
| date | date |  |
| name | string |  |
| close | float64 |  |
| change | float64 |  |
| change_pct | float64 |  |
| open | float64 |  |
| high | float64 |  |
| low | float64 |  |
| pre_close | float64 |  |
| volume | float64 |  |
| amount | float64 |  |

### index_weekly
- 主键: index_code, date
- 存储层: daily, 频率: weekly

| 字段 | 类型 | 备注 |
|------|------|------|
| index_code | string |  |
| date | date |  |
| open | float64 |  |
| high | float64 |  |
| low | float64 |  |
| close | float64 |  |
| volume | float64 |  |
| amount | float64 |  |

### industry_daily
- 主键: industry_code, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| industry_code | string |  |
| industry_name | string |  |
| date | date |  |
| open | float64 |  |
| high | float64 |  |
| low | float64 |  |
| close | float64 |  |
| volume | float64 |  |
| amount | float64 |  |
| change_pct | float64 |  |

### market_spot
- 主键: symbol, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| close | float64 |  |
| change_pct | float64 |  |
| volume | float64 |  |
| amount | float64 |  |
| market_cap | float64 |  |
| circulating_market_cap | float64 |  |
| pe_ratio | float64 |  |
| pb_ratio | float64 |  |
| turnover_rate | float64 |  |

### stock_daily
- 主键: symbol, date, adjust
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| open | float64 |  |
| high | float64 |  |
| low | float64 |  |
| close | float64 |  |
| pre_close | float64 |  |
| change | float64 |  |
| change_pct | float64 |  |
| amplitude | float64 |  |
| volume | float64 |  |
| amount | float64 |  |
| turnover_rate | float64 |  |
| adjust | string | 复权类型: pre/post/none |
| _source | string | 数据来源标识 |

### stock_minute
- 主键: symbol, date, time, freq
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| time | string |  |
| open | float64 |  |
| high | float64 |  |
| low | float64 |  |
| close | float64 |  |
| volume | float64 |  |
| amount | float64 |  |
| freq | string | 分钟线频率: 1/5/15/30/60 |

### stock_monthly
- 主键: symbol, date, adjust
- 存储层: daily, 频率: monthly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| open | float64 |  |
| high | float64 |  |
| low | float64 |  |
| close | float64 |  |
| volume | float64 |  |
| amount | float64 |  |
| turnover_rate | float64 |  |
| adjust | string | 复权类型: pre/post/none |

### stock_weekly
- 主键: symbol, date, adjust
- 存储层: daily, 频率: weekly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| open | float64 |  |
| high | float64 |  |
| low | float64 |  |
| close | float64 |  |
| volume | float64 |  |
| amount | float64 |  |
| turnover_rate | float64 |  |
| adjust | string | 复权类型: pre/post/none |

---

## 估值类（Valuation）

### adj_factor
- 主键: symbol, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| adj_factor | float64 |  |

### daily_basic
- 主键: symbol, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| pe_ttm | float64 |  |
| pe_lyr | float64 |  |
| pb | float64 |  |
| ps_ttm | float64 |  |
| pcf_ttm | float64 |  |
| dv_ratio | float64 |  |
| dv_ttm | float64 |  |
| total_mv | float64 |  |
| circ_mv | float64 |  |
| turnover_rate | float64 |  |
| turnover_rate_f | float64 |  |
| volume_ratio | float64 |  |
| total_share | float64 |  |
| float_share | float64 |  |
| free_share | float64 |  |

### index_daily_basic
- 主键: index_code, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| index_code | string |  |
| date | date |  |
| pe | float64 |  |
| pb | float64 |  |
| total_mv | float64 |  |
| float_mv | float64 |  |
| turnover_rate | float64 |  |
| volume_ratio | float64 |  |

### index_valuation
- 主键: index_code, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| index_code | string |  |
| date | date |  |
| pe | float64 |  |
| pb | float64 |  |
| dividend_yield | float64 |  |

### stock_valuation
- 主键: symbol, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| pe_ratio | float64 |  |
| pb_ratio | float64 |  |
| ps_ratio | float64 |  |
| pcf_ratio | float64 |  |
| peg_ratio | float64 |  |
| market_cap | float64 |  |
| circulating_market_cap | float64 |  |
| total_shares | float64 |  |
| circulating_shares | float64 |  |
| dv_ratio | float64 |  |
| dv_ttm | float64 |  |
| turnover_ratio | float64 |  |
| _source | string | 数据来源标识 |

---

## 资金流类（Money Flow）

### money_flow
- 主键: symbol, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| net_inflow | float64 |  |
| super_large_net_inflow | float64 |  |
| large_net_inflow | float64 |  |
| medium_net_inflow | float64 |  |
| small_net_inflow | float64 |  |
| net_inflow_pct | float64 |  |
| super_large_net_inflow_pct | float64 |  |
| large_net_inflow_pct | float64 |  |
| medium_net_inflow_pct | float64 |  |
| small_net_inflow_pct | float64 |  |
| _source | string | 数据来源标识 |

### north_holdings
- 主键: symbol, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| hold_shares | float64 |  |
| hold_ratio | float64 |  |
| hold_amount | float64 |  |
| change_ratio | float64 |  |

### north_money
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| net_inflow | float64 |  |
| sh_north_net_inflow | float64 |  |
| sz_north_net_inflow | float64 |  |
| north_net_inflow | float64 |  |
| south_net_inflow | float64 |  |
| _source | string | 数据来源标识 |

---

## 事件类（Trading Events）

### block_deal_summary
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| index_close | float64 |  |
| index_change_pct | float64 |  |
| total_amount | float64 |  |
| premium_amount | float64 |  |
| premium_ratio | float64 |  |
| discount_amount | float64 |  |
| discount_ratio | float64 |  |

### block_trade
- 主键: date, symbol, rank
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| symbol | string |  |
| name | string |  |
| price | float64 |  |
| close | float64 |  |
| change_pct | float64 |  |
| volume | float64 |  |
| amount | float64 |  |
| amount_to_float_ratio | float64 |  |
| trade_count | int64 |  |
| premium_rate | float64 |  |
| buyer_broker | string |  |
| seller_broker | string |  |
| rank | int64 |  |

### dragon_tiger
- 主键: date, symbol, rank
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| symbol | string |  |
| reason | string |  |
| buy_amount | float64 |  |
| sell_amount | float64 |  |
| net_amount | float64 |  |
| rank | int64 |  |
| _source | string | 数据来源标识 |

### dragon_tiger_detail
- 主键: date, symbol, broker, type
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| symbol | string |  |
| broker | string |  |
| buy_amount | float64 |  |
| sell_amount | float64 |  |
| net_amount | float64 |  |
| type | string |  |

### limit_data
- 主键: date, symbol, limit_type
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| symbol | string |  |
| limit_type | string |  |
| limit_times | int64 |  |
| first_time | string |  |
| last_time | string |  |
| open_times | int64 |  |
| turnover_rate | float64 |  |
| float_mkt_cap | float64 |  |
| _source | string | 数据来源标识 |

### limit_down_pool
- 主键: date, symbol
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| symbol | string |  |
| name | string |  |
| limit_time | string |  |
| limit_reason | string |  |
| turnover_rate | float64 |  |

### limit_stats
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| limit_up_count | int64 |  |
| limit_down_count | int64 |  |
| break_upboard_count | int64 |  |
| break_downboard_count | int64 |  |

### limit_up_pool
- 主键: date, symbol, pool_type
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| symbol | string |  |
| name | string |  |
| limit_times | int64 |  |
| first_limit_time | string |  |
| last_limit_time | string |  |
| open_times | int64 |  |
| limit_reason | string |  |
| turnover_rate | float64 |  |
| float_mkt_cap | float64 |  |
| pool_type | string |  |
| _source | string | 数据来源标识 |

---

## 财务类（Financial）

### analyst_forecast
- 主键: symbol, report_date
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| eps_mean | float64 |  |
| num_analysts | int64 |  |

### balance_detailed
- 主键: symbol, report_date
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| total_assets | float64 |  |
| current_assets | float64 |  |
| cash_equivalents | float64 |  |
| notes_receivable | float64 |  |
| accounts_receivable | float64 |  |
| inventory | float64 |  |
| other_current_assets | float64 |  |
| total_non_current_assets | float64 |  |
| long_term_equity | float64 |  |
| fixed_assets | float64 |  |
| construction_in_progress | float64 |  |
| intangible_assets | float64 |  |
| goodwill | float64 |  |
| deferred_tax_assets | float64 |  |
| total_liabilities | float64 |  |
| short_term_loan | float64 |  |
| accounts_payable | float64 |  |
| contract_liabilities | float64 |  |
| employee_payable | float64 |  |
| tax_payable | float64 |  |
| other_current_liabilities | float64 |  |
| total_non_current_liabilities | float64 |  |
| long_term_loan | float64 |  |
| bonds_payable | float64 |  |
| deferred_tax_liabilities | float64 |  |
| total_equity | float64 |  |
| total_shares | float64 |  |
| capital_reserve | float64 |  |
| surplus_reserve | float64 |  |
| undistributed_profit | float64 |  |
| equity_parent | float64 |  |
| minority_interest | float64 |  |

### cashflow_detailed
- 主键: symbol, report_date
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| goods_sale_cash | float64 |  |
| tax_refund_cash | float64 |  |
| goods_service_cash | float64 |  |
| employee_cash | float64 |  |
| tax_cash | float64 |  |
| other_operating_cash | float64 |  |
| operating_cf | float64 |  |
| invest_disposal_cash | float64 |  |
| invest_income_cash | float64 |  |
| fixed_asset_purchase | float64 |  |
| other_invest_cash | float64 |  |
| investing_cf | float64 |  |
| borrow_cash | float64 |  |
| repay_debt_cash | float64 |  |
| dividend_interest_cash | float64 |  |
| other_finance_cash | float64 |  |
| financing_cf | float64 |  |
| net_increase_cash | float64 |  |
| depreciation_amortization | float64 |  |

### fina_indicator
- 主键: symbol, report_date
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| eps | float64 |  |
| bps | float64 |  |
| roe | float64 |  |
| roa | float64 |  |
| grossprofit_margin | float64 |  |
| netprofit_margin | float64 |  |
| debt_to_assets | float64 |  |
| current_ratio | float64 |  |
| quick_ratio | float64 |  |
| ocf_to_or | float64 |  |
| or_yoy | float64 |  |
| op_yoy | float64 |  |
| netprofit_yoy | float64 |  |
| netprofit_cut_yoy | float64 |  |
| equity_yoy | float64 |  |
| assets_yoy | float64 |  |
| assets_turnover | float64 |  |
| ar_turnover | float64 |  |
| inventory_turnover | float64 |  |
| ap_turnover | float64 |  |
| cash_ratio | float64 |  |
| equity_to_asset | float64 |  |
| free_cash_flow | float64 |  |

### finance_indicators
- 主键: symbol, report_date
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| roe | float64 |  |
| roa | float64 |  |
| gross_profit_margin | float64 |  |
| net_profit_margin | float64 |  |
| debt_to_asset | float64 |  |
| current_ratio | float64 |  |
| quick_ratio | float64 |  |
| eps | float64 |  |
| eps_weighted | float64 |  |
| eps_adjusted | float64 |  |
| eps_deducted | float64 |  |
| eps_kc | float64 |  |
| eps_diluted | float64 |  |
| eps_yoy | float64 |  |
| bps | float64 |  |
| revenue | float64 |  |
| net_profit | float64 |  |
| operating_revenue_yoy | float64 |  |
| net_profit_yoy | float64 |  |
| net_profit_cut | float64 |  |
| net_profit_cut_yoy | float64 |  |
| operating_profit_yoy | float64 |  |
| ebit | float64 |  |
| ebitda | float64 |  |
| ebit_margin | float64 |  |
| receivables_turnover | float64 |  |
| inventory_turnover | float64 |  |
| total_asset_turnover | float64 |  |
| equity_multiplier | float64 |  |

### financial_balance
- 主键: symbol, report_date, report_type
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| report_type | string |  |
| total_assets | float64 |  |
| total_current_assets | float64 |  |
| total_non_current_assets | float64 |  |
| total_liabilities | float64 |  |
| total_current_liabilities | float64 |  |
| total_non_current_liabilities | float64 |  |
| total_equity | float64 |  |
| current_assets | float64 |  |
| current_liabilities | float64 |  |
| equity_parent | float64 |  |
| total_shares | float64 |  |
| capital_reserve | float64 |  |
| surplus_reserve | float64 |  |
| undistributed_profit | float64 |  |
| cash_equivalents | float64 |  |
| long_term_debt | float64 |  |
| short_term_loan | float64 |  |
| bonds_payable | float64 |  |
| fixed_assets | float64 |  |
| notes_receivable | float64 |  |
| accounts_receivable | float64 |  |
| inventory | float64 |  |
| prepayments | float64 |  |
| other_equity_instruments | float64 |  |
| construction_in_progress | float64 |  |
| intangible_assets | float64 |  |
| accounts_payable | float64 |  |
| advance_receipts | float64 |  |
| contract_assets | float64 |  |
| contract_liabilities | float64 |  |
| minority_interest | float64 |  |
| employee_benefits_payable | float64 |  |
| tax_payable | float64 |  |
| dividend_payable | float64 |  |
| interest_payable | float64 |  |
| long_term_equity_investment | float64 |  |
| investment_property | float64 |  |
| deferred_tax_assets | float64 |  |
| deferred_tax_liabilities | float64 |  |
| goodwill | float64 |  |
| right_of_use_assets | float64 |  |
| operating_lease_liabilities | float64 |  |
| other_current_assets | float64 |  |
| other_non_current_assets | float64 |  |
| other_current_liabilities | float64 |  |
| other_non_current_liabilities | float64 |  |

### financial_cashflow
- 主键: symbol, report_date, report_type
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| report_type | string |  |
| operating_cf | float64 |  |
| investing_cf | float64 |  |
| financing_cf | float64 |  |
| net_increase_cash | float64 |  |
| goods_service_cash | float64 |  |
| employee_cash | float64 |  |
| tax_cash | float64 |  |
| goods_sale_cash | float64 |  |
| free_cash_flow | float64 |  |
| capex | float64 |  |
| depreciation_amortization | float64 |  |
| repay_debt_cash | float64 |  |
| dividend_interest_cash | float64 |  |
| invest_disposal_cash | float64 |  |
| invest_income_cash | float64 |  |
| other_operating_cash | float64 |  |
| other_invest_cash | float64 |  |
| other_finance_cash | float64 |  |
| borrow_cash | float64 |  |

### financial_income
- 主键: symbol, report_date, report_type
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| report_type | string |  |
| operating_revenue | float64 |  |
| total_revenue | float64 |  |
| operating_profit | float64 |  |
| net_profit | float64 |  |
| total_profit | float64 |  |
| income_tax_expense | float64 |  |
| net_profit_parent | float64 |  |
| adjusted_net_profit | float64 |  |
| operating_cost | float64 |  |
| total_operating_cost | float64 |  |
| sale_expense | float64 |  |
| admin_expense | float64 |  |
| financial_expense | float64 |  |
| research_expense | float64 |  |
| eps | float64 |  |
| diluted_eps | float64 |  |
| interest_expense | float64 |  |
| interest_income | float64 |  |
| non_operating_income | float64 |  |
| non_operating_expense | float64 |  |
| fair_value_change_income | float64 |  |
| invest_income | float64 |  |
| operate_net_income | float64 |  |
| total_shares | float64 |  |
| asset_impairment_loss | float64 |  |
| minority_interest | float64 |  |
| total_operating_revenue | float64 |  |
| comprehensive_income | float64 |  |
| comprehensive_income_parent | float64 |  |
| net_profit_cut | float64 |  |
| credit_impairment_loss | float64 |  |
| operating_revenue_yoy | float64 |  |
| net_profit_yoy | float64 |  |

### goodwill
- 主键: symbol, report_date
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| goodwill | float64 |  |
| goodwill_impairment | float64 |  |
| net_profit | float64 |  |

### income_detailed
- 主键: symbol, report_date
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| total_revenue | float64 |  |
| operating_revenue | float64 |  |
| total_cost | float64 |  |
| operating_cost | float64 |  |
| sale_expense | float64 |  |
| admin_expense | float64 |  |
| financial_expense | float64 |  |
| research_expense | float64 |  |
| asset_impairment_loss | float64 |  |
| credit_impairment_loss | float64 |  |
| operating_profit | float64 |  |
| invest_income | float64 |  |
| non_operating_income | float64 |  |
| non_operating_expense | float64 |  |
| total_profit | float64 |  |
| income_tax | float64 |  |
| net_profit | float64 |  |
| net_profit_parent | float64 |  |
| adjusted_net_profit | float64 |  |
| minority_interest | float64 |  |
| comprehensive_income | float64 |  |
| comprehensive_income_parent | float64 |  |
| eps | float64 |  |
| diluted_eps | float64 |  |
| ebit | float64 |  |
| ebitda | float64 |  |

### shareholder
- 主键: symbol, report_date
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| num_shareholders | float64 |  |
| num_shareholders_change | float64 |  |
| num_shareholders_change_pct | float64 |  |

---

## 股东类（Shareholder）

### institution_holdings
- 主键: symbol, report_date, institution_code
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| institution_code | string |  |
| institution_name | string |  |
| holding_shares | float64 |  |
| holding_ratio | float64 |  |
| change | float64 |  |

### top10_float_shareholders
- 主键: symbol, report_date, rank
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| rank | int64 |  |
| shareholder_name | string |  |
| holding_shares | float64 |  |
| holding_ratio | float64 |  |
| change | float64 |  |

### top_shareholders
- 主键: symbol, report_date, rank
- 存储层: quarterly, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| rank | int64 |  |
| shareholder_name | string |  |
| holding_shares | float64 |  |
| holding_ratio | float64 |  |
| change | float64 |  |
| shareholder_type | string |  |

---

## 宏观类（Macro）

### bond_yield
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| yield_1y | float64 |  |
| yield_5y | float64 |  |
| yield_10y | float64 |  |
| yield_30y | float64 |  |

### cpi_data
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| cpi_yoy | float64 |  |
| cpi_mom | float64 |  |
| cpi_level | float64 |  |

### crude_oil
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| crude_oil_price | float64 |  |
| crude_oil_change_pct | float64 |  |

### currency_exchange_rate
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| usd_cny | float64 |  |
| eur_cny | float64 |  |
| gbp_cny | float64 |  |
| jpy_cny | float64 |  |
| hkd_cny | float64 |  |

### foreign_trade
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| export_amount | float64 |  |
| export_yoy | float64 |  |
| import_amount | float64 |  |
| import_yoy | float64 |  |
| trade_balance | float64 |  |

### gdp_data
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| gdp | float64 |  |
| gdp_yoy | float64 |  |
| gdp_qoq | float64 |  |

### gold_price
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| gold_price_usd | float64 |  |
| gold_price_cny | float64 |  |
| gold_change_pct | float64 |  |

### m2_supply
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| m2 | float64 |  |
| m2_yoy | float64 |  |
| m1 | float64 |  |
| m1_yoy | float64 |  |
| m0 | float64 |  |

### macro_indicator
- 主键: date, indicator
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| indicator | string |  |
| value | float64 |  |

### macro_series
- 主键: date, indicator
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| indicator | string |  |
| value | float64 |  |

### pmi_index
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| pmi_manufacturing | float64 |  |
| pmi_non_manufacturing | float64 |  |
| pmi_composite | float64 |  |

### ppi_data
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| ppi_yoy | float64 |  |
| ppi_mom | float64 |  |

### shibor_rate
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| shibor_overnight | float64 |  |
| shibor_1w | float64 |  |
| shibor_2w | float64 |  |
| shibor_1m | float64 |  |
| shibor_3m | float64 |  |
| shibor_6m | float64 |  |
| shibor_9m | float64 |  |
| shibor_1y | float64 |  |

### social_financing
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| total_amount | float64 |  |
| total_yoy | float64 |  |
| new_rmb_loans | float64 |  |

---

## 公司事件类（Corporate Events）

### audit_opinion
- 主键: symbol, report_date
- 存储层: event, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| auditor | string |  |
| opinion_type | string |  |

### disclosure_date
- 主键: symbol, report_date
- 存储层: event, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| disclosure_date | date |  |
| actual_date | date |  |
| report_type | string |  |

### dividend_detail
- 主键: symbol, ex_date
- 存储层: event, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| ex_date | date |  |
| record_date | date |  |
| cash_div | float64 |  |
| stock_div | float64 |  |
| transfer_div | float64 |  |
| bonus_distribution | float64 |  |
| div_describe | string |  |

### equity_pledge
- 主键: symbol, announce_date, pledgor
- 存储层: event, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| announce_date | date |  |
| pledgor | string |  |
| pledgee | string |  |
| pledge_shares | float64 |  |
| pledge_ratio | float64 |  |
| total_pledge_ratio | float64 |  |

### institutional_research
- 主键: symbol, survey_date, institution
- 存储层: event, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| survey_date | date |  |
| institution | string |  |
| num_participants | int64 |  |
| summary | string |  |

### performance_express
- 主键: symbol, announce_date, period
- 存储层: event, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| announce_date | date |  |
| period | string |  |
| operating_revenue | float64 |  |
| net_profit | float64 |  |
| eps | float64 |  |
| roe | float64 |  |

### performance_forecast
- 主键: symbol, announce_date, period
- 存储层: event, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| announce_date | date |  |
| period | string |  |
| forecast_type | string |  |
| net_profit_lower | float64 |  |
| net_profit_upper | float64 |  |
| change_ratio_lower | float64 |  |
| change_ratio_upper | float64 |  |

### repurchase
- 主键: symbol, announce_date
- 存储层: event, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| announce_date | date |  |
| repurchase_shares | float64 |  |
| repurchase_amount | float64 |  |
| price_low | float64 |  |
| price_high | float64 |  |
| status | string |  |

### restricted_release
- 主键: symbol, release_date
- 存储层: event, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| release_date | date |  |
| release_shares | float64 |  |
| release_ratio | float64 |  |
| release_market_value | float64 |  |

### revenue_composition
- 主键: symbol, report_date, segment_type, segment_name
- 存储层: event, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| report_date | date |  |
| segment_type | string |  |
| segment_name | string |  |
| revenue | float64 |  |
| revenue_ratio | float64 |  |
| cost | float64 |  |
| profit | float64 |  |
| profit_ratio | float64 |  |

### share_structure
- 主键: symbol, fetch_date, share_type
- 存储层: event, 频率: none
- **注意**: 仅 Tushare/AKShare 有实现

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| fetch_date | date |  |
| share_type | string |  |
| share_count | float64 |  |
| share_ratio | float64 |  |

### shareholder_changes
- 主键: symbol, announce_date, shareholder
- 存储层: event, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| announce_date | date |  |
| shareholder | string |  |
| change_shares | float64 |  |
| change_ratio | float64 |  |
| change_reason | string |  |
| after_shares | float64 |  |

### stock_pledge_detail
- 主键: symbol, announce_date, pledgor
- 存储层: event, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| announce_date | date |  |
| pledgor | string |  |
| pledgee | string |  |
| pledge_shares | float64 |  |
| pledge_ratio | float64 |  |
| total_shares_pledged | float64 |  |
| total_shares | float64 |  |

---

## 新闻资讯类（News & Events）

### analyst_report
- 主键: symbol, pub_date, broker
- 存储层: event, 频率: daily
- **注意**: 仅 AKShare 有实现

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| pub_date | date |  |
| title | string |  |
| author | string |  |
| broker | string |  |
| rating | string |  |
| target_price | float64 |  |
| url | string |  |

### eco_calendar
- 主键: date, country, event
- 存储层: daily, 频率: daily
- **注意**: 仅 AKShare 有实现

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| country | string |  |
| event | string |  |
| value | float64 |  |
| pre_value | float64 |  |
| fore_value | float64 |  |
| importance | string |  |

### insider_trade
- 主键: symbol, trade_date, trader_name
- 存储层: event, 频率: daily
- **注意**: 仅 AKShare 有实现

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| trade_date | date |  |
| trader_name | string |  |
| relation | string |  |
| change_shares | float64 |  |
| change_price | float64 |  |
| hold_shares_after | float64 |  |
| change_type | string |  |

### interactive_qa
- 主键: symbol, q_date, question
- 存储层: event, 频率: daily
- **注意**: 仅 AKShare 有实现

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| q_date | date |  |
| question | string |  |
| answer | string |  |
| source | string |  |

### major_contract
- 主键: symbol, announce_date, contract_name
- 存储层: event, 频率: daily
- **注意**: 仅 AKShare 有实现

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| announce_date | date |  |
| contract_type | string |  |
| contract_name | string |  |
| contract_amount | float64 |  |
| revenue_ratio | float64 |  |
| counterpart | string |  |

### news_flash
- 主键: pub_date, source_id
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| pub_date | date |  |
| pub_time | string |  |
| title | string |  |
| content | string |  |
| source | string |  |
| source_id | string |  |

### news_sentiment_daily
- 主键: symbol, date
- 存储层: daily, 频率: daily
- **注意**: 全部 adapter 返回空

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| sentiment_mean | float64 |  |
| sentiment_std | float64 |  |
| news_volume | int64 |  |
| positive_ratio | float64 |  |
| sentiment_zscore | float64 |  |
| source_count | int64 |  |

### policy_news
- 主键: pub_date, title
- 存储层: event, 频率: daily
- **注意**: 全部 adapter 返回空

| 字段 | 类型 | 备注 |
|------|------|------|
| pub_date | date |  |
| org | string |  |
| title | string |  |
| ptype | string |  |
| url | string |  |

### stock_announcement
- 主键: symbol, announce_date, title
- 存储层: event, 频率: daily
- **注意**: 仅 AKShare 有实现

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| announce_date | date |  |
| title | string |  |
| category | string |  |
| url | string |  |

### stock_news
- 主键: symbol, pub_date, source_id
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| pub_date | date |  |
| title | string |  |
| content | string |  |
| url | string |  |
| source | string |  |
| source_id | string |  |

---

## 概念板块类（Concept & Industry）

### concept_list
- 主键: concept_code, fetch_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| concept_code | string |  |
| concept_name | string |  |
| stock_count | int64 |  |
| source | string |  |
| fetch_date | date |  |

### concept_member
- 主键: concept_code, symbol, fetch_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| concept_code | string |  |
| symbol | string |  |
| include_date | date |  |
| fetch_date | date |  |

### industry
- 主键: symbol, fetch_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| industry_l1 | string |  |
| industry_l2 | string |  |
| industry_l3 | string |  |
| source | string |  |
| fetch_date | date |  |

### name_history
- 主键: symbol, effective_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| effective_date | date |  |
| old_name | string |  |
| new_name | string |  |
| change_reason | string |  |

### st_history
- 主键: symbol, date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| st_type | string |  |
| is_st | bool |  |

---

## 基金/ETF/可转债类（Fund & Convertible Bond）

### convert_bond_hist
- 主键: symbol, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| open | float64 |  |
| high | float64 |  |
| low | float64 |  |
| close | float64 |  |
| volume | float64 |  |
| amount | float64 |  |
| change | float64 |  |
| change_pct | float64 |  |
| pre_close | float64 |  |

### convert_bond_list
- 主键: bond_code, fetch_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| bond_code | string |  |
| bond_name | string |  |
| stock_code | string |  |
| stock_name | string |  |
| listing_date | date |  |
| fetch_date | date |  |

### etf_hist
- 主键: etf_code, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| etf_code | string |  |
| date | date |  |
| open | float64 |  |
| high | float64 |  |
| low | float64 |  |
| close | float64 |  |
| volume | float64 |  |
| amount | float64 |  |

### etf_list
- 主键: etf_code, fetch_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| etf_code | string |  |
| name | string |  |
| fund_type | string |  |
| management | string |  |
| custodian | string |  |
| listing_date | date |  |
| fetch_date | date |  |

### fund_nav
- 主键: fund_code, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| fund_code | string |  |
| date | date |  |
| nav | float64 |  |
| acc_nav | float64 |  |
| daily_return | float64 |  |

### fund_portfolio
- 主键: fund_code, date, symbol
- 存储层: daily, 频率: quarterly
- **注意**: 仅 AKShare 有实现

| 字段 | 类型 | 备注 |
|------|------|------|
| fund_code | string |  |
| date | date |  |
| symbol | string |  |
| weight | float64 |  |
| shares | float64 |  |
| market_value | float64 |  |

### lof_list
- 主键: lof_code, fetch_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| lof_code | string |  |
| name | string |  |
| listing_date | date |  |
| fetch_date | date |  |

---

## 辅助类（Auxiliary）

> 以下为辅助工具表，非分析核心数据。

### ah_premium
- 主键: symbol, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| a_price | float64 |  |
| h_price | float64 |  |
| exchange_rate | float64 |  |
| premium_rate | float64 |  |

### dividend
- 主键: symbol, ex_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| ex_date | date |  |
| cash_dividend | float64 |  |
| stock_dividend | float64 |  |
| stock_split | float64 |  |

### index_components
- 主键: index_code, date, symbol
- 存储层: snapshot, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| index_code | string |  |
| date | date |  |
| symbol | string |  |

### index_weight
- 主键: index_code, date, symbol
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| index_code | string |  |
| date | date |  |
| symbol | string |  |
| weight | float64 |  |

### margin_trading
- 主键: symbol, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| margin_balance | float64 |  |
| margin_buy | float64 |  |
| margin_repay | float64 |  |
| short_balance | float64 |  |
| short_sell | float64 |  |

### news_sources
- 主键: source_id, fetch_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| source_id | string |  |
| name | string |  |
| fetch_date | date |  |

### stk_limit_price
- 主键: symbol, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| limit_up_price | float64 |  |
| limit_down_price | float64 |  |

### stock_info
- 主键: symbol, fetch_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| name | string |  |
| list_date | date |  |
| fetch_date | date |  |

### stock_suspend
- 主键: symbol, date
- 存储层: event, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| suspend_type | string |  |
| reason | string |  |
| resume_date | date |  |

### trading_calendar
- 主键: date, fetch_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| is_trading_day | bool | 是否交易日 |
| fetch_date | date |  |

---

## 数据源可用性概览

| 表名 | 覆盖情况 |
|------|---------|
| analyst_report | 仅 AKShare 有实现 |
| call_auction | 仅 EastMoney/Tushare 有实现 |
| eco_calendar | 仅 AKShare 有实现 |
| fund_portfolio | 仅 AKShare 有实现 |
| insider_trade | 仅 AKShare 有实现 |
| interactive_qa | 仅 AKShare 有实现 |
| major_contract | 仅 AKShare 有实现 |
| news_sentiment_daily | 全部 adapter 返回空 |
| policy_news | 全部 adapter 返回空 |
| share_structure | 仅 Tushare/AKShare 有实现 |
| stock_announcement | 仅 AKShare 有实现 |

---

## 附录：类型差异

| 字段 | field_mapping 类型 | schema 类型 | 状态 |
|------|-------------------|-------------|------|
| date | date | date | ✅ 已统一 |
| volume | float64 | float64 | ✅ 已统一（DuckDB 兼容） |
| open/high/low/close/amount | float64 | float64 | ✅ 一致 |

---

## 附录B：数据源字段血缘映射（合并自 数据源字段血缘完整文档.md）

> `Status: merged` | 下方内容从原 数据源字段血缘完整文档.md (2026-05-15) 合并，记录各数据源适配器的真实字段映射关系。

### B.1 AKShare Adapter 字段映射

#### get_stock_daily
```
API来源: 东方财富 stock_zh_a_hist (主)
Fallback链: 东方财富 -> 腾讯 stock_zh_a_hist_tx -> 新浪 stock_zh_a_daily

实际返回字段:
  - date        (datetime64)  # 日期
  - open        (float64)     # 开盘价
  - high        (float64)     # 最高价
  - low         (float64)     # 最低价
  - close       (float64)     # 收盘价
  - volume      (float64)     # 成交量(手)
  - amount      (float64)     # 成交额(元)
  - turnover_rate (float64)   # 换手率(仅东方财富源)

列名映射(东方财富):
  "日期"→"date", "开盘"→"open", "最高"→"high", "最低"→"low",
  "收盘"→"close", "成交量"→"volume", "成交额"→"amount", "换手率"→"turnover_rate"

腾讯 fallback 注意: "amount" 实际是成交量(手), 需要重映射为 "volume",
  然后通过 volume×100×close 推算真实 amount。不返回 turnover_rate。
新浪 fallback: 只有 OHLCV+amount, 不返回 turnover_rate。
```

#### get_valuation
```
API来源: 东方财富 stock_value_em

实际返回字段:
  - date                   (datetime64)  # 日期
  - close                  (float64)     # 当日收盘价
  - change_pct             (float64)     # 当日涨跌幅
  - market_cap             (float64)     # 总市值
  - circulating_market_cap (float64)     # 流通市值
  - total_shares           (float64)     # 总股本
  - circulating_shares     (float64)     # 流通股本
  - pe_ratio               (float64)     # PE(TTM)
  - pe_ratio_static        (float64)     # PE(静)
  - pb_ratio               (float64)     # 市净率
  - peg_ratio              (float64)     # PEG值
  - pcf_ratio              (float64)     # 市现率
  - ps_ratio               (float64)     # 市销率

列名映射:
  "数据日期"→"date", "当日收盘价"→"close", "当日涨跌幅"→"change_pct",
  "总市值"→"market_cap", "流通市值"→"circulating_market_cap",
  "总股本"→"total_shares", "流通股本"→"circulating_shares",
  "PE(TTM)"→"pe_ratio", "PE(静)"→"pe_ratio_static",
  "市净率"→"pb_ratio", "PEG值"→"peg_ratio",
  "市现率"→"pcf_ratio", "市销率"→"ps_ratio"
```

#### get_financial (table="income")
```
API来源: 东方财富 stock_profit_sheet_by_report_em

字段映射:
  TOTAL_OPERATE_INCOME  → total_revenue          # 营业总收入
  OPERATE_INCOME        → operating_revenue      # 营业收入
  TOTAL_OPERATE_COST    → total_operating_cost   # 营业总成本
  OPERATE_COST          → operating_cost         # 营业成本
  SALE_EXPENSE          → sale_expense           # 销售费用
  MANAGE_EXPENSE        → admin_expense          # 管理费用
  FINANCE_EXPENSE       → financial_expense      # 财务费用
  RESEARCH_EXPENSE      → research_expense       # 研发费用
  OPERATE_PROFIT        → operating_profit       # 营业利润
  TOTAL_PROFIT          → total_profit           # 利润总额
  INCOME_TAX            → income_tax_expense     # 所得税费用
  NETPROFIT             → net_profit             # 净利润
  PARENT_NETPROFIT      → net_profit_parent      # 归母净利润
  DEDUCT_PARENT_NETPROFIT → adjusted_net_profit  # 扣非净利润
  MINORITY_INTEREST     → minority_interest      # 少数股东权益
  BASIC_EPS             → eps                    # 每股收益
  DILUTED_EPS           → diluted_eps            # 稀释每股收益
  ASSET_IMPAIRMENT_LOSS → asset_impairment_loss  # 资产减值损失
  INVEST_INCOME         → invest_income          # 投资收益
  NONBUSINESS_INCOME    → non_operating_income   # 营业外收入
  NONBUSINESS_EXPENSE   → non_operating_expense  # 营业外支出
  INTEREST_EXPENSE      → interest_expense       # 利息支出
  INTEREST_INCOME       → interest_income        # 利息收入
  FAIRVALUE_CHANGE_INCOME → fair_value_change_income # 公允价值变动收益
```

#### get_financial (table="balance")
```
API来源: 东方财富 stock_balance_sheet_by_report_em

字段映射:
  TOTAL_ASSETS             → total_assets                # 总资产
  TOTAL_CURRENT_ASSETS     → total_current_assets        # 流动资产合计
  TOTAL_NONCURRENT_ASSETS  → total_non_current_assets    # 非流动资产合计
  TOTAL_LIABILITIES        → total_liabilities           # 总负债
  TOTAL_CURRENT_LIAB       → current_liabilities         # 流动负债合计
  TOTAL_NONCURRENT_LIAB    → total_non_current_liabilities # 非流动负债合计
  TOTAL_EQUITY             → total_equity                # 股东权益合计
  PARENT_EQUITY_BALANCE    → equity_parent               # 归母权益
  CURRENT_ASSET_BALANCE    → current_assets              # 流动资产
  MONETARYFUNDS            → cash_equivalents            # 货币资金
  NOTE_RECE                → notes_receivable            # 应收票据
  ACCOUNTS_RECE            → accounts_receivable         # 应收账款
  INVENTORY                → inventory                   # 存货
  PREPAYMENT               → prepayments                 # 预付款项
  FIXED_ASSET              → fixed_assets                # 固定资产
  CIP                      → construction_in_progress    # 在建工程
  INTANGIBLE_ASSET         → intangible_assets           # 无形资产
  LONG_LOAN                → long_term_debt              # 长期借款
  SHORT_LOAN               → short_term_loan             # 短期借款
  BOND_PAYABLE             → bonds_payable               # 应付债券
  SHARE_CAPITAL            → total_shares                # 总股本
  CAPITAL_RESERVE          → capital_reserve             # 资本公积
  SURPLUS_RESERVE          → surplus_reserve             # 盈余公积
  UNASSIGN_RPOFIT          → undistributed_profit        # 未分配利润
  OTHER_EQUITY_TOOL        → other_equity_instruments    # 其他权益工具
```

#### get_financial (table="cashflow")
```
API来源: 东方财富 stock_cash_flow_sheet_by_report_em

字段映射:
  NETCASH_OPERATE  → operating_cf          # 经营活动现金流净额
  SALES_SERVICES   → goods_service_cash    # 购买商品接受劳务支付的现金
  NETCASH_INVEST   → investing_cf          # 投资活动现金流净额
  NETCASH_FINANCE  → financing_cf          # 筹资活动现金流净额
  CCE_ADD          → net_increase_cash     # 现金及等价物净增加额
  PAY_STAFF_CASH   → employee_cash         # 支付给职工以及为职工支付的现金
  PAY_ALL_TAX      → tax_cash              # 支付的各项税费
```

#### get_finance_indicators
```
API来源: 东方财富 stock_financial_analysis_indicator_em

字段:
  - date, roe, roa, gross_profit_margin, net_profit_margin
  - debt_to_asset, current_ratio, quick_ratio
  - asset_turnover, inventory_turnover, receivables_turnover
  - eps, eps_kc, eps_diluted, eps_yoy, bps, revenue, net_profit

注意: 百分比字段(roe, roa 等)API返回值是百分比(如15.2)，需除以100转为小数(如0.152)
```

#### get_dividend
```
API来源: 东方财富 stock_history_dividend_detail

字段: date, ex_date, cash_dividend, stock_dividend, stock_split

列名映射:
  "除权除息日"→"date", "派息"/"每股派息"→"cash_dividend",
  "送股"/"送股比例"→"stock_dividend", "转增"/"转增比例"→"stock_split"
```

#### get_index_daily
```
API来源: 东方财富 stock_zh_index_daily_em / 新浪 stock_zh_index_daily

字段: date, open, high, low, close, volume, amount, change_pct
```

#### get_index_valuation
```
API来源: 东方财富 stock_index_pe_lg + stock_index_pb_lg (合并)

字段: date, index_value, pe_static_equal_weight, pe_static, pe_static_median,
      pe_ttm_equal_weight, pe, pe_ttm_median, pb, pb_equal_weight, pb_median
```

#### get_money_flow
```
API来源: 东方财富 stock_individual_fund_flow

字段: date, net_inflow, net_inflow_pct,
      net_inflow_small, net_inflow_small_pct,
      net_inflow_medium, net_inflow_medium_pct,
      net_inflow_large, net_inflow_large_pct,
      net_inflow_super, net_inflow_super_pct
```

#### get_north_money
```
API来源: 东方财富 stock_hsgt_hist_em

字段: date, net_inflow, buy_amount, sell_amount

列名映射:
  "日期"→"date", "当日净流入"/"当日成交净买额"→"net_inflow",
  "当日买入额"/"买入成交额"→"buy_amount",
  "当日卖出额"/"卖出成交额"→"sell_amount"
```

### B.2 因子数据依赖

所有技术因子均使用前复权(qfq)日线行情:

| 因子名 | 数据来源 | 依赖字段 |
|--------|---------|---------|
| ma_5/10/20/60/120 | get_stock_daily (qfq) | close |
| ema_5/10/12/20/26 | get_stock_daily (qfq) | close |
| macd | get_stock_daily (qfq) | close |
| kdj | get_stock_daily (qfq) | high, low, close |
| rsi_6/rsi_14 | get_stock_daily (qfq) | close |
| boll | get_stock_daily (qfq) | close |
| atr | get_stock_daily (qfq) | high, low, close |
| cci_10/15/20/88 | get_stock_daily (qfq) | high, low, close |
| obv | get_stock_daily (qfq) | close, volume (TA-Lib) |
| adx | get_stock_daily (qfq) | high, low, close (TA-Lib) |

资金流因子直接从OHLCV日线行情计算:

| 因子名 | 数据来源 | 依赖字段 |
|--------|---------|---------|
| cmf_20 | get_stock_daily (qfq) | high, low, close, volume |
| force_index | get_stock_daily (qfq) | close, volume |
| vwma_20 | get_stock_daily (qfq) | close, volume |
| obv_slope | get_stock_daily (qfq) | close, volume |
| money_flow_20 | get_stock_daily | amount |

财务因子数据依赖:

| 因子名 | 数据来源 | 依赖字段 |
|--------|---------|---------|
| OperateNetIncome | get_financial(income) | operate_net_income |
| adjusted_profit | get_financial(income) | adjusted_net_profit |
| account_receivable_turnover | get_financial(income+balance) | operating_revenue, accounts_receivable |
| accounts_payable_turnover_days | get_financial(income+balance) | operating_cost, accounts_payable |
| PEG | get_valuation + get_financial(income) | pe_ratio, net_profit_parent |

### B.3 数据源适配器支持矩阵

| 方法 | AKShare | EastMoney | BaoStock | Tushare |
|------|---------|-----------|----------|---------|
| get_stock_daily | ✓ | ✓ | ✓ | ✓ |
| get_valuation | ✓ | ✓(字段较少) | ✓(仅PE/PS) | ✓ |
| get_financial | ✓(3表全) | ✓(3表全) | ✓(仅income) | ✓(3表全) |
| get_finance_indicators | ✓ | ✓ | ✓ | ✓ |
| get_dividend | ✓ | ✓ | ✓ | ✗ |
| get_money_flow | ✓ | ✓(字段名不同) | ✗ | ✗ |
| get_north_money | ✓ | ✓ | ✗ | ✗ |
| get_north_money_holdings | ✓ | ✓ | ✗ | ✗ |
| get_index_daily | ✓ | ✓ | ✓ | ✗ |
| get_index_valuation | ✓ | ✓ | ✗ | ✓ |
| get_bond_yield | ✓ | ✓ | ✗ | ✗ |
| get_analyst_forecast | ✓ | ✓ | ✗ | ✗ |

### B.4 EastMoney vs AKShare money_flow 字段命名差异

| 语义 | AKShare | EastMoney | Schema缓存层 |
|------|---------|-----------|-------------|
| 主力净流入-净额 | net_inflow | net_inflow | net_inflow |
| 主力净流入-净占比 | net_inflow_pct | net_inflow_ratio | net_inflow_pct |
| 超大单净流入-净额 | net_inflow_super | super_large_net_inflow | super_large_net_inflow |
| 大单净流入-净额 | net_inflow_large | large_net_inflow | large_net_inflow |
| 中单净流入-净额 | net_inflow_medium | medium_net_inflow | medium_net_inflow |
| 小单净流入-净额 | net_inflow_small | small_net_inflow | small_net_inflow |

### B.5 分区字段语义约定

| 分区字段 | 语义 | 使用表 |
|---------|------|--------|
| date | 交易日 | stock_daily, index_daily, money_flow等日线表 |
| report_date | 财报报告期 | financial_income, financial_balance, finance_indicators |
| announce_date | 公告日期 | equity_pledge, repurchase, performance_forecast |
| release_date | 限售股解禁日期 | restricted_release |
| survey_date | 机构调研日期 | institutional_research |
| ex_date | 除权除息日期 | dividend, dividend_detail |
| effective_date | 名称变更生效日期 | name_history |
| fetch_date | 元数据获取日期 | stock_info, industry, trading_calendar, concept_list |
| change_date | 股东变动日期 | management_holdings |

