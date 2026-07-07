# 数据字典

> 自动从 schema 定义生成，共 108 张表。
> 运行 `analysis-v2 schema dictionary` 重新生成。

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

---

## 宏观类（Macro）

### bond_yield
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| yield_cn_2y | float64 |  |
| yield_cn_5y | float64 |  |
| yield_cn_10y | float64 |  |
| yield_cn_30y | float64 |  |
| yield_cn_spread_10_2 | float64 |  |
| cn_gdp_yoy | float64 |  |
| yield_us_2y | float64 |  |
| yield_us_5y | float64 |  |
| yield_us_10y | float64 |  |
| yield_us_30y | float64 |  |
| yield_us_spread_10_2 | float64 |  |
| us_gdp_yoy | float64 |  |
| _source | string | 数据来源标识 |

### cpi_data
- 主键: date
- 存储层: daily, 频率: monthly

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| cpi_yoy | float64 |  |
| cpi_mom | float64 |  |
| cpi_level | float64 |  |
| _source | string | 数据来源标识 |

### crude_oil
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| crude_oil_price | float64 |  |
| crude_oil_change_pct | float64 |  |
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

### foreign_trade
- 主键: date
- 存储层: daily, 频率: monthly

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| export_amount | float64 |  |
| export_yoy | float64 |  |
| import_amount | float64 |  |
| import_yoy | float64 |  |
| trade_balance | float64 |  |
| _source | string | 数据来源标识 |

### gdp_data
- 主键: date
- 存储层: daily, 频率: quarterly

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| gdp | float64 |  |
| gdp_yoy | float64 |  |
| gdp_qoq | float64 |  |
| _source | string | 数据来源标识 |

### gold_price
- 主键: date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| gold_price_usd | float64 |  |
| gold_price_cny | float64 |  |
| gold_change_pct | float64 |  |
| _source | string | 数据来源标识 |

### m2_supply
- 主键: date
- 存储层: daily, 频率: monthly

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| m2 | float64 |  |
| m2_yoy | float64 |  |
| m1 | float64 |  |
| m1_yoy | float64 |  |
| m0 | float64 |  |
| _source | string | 数据来源标识 |

### macro_indicator
- 主键: date, indicator
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| indicator | string |  |
| value | float64 |  |
| _source | string | 数据来源标识 |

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
- 存储层: daily, 频率: monthly

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| pmi_manufacturing | float64 |  |
| pmi_non_manufacturing | float64 |  |
| pmi_composite | float64 |  |
| _source | string | 数据来源标识 |

### ppi_data
- 主键: date
- 存储层: daily, 频率: monthly

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| ppi_yoy | float64 |  |
| ppi_mom | float64 |  |
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

### social_financing
- 主键: date
- 存储层: daily, 频率: monthly

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| total_amount | float64 |  |
| total_yoy | float64 |  |
| new_rmb_loans | float64 |  |
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

### st_history
- 主键: symbol, date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| date | date |  |
| st_type | string |  |
| is_st | bool |  |
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

### lof_list
- 主键: lof_code, fetch_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| lof_code | string |  |
| name | string |  |
| listing_date | date |  |
| fetch_date | date |  |
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

### index_components
- 主键: index_code, date, symbol
- 存储层: snapshot, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| index_code | string |  |
| date | date |  |
| symbol | string |  |
| _source | string | 数据来源标识 |

### index_weight
- 主键: index_code, date, symbol
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| index_code | string |  |
| date | date |  |
| symbol | string |  |
| weight | float64 |  |
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

### stock_info
- 主键: symbol, fetch_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| symbol | string |  |
| name | string |  |
| list_date | date |  |
| fetch_date | date |  |
| _source | string | 数据来源标识 |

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
| _source | string | 数据来源标识 |

---

## 其他

### commodity_futures_daily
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
| open_interest | float64 |  |
| _source | string | 数据来源标识 |

### concept_sentiment
- 主键: concept, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| concept | string |  |
| date | date |  |
| mention_count | int64 |  |
| heat_ratio | float64 |  |
| related_stocks | string |  |
| stock_count | int64 |  |
| sentiment_mean | float64 |  |
| _source | string | 数据来源标识 |

### fund_list
- 主键: fund_code, fetch_date
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| fund_code | string |  |
| name | string |  |
| fund_type | string |  |
| management | string |  |
| custodian | string |  |
| issue_date | date |  |
| found_date | date |  |
| invest_type | string |  |
| fetch_date | date |  |
| _source | string | 数据来源标识 |

### industry_news_sentiment
- 主键: industry, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| industry | string |  |
| date | date |  |
| stock_count | int64 |  |
| coverage_ratio | float64 |  |
| sentiment_mean | float64 |  |
| sentiment_std | float64 |  |
| news_volume_total | int64 |  |
| positive_ratio | float64 |  |
| sentiment_zscore_mean | float64 |  |
| top_stocks | string |  |
| bottom_stocks | string |  |
| _source | string | 数据来源标识 |

### stock_hot_rank
- 主键: symbol, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | 备注 |
|------|------|------|
| date | date |  |
| hot_rank | int64 |  |
| symbol | string |  |
| stock_name | string |  |
| price | float64 |  |
| change | float64 |  |
| change_pct | float64 |  |

### theme_meta
- 主键: name
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| name | string |  |
| description | string |  |
| keywords | string |  |
| source | string |  |

### theme_stock
- 主键: theme_name, symbol
- 存储层: meta, 频率: none

| 字段 | 类型 | 备注 |
|------|------|------|
| theme_name | string |  |
| symbol | string |  |
| weight | float64 |  |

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