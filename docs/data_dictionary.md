# 数据字典

> 覆盖全部 92 张缓存表，6 个主要数据源（akshare, eastmoney, tushare, baostock, joinquant, efinance）。
>
> 符号说明：✅ 数据源有此字段 | ❌ 数据源不返回此字段 | ⚠️ 有条件/别名 | — 数据源未实现此接口

---

## 一、行情类（Market Data）

### stock_daily（个股日线）
- 主键: symbol, date, adjust
- 存储层: daily, 频率: daily

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| date | date | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| open | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| high | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| low | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| close | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| volume | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | schema 为 float64，field_mapping 定义 int64 |
| amount | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| turnover_rate | float64 | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | TS 需主动调用 daily_basic 接口 |
| adjust | string | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 复权类型: pre/post/none |
| _source | string | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

### stock_weekly（个股周线）
- 主键: symbol, date, adjust
- 存储层: daily, 频率: weekly

| 字段 | 类型 | 数据源 | 备注 |
|------|------|--------|------|
| symbol, date, open, high, low, close, volume, amount, turnover_rate, adjust | 同 daily | 同 daily | 与 stock_daily 完全相同的字段集 |

### stock_monthly（个股月线）
- 主键: symbol, date, adjust

同上，与 stock_daily 完全相同的字段集。

### stock_minute（个股分钟线）
- 主键: symbol, date, time, freq

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | ✅ | — | ✅ | ✅ |
| date | date | ✅ | ✅ | ✅ | — | ✅ | ✅ |
| time | string | ✅ | ✅ | ✅ | — | ✅ | ✅ |
| open | float64 | ✅ | ✅ | ✅ | — | ✅ | ✅ |
| high | float64 | ✅ | ✅ | ✅ | — | ✅ | ✅ |
| low | float64 | ✅ | ✅ | ✅ | — | ✅ | ✅ |
| close | float64 | ✅ | ✅ | ✅ | — | ✅ | ✅ |
| volume | float64 | ✅ | ✅ | ✅ | — | ✅ | ✅ |
| amount | float64 | ✅ | ✅ | ✅ | — | ✅ | ✅ |
| freq | string | ✅ | ✅ | ✅ | — | ✅ | ✅ |

### call_auction（集合竞价）
- 主键: symbol, date, time

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ❌ | ❌ | ❌ | — | ❌ | — | 所有源都不支持 |
| date | date | ❌ | ❌ | ❌ | — | ❌ | — |
| time | string | ❌ | ❌ | ❌ | — | ❌ | — |
| price | float64 | ❌ | ❌ | ❌ | — | ❌ | — |
| volume | float64 | ❌ | ❌ | ❌ | — | ❌ | — |
| amount | float64 | ❌ | ❌ | ❌ | — | ❌ | — |
| bid_volume | float64 | ❌ | ❌ | ❌ | — | ❌ | — |
| ask_volume | float64 | ❌ | ❌ | ❌ | — | ❌ | — |

### index_daily（指数日线）
- 主键: index_code, date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| index_code | string | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| date | date | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| open | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| high | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| low | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| close | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| volume | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| amount | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

### index_weekly / index_monthly（指数周线/月线）
与 index_daily 完全相同字段集。

### index_minute（指数分钟线）
- 主键: index_code, date, time, freq

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| index_code | string | ✅ | ✅ | — | — | — | — |
| date | date | ✅ | ✅ | — | — | — | — |
| time | string | ✅ | ✅ | — | — | — | — |
| open | float64 | ✅ | ✅ | — | — | — | — |
| high | float64 | ✅ | ✅ | — | — | — | — |
| low | float64 | ✅ | ✅ | — | — | — | — |
| close | float64 | ✅ | ✅ | — | — | — | — |
| volume | float64 | ✅ | ✅ | — | — | — | — |
| amount | float64 | ✅ | ✅ | — | — | — | — |
| avg_price | float64 | ✅ | ✅ | — | — | — | — |
| freq | string | ✅ | ✅ | — | — | — | — |

### index_spot（指数实时行情）
- 主键: index_code, date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| index_code | string | ✅ | ✅ | — | — | — | — |
| date | date | ✅ | ✅ | — | — | — | — |
| name | string | ✅ | ✅ | — | — | — | — |
| close | float64 | ✅ | ✅ | — | — | — | — |
| change | float64 | ✅ | ✅ | — | — | — | — |
| change_pct | float64 | ✅ | ✅ | — | — | — | — |
| open | float64 | ✅ | ✅ | — | — | — | — |
| high | float64 | ✅ | ✅ | — | — | — | — |
| low | float64 | ✅ | ✅ | — | — | — | — |
| prev_close | float64 | ✅ | ✅ | — | — | — | — |
| volume | float64 | ✅ | ✅ | — | — | — | — |
| amount | float64 | ✅ | ✅ | — | — | — | — |

### industry_daily（行业日线行情）
- 主键: industry_code, date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| industry_code | string | ✅ | ✅ | — | — | — | — |
| industry_name | string | ✅ | ✅ | — | — | — | — |
| date | date | ✅ | ✅ | — | — | — | — |
| open | float64 | ✅ | ✅ | — | — | — | — |
| high | float64 | ✅ | ✅ | — | — | — | — |
| low | float64 | ✅ | ✅ | — | — | — | — |
| close | float64 | ✅ | ✅ | — | — | — | — |
| volume | float64 | ✅ | ✅ | — | — | — | — |
| amount | float64 | ✅ | ✅ | — | — | — | — |
| change_pct | float64 | ✅ | ✅ | — | — | — | — |

### market_spot（个股实时行情快照）
- 主键: symbol, date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | — | — | — | ✅ |
| date | date | ✅ | ✅ | — | — | — | ✅ |
| close | float64 | ✅ | ✅ | — | — | — | ✅ |
| change_pct | float64 | ✅ | ✅ | — | — | — | ✅ |
| volume | float64 | ✅ | ✅ | — | — | — | ✅ |
| amount | float64 | ✅ | ✅ | — | — | — | ✅ |
| market_cap | float64 | ✅ | ✅ | — | — | — | ✅ | 与 stock_valuation.market_cap 重复 |
| circulating_market_cap | float64 | ✅ | ✅ | — | — | — | ✅ |
| pe_ratio | float64 | ✅ | ✅ | — | — | — | ✅ | 与 stock_valuation.pe_ratio 重复 |
| pb_ratio | float64 | ✅ | ✅ | — | — | — | ✅ | 与 stock_valuation.pb_ratio 重复 |
| turnover_rate | float64 | ✅ | ✅ | — | — | — | ✅ |

---

## 二、估值类（Valuation）

### stock_valuation（个股估值）
- 主键: symbol, date
- 存储层: daily, 频率: daily

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| date | date | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| pe_ratio | float64 | ✅ | ✅ | ✅ | ✅(peTTM) | ✅ | — |
| pb_ratio | float64 | ✅ | ✅ | ✅ | ❌ | ✅ | — | BS 显式设为 NaN（API 不支持） |
| ps_ratio | float64 | ✅ | ✅ | ✅(psTTM) | ✅(psTTM) | ✅ | — |
| pcf_ratio | float64 | ✅ | ✅ | ❌ | ❌ | ✅ | — | TS/BS 不返回 |
| peg_ratio | float64 | ✅ | ❌ | ❌ | ❌ | ❌ | — | 仅 AKShare 有 |
| market_cap | float64 | ✅ | ✅ | ✅(total_mv) | ❌ | ✅ | — | BS 不返回；TS 需 x10000 |
| circulating_market_cap | float64 | ✅ | ✅ | ✅(circ_mv) | ❌ | ✅ | — | BS 不返回 |
| total_shares | float64 | ✅ | ✅ | ❌ | ❌ | ✅ | — |
| circulating_shares | float64 | ✅ | ✅ | ❌ | ❌ | ✅ | — |

### index_valuation（指数估值）
- 主键: index_code, date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| index_code | string | ✅ | ✅ | ✅ | — | ❌ | — |
| date | date | ✅ | ✅ | ✅ | — | ❌ | — |
| pe | float64 | ✅ | ✅ | ✅ | — | ❌ | — |
| pb | float64 | ✅ | ✅ | ✅ | — | ❌ | — |
| dividend_yield | float64 | ✅ | ✅ | ❌ | — | ❌ | — |

### adj_factor（复权因子）
- 主键: symbol, date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| date | date | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| adj_factor | float64 | ✅ | ✅ | ✅ | ✅ | ✅ | — |

---

## 三、资金流类（Money Flow）

### money_flow（个股资金流）
- 主键: symbol, date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | ✅ | — | ✅ | — |
| date | date | ✅ | ✅ | ✅ | — | ✅ | — |
| net_inflow | float64 | ✅ | ✅ | ✅ | — | ✅ | — |
| super_large_net_inflow | float64 | ✅ | ✅ | ✅ | — | ⚠️ | JQ 列名 `net_inflow_super` |
| large_net_inflow | float64 | ✅ | ✅ | ✅ | — | ⚠️ | JQ 列名 `net_inflow_large` |
| medium_net_inflow | float64 | ✅ | ✅ | ✅ | — | ⚠️ | JQ 列名 `net_inflow_medium` |
| small_net_inflow | float64 | ✅ | ✅ | ✅ | — | ⚠️ | JQ 列名 `net_inflow_small` |

### north_money（北向资金）
- 主键: date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ✅ | — | ❌ | — |
| net_inflow | float64 | ✅ | ✅ | ✅ | — | ❌ | — |
| north_net_inflow | float64 | ✅ | ✅ | ❌ | — | ❌ | — | TS 不区分南北 |
| south_net_inflow | float64 | ✅ | ✅ | ❌ | — | ❌ | — | TS 不区分南北 |

### north_holdings（北向持股明细）
- 主键: symbol, date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | ❌ | — | ❌ | — |
| date | date | ✅ | ✅ | ❌ | — | ❌ | — |
| hold_shares | float64 | ✅ | ✅ | ❌ | — | ❌ | — |
| hold_ratio | float64 | ✅ | ✅ | ❌ | — | ❌ | — |
| hold_amount | float64 | ✅ | ✅ | ❌ | — | ❌ | — |
| change_ratio | float64 | ✅ | ❌ | ❌ | — | ❌ | — |

---

## 四、财务类（Financial）

### financial_income（利润表）
- 主键: symbol, report_date, report_type

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | ✅ | ❌ | — | — | BS：Income only，无水表/现表 |
| report_date | date | ✅ | ✅ | ✅ | ❌ | — | — |
| report_type | string | ✅ | ✅ | ✅ | ❌ | — | — |
| operating_revenue | float64 | ✅ | ✅ | ✅(revenue) | ❌ | — | — |
| total_revenue | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| operating_profit | float64 | ✅ | ✅ | ✅(operate_profit) | ❌ | — | — |
| net_profit | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| total_profit | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| income_tax_expense | float64 | ✅ | ✅ | ✅(income_tax) | ❌ | — | — |
| net_profit_parent | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| adjusted_net_profit | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| operating_cost | float64 | ✅ | ✅ | ✅(cost) | ❌ | — | — |
| total_operating_cost | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| sale_expense | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| admin_expense | float64 | ✅ | ✅ | ✅(manage_expense) | ❌ | — | — |
| financial_expense | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| research_expense | float64 | ✅ | ✅ | ✅(rd_expense) | ❌ | — | — |
| eps | float64 | ✅ | ✅ | ✅(basic_eps) | ❌ | — | — |
| diluted_eps | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| interest_expense | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| interest_income | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| non_operating_income | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| non_operating_expense | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| fair_value_change_income | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| invest_income | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| operate_net_income | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| total_shares | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| asset_impairment_loss | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| minority_interest | float64 | ✅ | ✅ | ❌ | ❌ | — | — |

### financial_balance（资产负债表）
- 主键: symbol, report_date, report_type

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | ✅ | ❌ | — | — |
| report_date | date | ✅ | ✅ | ✅ | ❌ | — | — |
| report_type | string | ✅ | ✅ | ✅ | ❌ | — | — |
| total_assets | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| total_current_assets | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| total_non_current_assets | float64 | ✅ | ✅ | ✅(noncurrent_assets) | ❌ | — | — |
| total_liabilities | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| total_current_liabilities | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| total_non_current_liabilities | float64 | ✅ | ✅ | ✅(noncurrent_liabilities) | ❌ | — | — |
| total_equity | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| current_assets | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| current_liabilities | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| equity_parent | float64 | ✅ | ✅ | ✅(parent_equity) | ❌ | — | — |
| total_shares | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| capital_reserve | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| surplus_reserve | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| undistributed_profit | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| cash_equivalents | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| long_term_debt | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| short_term_loan | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| bonds_payable | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| fixed_assets | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| notes_receivable | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| accounts_receivable | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| inventory | float64 | ✅ | ✅ | ✅ | ❌ | — | — |
| prepayments | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| other_equity_instruments | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| construction_in_progress | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| intangible_assets | float64 | ✅ | ✅ | ✅ | ❌ | — | — |

### financial_cashflow（现金流量表）
- 主键: symbol, report_date, report_type

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | ✅ | ❌ | — | — |
| report_date | date | ✅ | ✅ | ✅ | ❌ | — | — |
| report_type | string | ✅ | ✅ | ✅ | ❌ | — | — |
| operating_cf | float64 | ✅ | ✅ | ✅(net_operate_cash_flow) | ❌ | — | — |
| investing_cf | float64 | ✅ | ✅ | ✅(net_invest_cash_flow) | ❌ | — | — |
| financing_cf | float64 | ✅ | ✅ | ✅(net_finance_cash_flow) | ❌ | — | — |
| net_increase_cash | float64 | ✅ | ✅ | ✅(change_in_cash) | ❌ | — | — |
| goods_service_cash | float64 | ✅ | ✅ | ✅(goods_sale_cash) | ❌ | — | — |
| employee_cash | float64 | ✅ | ✅ | ❌ | ❌ | — | — |
| tax_cash | float64 | ✅ | ✅ | ❌ | ❌ | — | — |

### finance_indicators（财务指标）
- 主键: symbol, report_date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| report_date | date | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| roe | float64 | ✅(ROEJQ) | ✅ | ✅ | ✅(roeAvg) | ✅ | — |
| roa | float64 | ✅(ZZCJLL) | ✅ | ✅(roa_avg) | ❌ | ✅ | — |
| gross_profit_margin | float64 | ✅(XSMLL) | ✅ | ✅ | ✅(gpMargin) | ✅ | — |
| net_profit_margin | float64 | ✅(XSJLL) | ✅ | ✅ | ✅(npMargin) | ✅ | — |
| debt_to_asset | float64 | ✅(ZCFZL) | ✅ | ✅ | ✅(liabilityToAsset) | ✅ | — |
| current_ratio | float64 | ✅(LD) | ✅ | ✅ | ✅ | ✅ | — |
| quick_ratio | float64 | ✅(SD) | ✅ | ✅ | ✅ | ✅ | — |
| eps | float64 | ✅(EPSJB) | ✅ | ✅ | ✅(epsTTM) | ✅ | — |
| eps_weighted | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |
| eps_adjusted | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |
| eps_deducted | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |
| eps_kc | float64 | ✅(EPSKCJB) | ✅ | ❌ | ❌ | ❌ | — |
| eps_diluted | float64 | ✅(EPSXS) | ✅ | ❌ | ❌ | ❌ | — |
| eps_yoy | float64 | ✅(EPSJBTZ) | ✅ | ❌ | ❌ | ❌ | — |
| bps | float64 | ✅(NAPS/BPS) | ✅ | ✅ | ❌ | ✅ | — |
| revenue | float64 | ✅ | ✅ | ✅ | ❌ | ✅ | — |
| net_profit | float64 | ✅ | ✅ | ✅ | ❌ | ✅ | — |

### shareholder（股东户数）
- 主键: symbol, report_date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | ❌ | — | ✅ | — |
| report_date | date | ✅ | ✅ | ❌ | — | ✅ | — |
| num_shareholders | float64 | ✅ | ✅ | ❌ | — | ✅ | — |
| num_shareholders_change | float64 | ✅ | ✅ | ❌ | — | ❌ | — |
| num_shareholders_change_pct | float64 | ✅ | ✅ | ❌ | — | ❌ | — |

### analyst_forecast（分析师预测）
- 主键: symbol, report_date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol | string | ✅ | ✅ | ❌ | — | ✅ | — |
| report_date | date | ✅ | ✅ | ❌ | — | ✅ | — |
| eps_mean | float64 | ✅(均值) | ✅ | ❌ | — | ✅(eps_avg) | — |
| num_analysts | int64 | ✅ | ✅ | ❌ | — | ✅(inst_num) | — |

### goodwill（商誉）
- 主键: symbol, report_date

| 字段 | 类型 | 数据源 | 备注 |
|------|------|--------|------|
| symbol | string | 仅 AKShare / EastMoney | TS/BS/JQ 不实现 |
| report_date | date | 同上 |
| goodwill | float64 | 同上 |
| goodwill_impairment | float64 | 同上 |
| net_profit | float64 | 同上 |

---

## 五、宏观类（Macro）

### bond_yield（国债收益率）
- 主键: date

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | — | — | ❌ | — |
| yield_1y | float64 | ❌ | ✅ | — | — | ❌ | — | AK 上游返回 `yield_cn_1y` 但未映射到 schema |
| yield_5y | float64 | ❌ | ✅ | — | — | ❌ | — | 同上 |
| yield_10y | float64 | ✅ | ✅ | — | — | ❌ | — |
| yield_30y | float64 | ❌ | ✅ | — | — | ❌ | — |

### cpi_data（CPI）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| cpi_yoy | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| cpi_mom | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |
| cpi_level | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |

### ppi_data（PPI）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| ppi_yoy | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| ppi_mom | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |

### pmi_index（PMI）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| pmi_manufacturing | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| pmi_non_manufacturing | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |
| pmi_composite | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |

### gdp_data（GDP）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| gdp | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| gdp_yoy | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| gdp_qoq | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |

### foreign_trade（对外贸易）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| export_amount | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| export_yoy | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| import_amount | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| import_yoy | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| trade_balance | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |

### m2_supply（M2 货币供应）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| m2 | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| m2_yoy | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| m1 | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |
| m1_yoy | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |
| m0 | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |

### social_financing（社会融资）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| total_amount | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| total_yoy | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| new_rmb_loans | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |

### shibor_rate（Shibor 利率）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| shibor_overnight | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| shibor_1w ~ shibor_1y | float64 | ✅ | ✅ | 部分 | ❌ | ❌ | — |

### gold_price（黄金价格）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| gold_price_usd | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| gold_price_cny | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| gold_change_pct | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |

### crude_oil（原油价格）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| crude_oil_price | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| crude_oil_change_pct | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |

### currency_exchange_rate（汇率）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| usd_cny | float64 | ✅ | ✅ | ✅ | ❌ | ❌ | — |
| eur_cny | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |
| gbp_cny | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |
| jpy_cny | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |
| hkd_cny | float64 | ✅ | ✅ | ❌ | ❌ | ❌ | — |

### macro_indicator / macro_series（宏观通用宽表）
- 主键: date, indicator

以 `(date, indicator, value)` 三元组形式存储，indicator 取值如 `cpi, ppi, pmi, gdp, m2` 等。

---

## 六、事件类（Trading Events）

### dragon_tiger（龙虎榜）
- 主键: date, symbol, rank

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ❌ | — | — | — |
| symbol | string | ✅ | ✅ | ❌ | — | — | — |
| reason | string | ✅ | ✅ | ❌ | — | — | — |
| buy_amount | float64 | ✅ | ✅ | ❌ | — | — | — |
| sell_amount | float64 | ✅ | ✅ | ❌ | — | — | — |
| net_amount | float64 | ✅ | ✅ | ❌ | — | — | — |
| rank | int64 | ✅ | ✅ | ❌ | — | — | — |

### dragon_tiger_detail（龙虎榜营业部明细）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date, symbol, broker, type, buy_amount, sell_amount, net_amount | 同 dragon_tiger | ✅ | ✅ | ❌ | — | — | — |

### limit_data（涨跌停数据）
- 主键: date, symbol, limit_type

| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ❌ | — | — | — |
| symbol | string | ✅ | ✅ | ❌ | — | — | — |
| limit_type | string | ✅ | ✅ | ❌ | — | — | — |
| limit_times | int64 | ✅ | ✅ | ❌ | — | — | — |
| first_time | string | ✅ | ✅ | ❌ | — | — | — |
| last_time | string | ✅ | ✅ | ❌ | — | — | — |
| open_times | int64 | ✅ | ✅ | ❌ | — | — | — |
| turnover_rate | float64 | ✅ | ✅ | ❌ | — | — | — |
| float_mkt_cap | float64 | ✅ | ✅ | ❌ | — | — | — |

### limit_up_pool（涨停池）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ❌ | — | — | — |
| symbol | string | ✅ | ✅ | ❌ | — | — | — |
| name | string | ✅ | ✅ | ❌ | — | — | — |
| limit_times | int64 | ✅ | ✅ | ❌ | — | — | — |
| first_limit_time | string | ✅ | ✅ | ❌ | — | — | — |
| last_limit_time | string | ✅ | ✅ | ❌ | — | — | — |
| open_times | int64 | ✅ | ✅ | ❌ | — | — | — |
| limit_reason | string | ✅ | ✅ | ❌ | — | — | — |
| turnover_rate | float64 | ✅ | ✅ | ❌ | — | — | — |
| float_mkt_cap | float64 | ✅ | ✅ | ❌ | — | — | — |
| pool_type | string | ✅ | ✅ | ❌ | — | — | — |

### limit_down_pool（跌停池）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date, symbol, name, limit_time, limit_reason, turnover_rate | — | ✅ | ✅ | ❌ | — | — | — |

### block_trade（大宗交易）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| date | date | ✅ | ✅ | ❌ | — | — | — |
| symbol | string | ✅ | ✅ | ❌ | — | — | — |
| price | float64 | ✅ | ✅ | ❌ | — | — | — |
| volume | float64 | ✅ | ✅ | ❌ | — | — | — |
| amount | float64 | ✅ | ✅ | ❌ | — | — | — |
| premium_rate | float64 | ✅ | ✅ | ❌ | — | — | — |
| buyer_broker | string | ✅ | ✅ | ❌ | — | — | — |
| seller_broker | string | ✅ | ✅ | ❌ | — | — | — |

---

## 七、公司事件类（Corporate Events）

### equity_pledge（股权质押）
| 字段 | 类型 | AK/EM | 备注 |
|------|------|-------|------|
| symbol, announce_date, pledgor, pledgee, pledge_shares, pledge_ratio, total_pledge_ratio | float64 | ✅ | TS/BS/JQ 不实现 |

### restricted_release（限售解禁）
| 字段 | 类型 | AK/EM | 备注 |
|------|------|-------|------|
| symbol, release_date, release_shares, release_ratio, release_market_value | float64 | ✅ | TS/BS/JQ 不实现 |

### repurchase（股票回购）
| 字段 | 类型 | AK/EM | 备注 |
|------|------|-------|------|
| symbol, announce_date, repurchase_shares, repurchase_amount, price_low, price_high, status | — | ✅ | TS/BS/JQ 不实现 |

### performance_forecast（业绩预告）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol, announce_date, period, forecast_type | string | ✅ | ✅ | ❌ | ✅ | — | — |
| net_profit_lower, net_profit_upper, change_ratio_lower, change_ratio_upper | float64 | ✅ | ✅ | ❌ | ✅ | — | — |

### performance_express（业绩快报）
| 字段 | 类型 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|------|----|----|----|----|----|----|------|
| symbol, announce_date, period | string | ✅ | ✅ | ❌ | ✅ | — | — |
| operating_revenue, net_profit, eps, roe | float64 | ✅ | ✅ | ❌ | ✅ | — | — |

### institutional_research（机构调研）
| 字段 | 类型 | AK/EM | 备注 |
|------|------|-------|------|
| symbol, survey_date, institution, num_participants, summary | — | ✅ | TS/BS/JQ 不实现 |

---

## 八、股东类（Shareholder）

### top_shareholders（十大股东）
| 字段 | 类型 | AK/EM | TS | BS | JQ | 备注 |
|------|------|-------|----|----|----|------|
| symbol, report_date, rank, shareholder_name, holding_shares, holding_ratio, change, shareholder_type | — | ✅ | ❌ | — | ❌ | TS 有但未实现 |

### top10_float_shareholders（十大流通股东）
同上，少 shareholder_type 字段。

### institution_holdings（机构持仓）
| 字段 | 类型 | AK/EM | TS | BS | JQ | 备注 |
|------|------|-------|----|----|----|------|
| symbol, report_date, institution_code, institution_name, holding_shares, holding_ratio, change | — | ✅ | ❌ | — | ❌ |

### shareholder_changes（股东增减持）
| 字段 | 类型 | AK/EM | 备注 |
|------|------|-------|------|
| symbol, announce_date, shareholder, change_shares, change_ratio, change_reason, after_shares | — | ✅ | TS/BS/JQ 不实现 |

### management_holdings（管理层持股）
> **整表无数据源**。所有 adapter 返回空。

### share_structure（股本结构）
> **整表无数据源**。所有 adapter 返回空。

---

## 九、概念板块类（Concept & Industry）

### concept_list（概念板块列表）
| 字段 | AK/EM | 备注 |
|------|-------|------|
| concept_code, concept_name, stock_count, source, fetch_date | ✅ | TS/BS/JQ 不实现 |

### concept_member（概念板块成分股）
| 字段 | AK/EM | 备注 |
|------|-------|------|
| concept_code, symbol, include_date, fetch_date | ✅ | TS/BS/JQ 不实现 |

### industry（行业分类）
| 字段 | AK(sw) | EM | TS | BS | JQ | 备注 |
|------|--------|----|----|----|----|------|
| symbol, industry_l1, industry_l2, industry_l3, source, fetch_date | ✅ | ✅ | ✅ | ❌ | ✅ |

### st_history（ST 记录）
| 字段 | AK/EM | 备注 |
|------|-------|------|
| symbol, date, st_type, is_st | ✅ | TS/BS/JQ 不实现 |

### name_history（曾用名）
| 字段 | AK/EM | 备注 |
|------|-------|------|
| symbol, effective_date, old_name, new_name, change_reason | ✅ | TS/BS/JQ 不实现 |

---

## 十、基金/ETF/可转债类（Fund & Convertible Bond）

### etf_list（ETF 列表）
| 字段 | AK/EM | 备注 |
|------|-------|------|
| etf_code, name, fund_type, management, custodian, listing_date, fetch_date | ✅ | TS/BS/JQ 不实现；Storage 层 NotImplementedError |

### etf_hist（ETF 日线）
| 字段 | AK/EM | 备注 |
|------|-------|------|
| etf_code, date, open, high, low, close, volume, amount | ✅ | 同上 |

### fund_nav（基金净值）
| 字段 | AK/EM | 备注 |
|------|-------|------|
| fund_code, date, nav, acc_nav, daily_return | ✅ | 同上 |

### convert_bond_list（可转债列表）
| 字段 | AK/EM | 备注 |
|------|-------|------|
| bond_code, bond_name, stock_code, stock_name, listing_date, fetch_date | ✅ | 同上 |

### convert_bond_hist（可转债日线）
| 字段 | AK/EM | 备注 |
|------|-------|------|
| bond_code, date, open, high, low, close, volume, amount, conversion_price, conversion_value, premium_rate | ✅ | 同上 |

### fund_portfolio（基金持仓）
> **整表无数据源**。所有 adapter 和 Storage 都不实现。

### lof_list（LOF 列表）
> **整表无数据源**。同上。

---

## 十一、辅助类（Auxiliary）

### stock_info（股票基本信息）
| 字段 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|----|----|----|----|----|----|------|
| symbol | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| name | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| list_date | ✅ | ✅ | ✅ | ✅ | ✅ | — |

### trading_calendar（交易日历）
| 字段 | 全源 | 备注 |
|------|------|------|
| date, is_trading_day, fetch_date | ✅ 所有源 | |

### ah_premium（AH 股溢价）
| 字段 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|----|----|----|----|----|----|------|
| symbol, date, a_price, h_price, exchange_rate, premium_rate | ✅ | ✅ | ❌ | — | ❌ | — |

### margin_trading（融资融券）
| 字段 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|----|----|----|----|----|----|------|
| symbol, date | ✅ | ✅ | ❌ | — | ✅ | — |
| margin_balance | ✅ | ✅ | ❌ | — | ✅(fin_value) | — |
| margin_buy | ✅ | ✅ | ❌ | — | ✅(fin_buy_value) | — |
| margin_repay | ✅ | ✅ | ❌ | — | ✅(fin_refund_value) | — |
| short_balance | ✅ | ✅ | ❌ | — | ✅(sec_value) | — |
| short_sell | ✅ | ✅ | ❌ | — | ✅(sec_sell_value) | — |

### dividend（分红除权）
| 字段 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|----|----|----|----|----|----|------|
| symbol | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| ex_date | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| cash_dividend | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| stock_dividend | ✅ | ✅ | ✅ | ✅(dividStocksPs) | ✅ | — |
| stock_split | ✅ | ✅ | ✅ | ✅(dividCashStock) | ✅ | — |

### index_components（指数成分股）
| 字段 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|----|----|----|----|----|----|------|
| index_code, date, symbol | ✅ | ✅ | ✅ | — | ✅ | — |

### index_weight（指数权重）
| 字段 | AK | EM | TS | BS | JQ | EF | 备注 |
|------|----|----|----|----|----|----|------|
| index_code, date, symbol, weight | ✅ | ✅ | ❌ | — | — | — |

---

## 十二、其他（无数据源 / 暂缺）

以下表在 schema 中完整定义，但**所有 adapter 全部返回空 DataFrame**：

| 表名 | 字段 | 定义位置 |
|------|------|---------|
| stock_hot_rank | name, hot_rank, hot_score, change_pct | daily.py |
| stock_comment | name, rating, score, market_type, overall_rating | daily.py |
| new_high_low_stat | new_high_count, new_low_count, break_high_count, break_low_count | daily.py |
| below_net_asset_stat | name, close, pb_ratio, change_pct | daily.py |
| market_anomalies | name, time, change_pct, reason, description | daily.py |
| technical_ranking | name, close, change_pct, ranking_type | daily.py |
| peer_comparison | peer_name, indicator_value, peer_indicator_value, industry_avg | daily.py |
| block_deal_summary | total_count, total_amount, total_volume | daily.py |
| esg_rating | esg_score, esg_rating, env_score, social_score, gov_score | daily.py |
| dividend_plan | name, dividend_plan, cash_dividend, stock_dividend, ex_date, record_date | event.py |
| management_holdings | position, change_shares, change_ratio, change_reason | event.py |
| share_structure | share_type, share_count, share_ratio | event.py |
| news_sources | name, column_name, type, interval, home_url, title, desc | meta.py |
| news_data | title, url, mobile_url, pub_date, extra | meta.py |

---

## 附：类型定义

> `core/field_mapping.py` 中定义的规范字段类型与 schema 实际类型的差异。

| 字段 | field_mapping 类型 | schema 类型 | 备注 |
|------|-------------------|-------------|------|
| date | datetime | date | ✅ 兼容 |
| open, high, low, close, amount | float64 | float64 | ✅ 一致 |
| volume | **int64** | **float64** | ❌ 不一致 |

