# Schema 字段分析报告（动态生成）

> Status: generated | 由 scripts/generate_schema_report.py 生成，不要手工编辑

生成时间: 2026-05-15 10:24:02

总表数: 112
总字段名（去重）: 470

---

## A. 跨表重复字段

### A1. OHLCV 基础行情字段

| 字段 | 出现表数 | 出现表 |
|------|---------|--------|
| **amount** | 15 | stock_daily, index_daily, market_spot, block_trade, industry_daily, stock_minute, call_auction, index_minute, etf_hist, convert_bond_hist, stock_weekly, stock_monthly, index_weekly, index_monthly, index_spot |
| **close** | 16 | stock_daily, index_daily, market_spot, block_trade, industry_daily, below_net_asset_stat, stock_minute, index_minute, technical_ranking, etf_hist, convert_bond_hist, stock_weekly, stock_monthly, index_weekly, index_monthly, index_spot |
| **high** | 12 | stock_daily, index_daily, industry_daily, stock_minute, index_minute, etf_hist, convert_bond_hist, stock_weekly, stock_monthly, index_weekly, index_monthly, index_spot |
| **low** | 12 | stock_daily, index_daily, industry_daily, stock_minute, index_minute, etf_hist, convert_bond_hist, stock_weekly, stock_monthly, index_weekly, index_monthly, index_spot |
| **open** | 12 | stock_daily, index_daily, industry_daily, stock_minute, index_minute, etf_hist, convert_bond_hist, stock_weekly, stock_monthly, index_weekly, index_monthly, index_spot |
| **volume** | 15 | stock_daily, index_daily, market_spot, block_trade, industry_daily, stock_minute, call_auction, index_minute, etf_hist, convert_bond_hist, stock_weekly, stock_monthly, index_weekly, index_monthly, index_spot |

**判定**: ✅ 正常，按不同标的和频率自然出现。

### A2. 估值/市值字段（跨表冗余）

| 字段 | 出现表数 | 出现表 |
|------|---------|--------|
| **circulating_market_cap** | 2 | stock_valuation, market_spot |
| **dv_ratio** | 2 | stock_valuation, daily_basic |
| **dv_ttm** | 2 | stock_valuation, daily_basic |
| **market_cap** | 2 | stock_valuation, market_spot |
| **pb_ratio** | 3 | stock_valuation, market_spot, below_net_asset_stat |
| **pcf_ratio** | 1 | stock_valuation |
| **pe_ratio** | 2 | stock_valuation, market_spot |
| **peg_ratio** | 1 | stock_valuation |
| **ps_ratio** | 1 | stock_valuation |
| **total_shares** | 5 | stock_valuation, stock_pledge_detail, financial_income, financial_balance, balance_detailed |
| **turnover_rate** | 9 | stock_daily, market_spot, limit_data, limit_up_pool, limit_down_pool, daily_basic, index_daily_basic, stock_weekly, stock_monthly |

### A3. 财务字段同名不同口径

| 字段 | 出现表 |
|------|--------|
| **eps** | performance_express(float64), finance_indicators(float64), financial_income(float64), fina_indicator(float64), income_detailed(float64) |
| **net_profit** | performance_express(float64), finance_indicators(float64), financial_income(float64), goodwill(float64), income_detailed(float64) |
| **revenue** | revenue_composition(float64), finance_indicators(float64) |
| **roe** | performance_express(float64), finance_indicators(float64), fina_indicator(float64) |

### A4. 字段命名不一致

- **_source vs source**:
  - `source` → esg_rating, industry, concept_list, stock_news, news_flash, interactive_qa
  - `_source` → stock_daily, stock_valuation, index_daily, money_flow, north_money, limit_data, dragon_tiger, limit_up_pool
- **first_time vs first_limit_time**:
  - `first_limit_time` → limit_up_pool
  - `first_time` → limit_data
- **last_time vs last_limit_time**:
  - `last_limit_time` → limit_up_pool
  - `last_time` → limit_data
- **market_cap vs total_mv**:
  - `total_mv` → daily_basic, index_daily_basic
  - `market_cap` → stock_valuation, market_spot
- **circulating_market_cap vs circ_mv vs float_mkt_cap**:
  - `circulating_market_cap` → stock_valuation, market_spot
  - `circ_mv` → daily_basic
  - `float_mkt_cap` → limit_data, limit_up_pool
- **net_inflow_super vs super_large_net_inflow**:
  - `super_large_net_inflow` → money_flow
- **net_inflow_large vs large_net_inflow**:
  - `large_net_inflow` → money_flow
- **hold_shares vs holding_shares**:
  - `holding_shares` → top_shareholders, institution_holdings, top10_float_shareholders
  - `hold_shares` → north_holdings
- **hold_ratio vs holding_ratio**:
  - `hold_ratio` → north_holdings
  - `holding_ratio` → top_shareholders, institution_holdings, top10_float_shareholders

### A5. 相同字段名、不同实体含义

| 字段 | 出现表 |
|------|--------|
| **name** | stock_info, etf_list, limit_up_pool, stock_comment, esg_rating, industry, block_trade, news_sources, lof_list, convert_bond_list |
| **change** | index_spot, top_shareholders, stock_daily |
| **holding_shares** | top_shareholders, fund_portfolio |
| **premium_rate** | block_trade, ah_premium, convert_bond_hist |

## B. 无数据源表（DEPRECATED - 所有 adapter 返回空 DataFrame）

共 **13** 张表：

| # | 表名 | 字段数 | 定义位置 |
|---|------|--------|---------|
| 1 | **below_net_asset_stat** | 6 | daily.py |
| 2 | **call_auction** | 8 | daily.py |
| 3 | **dividend_plan** | 8 | event.py |
| 4 | **esg_rating** | 9 | daily.py |
| 5 | **management_holdings** | 7 | event.py |
| 6 | **market_anomalies** | 7 | daily.py |
| 7 | **new_high_low_stat** | 5 | daily.py |
| 8 | **news_data** | 7 | meta.py |
| 9 | **peer_comparison** | 8 | daily.py |
| 10 | **share_structure** | 5 | event.py |
| 11 | **stock_comment** | 7 | daily.py |
| 12 | **stock_hot_rank** | 6 | daily.py |
| 13 | **technical_ranking** | 6 | daily.py |

## C. 类型不一致

### C1. 跨表类型不一致

✅ 所有字段在不同表中类型一致。

### C2. FIELD_TYPES vs Schema 类型不一致

`field_mapping.py:FIELD_TYPES` 中定义的类型与 schema 定义不一致：

✅ 完全一致。

## D. 列名别名与适配器映射

详见 `normalizers.py` 中的 `_ADAPTER_ALIASES`：

| 别名映射 | 说明 |
|---------|------|
| `hold_shares → holding_shares` | north_holdings → top_shareholders/institution_holdings |
| `hold_ratio → holding_ratio` | north_holdings → top_shareholders/institution_holdings |
| `net_inflow_super → super_large_net_inflow` | money_flow schema 名为 super_large_net_inflow |
| `net_inflow_large → large_net_inflow` | 同上 |
| `net_inflow_medium → medium_net_inflow` | 同上 |
| `net_inflow_small → small_net_inflow` | 同上 |
| `vol → volume` | 部分数据源返回 vol |
| `first_limit_time → first_time` | limit_up_pool → limit_data |
| `last_limit_time → last_time` | limit_up_pool → limit_data |

## E. 统计摘要

| 指标 | 数值 |
|------|------|
| 总表数 | 112 |
| 总字段名（去重） | 470 |
| 正常跨表重复字段（OHLCV为主） | ~6 |
| 命名不一致 | 9 处 |
| 类型不一致 | 0 处 |
| 整表无数据源 | 13 张（89 个字段） |

---

## F. 洞察与建议

### F1. 最高跨表重复字段（非OHLCV）

| 字段 | 出现次数 | 出现表 |
|------|---------|--------|
| **report_date** | 17 | revenue_composition, audit_opinion, disclosure_date, finance_indicators, financial_income, financial_balance, financial_cashflow, shareholder, analyst_forecast, goodwill, top_shareholders, institution_holdings, top10_float_shareholders, fina_indicator, income_detailed, balance_detailed, cashflow_detailed |
| **name** | 15 | block_trade, stock_hot_rank, stock_comment, esg_rating, below_net_asset_stat, limit_up_pool, limit_down_pool, market_anomalies, technical_ranking, dividend_plan, stock_info, etf_list, lof_list, news_sources, index_spot |
| **fetch_date** | 11 | esg_rating, share_structure, stock_info, industry, trading_calendar, concept_list, concept_member, etf_list, convert_bond_list, lof_list, news_sources |
| **change_pct** | 10 | stock_daily, market_spot, block_trade, industry_daily, stock_hot_rank, below_net_asset_stat, market_anomalies, technical_ranking, convert_bond_hist, index_spot |
| **turnover_rate** | 9 | stock_daily, market_spot, limit_data, limit_up_pool, limit_down_pool, daily_basic, index_daily_basic, stock_weekly, stock_monthly |
| **index_code** | 9 | index_daily, index_valuation, index_minute, index_weight, index_daily_basic, index_weekly, index_monthly, index_components, index_spot |
| **announce_date** | 9 | equity_pledge, repurchase, performance_forecast, performance_express, shareholder_changes, dividend_plan, stock_pledge_detail, major_contract, stock_announcement |
| **_source** | 8 | stock_daily, stock_valuation, index_daily, money_flow, north_money, limit_data, dragon_tiger, limit_up_pool |
| **change** | 6 | stock_daily, convert_bond_hist, top_shareholders, institution_holdings, top10_float_shareholders, index_spot |
| **source** | 6 | esg_rating, industry, concept_list, stock_news, news_flash, interactive_qa |
| **title** | 6 | news_data, stock_news, news_flash, analyst_report, stock_announcement, policy_news |
| **total_shares** | 5 | stock_valuation, stock_pledge_detail, financial_income, financial_balance, balance_detailed |
| **net_profit** | 5 | performance_express, finance_indicators, financial_income, goodwill, income_detailed |
| **eps** | 5 | performance_express, finance_indicators, financial_income, fina_indicator, income_detailed |
| **url** | 5 | news_data, stock_news, analyst_report, stock_announcement, policy_news |

### F2b. 可能有数据但缺少适配器实现的表

这些表的 provider_method 不在任何非 mock 适配器中实现（可能仅依赖 storage 回读）：

- **balance_detailed** (`get_balance_detailed`) — quarterly.py
- **cashflow_detailed** (`get_cashflow_detailed`) — quarterly.py
- **daily_basic** (`get_daily_basic`) — daily.py
- **dividend_detail** (`get_dividend_detail`) — event.py
- **fina_indicator** (`get_fina_indicator`) — quarterly.py
- **income_detailed** (`get_income_detailed`) — quarterly.py
- **index_daily_basic** (`get_index_daily_basic`) — daily.py
- **stk_limit_price** (`get_limit_price`) — daily.py
- **stock_pledge_detail** (`get_pledge_detail`) — event.py
- **stock_suspend** (`get_stock_suspend`) — daily.py

### F3. 建议统一的命名

- _source vs source
- first_time vs first_limit_time
- last_time vs last_limit_time
- market_cap vs total_mv
- circulating_market_cap vs circ_mv vs float_mkt_cap
- net_inflow_super vs super_large_net_inflow
- net_inflow_large vs large_net_inflow
- hold_shares vs holding_shares
- hold_ratio vs holding_ratio
