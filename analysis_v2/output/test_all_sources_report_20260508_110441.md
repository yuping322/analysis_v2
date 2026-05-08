# 数据源接口测试报告

**测试时间**: 2026-05-08 10:28:47
**测试接口数**: 68
**测试数据源数**: 6

## 一、按数据源统计

| 数据源 | OK | EMPTY | NOT_IMPL | API_ERROR | NETWORK | TOKEN | TIMEOUT | 总计 |
|--------|-----|-------|----------|-----------|---------|-------|---------|------|
| AKShare | 39 | 29 | 0 | 0 | 0 | 0 | 0 | 68 |
| BaoStock | 0 | 36 | 32 | 0 | 0 | 0 | 0 | 68 |
| EFinance | 3 | 2 | 63 | 0 | 0 | 0 | 0 | 68 |
| EastMoney | 43 | 24 | 1 | 0 | 0 | 0 | 0 | 68 |
| Lixinger | 26 | 42 | 0 | 0 | 0 | 0 | 0 | 68 |
| Tushare | 6 | 62 | 0 | 0 | 0 | 0 | 0 | 68 |

## 二、接口详细结果

| 接口 |AKShare | BaoStock | EFinance | EastMoney | Lixinger | Tushare |
|---|---|---|---|---|---|---|
| get_ah_premium | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_analyst_forecast | ✅3r/6c | 🚫 N/I | 🚫 N/I | ✅3r/6c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_block_deal | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_block_deal_summary | ✅4549r/9c | 🚫 N/I | 🚫 N/I | ✅4549r/9c | ✅103r/7c | ⚠️ EMPTY |
| get_bond_yield | ✅9250r/12c | 🚫 N/I | 🚫 N/I | ✅9250r/12c | ✅3390r/6c | ⚠️ EMPTY |
| get_call_auction | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_concept_constituents | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_concept_list | ✅486r/12c | ⚠️ EMPTY | 🚫 N/I | ✅486r/12c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_convert_bond_hist | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY |
| get_convert_bond_list | ✅30r/23c | 🚫 N/I | 🚫 N/I | ✅30r/23c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_cpi_data | ✅219r/12c | ⚠️ EMPTY | 🚫 N/I | ✅219r/12c | ✅120r/1c | ⚠️ EMPTY |
| get_crude_oil | ✅319r/4c | ⚠️ EMPTY | 🚫 N/I | ✅319r/4c | ✅2564r/3c | ⚠️ EMPTY |
| get_currency_exchange_rate | ✅180r/5c | 🚫 N/I | 🚫 N/I | ✅180r/5c | ✅242r/6c | ⚠️ EMPTY |
| get_dividend | ✅28r/4c | ⚠️ EMPTY | 🚫 N/I | ✅28r/4c | ⚠️ EMPTY | ✅51r/13c |
| get_dragon_tiger_list | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ✅72r/21c | ✅560r/7c | ⚠️ EMPTY |
| get_dragon_tiger_summary | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_equity_pledge | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_etf_hist | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ✅1535r/10c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_etf_list | ✅382r/13c | ⚠️ EMPTY | 🚫 N/I | ✅382r/13c | ✅500r/9c | ⚠️ EMPTY |
| get_finance_indicators | ✅121r/15c | ⚠️ EMPTY | 🚫 N/I | ✅45r/14c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_financial | ✅121r/14c | ⚠️ EMPTY | 🚫 N/I | ✅122r/103c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_foreign_trade | ✅565r/5c | 🚫 N/I | 🚫 N/I | ✅565r/5c | ✅119r/6c | ⚠️ EMPTY |
| get_fund_nav | ✅5915r/3c | 🚫 N/I | 🚫 N/I | ✅5915r/3c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_fund_portfolio | ✅369r/7c | 🚫 N/I | 🚫 N/I | ✅369r/7c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_gdp | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ✅40r/1c | ⚠️ EMPTY |
| get_gold_price | ✅2440r/2c | ⚠️ EMPTY | 🚫 N/I | ✅2440r/2c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_goodwill_data | ✅2615r/10c | 🚫 N/I | 🚫 N/I | ✅2615r/9c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_index_components | ✅280r/0c | ⚠️ EMPTY | 🚫 N/I | ✅300r/0c | ✅300r/0c | ⚠️ EMPTY |
| get_index_daily | ⚠️ EMPTY | ⚠️ EMPTY | ✅10r/10c | ⚠️ EMPTY | ✅10r/7c | ⚠️ EMPTY |
| get_index_valuation | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ✅1r/3c | ⚠️ EMPTY |
| get_industry_classification | ✅1r/4c | ⚠️ EMPTY | 🚫 N/I | ✅1r/4c | ✅1r/4c | ⚠️ EMPTY |
| get_industry_daily | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ✅4000r/14c |
| get_industry_list | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_institution_holdings | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ✅2r/3c | ✅23362r/9c | ⚠️ EMPTY |
| get_institutional_research | ✅10r/11c | ⚠️ EMPTY | 🚫 N/I | ✅10r/11c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_limit_down_pool | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_limit_list | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_limit_stats | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ✅100r/16c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_limit_up_pool | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_lof_list | ✅390r/14c | 🚫 N/I | 🚫 N/I | ✅390r/14c | ✅500r/9c | ⚠️ EMPTY |
| get_m2_supply | ✅219r/9c | ⚠️ EMPTY | 🚫 N/I | ✅219r/9c | ✅119r/1c | ⚠️ EMPTY |
| get_macro_indicator | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ✅40r/1c | ⚠️ EMPTY |
| get_macro_series | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_margin_trading | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ✅54r/11c | ⚠️ EMPTY |
| get_market_spot | ⚠️ EMPTY | 🚫 N/I | ✅5850r/8c | ⚠️ EMPTY | ⚠️ EMPTY | ✅5329r/11c |
| get_money_flow | ✅120r/5c | 🚫 N/I | 🚫 N/I | ✅120r/12c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_name_history | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_north_money | ✅2663r/3c | 🚫 N/I | 🚫 N/I | ✅2663r/12c | ✅4r/2c | ⚠️ EMPTY |
| get_north_money_holdings | ✅1723r/8c | 🚫 N/I | 🚫 N/I | ✅1723r/8c | ⚠️ EMPTY | ✅2254r/6c |
| get_performance_express | ✅1655r/16c | ⚠️ EMPTY | 🚫 N/I | ✅1r/16c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_performance_forecast | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_pmi_index | ✅220r/4c | ⚠️ EMPTY | 🚫 N/I | ✅220r/4c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_ppi_data | ✅243r/3c | ⚠️ EMPTY | 🚫 N/I | ✅243r/3c | ✅120r/1c | ⚠️ EMPTY |
| get_repurchase_data | ✅5090r/18c | ⚠️ EMPTY | 🚫 N/I | ✅5090r/18c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_restricted_release | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ✅10r/12c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_shareholder_changes | ✅20r/7c | 🚫 N/I | 🚫 N/I | ✅20r/10c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_shareholder_data | ✅67r/14c | 🚫 N/I | 🚫 N/I | ✅67r/14c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_shibor_rate | ✅2275r/16c | ⚠️ EMPTY | 🚫 N/I | ✅2275r/16c | ✅2490r/9c | ⚠️ EMPTY |
| get_social_financing | ✅219r/6c | 🚫 N/I | 🚫 N/I | ✅219r/5c | ✅119r/9c | ⚠️ EMPTY |
| get_st_stocks | ✅266r/0c | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_stock_daily | ✅10r/6c | ⚠️ EMPTY | ✅10r/10c | ✅10r/11c | ⚠️ EMPTY | ✅10r/10c |
| get_stock_industry | ✅1r/0c | ⚠️ EMPTY | 🚫 N/I | ✅1r/0c | ✅3r/0c | ⚠️ EMPTY |
| get_stock_info | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ✅5r/0c |
| get_stock_minute | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ✅1970r/6c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_top10_float_shareholders | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ✅890r/9c | ⚠️ EMPTY |
| get_top_shareholders | ✅11r/13c | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_trading_calendar | ✅5025r/0c | ⚠️ EMPTY | 🚫 N/I | ✅5025r/0c | ✅242r/0c | ⚠️ EMPTY |
| get_valuation | ✅2021r/12c | ⚠️ EMPTY | 🚫 N/I | ✅2021r/6c | ✅1r/7c | ⚠️ EMPTY |
