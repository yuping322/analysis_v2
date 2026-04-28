# 数据源接口测试报告

**测试时间**: 2026-04-28 13:58:58
**测试接口数**: 70
**测试数据源数**: 6

## 一、按数据源统计

| 数据源 | OK | EMPTY | NOT_IMPL | API_ERROR | NETWORK | TOKEN | TIMEOUT | 总计 |
|--------|-----|-------|----------|-----------|---------|-------|---------|------|
| AKShare | 40 | 30 | 0 | 0 | 0 | 0 | 0 | 70 |
| BaoStock | 2 | 48 | 20 | 0 | 0 | 0 | 0 | 70 |
| EFinance | 2 | 5 | 63 | 0 | 0 | 0 | 0 | 70 |
| EastMoney | 40 | 29 | 1 | 0 | 0 | 0 | 0 | 70 |
| Lixinger | 37 | 33 | 0 | 0 | 0 | 0 | 0 | 70 |
| Tushare | 6 | 64 | 0 | 0 | 0 | 0 | 0 | 70 |

## 二、接口详细结果

| 接口 |AKShare | BaoStock | EFinance | EastMoney | Lixinger | Tushare |
|---|---|---|---|---|---|---|
| get_ah_premium | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_analyst_forecast | ✅3r/6c | 🚫 N/I | 🚫 N/I | ✅3r/6c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_block_deal | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_block_deal_summary | ✅4544r/9c | ⚠️ EMPTY | 🚫 N/I | ✅4544r/9c | ✅103r/7c | ⚠️ EMPTY |
| get_bond_yield | ✅9242r/12c | 🚫 N/I | 🚫 N/I | ✅9242r/12c | ✅3397r/6c | ⚠️ EMPTY |
| get_call_auction | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_concept_constituents | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_concept_list | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_convert_bond_hist | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY |
| get_convert_bond_list | ✅30r/23c | ⚠️ EMPTY | 🚫 N/I | ✅30r/23c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_cpi_data | ✅219r/12c | ⚠️ EMPTY | 🚫 N/I | ✅219r/12c | ✅120r/1c | ⚠️ EMPTY |
| get_crude_oil | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ✅2561r/3c | ⚠️ EMPTY |
| get_currency_exchange_rate | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ✅244r/6c | ⚠️ EMPTY |
| get_dividend | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ✅28r/4c | ✅20r/13c | ✅51r/13c |
| get_dragon_tiger_list | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ✅72r/20c | ✅560r/7c | ⚠️ EMPTY |
| get_dragon_tiger_summary | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_equity_pledge | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_etf_hist | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_etf_list | ✅382r/13c | ⚠️ EMPTY | 🚫 N/I | ✅360r/13c | ✅500r/9c | ⚠️ EMPTY |
| get_finance_indicators | ✅121r/10c | ⚠️ EMPTY | 🚫 N/I | ✅45r/10c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_financial | ✅121r/14c | ⚠️ EMPTY | 🚫 N/I | ✅122r/97c | ✅1r/9c | ⚠️ EMPTY |
| get_foreign_trade | ✅565r/5c | 🚫 N/I | 🚫 N/I | ✅565r/5c | ✅120r/6c | ⚠️ EMPTY |
| get_fund_nav | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_fund_portfolio | ✅369r/7c | ⚠️ EMPTY | 🚫 N/I | ✅369r/7c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_gdp | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ✅39r/1c | ⚠️ EMPTY |
| get_gold_price | ✅219r/7c | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ✅2408r/2c | ⚠️ EMPTY |
| get_goodwill_data | ✅2615r/10c | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_index_components | ✅280r/0c | ⚠️ EMPTY | 🚫 N/I | ✅300r/0c | ✅300r/0c | ⚠️ EMPTY |
| get_index_daily | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ✅10r/5c | ✅10r/7c | ⚠️ EMPTY |
| get_index_valuation | ✅5114r/11c | 🚫 N/I | 🚫 N/I | ✅5114r/2c | ✅1r/3c | ⚠️ EMPTY |
| get_industry_classification | ✅1r/4c | ⚠️ EMPTY | 🚫 N/I | ✅1r/4c | ✅1r/4c | ⚠️ EMPTY |
| get_industry_daily | ✅1529r/6c | 🚫 N/I | 🚫 N/I | ✅1529r/6c | ⚠️ EMPTY | ✅4000r/14c |
| get_industry_list | ✅90r/0c | 🚫 N/I | 🚫 N/I | ✅90r/0c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_institution_holdings | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ✅10r/7c | ✅23362r/9c | ⚠️ EMPTY |
| get_institutional_research | ✅10r/11c | ⚠️ EMPTY | 🚫 N/I | ✅10r/11c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_limit_down_pool | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_limit_list | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_limit_stats | ✅64r/16c | ⚠️ EMPTY | 🚫 N/I | ✅64r/16c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_limit_up_pool | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_lof_list | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ✅500r/9c | ⚠️ EMPTY |
| get_m2_supply | ✅219r/9c | ⚠️ EMPTY | 🚫 N/I | ✅219r/9c | ✅120r/1c | ⚠️ EMPTY |
| get_macro_indicator | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ✅39r/1c | ⚠️ EMPTY |
| get_macro_series | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_margin_trading | ✅18r/6c | 🚫 N/I | 🚫 N/I | ✅19r/6c | ✅56r/11c | ⚠️ EMPTY |
| get_market_spot | ✅5509r/13c | 🚫 N/I | ⚠️ EMPTY | ✅5509r/13c | ⚠️ EMPTY | ✅5329r/11c |
| get_money_flow | ✅120r/5c | 🚫 N/I | 🚫 N/I | ✅120r/12c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_name_history | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_north_money | ✅2658r/3c | 🚫 N/I | 🚫 N/I | ✅2658r/12c | ✅4r/2c | ⚠️ EMPTY |
| get_north_money_holdings | ✅1723r/8c | 🚫 N/I | 🚫 N/I | ✅1723r/8c | ⚠️ EMPTY | ✅2254r/6c |
| get_performance_express | ✅1655r/16c | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ✅1056r/4c | ⚠️ EMPTY |
| get_performance_forecast | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ✅1056r/4c | ⚠️ EMPTY |
| get_pmi_index | ✅219r/4c | ⚠️ EMPTY | 🚫 N/I | ✅219r/4c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_ppi_data | ✅243r/3c | ⚠️ EMPTY | 🚫 N/I | ✅243r/3c | ✅120r/1c | ⚠️ EMPTY |
| get_repurchase_data | ✅5072r/18c | ⚠️ EMPTY | 🚫 N/I | ✅5072r/18c | ✅1056r/4c | ⚠️ EMPTY |
| get_restricted_release | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_shareholder_changes | ✅20r/7c | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_shareholder_data | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ✅5r/4c | ⚠️ EMPTY |
| get_shibor_rate | ✅2271r/16c | ⚠️ EMPTY | 🚫 N/I | ✅2271r/16c | ✅2491r/9c | ⚠️ EMPTY |
| get_social_financing | ✅219r/6c | 🚫 N/I | 🚫 N/I | ✅219r/5c | ✅119r/10c | ⚠️ EMPTY |
| get_st_stocks | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ✅195r/0c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_stock_daily | ✅10r/7c | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ✅10r/9c | ⚠️ EMPTY |
| get_stock_daily_batch | ✅1r/0c | ✅1r/0c | ✅1r/0c | ✅1r/0c | ✅1r/0c | ✅1r/0c |
| get_stock_industry | ✅6r/0c | ⚠️ EMPTY | 🚫 N/I | ✅6r/0c | ✅3r/0c | ⚠️ EMPTY |
| get_stock_info | ✅5r/0c | ⚠️ EMPTY | 🚫 N/I | ✅5r/0c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_stock_minute | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ✅1970r/6c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_top10_float_shareholders | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ✅890r/9c | ⚠️ EMPTY |
| get_top_shareholders | ✅3r/13c | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ✅1026r/8c | ⚠️ EMPTY |
| get_trading_calendar | ✅8797r/0c | ⚠️ EMPTY | 🚫 N/I | ✅8797r/0c | ✅242r/0c | ⚠️ EMPTY |
| get_valuation | ✅2016r/12c | ⚠️ EMPTY | 🚫 N/I | ✅2016r/6c | ✅1r/7c | ⚠️ EMPTY |
| get_valuation_batch | ✅1r/0c | ✅1r/0c | ✅1r/0c | ✅1r/0c | ✅2r/0c | ✅1r/0c |
