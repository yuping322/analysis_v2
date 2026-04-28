# 数据源接口测试报告

**测试时间**: 2026-04-28 13:51:24
**测试接口数**: 70
**测试数据源数**: 6

## 一、按数据源统计

| 数据源 | OK | EMPTY | NOT_IMPL | API_ERROR | NETWORK | TOKEN | TIMEOUT | 总计 |
|--------|-----|-------|----------|-----------|---------|-------|---------|------|
| AKShare | 13 | 12 | 0 | 45 | 0 | 0 | 0 | 70 |
| BaoStock | 1 | 22 | 2 | 45 | 0 | 0 | 0 | 70 |
| EFinance | 2 | 4 | 19 | 45 | 0 | 0 | 0 | 70 |
| EastMoney | 17 | 8 | 0 | 45 | 0 | 0 | 0 | 70 |
| Lixinger | 12 | 13 | 0 | 45 | 0 | 0 | 0 | 70 |
| Tushare | 3 | 22 | 0 | 45 | 0 | 0 | 0 | 70 |

## 二、接口详细结果

| 接口 |AKShare | BaoStock | EFinance | EastMoney | Lixinger | Tushare |
|---|---|---|---|---|---|---|
| get_ah_premium | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_analyst_forecast | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_block_deal | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_block_deal_summary | ✅4544r/9c | ⚠️ EMPTY | 🚫 N/I | ✅4544r/9c | ✅103r/7c | ⚠️ EMPTY |
| get_bond_yield | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_call_auction | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_concept_constituents | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_concept_list | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_convert_bond_hist | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_convert_bond_list | ✅30r/23c | ⚠️ EMPTY | 🚫 N/I | ✅30r/23c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_cpi_data | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_crude_oil | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_currency_exchange_rate | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_dividend | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ✅28r/4c | ✅20r/13c | ✅51r/13c |
| get_dragon_tiger_list | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ✅72r/20c | ✅560r/7c | ⚠️ EMPTY |
| get_dragon_tiger_summary | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_equity_pledge | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_etf_hist | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_etf_list | ✅382r/13c | ⚠️ EMPTY | 🚫 N/I | ✅382r/13c | ✅500r/9c | ⚠️ EMPTY |
| get_finance_indicators | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_financial | ✅121r/14c | ⚠️ EMPTY | 🚫 N/I | ✅122r/97c | ✅1r/9c | ⚠️ EMPTY |
| get_foreign_trade | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_fund_nav | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_fund_portfolio | ✅369r/7c | ⚠️ EMPTY | 🚫 N/I | ✅369r/7c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_gdp | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_gold_price | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_goodwill_data | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_index_components | ✅280r/0c | ⚠️ EMPTY | 🚫 N/I | ✅300r/0c | ✅300r/0c | ⚠️ EMPTY |
| get_index_daily | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ✅10r/5c | ✅10r/7c | ⚠️ EMPTY |
| get_index_valuation | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_industry_classification | ✅1r/4c | ⚠️ EMPTY | 🚫 N/I | ✅1r/4c | ✅1r/4c | ⚠️ EMPTY |
| get_industry_daily | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_industry_list | ✅90r/0c | 🚫 N/I | 🚫 N/I | ✅90r/0c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_institution_holdings | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_institutional_research | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_limit_down_pool | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_limit_list | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_limit_stats | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_limit_up_pool | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_lof_list | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ✅500r/9c | ⚠️ EMPTY |
| get_m2_supply | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_macro_indicator | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_macro_series | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_margin_trading | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_market_spot | ✅5509r/13c | 🚫 N/I | ⚠️ EMPTY | ✅5509r/13c | ⚠️ EMPTY | ✅5329r/11c |
| get_money_flow | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_name_history | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_north_money | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_north_money_holdings | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_performance_express | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_performance_forecast | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_pmi_index | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_ppi_data | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_repurchase_data | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_restricted_release | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_shareholder_changes | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_shareholder_data | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_shibor_rate | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_social_financing | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_st_stocks | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ✅195r/0c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_stock_daily | ✅10r/7c | ⚠️ EMPTY | ✅10r/10c | ⚠️ EMPTY | ✅10r/9c | ⚠️ EMPTY |
| get_stock_daily_batch | ✅1r/0c | ✅1r/0c | ✅1r/0c | ✅1r/0c | ✅1r/0c | ✅1r/0c |
| get_stock_industry | ✅6r/0c | ⚠️ EMPTY | 🚫 N/I | ✅6r/0c | ✅3r/0c | ⚠️ EMPTY |
| get_stock_info | ✅5r/0c | ⚠️ EMPTY | 🚫 N/I | ✅5r/0c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_stock_minute | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ✅1970r/6c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_top10_float_shareholders | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_top_shareholders | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_trading_calendar | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_valuation | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |
| get_valuation_batch | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API | ❌ API |

## 三、发现的问题

| 接口 | 数据源 | 问题类型 | 错误信息 | 建议 |
|------|--------|----------|---------|------|
| get_ah_premium | AKShare | API_ERROR | TypeError: AKShareDataSource.get_ah_premium() got ... | API参数错误或返回格式变更 |
| get_analyst_forecast | AKShare | API_ERROR | TypeError: AKShareDataSource.get_analyst_forecast(... | API参数错误或返回格式变更 |
| get_block_deal | AKShare | API_ERROR | TypeError: AKShareDataSource.get_block_deal() got ... | API参数错误或返回格式变更 |
| get_bond_yield | AKShare | API_ERROR | TypeError: AKShareDataSource.get_bond_yield() got ... | API参数错误或返回格式变更 |
| get_convert_bond_hist | AKShare | API_ERROR | TypeError: AKShareDataSource.get_convert_bond_hist... | API参数错误或返回格式变更 |
| get_cpi_data | AKShare | API_ERROR | TypeError: AKShareDataSource.get_cpi_data() got an... | API参数错误或返回格式变更 |
| get_crude_oil | AKShare | API_ERROR | TypeError: AKShareDataSource.get_crude_oil() got a... | API参数错误或返回格式变更 |
| get_currency_exchange_rate | AKShare | API_ERROR | TypeError: AKShareDataSource.get_currency_exchange... | API参数错误或返回格式变更 |
| get_dragon_tiger_summary | AKShare | API_ERROR | TypeError: AKShareDataSource.get_dragon_tiger_summ... | API参数错误或返回格式变更 |
| get_equity_pledge | AKShare | API_ERROR | TypeError: AKShareDataSource.get_equity_pledge() g... | API参数错误或返回格式变更 |
| get_etf_hist | AKShare | API_ERROR | TypeError: AKShareDataSource.get_etf_hist() got an... | API参数错误或返回格式变更 |
| get_finance_indicators | AKShare | API_ERROR | TypeError: AKShareDataSource.get_finance_indicator... | API参数错误或返回格式变更 |
| get_foreign_trade | AKShare | API_ERROR | TypeError: AKShareDataSource.get_foreign_trade() g... | API参数错误或返回格式变更 |
| get_fund_nav | AKShare | API_ERROR | TypeError: AKShareDataSource.get_fund_nav() got an... | API参数错误或返回格式变更 |
| get_gdp | AKShare | API_ERROR | TypeError: AKShareDataSource.get_gdp() got an unex... | API参数错误或返回格式变更 |
| get_gold_price | AKShare | API_ERROR | TypeError: AKShareDataSource.get_gold_price() got ... | API参数错误或返回格式变更 |
| get_goodwill_data | AKShare | API_ERROR | TypeError: AKShareDataSource.get_goodwill_data() g... | API参数错误或返回格式变更 |
| get_index_valuation | AKShare | API_ERROR | TypeError: AKShareDataSource.get_index_valuation()... | API参数错误或返回格式变更 |
| get_industry_daily | AKShare | API_ERROR | TypeError: AKShareDataSource.get_industry_daily() ... | API参数错误或返回格式变更 |
| get_institution_holdings | AKShare | API_ERROR | TypeError: AKShareDataSource.get_institution_holdi... | API参数错误或返回格式变更 |
| get_institutional_research | AKShare | API_ERROR | TypeError: AKShareDataSource.get_institutional_res... | API参数错误或返回格式变更 |
| get_limit_list | AKShare | API_ERROR | TypeError: AKShareDataSource.get_limit_list() got ... | API参数错误或返回格式变更 |
| get_limit_stats | AKShare | API_ERROR | TypeError: AKShareDataSource.get_limit_stats() got... | API参数错误或返回格式变更 |
| get_m2_supply | AKShare | API_ERROR | TypeError: AKShareDataSource.get_m2_supply() got a... | API参数错误或返回格式变更 |
| get_macro_indicator | AKShare | API_ERROR | TypeError: AKShareDataSource.get_macro_indicator()... | API参数错误或返回格式变更 |
| get_macro_series | AKShare | API_ERROR | TypeError: AKShareDataSource.get_macro_series() go... | API参数错误或返回格式变更 |
| get_margin_trading | AKShare | API_ERROR | TypeError: AKShareDataSource.get_margin_trading() ... | API参数错误或返回格式变更 |
| get_money_flow | AKShare | API_ERROR | TypeError: AKShareDataSource.get_money_flow() got ... | API参数错误或返回格式变更 |
| get_north_money | AKShare | API_ERROR | TypeError: AKShareDataSource.get_north_money() got... | API参数错误或返回格式变更 |
| get_north_money_holdings | AKShare | API_ERROR | TypeError: AKShareDataSource.get_north_money_holdi... | API参数错误或返回格式变更 |
| get_performance_express | AKShare | API_ERROR | TypeError: AKShareDataSource.get_performance_expre... | API参数错误或返回格式变更 |
| get_performance_forecast | AKShare | API_ERROR | TypeError: AKShareDataSource.get_performance_forec... | API参数错误或返回格式变更 |
| get_pmi_index | AKShare | API_ERROR | TypeError: AKShareDataSource.get_pmi_index() got a... | API参数错误或返回格式变更 |
| get_ppi_data | AKShare | API_ERROR | TypeError: AKShareDataSource.get_ppi_data() got an... | API参数错误或返回格式变更 |
| get_repurchase_data | AKShare | API_ERROR | TypeError: AKShareDataSource.get_repurchase_data()... | API参数错误或返回格式变更 |
| get_restricted_release | AKShare | API_ERROR | TypeError: AKShareDataSource.get_restricted_releas... | API参数错误或返回格式变更 |
| get_shareholder_changes | AKShare | API_ERROR | TypeError: AKShareDataSource.get_shareholder_chang... | API参数错误或返回格式变更 |
| get_shareholder_data | AKShare | API_ERROR | TypeError: AKShareDataSource.get_shareholder_data(... | API参数错误或返回格式变更 |
| get_shibor_rate | AKShare | API_ERROR | TypeError: AKShareDataSource.get_shibor_rate() got... | API参数错误或返回格式变更 |
| get_social_financing | AKShare | API_ERROR | TypeError: AKShareDataSource.get_social_financing(... | API参数错误或返回格式变更 |
| get_top10_float_shareholders | AKShare | API_ERROR | TypeError: AKShareDataSource.get_top10_float_share... | API参数错误或返回格式变更 |
| get_top_shareholders | AKShare | API_ERROR | TypeError: AKShareDataSource.get_top_shareholders(... | API参数错误或返回格式变更 |
| get_trading_calendar | AKShare | API_ERROR | TypeError: AKShareDataSource.get_trading_calendar(... | API参数错误或返回格式变更 |
| get_valuation | AKShare | API_ERROR | TypeError: AKShareDataSource.get_valuation() got a... | API参数错误或返回格式变更 |
| get_valuation_batch | AKShare | API_ERROR | TypeError: AKShareDataSource.get_valuation_batch()... | API参数错误或返回格式变更 |
| get_ah_premium | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_ah_premium() go... | API参数错误或返回格式变更 |
| get_analyst_forecast | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_analyst_forecas... | API参数错误或返回格式变更 |
| get_block_deal | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_block_deal() go... | API参数错误或返回格式变更 |
| get_bond_yield | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_bond_yield() go... | API参数错误或返回格式变更 |
| get_convert_bond_hist | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_convert_bond_hi... | API参数错误或返回格式变更 |
| get_cpi_data | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_cpi_data() got ... | API参数错误或返回格式变更 |
| get_crude_oil | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_crude_oil() got... | API参数错误或返回格式变更 |
| get_currency_exchange_rate | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_currency_exchan... | API参数错误或返回格式变更 |
| get_dragon_tiger_summary | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_dragon_tiger_su... | API参数错误或返回格式变更 |
| get_equity_pledge | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_equity_pledge()... | API参数错误或返回格式变更 |
| get_etf_hist | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_etf_hist() got ... | API参数错误或返回格式变更 |
| get_finance_indicators | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_finance_indicat... | API参数错误或返回格式变更 |
| get_foreign_trade | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_foreign_trade()... | API参数错误或返回格式变更 |
| get_fund_nav | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_fund_nav() got ... | API参数错误或返回格式变更 |
| get_gdp | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_gdp() got an un... | API参数错误或返回格式变更 |
| get_gold_price | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_gold_price() go... | API参数错误或返回格式变更 |
| get_goodwill_data | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_goodwill_data()... | API参数错误或返回格式变更 |
| get_index_valuation | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_index_valuation... | API参数错误或返回格式变更 |
| get_industry_daily | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_industry_daily(... | API参数错误或返回格式变更 |
| get_institution_holdings | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_institution_hol... | API参数错误或返回格式变更 |
| get_institutional_research | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_institutional_r... | API参数错误或返回格式变更 |
| get_limit_list | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_limit_list() go... | API参数错误或返回格式变更 |
| get_limit_stats | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_limit_stats() g... | API参数错误或返回格式变更 |
| get_m2_supply | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_m2_supply() got... | API参数错误或返回格式变更 |
| get_macro_indicator | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_macro_indicator... | API参数错误或返回格式变更 |
| get_macro_series | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_macro_series() ... | API参数错误或返回格式变更 |
| get_margin_trading | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_margin_trading(... | API参数错误或返回格式变更 |
| get_money_flow | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_money_flow() go... | API参数错误或返回格式变更 |
| get_north_money | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_north_money() g... | API参数错误或返回格式变更 |
| get_north_money_holdings | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_north_money_hol... | API参数错误或返回格式变更 |
| get_performance_express | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_performance_exp... | API参数错误或返回格式变更 |
| get_performance_forecast | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_performance_for... | API参数错误或返回格式变更 |
| get_pmi_index | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_pmi_index() got... | API参数错误或返回格式变更 |
| get_ppi_data | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_ppi_data() got ... | API参数错误或返回格式变更 |
| get_repurchase_data | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_repurchase_data... | API参数错误或返回格式变更 |
| get_restricted_release | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_restricted_rele... | API参数错误或返回格式变更 |
| get_shareholder_changes | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_shareholder_cha... | API参数错误或返回格式变更 |
| get_shareholder_data | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_shareholder_dat... | API参数错误或返回格式变更 |
| get_shibor_rate | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_shibor_rate() g... | API参数错误或返回格式变更 |
| get_social_financing | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_social_financin... | API参数错误或返回格式变更 |
| get_top10_float_shareholders | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_top10_float_sha... | API参数错误或返回格式变更 |
| get_top_shareholders | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_top_shareholder... | API参数错误或返回格式变更 |
| get_trading_calendar | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_trading_calenda... | API参数错误或返回格式变更 |
| get_valuation | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_valuation() got... | API参数错误或返回格式变更 |
| get_valuation_batch | EastMoney | API_ERROR | TypeError: EastMoneyDataSource.get_valuation_batch... | API参数错误或返回格式变更 |
| get_ah_premium | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_ah_premium() got... | API参数错误或返回格式变更 |
| get_analyst_forecast | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_analyst_forecast... | API参数错误或返回格式变更 |
| get_block_deal | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_block_deal() got... | API参数错误或返回格式变更 |
| get_bond_yield | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_bond_yield() got... | API参数错误或返回格式变更 |
| get_convert_bond_hist | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_convert_bond_his... | API参数错误或返回格式变更 |
| get_cpi_data | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_cpi_data() got a... | API参数错误或返回格式变更 |
| get_crude_oil | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_crude_oil() got ... | API参数错误或返回格式变更 |
| get_currency_exchange_rate | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_currency_exchang... | API参数错误或返回格式变更 |
| get_dragon_tiger_summary | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_dragon_tiger_sum... | API参数错误或返回格式变更 |
| get_equity_pledge | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_equity_pledge() ... | API参数错误或返回格式变更 |
| get_etf_hist | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_etf_hist() got a... | API参数错误或返回格式变更 |
| get_finance_indicators | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_finance_indicato... | API参数错误或返回格式变更 |
| get_foreign_trade | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_foreign_trade() ... | API参数错误或返回格式变更 |
| get_fund_nav | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_fund_nav() got a... | API参数错误或返回格式变更 |
| get_gdp | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_gdp() got an une... | API参数错误或返回格式变更 |
| get_gold_price | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_gold_price() got... | API参数错误或返回格式变更 |
| get_goodwill_data | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_goodwill_data() ... | API参数错误或返回格式变更 |
| get_index_valuation | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_index_valuation(... | API参数错误或返回格式变更 |
| get_industry_daily | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_industry_daily()... | API参数错误或返回格式变更 |
| get_institution_holdings | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_institution_hold... | API参数错误或返回格式变更 |
| get_institutional_research | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_institutional_re... | API参数错误或返回格式变更 |
| get_limit_list | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_limit_list() got... | API参数错误或返回格式变更 |
| get_limit_stats | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_limit_stats() go... | API参数错误或返回格式变更 |
| get_m2_supply | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_m2_supply() got ... | API参数错误或返回格式变更 |
| get_macro_indicator | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_macro_indicator(... | API参数错误或返回格式变更 |
| get_macro_series | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_macro_series() g... | API参数错误或返回格式变更 |
| get_margin_trading | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_margin_trading()... | API参数错误或返回格式变更 |
| get_money_flow | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_money_flow() got... | API参数错误或返回格式变更 |
| get_north_money | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_north_money() go... | API参数错误或返回格式变更 |
| get_north_money_holdings | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_north_money_hold... | API参数错误或返回格式变更 |
| get_performance_express | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_performance_expr... | API参数错误或返回格式变更 |
| get_performance_forecast | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_performance_fore... | API参数错误或返回格式变更 |
| get_pmi_index | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_pmi_index() got ... | API参数错误或返回格式变更 |
| get_ppi_data | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_ppi_data() got a... | API参数错误或返回格式变更 |
| get_repurchase_data | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_repurchase_data(... | API参数错误或返回格式变更 |
| get_restricted_release | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_restricted_relea... | API参数错误或返回格式变更 |
| get_shareholder_changes | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_shareholder_chan... | API参数错误或返回格式变更 |
| get_shareholder_data | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_shareholder_data... | API参数错误或返回格式变更 |
| get_shibor_rate | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_shibor_rate() go... | API参数错误或返回格式变更 |
| get_social_financing | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_social_financing... | API参数错误或返回格式变更 |
| get_top10_float_shareholders | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_top10_float_shar... | API参数错误或返回格式变更 |
| get_top_shareholders | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_top_shareholders... | API参数错误或返回格式变更 |
| get_trading_calendar | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_trading_calendar... | API参数错误或返回格式变更 |
| get_valuation | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_valuation() got ... | API参数错误或返回格式变更 |
| get_valuation_batch | BaoStock | API_ERROR | TypeError: BaoStockDataSource.get_valuation_batch(... | API参数错误或返回格式变更 |
| get_ah_premium | Tushare | API_ERROR | TypeError: TushareDataSource.get_ah_premium() got ... | API参数错误或返回格式变更 |
| get_analyst_forecast | Tushare | API_ERROR | TypeError: TushareDataSource.get_analyst_forecast(... | API参数错误或返回格式变更 |
| get_block_deal | Tushare | API_ERROR | TypeError: TushareDataSource.get_block_deal() got ... | API参数错误或返回格式变更 |
| get_bond_yield | Tushare | API_ERROR | TypeError: TushareDataSource.get_bond_yield() got ... | API参数错误或返回格式变更 |
| get_convert_bond_hist | Tushare | API_ERROR | TypeError: TushareDataSource.get_convert_bond_hist... | API参数错误或返回格式变更 |
| get_cpi_data | Tushare | API_ERROR | TypeError: TushareDataSource.get_cpi_data() got an... | API参数错误或返回格式变更 |
| get_crude_oil | Tushare | API_ERROR | TypeError: TushareDataSource.get_crude_oil() got a... | API参数错误或返回格式变更 |
| get_currency_exchange_rate | Tushare | API_ERROR | TypeError: TushareDataSource.get_currency_exchange... | API参数错误或返回格式变更 |
| get_dragon_tiger_summary | Tushare | API_ERROR | TypeError: TushareDataSource.get_dragon_tiger_summ... | API参数错误或返回格式变更 |
| get_equity_pledge | Tushare | API_ERROR | TypeError: TushareDataSource.get_equity_pledge() g... | API参数错误或返回格式变更 |
| get_etf_hist | Tushare | API_ERROR | TypeError: TushareDataSource.get_etf_hist() got an... | API参数错误或返回格式变更 |
| get_finance_indicators | Tushare | API_ERROR | TypeError: TushareDataSource.get_finance_indicator... | API参数错误或返回格式变更 |
| get_foreign_trade | Tushare | API_ERROR | TypeError: TushareDataSource.get_foreign_trade() g... | API参数错误或返回格式变更 |
| get_fund_nav | Tushare | API_ERROR | TypeError: TushareDataSource.get_fund_nav() got an... | API参数错误或返回格式变更 |
| get_gdp | Tushare | API_ERROR | TypeError: TushareDataSource.get_gdp() got an unex... | API参数错误或返回格式变更 |
| get_gold_price | Tushare | API_ERROR | TypeError: TushareDataSource.get_gold_price() got ... | API参数错误或返回格式变更 |
| get_goodwill_data | Tushare | API_ERROR | TypeError: TushareDataSource.get_goodwill_data() g... | API参数错误或返回格式变更 |
| get_index_valuation | Tushare | API_ERROR | TypeError: TushareDataSource.get_index_valuation()... | API参数错误或返回格式变更 |
| get_industry_daily | Tushare | API_ERROR | TypeError: TushareDataSource.get_industry_daily() ... | API参数错误或返回格式变更 |
| get_institution_holdings | Tushare | API_ERROR | TypeError: TushareDataSource.get_institution_holdi... | API参数错误或返回格式变更 |
| get_institutional_research | Tushare | API_ERROR | TypeError: TushareDataSource.get_institutional_res... | API参数错误或返回格式变更 |
| get_limit_list | Tushare | API_ERROR | TypeError: TushareDataSource.get_limit_list() got ... | API参数错误或返回格式变更 |
| get_limit_stats | Tushare | API_ERROR | TypeError: TushareDataSource.get_limit_stats() got... | API参数错误或返回格式变更 |
| get_m2_supply | Tushare | API_ERROR | TypeError: TushareDataSource.get_m2_supply() got a... | API参数错误或返回格式变更 |
| get_macro_indicator | Tushare | API_ERROR | TypeError: TushareDataSource.get_macro_indicator()... | API参数错误或返回格式变更 |
| get_macro_series | Tushare | API_ERROR | TypeError: TushareDataSource.get_macro_series() go... | API参数错误或返回格式变更 |
| get_margin_trading | Tushare | API_ERROR | TypeError: TushareDataSource.get_margin_trading() ... | API参数错误或返回格式变更 |
| get_money_flow | Tushare | API_ERROR | TypeError: TushareDataSource.get_money_flow() got ... | API参数错误或返回格式变更 |
| get_north_money | Tushare | API_ERROR | TypeError: TushareDataSource.get_north_money() got... | API参数错误或返回格式变更 |
| get_north_money_holdings | Tushare | API_ERROR | TypeError: TushareDataSource.get_north_money_holdi... | API参数错误或返回格式变更 |
| get_performance_express | Tushare | API_ERROR | TypeError: TushareDataSource.get_performance_expre... | API参数错误或返回格式变更 |
| get_performance_forecast | Tushare | API_ERROR | TypeError: TushareDataSource.get_performance_forec... | API参数错误或返回格式变更 |
| get_pmi_index | Tushare | API_ERROR | TypeError: TushareDataSource.get_pmi_index() got a... | API参数错误或返回格式变更 |
| get_ppi_data | Tushare | API_ERROR | TypeError: TushareDataSource.get_ppi_data() got an... | API参数错误或返回格式变更 |
| get_repurchase_data | Tushare | API_ERROR | TypeError: TushareDataSource.get_repurchase_data()... | API参数错误或返回格式变更 |
| get_restricted_release | Tushare | API_ERROR | TypeError: TushareDataSource.get_restricted_releas... | API参数错误或返回格式变更 |
| get_shareholder_changes | Tushare | API_ERROR | TypeError: TushareDataSource.get_shareholder_chang... | API参数错误或返回格式变更 |
| get_shareholder_data | Tushare | API_ERROR | TypeError: TushareDataSource.get_shareholder_data(... | API参数错误或返回格式变更 |
| get_shibor_rate | Tushare | API_ERROR | TypeError: TushareDataSource.get_shibor_rate() got... | API参数错误或返回格式变更 |
| get_social_financing | Tushare | API_ERROR | TypeError: TushareDataSource.get_social_financing(... | API参数错误或返回格式变更 |
| get_top10_float_shareholders | Tushare | API_ERROR | TypeError: TushareDataSource.get_top10_float_share... | API参数错误或返回格式变更 |
| get_top_shareholders | Tushare | API_ERROR | TypeError: TushareDataSource.get_top_shareholders(... | API参数错误或返回格式变更 |
| get_trading_calendar | Tushare | API_ERROR | TypeError: TushareDataSource.get_trading_calendar(... | API参数错误或返回格式变更 |
| get_valuation | Tushare | API_ERROR | TypeError: TushareDataSource.get_valuation() got a... | API参数错误或返回格式变更 |
| get_valuation_batch | Tushare | API_ERROR | TypeError: TushareDataSource.get_valuation_batch()... | API参数错误或返回格式变更 |
| get_ah_premium | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_ah_premium() got... | API参数错误或返回格式变更 |
| get_analyst_forecast | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_analyst_forecast... | API参数错误或返回格式变更 |
| get_block_deal | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_block_deal() got... | API参数错误或返回格式变更 |
| get_bond_yield | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_bond_yield() got... | API参数错误或返回格式变更 |
| get_convert_bond_hist | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_convert_bond_his... | API参数错误或返回格式变更 |
| get_cpi_data | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_cpi_data() got a... | API参数错误或返回格式变更 |
| get_crude_oil | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_crude_oil() got ... | API参数错误或返回格式变更 |
| get_currency_exchange_rate | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_currency_exchang... | API参数错误或返回格式变更 |
| get_dragon_tiger_summary | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_dragon_tiger_sum... | API参数错误或返回格式变更 |
| get_equity_pledge | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_equity_pledge() ... | API参数错误或返回格式变更 |
| get_etf_hist | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_etf_hist() got a... | API参数错误或返回格式变更 |
| get_finance_indicators | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_finance_indicato... | API参数错误或返回格式变更 |
| get_foreign_trade | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_foreign_trade() ... | API参数错误或返回格式变更 |
| get_fund_nav | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_fund_nav() got a... | API参数错误或返回格式变更 |
| get_gdp | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_gdp() got an une... | API参数错误或返回格式变更 |
| get_gold_price | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_gold_price() got... | API参数错误或返回格式变更 |
| get_goodwill_data | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_goodwill_data() ... | API参数错误或返回格式变更 |
| get_index_valuation | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_index_valuation(... | API参数错误或返回格式变更 |
| get_industry_daily | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_industry_daily()... | API参数错误或返回格式变更 |
| get_institution_holdings | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_institution_hold... | API参数错误或返回格式变更 |
| get_institutional_research | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_institutional_re... | API参数错误或返回格式变更 |
| get_limit_list | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_limit_list() got... | API参数错误或返回格式变更 |
| get_limit_stats | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_limit_stats() go... | API参数错误或返回格式变更 |
| get_m2_supply | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_m2_supply() got ... | API参数错误或返回格式变更 |
| get_macro_indicator | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_macro_indicator(... | API参数错误或返回格式变更 |
| get_macro_series | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_macro_series() g... | API参数错误或返回格式变更 |
| get_margin_trading | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_margin_trading()... | API参数错误或返回格式变更 |
| get_money_flow | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_money_flow() got... | API参数错误或返回格式变更 |
| get_north_money | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_north_money() go... | API参数错误或返回格式变更 |
| get_north_money_holdings | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_north_money_hold... | API参数错误或返回格式变更 |
| get_performance_express | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_performance_expr... | API参数错误或返回格式变更 |
| get_performance_forecast | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_performance_fore... | API参数错误或返回格式变更 |
| get_pmi_index | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_pmi_index() got ... | API参数错误或返回格式变更 |
| get_ppi_data | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_ppi_data() got a... | API参数错误或返回格式变更 |
| get_repurchase_data | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_repurchase_data(... | API参数错误或返回格式变更 |
| get_restricted_release | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_restricted_relea... | API参数错误或返回格式变更 |
| get_shareholder_changes | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_shareholder_chan... | API参数错误或返回格式变更 |
| get_shareholder_data | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_shareholder_data... | API参数错误或返回格式变更 |
| get_shibor_rate | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_shibor_rate() go... | API参数错误或返回格式变更 |
| get_social_financing | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_social_financing... | API参数错误或返回格式变更 |
| get_top10_float_shareholders | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_top10_float_shar... | API参数错误或返回格式变更 |
| get_top_shareholders | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_top_shareholders... | API参数错误或返回格式变更 |
| get_trading_calendar | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_trading_calendar... | API参数错误或返回格式变更 |
| get_valuation | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_valuation() got ... | API参数错误或返回格式变更 |
| get_valuation_batch | EFinance | API_ERROR | TypeError: EFinanceDataSource.get_valuation_batch(... | API参数错误或返回格式变更 |
| get_ah_premium | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_ah_premium() got... | API参数错误或返回格式变更 |
| get_analyst_forecast | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_analyst_forecast... | API参数错误或返回格式变更 |
| get_block_deal | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_block_deal() got... | API参数错误或返回格式变更 |
| get_bond_yield | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_bond_yield() got... | API参数错误或返回格式变更 |
| get_convert_bond_hist | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_convert_bond_his... | API参数错误或返回格式变更 |
| get_cpi_data | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_cpi_data() got a... | API参数错误或返回格式变更 |
| get_crude_oil | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_crude_oil() got ... | API参数错误或返回格式变更 |
| get_currency_exchange_rate | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_currency_exchang... | API参数错误或返回格式变更 |
| get_dragon_tiger_summary | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_dragon_tiger_sum... | API参数错误或返回格式变更 |
| get_equity_pledge | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_equity_pledge() ... | API参数错误或返回格式变更 |
| get_etf_hist | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_etf_hist() got a... | API参数错误或返回格式变更 |
| get_finance_indicators | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_finance_indicato... | API参数错误或返回格式变更 |
| get_foreign_trade | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_foreign_trade() ... | API参数错误或返回格式变更 |
| get_fund_nav | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_fund_nav() got a... | API参数错误或返回格式变更 |
| get_gdp | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_gdp() got an une... | API参数错误或返回格式变更 |
| get_gold_price | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_gold_price() got... | API参数错误或返回格式变更 |
| get_goodwill_data | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_goodwill_data() ... | API参数错误或返回格式变更 |
| get_index_valuation | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_index_valuation(... | API参数错误或返回格式变更 |
| get_industry_daily | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_industry_daily()... | API参数错误或返回格式变更 |
| get_institution_holdings | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_institution_hold... | API参数错误或返回格式变更 |
| get_institutional_research | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_institutional_re... | API参数错误或返回格式变更 |
| get_limit_list | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_limit_list() got... | API参数错误或返回格式变更 |
| get_limit_stats | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_limit_stats() go... | API参数错误或返回格式变更 |
| get_m2_supply | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_m2_supply() got ... | API参数错误或返回格式变更 |
| get_macro_indicator | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_macro_indicator(... | API参数错误或返回格式变更 |
| get_macro_series | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_macro_series() g... | API参数错误或返回格式变更 |
| get_margin_trading | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_margin_trading()... | API参数错误或返回格式变更 |
| get_money_flow | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_money_flow() got... | API参数错误或返回格式变更 |
| get_north_money | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_north_money() go... | API参数错误或返回格式变更 |
| get_north_money_holdings | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_north_money_hold... | API参数错误或返回格式变更 |
| get_performance_express | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_performance_expr... | API参数错误或返回格式变更 |
| get_performance_forecast | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_performance_fore... | API参数错误或返回格式变更 |
| get_pmi_index | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_pmi_index() got ... | API参数错误或返回格式变更 |
| get_ppi_data | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_ppi_data() got a... | API参数错误或返回格式变更 |
| get_repurchase_data | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_repurchase_data(... | API参数错误或返回格式变更 |
| get_restricted_release | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_restricted_relea... | API参数错误或返回格式变更 |
| get_shareholder_changes | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_shareholder_chan... | API参数错误或返回格式变更 |
| get_shareholder_data | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_shareholder_data... | API参数错误或返回格式变更 |
| get_shibor_rate | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_shibor_rate() go... | API参数错误或返回格式变更 |
| get_social_financing | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_social_financing... | API参数错误或返回格式变更 |
| get_top10_float_shareholders | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_top10_float_shar... | API参数错误或返回格式变更 |
| get_top_shareholders | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_top_shareholders... | API参数错误或返回格式变更 |
| get_trading_calendar | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_trading_calendar... | API参数错误或返回格式变更 |
| get_valuation | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_valuation() got ... | API参数错误或返回格式变更 |
| get_valuation_batch | Lixinger | API_ERROR | TypeError: LixingerDataSource.get_valuation_batch(... | API参数错误或返回格式变更 |

## 五、API变更/错误汇总

以下接口可能因API变更而失败：

- **get_ah_premium** (AKShare): TypeError: AKShareDataSource.get_ah_premium() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_analyst_forecast** (AKShare): TypeError: AKShareDataSource.get_analyst_forecast() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_block_deal** (AKShare): TypeError: AKShareDataSource.get_block_deal() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_bond_yield** (AKShare): TypeError: AKShareDataSource.get_bond_yield() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_convert_bond_hist** (AKShare): TypeError: AKShareDataSource.get_convert_bond_hist() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_cpi_data** (AKShare): TypeError: AKShareDataSource.get_cpi_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_crude_oil** (AKShare): TypeError: AKShareDataSource.get_crude_oil() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_currency_exchange_rate** (AKShare): TypeError: AKShareDataSource.get_currency_exchange_rate() got an unexpected keyword argumen
  - 建议: API参数错误或返回格式变更

- **get_dragon_tiger_summary** (AKShare): TypeError: AKShareDataSource.get_dragon_tiger_summary() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_equity_pledge** (AKShare): TypeError: AKShareDataSource.get_equity_pledge() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_etf_hist** (AKShare): TypeError: AKShareDataSource.get_etf_hist() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_finance_indicators** (AKShare): TypeError: AKShareDataSource.get_finance_indicators() got an unexpected keyword argument 'c
  - 建议: API参数错误或返回格式变更

- **get_foreign_trade** (AKShare): TypeError: AKShareDataSource.get_foreign_trade() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_fund_nav** (AKShare): TypeError: AKShareDataSource.get_fund_nav() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_gdp** (AKShare): TypeError: AKShareDataSource.get_gdp() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_gold_price** (AKShare): TypeError: AKShareDataSource.get_gold_price() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_goodwill_data** (AKShare): TypeError: AKShareDataSource.get_goodwill_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_index_valuation** (AKShare): TypeError: AKShareDataSource.get_index_valuation() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_industry_daily** (AKShare): TypeError: AKShareDataSource.get_industry_daily() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_institution_holdings** (AKShare): TypeError: AKShareDataSource.get_institution_holdings() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_institutional_research** (AKShare): TypeError: AKShareDataSource.get_institutional_research() got an unexpected keyword argumen
  - 建议: API参数错误或返回格式变更

- **get_limit_list** (AKShare): TypeError: AKShareDataSource.get_limit_list() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_limit_stats** (AKShare): TypeError: AKShareDataSource.get_limit_stats() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_m2_supply** (AKShare): TypeError: AKShareDataSource.get_m2_supply() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_macro_indicator** (AKShare): TypeError: AKShareDataSource.get_macro_indicator() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_macro_series** (AKShare): TypeError: AKShareDataSource.get_macro_series() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_margin_trading** (AKShare): TypeError: AKShareDataSource.get_margin_trading() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_money_flow** (AKShare): TypeError: AKShareDataSource.get_money_flow() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_north_money** (AKShare): TypeError: AKShareDataSource.get_north_money() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_north_money_holdings** (AKShare): TypeError: AKShareDataSource.get_north_money_holdings() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_performance_express** (AKShare): TypeError: AKShareDataSource.get_performance_express() got an unexpected keyword argument '
  - 建议: API参数错误或返回格式变更

- **get_performance_forecast** (AKShare): TypeError: AKShareDataSource.get_performance_forecast() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_pmi_index** (AKShare): TypeError: AKShareDataSource.get_pmi_index() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_ppi_data** (AKShare): TypeError: AKShareDataSource.get_ppi_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_repurchase_data** (AKShare): TypeError: AKShareDataSource.get_repurchase_data() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_restricted_release** (AKShare): TypeError: AKShareDataSource.get_restricted_release() got an unexpected keyword argument 'c
  - 建议: API参数错误或返回格式变更

- **get_shareholder_changes** (AKShare): TypeError: AKShareDataSource.get_shareholder_changes() got an unexpected keyword argument '
  - 建议: API参数错误或返回格式变更

- **get_shareholder_data** (AKShare): TypeError: AKShareDataSource.get_shareholder_data() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_shibor_rate** (AKShare): TypeError: AKShareDataSource.get_shibor_rate() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_social_financing** (AKShare): TypeError: AKShareDataSource.get_social_financing() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_top10_float_shareholders** (AKShare): TypeError: AKShareDataSource.get_top10_float_shareholders() got an unexpected keyword argum
  - 建议: API参数错误或返回格式变更

- **get_top_shareholders** (AKShare): TypeError: AKShareDataSource.get_top_shareholders() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_trading_calendar** (AKShare): TypeError: AKShareDataSource.get_trading_calendar() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_valuation** (AKShare): TypeError: AKShareDataSource.get_valuation() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_valuation_batch** (AKShare): TypeError: AKShareDataSource.get_valuation_batch() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_ah_premium** (EastMoney): TypeError: EastMoneyDataSource.get_ah_premium() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_analyst_forecast** (EastMoney): TypeError: EastMoneyDataSource.get_analyst_forecast() got an unexpected keyword argument 'c
  - 建议: API参数错误或返回格式变更

- **get_block_deal** (EastMoney): TypeError: EastMoneyDataSource.get_block_deal() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_bond_yield** (EastMoney): TypeError: EastMoneyDataSource.get_bond_yield() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_convert_bond_hist** (EastMoney): TypeError: EastMoneyDataSource.get_convert_bond_hist() got an unexpected keyword argument '
  - 建议: API参数错误或返回格式变更

- **get_cpi_data** (EastMoney): TypeError: EastMoneyDataSource.get_cpi_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_crude_oil** (EastMoney): TypeError: EastMoneyDataSource.get_crude_oil() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_currency_exchange_rate** (EastMoney): TypeError: EastMoneyDataSource.get_currency_exchange_rate() got an unexpected keyword argum
  - 建议: API参数错误或返回格式变更

- **get_dragon_tiger_summary** (EastMoney): TypeError: EastMoneyDataSource.get_dragon_tiger_summary() got an unexpected keyword argumen
  - 建议: API参数错误或返回格式变更

- **get_equity_pledge** (EastMoney): TypeError: EastMoneyDataSource.get_equity_pledge() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_etf_hist** (EastMoney): TypeError: EastMoneyDataSource.get_etf_hist() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_finance_indicators** (EastMoney): TypeError: EastMoneyDataSource.get_finance_indicators() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_foreign_trade** (EastMoney): TypeError: EastMoneyDataSource.get_foreign_trade() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_fund_nav** (EastMoney): TypeError: EastMoneyDataSource.get_fund_nav() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_gdp** (EastMoney): TypeError: EastMoneyDataSource.get_gdp() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_gold_price** (EastMoney): TypeError: EastMoneyDataSource.get_gold_price() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_goodwill_data** (EastMoney): TypeError: EastMoneyDataSource.get_goodwill_data() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_index_valuation** (EastMoney): TypeError: EastMoneyDataSource.get_index_valuation() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_industry_daily** (EastMoney): TypeError: EastMoneyDataSource.get_industry_daily() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_institution_holdings** (EastMoney): TypeError: EastMoneyDataSource.get_institution_holdings() got an unexpected keyword argumen
  - 建议: API参数错误或返回格式变更

- **get_institutional_research** (EastMoney): TypeError: EastMoneyDataSource.get_institutional_research() got an unexpected keyword argum
  - 建议: API参数错误或返回格式变更

- **get_limit_list** (EastMoney): TypeError: EastMoneyDataSource.get_limit_list() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_limit_stats** (EastMoney): TypeError: EastMoneyDataSource.get_limit_stats() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_m2_supply** (EastMoney): TypeError: EastMoneyDataSource.get_m2_supply() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_macro_indicator** (EastMoney): TypeError: EastMoneyDataSource.get_macro_indicator() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_macro_series** (EastMoney): TypeError: EastMoneyDataSource.get_macro_series() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_margin_trading** (EastMoney): TypeError: EastMoneyDataSource.get_margin_trading() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_money_flow** (EastMoney): TypeError: EastMoneyDataSource.get_money_flow() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_north_money** (EastMoney): TypeError: EastMoneyDataSource.get_north_money() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_north_money_holdings** (EastMoney): TypeError: EastMoneyDataSource.get_north_money_holdings() got an unexpected keyword argumen
  - 建议: API参数错误或返回格式变更

- **get_performance_express** (EastMoney): TypeError: EastMoneyDataSource.get_performance_express() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_performance_forecast** (EastMoney): TypeError: EastMoneyDataSource.get_performance_forecast() got an unexpected keyword argumen
  - 建议: API参数错误或返回格式变更

- **get_pmi_index** (EastMoney): TypeError: EastMoneyDataSource.get_pmi_index() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_ppi_data** (EastMoney): TypeError: EastMoneyDataSource.get_ppi_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_repurchase_data** (EastMoney): TypeError: EastMoneyDataSource.get_repurchase_data() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_restricted_release** (EastMoney): TypeError: EastMoneyDataSource.get_restricted_release() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_shareholder_changes** (EastMoney): TypeError: EastMoneyDataSource.get_shareholder_changes() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_shareholder_data** (EastMoney): TypeError: EastMoneyDataSource.get_shareholder_data() got an unexpected keyword argument 'c
  - 建议: API参数错误或返回格式变更

- **get_shibor_rate** (EastMoney): TypeError: EastMoneyDataSource.get_shibor_rate() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_social_financing** (EastMoney): TypeError: EastMoneyDataSource.get_social_financing() got an unexpected keyword argument 'c
  - 建议: API参数错误或返回格式变更

- **get_top10_float_shareholders** (EastMoney): TypeError: EastMoneyDataSource.get_top10_float_shareholders() got an unexpected keyword arg
  - 建议: API参数错误或返回格式变更

- **get_top_shareholders** (EastMoney): TypeError: EastMoneyDataSource.get_top_shareholders() got an unexpected keyword argument 'c
  - 建议: API参数错误或返回格式变更

- **get_trading_calendar** (EastMoney): TypeError: EastMoneyDataSource.get_trading_calendar() got an unexpected keyword argument 'c
  - 建议: API参数错误或返回格式变更

- **get_valuation** (EastMoney): TypeError: EastMoneyDataSource.get_valuation() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_valuation_batch** (EastMoney): TypeError: EastMoneyDataSource.get_valuation_batch() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_ah_premium** (BaoStock): TypeError: BaoStockDataSource.get_ah_premium() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_analyst_forecast** (BaoStock): TypeError: BaoStockDataSource.get_analyst_forecast() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_block_deal** (BaoStock): TypeError: BaoStockDataSource.get_block_deal() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_bond_yield** (BaoStock): TypeError: BaoStockDataSource.get_bond_yield() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_convert_bond_hist** (BaoStock): TypeError: BaoStockDataSource.get_convert_bond_hist() got an unexpected keyword argument 'c
  - 建议: API参数错误或返回格式变更

- **get_cpi_data** (BaoStock): TypeError: BaoStockDataSource.get_cpi_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_crude_oil** (BaoStock): TypeError: BaoStockDataSource.get_crude_oil() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_currency_exchange_rate** (BaoStock): TypeError: BaoStockDataSource.get_currency_exchange_rate() got an unexpected keyword argume
  - 建议: API参数错误或返回格式变更

- **get_dragon_tiger_summary** (BaoStock): TypeError: BaoStockDataSource.get_dragon_tiger_summary() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_equity_pledge** (BaoStock): TypeError: BaoStockDataSource.get_equity_pledge() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_etf_hist** (BaoStock): TypeError: BaoStockDataSource.get_etf_hist() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_finance_indicators** (BaoStock): TypeError: BaoStockDataSource.get_finance_indicators() got an unexpected keyword argument '
  - 建议: API参数错误或返回格式变更

- **get_foreign_trade** (BaoStock): TypeError: BaoStockDataSource.get_foreign_trade() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_fund_nav** (BaoStock): TypeError: BaoStockDataSource.get_fund_nav() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_gdp** (BaoStock): TypeError: BaoStockDataSource.get_gdp() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_gold_price** (BaoStock): TypeError: BaoStockDataSource.get_gold_price() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_goodwill_data** (BaoStock): TypeError: BaoStockDataSource.get_goodwill_data() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_index_valuation** (BaoStock): TypeError: BaoStockDataSource.get_index_valuation() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_industry_daily** (BaoStock): TypeError: BaoStockDataSource.get_industry_daily() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_institution_holdings** (BaoStock): TypeError: BaoStockDataSource.get_institution_holdings() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_institutional_research** (BaoStock): TypeError: BaoStockDataSource.get_institutional_research() got an unexpected keyword argume
  - 建议: API参数错误或返回格式变更

- **get_limit_list** (BaoStock): TypeError: BaoStockDataSource.get_limit_list() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_limit_stats** (BaoStock): TypeError: BaoStockDataSource.get_limit_stats() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_m2_supply** (BaoStock): TypeError: BaoStockDataSource.get_m2_supply() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_macro_indicator** (BaoStock): TypeError: BaoStockDataSource.get_macro_indicator() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_macro_series** (BaoStock): TypeError: BaoStockDataSource.get_macro_series() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_margin_trading** (BaoStock): TypeError: BaoStockDataSource.get_margin_trading() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_money_flow** (BaoStock): TypeError: BaoStockDataSource.get_money_flow() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_north_money** (BaoStock): TypeError: BaoStockDataSource.get_north_money() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_north_money_holdings** (BaoStock): TypeError: BaoStockDataSource.get_north_money_holdings() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_performance_express** (BaoStock): TypeError: BaoStockDataSource.get_performance_express() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_performance_forecast** (BaoStock): TypeError: BaoStockDataSource.get_performance_forecast() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_pmi_index** (BaoStock): TypeError: BaoStockDataSource.get_pmi_index() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_ppi_data** (BaoStock): TypeError: BaoStockDataSource.get_ppi_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_repurchase_data** (BaoStock): TypeError: BaoStockDataSource.get_repurchase_data() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_restricted_release** (BaoStock): TypeError: BaoStockDataSource.get_restricted_release() got an unexpected keyword argument '
  - 建议: API参数错误或返回格式变更

- **get_shareholder_changes** (BaoStock): TypeError: BaoStockDataSource.get_shareholder_changes() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_shareholder_data** (BaoStock): TypeError: BaoStockDataSource.get_shareholder_data() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_shibor_rate** (BaoStock): TypeError: BaoStockDataSource.get_shibor_rate() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_social_financing** (BaoStock): TypeError: BaoStockDataSource.get_social_financing() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_top10_float_shareholders** (BaoStock): TypeError: BaoStockDataSource.get_top10_float_shareholders() got an unexpected keyword argu
  - 建议: API参数错误或返回格式变更

- **get_top_shareholders** (BaoStock): TypeError: BaoStockDataSource.get_top_shareholders() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_trading_calendar** (BaoStock): TypeError: BaoStockDataSource.get_trading_calendar() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_valuation** (BaoStock): TypeError: BaoStockDataSource.get_valuation() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_valuation_batch** (BaoStock): TypeError: BaoStockDataSource.get_valuation_batch() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_ah_premium** (Tushare): TypeError: TushareDataSource.get_ah_premium() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_analyst_forecast** (Tushare): TypeError: TushareDataSource.get_analyst_forecast() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_block_deal** (Tushare): TypeError: TushareDataSource.get_block_deal() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_bond_yield** (Tushare): TypeError: TushareDataSource.get_bond_yield() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_convert_bond_hist** (Tushare): TypeError: TushareDataSource.get_convert_bond_hist() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_cpi_data** (Tushare): TypeError: TushareDataSource.get_cpi_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_crude_oil** (Tushare): TypeError: TushareDataSource.get_crude_oil() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_currency_exchange_rate** (Tushare): TypeError: TushareDataSource.get_currency_exchange_rate() got an unexpected keyword argumen
  - 建议: API参数错误或返回格式变更

- **get_dragon_tiger_summary** (Tushare): TypeError: TushareDataSource.get_dragon_tiger_summary() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_equity_pledge** (Tushare): TypeError: TushareDataSource.get_equity_pledge() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_etf_hist** (Tushare): TypeError: TushareDataSource.get_etf_hist() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_finance_indicators** (Tushare): TypeError: TushareDataSource.get_finance_indicators() got an unexpected keyword argument 'c
  - 建议: API参数错误或返回格式变更

- **get_foreign_trade** (Tushare): TypeError: TushareDataSource.get_foreign_trade() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_fund_nav** (Tushare): TypeError: TushareDataSource.get_fund_nav() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_gdp** (Tushare): TypeError: TushareDataSource.get_gdp() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_gold_price** (Tushare): TypeError: TushareDataSource.get_gold_price() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_goodwill_data** (Tushare): TypeError: TushareDataSource.get_goodwill_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_index_valuation** (Tushare): TypeError: TushareDataSource.get_index_valuation() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_industry_daily** (Tushare): TypeError: TushareDataSource.get_industry_daily() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_institution_holdings** (Tushare): TypeError: TushareDataSource.get_institution_holdings() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_institutional_research** (Tushare): TypeError: TushareDataSource.get_institutional_research() got an unexpected keyword argumen
  - 建议: API参数错误或返回格式变更

- **get_limit_list** (Tushare): TypeError: TushareDataSource.get_limit_list() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_limit_stats** (Tushare): TypeError: TushareDataSource.get_limit_stats() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_m2_supply** (Tushare): TypeError: TushareDataSource.get_m2_supply() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_macro_indicator** (Tushare): TypeError: TushareDataSource.get_macro_indicator() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_macro_series** (Tushare): TypeError: TushareDataSource.get_macro_series() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_margin_trading** (Tushare): TypeError: TushareDataSource.get_margin_trading() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_money_flow** (Tushare): TypeError: TushareDataSource.get_money_flow() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_north_money** (Tushare): TypeError: TushareDataSource.get_north_money() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_north_money_holdings** (Tushare): TypeError: TushareDataSource.get_north_money_holdings() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_performance_express** (Tushare): TypeError: TushareDataSource.get_performance_express() got an unexpected keyword argument '
  - 建议: API参数错误或返回格式变更

- **get_performance_forecast** (Tushare): TypeError: TushareDataSource.get_performance_forecast() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_pmi_index** (Tushare): TypeError: TushareDataSource.get_pmi_index() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_ppi_data** (Tushare): TypeError: TushareDataSource.get_ppi_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_repurchase_data** (Tushare): TypeError: TushareDataSource.get_repurchase_data() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_restricted_release** (Tushare): TypeError: TushareDataSource.get_restricted_release() got an unexpected keyword argument 'c
  - 建议: API参数错误或返回格式变更

- **get_shareholder_changes** (Tushare): TypeError: TushareDataSource.get_shareholder_changes() got an unexpected keyword argument '
  - 建议: API参数错误或返回格式变更

- **get_shareholder_data** (Tushare): TypeError: TushareDataSource.get_shareholder_data() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_shibor_rate** (Tushare): TypeError: TushareDataSource.get_shibor_rate() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_social_financing** (Tushare): TypeError: TushareDataSource.get_social_financing() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_top10_float_shareholders** (Tushare): TypeError: TushareDataSource.get_top10_float_shareholders() got an unexpected keyword argum
  - 建议: API参数错误或返回格式变更

- **get_top_shareholders** (Tushare): TypeError: TushareDataSource.get_top_shareholders() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_trading_calendar** (Tushare): TypeError: TushareDataSource.get_trading_calendar() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_valuation** (Tushare): TypeError: TushareDataSource.get_valuation() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_valuation_batch** (Tushare): TypeError: TushareDataSource.get_valuation_batch() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_ah_premium** (EFinance): TypeError: EFinanceDataSource.get_ah_premium() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_analyst_forecast** (EFinance): TypeError: EFinanceDataSource.get_analyst_forecast() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_block_deal** (EFinance): TypeError: EFinanceDataSource.get_block_deal() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_bond_yield** (EFinance): TypeError: EFinanceDataSource.get_bond_yield() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_convert_bond_hist** (EFinance): TypeError: EFinanceDataSource.get_convert_bond_hist() got an unexpected keyword argument 'c
  - 建议: API参数错误或返回格式变更

- **get_cpi_data** (EFinance): TypeError: EFinanceDataSource.get_cpi_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_crude_oil** (EFinance): TypeError: EFinanceDataSource.get_crude_oil() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_currency_exchange_rate** (EFinance): TypeError: EFinanceDataSource.get_currency_exchange_rate() got an unexpected keyword argume
  - 建议: API参数错误或返回格式变更

- **get_dragon_tiger_summary** (EFinance): TypeError: EFinanceDataSource.get_dragon_tiger_summary() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_equity_pledge** (EFinance): TypeError: EFinanceDataSource.get_equity_pledge() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_etf_hist** (EFinance): TypeError: EFinanceDataSource.get_etf_hist() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_finance_indicators** (EFinance): TypeError: EFinanceDataSource.get_finance_indicators() got an unexpected keyword argument '
  - 建议: API参数错误或返回格式变更

- **get_foreign_trade** (EFinance): TypeError: EFinanceDataSource.get_foreign_trade() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_fund_nav** (EFinance): TypeError: EFinanceDataSource.get_fund_nav() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_gdp** (EFinance): TypeError: EFinanceDataSource.get_gdp() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_gold_price** (EFinance): TypeError: EFinanceDataSource.get_gold_price() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_goodwill_data** (EFinance): TypeError: EFinanceDataSource.get_goodwill_data() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_index_valuation** (EFinance): TypeError: EFinanceDataSource.get_index_valuation() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_industry_daily** (EFinance): TypeError: EFinanceDataSource.get_industry_daily() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_institution_holdings** (EFinance): TypeError: EFinanceDataSource.get_institution_holdings() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_institutional_research** (EFinance): TypeError: EFinanceDataSource.get_institutional_research() got an unexpected keyword argume
  - 建议: API参数错误或返回格式变更

- **get_limit_list** (EFinance): TypeError: EFinanceDataSource.get_limit_list() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_limit_stats** (EFinance): TypeError: EFinanceDataSource.get_limit_stats() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_m2_supply** (EFinance): TypeError: EFinanceDataSource.get_m2_supply() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_macro_indicator** (EFinance): TypeError: EFinanceDataSource.get_macro_indicator() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_macro_series** (EFinance): TypeError: EFinanceDataSource.get_macro_series() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_margin_trading** (EFinance): TypeError: EFinanceDataSource.get_margin_trading() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_money_flow** (EFinance): TypeError: EFinanceDataSource.get_money_flow() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_north_money** (EFinance): TypeError: EFinanceDataSource.get_north_money() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_north_money_holdings** (EFinance): TypeError: EFinanceDataSource.get_north_money_holdings() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_performance_express** (EFinance): TypeError: EFinanceDataSource.get_performance_express() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_performance_forecast** (EFinance): TypeError: EFinanceDataSource.get_performance_forecast() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_pmi_index** (EFinance): TypeError: EFinanceDataSource.get_pmi_index() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_ppi_data** (EFinance): TypeError: EFinanceDataSource.get_ppi_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_repurchase_data** (EFinance): TypeError: EFinanceDataSource.get_repurchase_data() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_restricted_release** (EFinance): TypeError: EFinanceDataSource.get_restricted_release() got an unexpected keyword argument '
  - 建议: API参数错误或返回格式变更

- **get_shareholder_changes** (EFinance): TypeError: EFinanceDataSource.get_shareholder_changes() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_shareholder_data** (EFinance): TypeError: EFinanceDataSource.get_shareholder_data() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_shibor_rate** (EFinance): TypeError: EFinanceDataSource.get_shibor_rate() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_social_financing** (EFinance): TypeError: EFinanceDataSource.get_social_financing() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_top10_float_shareholders** (EFinance): TypeError: EFinanceDataSource.get_top10_float_shareholders() got an unexpected keyword argu
  - 建议: API参数错误或返回格式变更

- **get_top_shareholders** (EFinance): TypeError: EFinanceDataSource.get_top_shareholders() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_trading_calendar** (EFinance): TypeError: EFinanceDataSource.get_trading_calendar() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_valuation** (EFinance): TypeError: EFinanceDataSource.get_valuation() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_valuation_batch** (EFinance): TypeError: EFinanceDataSource.get_valuation_batch() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_ah_premium** (Lixinger): TypeError: LixingerDataSource.get_ah_premium() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_analyst_forecast** (Lixinger): TypeError: LixingerDataSource.get_analyst_forecast() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_block_deal** (Lixinger): TypeError: LixingerDataSource.get_block_deal() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_bond_yield** (Lixinger): TypeError: LixingerDataSource.get_bond_yield() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_convert_bond_hist** (Lixinger): TypeError: LixingerDataSource.get_convert_bond_hist() got an unexpected keyword argument 'c
  - 建议: API参数错误或返回格式变更

- **get_cpi_data** (Lixinger): TypeError: LixingerDataSource.get_cpi_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_crude_oil** (Lixinger): TypeError: LixingerDataSource.get_crude_oil() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_currency_exchange_rate** (Lixinger): TypeError: LixingerDataSource.get_currency_exchange_rate() got an unexpected keyword argume
  - 建议: API参数错误或返回格式变更

- **get_dragon_tiger_summary** (Lixinger): TypeError: LixingerDataSource.get_dragon_tiger_summary() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_equity_pledge** (Lixinger): TypeError: LixingerDataSource.get_equity_pledge() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_etf_hist** (Lixinger): TypeError: LixingerDataSource.get_etf_hist() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_finance_indicators** (Lixinger): TypeError: LixingerDataSource.get_finance_indicators() got an unexpected keyword argument '
  - 建议: API参数错误或返回格式变更

- **get_foreign_trade** (Lixinger): TypeError: LixingerDataSource.get_foreign_trade() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_fund_nav** (Lixinger): TypeError: LixingerDataSource.get_fund_nav() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_gdp** (Lixinger): TypeError: LixingerDataSource.get_gdp() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_gold_price** (Lixinger): TypeError: LixingerDataSource.get_gold_price() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_goodwill_data** (Lixinger): TypeError: LixingerDataSource.get_goodwill_data() got an unexpected keyword argument 'count
  - 建议: API参数错误或返回格式变更

- **get_index_valuation** (Lixinger): TypeError: LixingerDataSource.get_index_valuation() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_industry_daily** (Lixinger): TypeError: LixingerDataSource.get_industry_daily() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_institution_holdings** (Lixinger): TypeError: LixingerDataSource.get_institution_holdings() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_institutional_research** (Lixinger): TypeError: LixingerDataSource.get_institutional_research() got an unexpected keyword argume
  - 建议: API参数错误或返回格式变更

- **get_limit_list** (Lixinger): TypeError: LixingerDataSource.get_limit_list() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_limit_stats** (Lixinger): TypeError: LixingerDataSource.get_limit_stats() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_m2_supply** (Lixinger): TypeError: LixingerDataSource.get_m2_supply() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_macro_indicator** (Lixinger): TypeError: LixingerDataSource.get_macro_indicator() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_macro_series** (Lixinger): TypeError: LixingerDataSource.get_macro_series() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_margin_trading** (Lixinger): TypeError: LixingerDataSource.get_margin_trading() got an unexpected keyword argument 'coun
  - 建议: API参数错误或返回格式变更

- **get_money_flow** (Lixinger): TypeError: LixingerDataSource.get_money_flow() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_north_money** (Lixinger): TypeError: LixingerDataSource.get_north_money() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_north_money_holdings** (Lixinger): TypeError: LixingerDataSource.get_north_money_holdings() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_performance_express** (Lixinger): TypeError: LixingerDataSource.get_performance_express() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_performance_forecast** (Lixinger): TypeError: LixingerDataSource.get_performance_forecast() got an unexpected keyword argument
  - 建议: API参数错误或返回格式变更

- **get_pmi_index** (Lixinger): TypeError: LixingerDataSource.get_pmi_index() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_ppi_data** (Lixinger): TypeError: LixingerDataSource.get_ppi_data() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_repurchase_data** (Lixinger): TypeError: LixingerDataSource.get_repurchase_data() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

- **get_restricted_release** (Lixinger): TypeError: LixingerDataSource.get_restricted_release() got an unexpected keyword argument '
  - 建议: API参数错误或返回格式变更

- **get_shareholder_changes** (Lixinger): TypeError: LixingerDataSource.get_shareholder_changes() got an unexpected keyword argument 
  - 建议: API参数错误或返回格式变更

- **get_shareholder_data** (Lixinger): TypeError: LixingerDataSource.get_shareholder_data() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_shibor_rate** (Lixinger): TypeError: LixingerDataSource.get_shibor_rate() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_social_financing** (Lixinger): TypeError: LixingerDataSource.get_social_financing() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_top10_float_shareholders** (Lixinger): TypeError: LixingerDataSource.get_top10_float_shareholders() got an unexpected keyword argu
  - 建议: API参数错误或返回格式变更

- **get_top_shareholders** (Lixinger): TypeError: LixingerDataSource.get_top_shareholders() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_trading_calendar** (Lixinger): TypeError: LixingerDataSource.get_trading_calendar() got an unexpected keyword argument 'co
  - 建议: API参数错误或返回格式变更

- **get_valuation** (Lixinger): TypeError: LixingerDataSource.get_valuation() got an unexpected keyword argument 'count'
  - 建议: API参数错误或返回格式变更

- **get_valuation_batch** (Lixinger): TypeError: LixingerDataSource.get_valuation_batch() got an unexpected keyword argument 'cou
  - 建议: API参数错误或返回格式变更

