# 数据源接口测试报告

**测试时间**: 2026-04-28 15:56:44
**测试接口数**: 70
**测试数据源数**: 6

## 一、按数据源统计

| 数据源 | OK | EMPTY | NOT_IMPL | API_ERROR | NETWORK | TOKEN | TIMEOUT | 总计 |
|--------|-----|-------|----------|-----------|---------|-------|---------|------|
| AKShare | 42 | 28 | 0 | 0 | 0 | 0 | 0 | 70 |
| BaoStock | 2 | 48 | 20 | 0 | 0 | 0 | 0 | 70 |
| EFinance | 2 | 5 | 63 | 0 | 0 | 0 | 0 | 70 |
| EastMoney | 43 | 26 | 1 | 0 | 0 | 0 | 0 | 70 |
| Lixinger | 1 | 15 | 0 | 0 | 0 | 54 | 0 | 70 |
| Tushare | 2 | 68 | 0 | 0 | 0 | 0 | 0 | 70 |

## 二、接口详细结果

| 接口 |AKShare | BaoStock | EFinance | EastMoney | Lixinger | Tushare |
|---|---|---|---|---|---|---|
| get_ah_premium | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_analyst_forecast | ✅3r/6c | 🚫 N/I | 🚫 N/I | ✅3r/6c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_block_deal | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_block_deal_summary | ✅4544r/9c | ⚠️ EMPTY | 🚫 N/I | ✅4544r/9c | 🔑 TOKEN | ⚠️ EMPTY |
| get_bond_yield | ✅9242r/12c | 🚫 N/I | 🚫 N/I | ✅9242r/12c | 🔑 TOKEN | ⚠️ EMPTY |
| get_call_auction | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_concept_constituents | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_concept_list | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_convert_bond_hist | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY |
| get_convert_bond_list | ✅30r/23c | ⚠️ EMPTY | 🚫 N/I | ✅30r/23c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_cpi_data | ✅219r/12c | ⚠️ EMPTY | 🚫 N/I | ✅219r/12c | 🔑 TOKEN | ⚠️ EMPTY |
| get_crude_oil | ✅319r/4c | ⚠️ EMPTY | 🚫 N/I | ✅319r/4c | 🔑 TOKEN | ⚠️ EMPTY |
| get_currency_exchange_rate | ✅180r/5c | 🚫 N/I | 🚫 N/I | ✅180r/5c | 🔑 TOKEN | ⚠️ EMPTY |
| get_dividend | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ✅28r/4c | 🔑 TOKEN | ⚠️ EMPTY |
| get_dragon_tiger_list | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ✅72r/20c | 🔑 TOKEN | ⚠️ EMPTY |
| get_dragon_tiger_summary | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_equity_pledge | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_etf_hist | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_etf_list | ✅360r/13c | ⚠️ EMPTY | 🚫 N/I | ✅360r/13c | 🔑 TOKEN | ⚠️ EMPTY |
| get_finance_indicators | ✅121r/10c | ⚠️ EMPTY | 🚫 N/I | ✅45r/10c | 🔑 TOKEN | ⚠️ EMPTY |
| get_financial | ✅121r/14c | ⚠️ EMPTY | 🚫 N/I | ✅122r/97c | 🔑 TOKEN | ⚠️ EMPTY |
| get_foreign_trade | ✅565r/5c | 🚫 N/I | 🚫 N/I | ✅565r/5c | 🔑 TOKEN | ⚠️ EMPTY |
| get_fund_nav | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_fund_portfolio | ✅369r/7c | ⚠️ EMPTY | 🚫 N/I | ✅369r/7c | 🔑 TOKEN | ⚠️ EMPTY |
| get_gdp | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_gold_price | ✅2435r/2c | ⚠️ EMPTY | 🚫 N/I | ✅2435r/2c | 🔑 TOKEN | ⚠️ EMPTY |
| get_goodwill_data | ✅2615r/10c | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_index_components | ✅280r/0c | ⚠️ EMPTY | 🚫 N/I | ✅300r/0c | 🔑 TOKEN | ⚠️ EMPTY |
| get_index_daily | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ✅10r/5c | 🔑 TOKEN | ⚠️ EMPTY |
| get_index_valuation | ✅5114r/11c | 🚫 N/I | 🚫 N/I | ✅5114r/2c | 🔑 TOKEN | ⚠️ EMPTY |
| get_industry_classification | ✅1r/4c | ⚠️ EMPTY | 🚫 N/I | ✅1r/4c | 🔑 TOKEN | ⚠️ EMPTY |
| get_industry_daily | ✅1529r/6c | 🚫 N/I | 🚫 N/I | ✅1529r/6c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_industry_list | ✅90r/0c | 🚫 N/I | 🚫 N/I | ✅90r/0c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_institution_holdings | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ✅10r/7c | 🔑 TOKEN | ⚠️ EMPTY |
| get_institutional_research | ✅10r/11c | ⚠️ EMPTY | 🚫 N/I | ✅10r/11c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_limit_down_pool | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_limit_list | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_limit_stats | ✅65r/16c | ⚠️ EMPTY | 🚫 N/I | ✅65r/16c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_limit_up_pool | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_lof_list | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_m2_supply | ✅219r/9c | ⚠️ EMPTY | 🚫 N/I | ✅219r/9c | 🔑 TOKEN | ⚠️ EMPTY |
| get_macro_indicator | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_macro_series | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_margin_trading | ✅16r/6c | 🚫 N/I | 🚫 N/I | ✅19r/6c | 🔑 TOKEN | ⚠️ EMPTY |
| get_market_spot | ✅5509r/13c | 🚫 N/I | ⚠️ EMPTY | ✅5509r/13c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_money_flow | ✅121r/5c | 🚫 N/I | 🚫 N/I | ✅121r/12c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_name_history | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY |
| get_north_money | ✅2658r/3c | 🚫 N/I | 🚫 N/I | ✅2658r/12c | 🔑 TOKEN | ⚠️ EMPTY |
| get_north_money_holdings | ✅1723r/8c | 🚫 N/I | 🚫 N/I | ✅1723r/8c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_performance_express | ✅1655r/16c | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_performance_forecast | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_pmi_index | ✅219r/4c | ⚠️ EMPTY | 🚫 N/I | ✅219r/4c | 🔑 TOKEN | ⚠️ EMPTY |
| get_ppi_data | ✅243r/3c | ⚠️ EMPTY | 🚫 N/I | ✅243r/3c | 🔑 TOKEN | ⚠️ EMPTY |
| get_repurchase_data | ✅5072r/18c | ⚠️ EMPTY | 🚫 N/I | ✅5072r/18c | 🔑 TOKEN | ⚠️ EMPTY |
| get_restricted_release | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_shareholder_changes | ✅20r/7c | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_shareholder_data | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_shibor_rate | ✅2271r/16c | ⚠️ EMPTY | 🚫 N/I | ✅2271r/16c | 🔑 TOKEN | ⚠️ EMPTY |
| get_social_financing | ✅219r/6c | 🚫 N/I | 🚫 N/I | ✅219r/5c | 🔑 TOKEN | ⚠️ EMPTY |
| get_st_stocks | ⚠️ EMPTY | ⚠️ EMPTY | 🚫 N/I | ✅195r/0c | 🔑 TOKEN | ⚠️ EMPTY |
| get_stock_daily | ✅10r/7c | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_stock_daily_batch | ✅1r/0c | ✅1r/0c | ✅1r/0c | ✅1r/0c | ✅1r/0c | ✅1r/0c |
| get_stock_industry | ✅6r/0c | ⚠️ EMPTY | 🚫 N/I | ✅6r/0c | 🔑 TOKEN | ⚠️ EMPTY |
| get_stock_info | ✅5r/0c | ⚠️ EMPTY | 🚫 N/I | ✅5r/0c | 🔑 TOKEN | ⚠️ EMPTY |
| get_stock_minute | ⚠️ EMPTY | ⚠️ EMPTY | ⚠️ EMPTY | ✅1970r/6c | ⚠️ EMPTY | ⚠️ EMPTY |
| get_top10_float_shareholders | ⚠️ EMPTY | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_top_shareholders | ✅3r/13c | 🚫 N/I | 🚫 N/I | ⚠️ EMPTY | 🔑 TOKEN | ⚠️ EMPTY |
| get_trading_calendar | ✅8797r/0c | ⚠️ EMPTY | 🚫 N/I | ✅8797r/0c | 🔑 TOKEN | ⚠️ EMPTY |
| get_valuation | ✅2017r/12c | ⚠️ EMPTY | 🚫 N/I | ✅2017r/6c | 🔑 TOKEN | ⚠️ EMPTY |
| get_valuation_batch | ✅1r/0c | ✅1r/0c | ✅1r/0c | ✅1r/0c | 🔑 TOKEN | ✅1r/0c |

## 三、发现的问题

| 接口 | 数据源 | 问题类型 | 错误信息 | 建议 |
|------|--------|----------|---------|------|
| get_ah_premium | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_block_deal | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_block_deal_summary | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_bond_yield | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_concept_constituents | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_concept_list | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_cpi_data | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_crude_oil | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_currency_exchange_rate | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_dividend | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_dragon_tiger_list | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_dragon_tiger_summary | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_equity_pledge | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_etf_hist | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_etf_list | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_finance_indicators | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_financial | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_foreign_trade | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_fund_nav | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_fund_portfolio | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_gdp | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_gold_price | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_goodwill_data | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_index_components | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_index_daily | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_index_valuation | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_industry_classification | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_institution_holdings | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_limit_list | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_lof_list | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_m2_supply | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_macro_indicator | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_macro_series | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_margin_trading | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_north_money | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_performance_express | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_performance_forecast | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_pmi_index | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_ppi_data | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_repurchase_data | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_restricted_release | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_shareholder_changes | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_shareholder_data | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_shibor_rate | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_social_financing | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_st_stocks | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_stock_daily | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_stock_industry | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_stock_info | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_top10_float_shareholders | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_top_shareholders | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_trading_calendar | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_valuation | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |
| get_valuation_batch | Lixinger | TOKEN | 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN | Token过期或权限不足，请更新Token |

## 四、Token/权限问题汇总

以下接口可能因Token过期或权限不足返回空数据：

- **get_ah_premium** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_block_deal** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_block_deal_summary** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_bond_yield** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_concept_constituents** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_concept_list** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_cpi_data** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_crude_oil** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_currency_exchange_rate** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_dividend** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_dragon_tiger_list** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_dragon_tiger_summary** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_equity_pledge** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_etf_hist** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_etf_list** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_finance_indicators** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_financial** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_foreign_trade** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_fund_nav** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_fund_portfolio** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_gdp** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_gold_price** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_goodwill_data** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_index_components** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_index_daily** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_index_valuation** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_industry_classification** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_institution_holdings** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_limit_list** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_lof_list** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_m2_supply** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_macro_indicator** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_macro_series** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_margin_trading** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_north_money** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_performance_express** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_performance_forecast** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_pmi_index** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_ppi_data** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_repurchase_data** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_restricted_release** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_shareholder_changes** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_shareholder_data** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_shibor_rate** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_social_financing** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_st_stocks** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_stock_daily** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_stock_industry** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_stock_info** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_top10_float_shareholders** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_top_shareholders** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_trading_calendar** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_valuation** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN
- **get_valuation_batch** (Lixinger): 理杏仁 Token 未配置，请设置环境变量 LIXINGER_TOKEN

建议：检查Token是否过期，或升级数据源权限。
