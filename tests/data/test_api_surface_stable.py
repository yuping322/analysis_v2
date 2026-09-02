"""`analysis_v2.data` 模块级 API 表面（`_API_METHODS`）的冻结快照。

`data/__init__.py::_build_api_methods()` 把三类名字合并成一张对外可调用
方法表：TableDef 派生的路由方法 + 别名、`OperationDef.method`、以及
`_ORPHAN_LEGACY_API_METHODS`（既没有 TableDef 也没有 OperationDef、纯粹
靠 domains/ mixin 提供实现的历史遗留名字）。

2026-09-02 Step 1 删掉了 8 个被 domains/ mixin 静默遮蔽的 `OperationDef`
声明（见 docs/design/table_contract_dispatch_consolidation_20260902.md）。
其中 6 个（get_below_net_asset_stat/get_index_implied_vol/
get_management_holdings/get_peer_comparison/get_industry_list/
get_stock_industry）原来靠那个（死的）OperationDef 声明进入 _API_METHODS，
删除声明后改用 _ORPHAN_LEGACY_API_METHODS 补住——本文件把这次"表面不变"
的断言钉成可执行测试，而不是只在设计文档里描述。
"""

from __future__ import annotations

import analysis_v2.data as _data

# 2026-09-02 生成。变化必须来自一次有意识的裁决（新增/删除一张表、一个
# OperationDef，或调整某个 api_expose），不能是重构派发逻辑的意外副作用。
EXPECTED_API_METHODS: frozenset[str] = frozenset(
    {
        "get_ah_premium",
        "get_analyst_forecast",
        "get_analyst_report",
        "get_below_net_asset_stat",
        "get_block_deal",
        "get_block_deal_summary",
        "get_bond_yield",
        "get_call_auction",
        "get_commodity_futures_daily",
        "get_concept_constituents",
        "get_concept_list",
        "get_convert_bond_hist",
        "get_convert_bond_list",
        "get_cpi_data",
        "get_crude_oil",
        "get_currency_exchange_rate",
        "get_dividend",
        "get_dividend_plan",
        "get_dragon_tiger_list",
        "get_dragon_tiger_summary",
        "get_eco_calendar",
        "get_equity_pledge",
        "get_esg_rating",
        "get_etf_hist",
        "get_etf_list",
        "get_finance_indicators",
        "get_financial",
        "get_foreign_trade",
        "get_fund_nav",
        "get_fund_portfolio",
        "get_gdp",
        "get_gold_price",
        "get_goodwill_data",
        "get_index_components",
        "get_index_daily",
        "get_index_implied_vol",
        "get_index_minute",
        "get_index_spot",
        "get_index_valuation",
        "get_index_weight",
        "get_industry_classification",
        "get_industry_daily",
        "get_industry_list",
        "get_insider_trade",
        "get_institution_holdings",
        "get_institutional_research",
        "get_interactive_qa",
        "get_limit_down_pool",
        "get_limit_list",
        "get_limit_stats",
        "get_limit_up_pool",
        "get_lof_list",
        "get_m2_supply",
        "get_macro_indicator",
        "get_macro_series",
        "get_major_contract",
        "get_management_holdings",
        "get_margin_trading",
        "get_market_anomalies",
        "get_market_spot",
        "get_money_flow",
        "get_name_history",
        "get_new_high_low_stat",
        "get_news_data",
        "get_news_flash",
        "get_news_sentiment_daily",
        "get_news_sources",
        "get_north_money",
        "get_north_money_holdings",
        "get_peer_comparison",
        "get_performance_express",
        "get_performance_forecast",
        "get_pmi_index",
        "get_policy_news",
        "get_ppi_data",
        "get_realtime_hot",
        "get_realtime_news",
        "get_repurchase_data",
        "get_restricted_release",
        "get_sector_fund_flow",
        "get_share_structure",
        "get_shareholder_changes",
        "get_shareholder_data",
        "get_shibor_rate",
        "get_social_financing",
        "get_st_stocks",
        "get_stock_announcement",
        "get_stock_comment",
        "get_stock_daily",
        "get_stock_hk_daily",
        "get_stock_hot_rank",
        "get_stock_industry",
        "get_stock_info",
        "get_stock_list",
        "get_stock_minute",
        "get_stock_news",
        "get_technical_ranking",
        "get_top10_float_shareholders",
        "get_top_shareholders",
        "get_trading_calendar",
        "get_valuation",
        "is_available",
    }
)


def test_api_methods_match_frozen_snapshot():
    actual = frozenset(_data._API_METHODS)
    assert actual == EXPECTED_API_METHODS, (
        "analysis_v2.data 模块级 API 表面变化了——如果是本次改动有意为之"
        "（比如新增一张表、调整某个 api_expose），更新本文件的 "
        "EXPECTED_API_METHODS；如果不是，说明某处改动意外增删了一个可调用"
        "的方法名。"
    )
