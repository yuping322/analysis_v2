"""View 派发解析结果的冻结快照。

`View.__getattr__`（`data/mixin.py`）按四段顺序解析 `get_*` 方法名：
domains mixin 覆盖 → TableDef 表名直配 → TableDef.provider_method 兜底 →
OperationDef 转发。这四段谁赢由代码里散落的优先级规则决定，本文件把"每个
名字实际解析到哪一段"整体冻结成一张表——后续任何一次改动派发逻辑（合并
mixin、加装配期校验、缓存解析结果……），这张表的 diff 就是"解析结果发生了
什么变化"的完整清单，不用每次都去读 `__getattr__` 的实现来确认没改坏。

`_origin()` 是对 `View.__getattr__` 优先级规则的独立复刻（不读 View 实例
内部属性），这样这个测试既检验"派发规则"这个概念本身没有漂移，也不会因为
View 的内部字段名变化（如 Step 3 把 `_mixins` 摊平成 `_overrides`）而跟着重写。
见 docs/design/table_contract_dispatch_consolidation_20260902.md Step 0。
"""

from __future__ import annotations

from analysis_v2.data.production import ALL_MIXINS
from analysis_v2.schemas import _load_all_operation_defs, _load_all_table_defs
from analysis_v2.schemas.base import resolve_provider_method

# 2026-09-02 生成，见上面模块 docstring 引用的设计文档 Step 0。
# 全量快照——变化必须是一次有意识的裁决（比如 Step 1 删掉某个 OperationDef
# 声明），不能是派发逻辑改动的意外副作用。
EXPECTED_ORIGINS: dict[str, str] = {
    "get_adj_factor": "table",
    "get_ah_premium": "table",
    "get_analyst_forecast": "table",
    "get_analyst_report": "table",
    "get_audit_opinion": "table",
    "get_balance_detailed": "table",
    "get_below_net_asset_stat": "override",
    "get_block_deal": "override",
    "get_block_deal_summary": "override",
    "get_block_trade": "table",
    "get_bond_yield": "table",
    "get_call_auction": "override",
    "get_cashflow_detailed": "table",
    "get_commodity_futures_daily": "table",
    "get_concept_constituents": "override",
    "get_concept_list": "override",
    "get_concept_member": "table",
    "get_concept_sentiment": "override",
    "get_convert_bond_hist": "table",
    "get_convert_bond_list": "override",
    "get_cpi_data": "table",
    "get_crude_oil": "table",
    "get_currency_exchange_rate": "table",
    "get_daily_basic": "table",
    "get_disclosure_date": "table",
    "get_dividend": "table",
    "get_dividend_detail": "table",
    "get_dividend_plan": "override",
    "get_dragon_tiger": "table",
    "get_dragon_tiger_detail": "table",
    "get_dragon_tiger_list": "override",
    "get_dragon_tiger_summary": "provider_method",
    "get_eco_calendar": "table",
    "get_equity_pledge": "table",
    "get_esg_rating": "operation",
    "get_etf_hist": "override",
    "get_etf_list": "override",
    "get_fina_indicator": "table",
    "get_finance_indicators": "table",
    "get_financial": "override",
    "get_financial_balance": "table",
    "get_financial_batch": "override",
    "get_financial_cashflow": "table",
    "get_financial_income": "table",
    "get_foreign_trade": "table",
    "get_fund_list": "override",
    "get_fund_nav": "table",
    "get_fund_portfolio": "override",
    "get_fund_share": "override",
    "get_gdp": "provider_method",
    "get_gdp_data": "table",
    "get_gold_price": "table",
    "get_goodwill": "table",
    "get_goodwill_data": "provider_method",
    "get_income_detailed": "table",
    "get_index_components": "override",
    "get_index_daily": "override",
    "get_index_daily_basic": "table",
    "get_index_implied_vol": "override",
    "get_index_minute": "table",
    "get_index_monthly": "table",
    "get_index_spot": "override",
    "get_index_valuation": "override",
    "get_index_weekly": "table",
    "get_index_weight": "override",
    "get_industry": "table",
    "get_industry_classification": "override",
    "get_industry_daily": "override",
    "get_industry_list": "override",
    "get_industry_news_sentiment": "override",
    "get_insider_trade": "table",
    "get_institution_holdings": "table",
    "get_institutional_research": "table",
    "get_interactive_qa": "operation",
    "get_limit_data": "table",
    "get_limit_down_pool": "override",
    "get_limit_list": "provider_method",
    "get_limit_price": "provider_method",
    "get_limit_stats": "table",
    "get_limit_up_pool": "override",
    "get_limit_up_pool_detailed": "override",
    "get_lof_list": "override",
    "get_m2_supply": "table",
    "get_macro_indicator": "override",
    "get_macro_series": "override",
    "get_major_contract": "table",
    "get_management_holdings": "override",
    "get_margin_trading": "table",
    "get_market_anomalies": "operation",
    "get_market_spot": "override",
    "get_money_flow": "table",
    "get_name_history": "table",
    "get_new_high_low_stat": "operation",
    "get_news_data": "operation",
    "get_news_flash": "table",
    "get_news_raw": "table",
    "get_news_sentiment_daily": "table",
    "get_news_sources": "table",
    "get_north_holdings": "table",
    "get_north_money": "table",
    "get_north_money_holdings": "provider_method",
    "get_peer_comparison": "override",
    "get_performance_express": "table",
    "get_performance_forecast": "table",
    "get_pledge_detail": "provider_method",
    "get_pmi_index": "table",
    "get_policy_news": "operation",
    "get_ppi_data": "table",
    "get_realtime_hot": "operation",
    "get_realtime_news": "operation",
    "get_repurchase": "table",
    "get_repurchase_data": "override",
    "get_restricted_release": "table",
    "get_revenue_composition": "table",
    "get_share_structure": "table",
    "get_shareholder": "table",
    "get_shareholder_changes": "table",
    "get_shareholder_data": "provider_method",
    "get_shibor_rate": "table",
    "get_social_financing": "table",
    "get_st_history": "table",
    "get_st_stocks": "override",
    "get_stk_limit_price": "table",
    "get_stock_announcement": "table",
    "get_stock_comment": "override",
    "get_stock_daily": "override",
    "get_stock_hot_rank": "table",
    "get_stock_industry": "override",
    "get_stock_info": "override",
    "get_stock_list": "operation",
    "get_stock_minute": "override",
    "get_stock_monthly": "table",
    "get_stock_news": "table",
    "get_stock_pledge_detail": "table",
    "get_stock_suspend": "table",
    "get_stock_valuation": "table",
    "get_stock_weekly": "table",
    "get_supported_markets": "override",
    "get_technical_ranking": "override",
    "get_theme_basket": "provider_method",
    "get_theme_list": "provider_method",
    "get_theme_meta": "table",
    "get_theme_stock": "table",
    "get_top10_float_shareholders": "table",
    "get_top_shareholders": "table",
    "get_trading_calendar": "override",
    "get_valuation": "provider_method",
    "resolve_symbol_themes": "operation",
}


def _compute_origins() -> dict[str, str]:
    table_defs = _load_all_table_defs()
    op_defs = _load_all_operation_defs()

    mixin_names: set[str] = set()
    for cls in ALL_MIXINS:
        for k in cls.__dict__:
            if k.startswith("get_"):
                mixin_names.add(k)

    table_names = {td.name for td in table_defs}
    pm_index: dict[str, str] = {}
    for td in table_defs:
        pm = resolve_provider_method(td)
        if pm and pm not in pm_index:
            pm_index[pm] = td.name

    op_names = {op.method for op in op_defs}

    all_names = (
        mixin_names | {f"get_{n}" for n in table_names} | set(pm_index) | op_names
    )

    def origin(name: str) -> str:
        if name in mixin_names:
            return "override"
        if name.startswith("get_") and name[len("get_") :] in table_names:
            return "table"
        if name in pm_index:
            return "provider_method"
        if name in op_names:
            return "operation"
        return "missing"

    return {n: origin(n) for n in sorted(all_names)}


def test_dispatch_origins_match_frozen_snapshot():
    actual = _compute_origins()
    assert actual == EXPECTED_ORIGINS, (
        "View 的派发解析结果发生了变化——如果这是本次改动有意为之的裁决"
        "（比如 Step 1 删除某个被遮蔽的 OperationDef 声明），更新本文件的 "
        "EXPECTED_ORIGINS 并在提交信息里说明；如果不是，说明某处改动意外"
        "改变了某个 get_* 方法的解析路径。"
    )
