"""从 schema 定义自动生成数据字典"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def get_registered_tables():
    import analysis_v2.core.schemas.daily
    import analysis_v2.core.schemas.event
    import analysis_v2.core.schemas.meta
    import analysis_v2.core.schemas.monthly
    import analysis_v2.core.schemas.news_event
    import analysis_v2.core.schemas.quarterly
    import analysis_v2.core.schemas.snapshot  # noqa: F401
    from analysis_v2.core.schemas.base import TABLES

    return TABLES.list_all()


def classify_table(table) -> str:
    name = table.name
    storage = table.storage_layer
    if name in (
        "stock_daily",
        "stock_weekly",
        "stock_monthly",
        "stock_minute",
        "call_auction",
        "index_daily",
        "index_weekly",
        "index_monthly",
        "index_minute",
        "index_spot",
        "industry_daily",
        "market_spot",
    ):
        return "行情类（Market Data）"
    if name in (
        "stock_valuation",
        "index_valuation",
        "adj_factor",
        "daily_basic",
        "index_daily_basic",
    ):
        return "估值类（Valuation）"
    if name in ("money_flow", "north_money", "north_holdings"):
        return "资金流类（Money Flow）"
    if storage == "daily" and name in (
        "bond_yield",
        "cpi_data",
        "ppi_data",
        "pmi_index",
        "gdp_data",
        "foreign_trade",
        "m2_supply",
        "social_financing",
        "shibor_rate",
        "gold_price",
        "crude_oil",
        "currency_exchange_rate",
        "macro_indicator",
        "macro_series",
    ):
        return "宏观类（Macro）"
    if storage == "quarterly":
        if "income" in name or "balance" in name or "cashflow" in name:
            return "财务类（Financial）"
        if name in (
            "finance_indicators",
            "fina_indicator",
            "shareholder",
            "analyst_forecast",
            "goodwill",
            "income_detailed",
            "balance_detailed",
            "cashflow_detailed",
        ):
            return "财务类（Financial）"
        if name in (
            "top_shareholders",
            "top10_float_shareholders",
            "institution_holdings",
        ):
            return "股东类（Shareholder）"
    if storage == "event":
        if name in (
            "equity_pledge",
            "restricted_release",
            "repurchase",
            "performance_forecast",
            "performance_express",
            "institutional_research",
            "shareholder_changes",
            "dividend_detail",
            "stock_pledge_detail",
            "revenue_composition",
            "audit_opinion",
            "disclosure_date",
            "share_structure",
        ):
            return "公司事件类（Corporate Events）"
    if name in (
        "stock_news",
        "news_flash",
        "analyst_report",
        "insider_trade",
        "major_contract",
        "interactive_qa",
        "stock_announcement",
        "eco_calendar",
        "policy_news",
        "news_sentiment_daily",
    ):
        return "新闻资讯类（News & Events）"
    if name in (
        "dragon_tiger",
        "dragon_tiger_detail",
        "limit_data",
        "limit_up_pool",
        "limit_down_pool",
        "limit_stats",
        "block_trade",
        "block_deal_summary",
    ):
        return "事件类（Trading Events）"
    if name in (
        "concept_list",
        "concept_member",
        "industry",
        "st_history",
        "name_history",
    ):
        return "概念板块类（Concept & Industry）"
    if name in (
        "etf_list",
        "etf_hist",
        "fund_nav",
        "fund_portfolio",
        "lof_list",
        "convert_bond_list",
        "convert_bond_hist",
    ):
        return "基金/ETF/可转债类（Fund & Convertible Bond）"
    if name in (
        "stock_info",
        "trading_calendar",
        "dividend",
        "ah_premium",
        "margin_trading",
        "index_components",
        "index_weight",
        "stock_suspend",
        "stk_limit_price",
        "news_sources",
    ):
        return "辅助类（Auxiliary）"
    return "其他"


# 已知缺少通用数据源的表（供采购参考）
SOURCELESS_TABLES = {
    "call_auction": "仅 EastMoney/Tushare 有实现",
    "fund_portfolio": "仅 AKShare 有实现",
    "analyst_report": "仅 AKShare 有实现",
    "insider_trade": "仅 AKShare 有实现",
    "major_contract": "仅 AKShare 有实现",
    "interactive_qa": "仅 AKShare 有实现",
    "stock_announcement": "仅 AKShare 有实现",
    "eco_calendar": "仅 AKShare 有实现",
    "policy_news": "全部 adapter 返回空",
    "news_sentiment_daily": "全部 adapter 返回空",
    "share_structure": "仅 Tushare/AKShare 有实现",
}


def format_table(table) -> str:
    lines = []
    name = table.name
    pk = ", ".join(table.primary_key)
    storage = table.storage_layer
    freq = table.frequency

    lines.append(f"### {name}")
    lines.append(f"- 主键: {pk}")
    lines.append(f"- 存储层: {storage}, 频率: {freq}")

    if name in SOURCELESS_TABLES:
        lines.append(f"- **注意**: {SOURCELESS_TABLES[name]}")

    fields = list(table.schema.items())
    lines.append("")
    lines.append("| 字段 | 类型 | 备注 |")
    lines.append("|------|------|------|")
    for field_name, field_type in fields:
        notes = ""
        if field_name == "_source":
            notes = "数据来源标识"
        elif field_name == "adjust":
            notes = "复权类型: pre/post/none"
        elif field_name == "freq":
            notes = "分钟线频率: 1/5/15/30/60"
        elif field_name == "is_trading_day":
            notes = "是否交易日"
        lines.append(f"| {field_name} | {field_type} | {notes} |")

    lines.append("")
    return "\n".join(lines)


def generate_dictionary(tables: dict[str, dict]) -> str:
    lines = []
    lines.append("# 数据字典")
    lines.append("")
    lines.append(f"> 自动从 schema 定义生成，共 {len(tables)} 张表。")
    lines.append("> 运行 `python scripts/export_data_dictionary.py` 重新生成。")
    lines.append("")
    lines.append("---")
    lines.append("")

    categories: dict[str, list] = {}
    for name, table in sorted(tables.items()):
        cat = classify_table(table)
        categories.setdefault(cat, []).append((name, table))

    cat_order = [
        "行情类（Market Data）",
        "估值类（Valuation）",
        "资金流类（Money Flow）",
        "事件类（Trading Events）",
        "财务类（Financial）",
        "股东类（Shareholder）",
        "宏观类（Macro）",
        "公司事件类（Corporate Events）",
        "新闻资讯类（News & Events）",
        "概念板块类（Concept & Industry）",
        "基金/ETF/可转债类（Fund & Convertible Bond）",
        "辅助类（Auxiliary）",
        "其他",
    ]

    for cat in cat_order:
        if cat not in categories:
            continue
        items = categories[cat]
        lines.append(f"## {cat}")
        lines.append("")
        if cat == "辅助类（Auxiliary）":
            lines.append("> 以下为辅助工具表，非分析核心数据。")
            lines.append("")
        for name, table in items:
            lines.append(format_table(table))
        lines.append("---")
        lines.append("")

    lines.append("## 数据源可用性概览")
    lines.append("")
    lines.append("| 表名 | 覆盖情况 |")
    lines.append("|------|---------|")
    for name, note in sorted(SOURCELESS_TABLES.items()):
        lines.append(f"| {name} | {note} |")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 附录：类型差异")
    lines.append("")
    lines.append("| 字段 | field_mapping 类型 | schema 类型 | 状态 |")
    lines.append("|------|-------------------|-------------|------|")
    lines.append("| date | date | date | ✅ 已统一 |")
    lines.append("| volume | float64 | float64 | ✅ 已统一（DuckDB 兼容） |")
    lines.append("| open/high/low/close/amount | float64 | float64 | ✅ 一致 |")

    return "\n".join(lines)


def main():
    tables = get_registered_tables()
    doc = generate_dictionary(tables)

    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs",
        "data_dictionary.md",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    print(f"数据字典已生成: {out_path}")
    print(f"共 {len(tables)} 张表")


if __name__ == "__main__":
    main()
