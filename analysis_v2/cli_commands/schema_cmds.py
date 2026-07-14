"""Schema domain — data dictionary & schema quality analysis.

Two subcommands merged from scripts/:
  - schema dictionary  ← scripts/export_data_dictionary.py
  - schema report      ← scripts/generate_schema_report.py
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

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
    "news_sentiment_daily": "DEPRECATED (2026-07-13): 不再同步, 全部 adapter 返回空",
    "share_structure": "仅 Tushare/AKShare 有实现",
}

# 用于 detect_empty_tables 的 schema 文件列表
_SCHEMA_FILES = [
    "daily.py",
    "event.py",
    "meta.py",
    "quarterly.py",
    "monthly.py",
    "snapshot.py",
    "news_event.py",
]


# ─────────────────────────────────────────────────────────────────────────
# Common helpers
# ─────────────────────────────────────────────────────────────────────────


def _ensure_schemas_loaded() -> None:
    """Import all schema modules to populate TABLES registry."""
    import analysis_v2.core.schemas.daily  # noqa: F401
    import analysis_v2.core.schemas.event  # noqa: F401
    import analysis_v2.core.schemas.meta  # noqa: F401
    import analysis_v2.core.schemas.monthly  # noqa: F401
    import analysis_v2.core.schemas.news_event  # noqa: F401
    import analysis_v2.core.schemas.quarterly  # noqa: F401
    import analysis_v2.core.schemas.snapshot  # noqa: F401


def _schemas_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "core" / "schemas"


def _data_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data"


def _get_source_file(table_name: str) -> str | None:
    """Find the source file path for a given table's CacheTable definition."""
    schemas_dir = _schemas_dir()
    for f in sorted(schemas_dir.glob("*.py")):
        text = f.read_text()
        if f'name="{table_name}"' in text:
            return f.name
    return None


# ─────────────────────────────────────────────────────────────────────────
# dictionary subcommand
# ─────────────────────────────────────────────────────────────────────────


def _classify_table(table) -> str:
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
        "news_sentiment_daily"  # DEPRECATED (2026-07-13),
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


def _format_table(table) -> str:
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


def _generate_dictionary(tables: dict) -> str:
    lines = []
    lines.append("# 数据字典")
    lines.append("")
    lines.append(f"> 自动从 schema 定义生成，共 {len(tables)} 张表。")
    lines.append("> 运行 `analysis-v2 schema dictionary` 重新生成。")
    lines.append("")
    lines.append("---")
    lines.append("")

    categories: dict[str, list] = {}
    for name, table in sorted(tables.items()):
        cat = _classify_table(table)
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
            lines.append(_format_table(table))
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


def _cmd_dictionary(args: argparse.Namespace) -> None:
    from analysis_v2.core.schemas.base import TABLES

    _ensure_schemas_loaded()
    tables = TABLES.list_all()
    doc = _generate_dictionary(tables)

    if args.output:
        out_path = Path(args.output)
    else:
        out_path = Path(__file__).resolve().parent.parent.parent / "docs" / "data_dictionary.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    print(f"数据字典已生成: {out_path}")
    print(f"共 {len(tables)} 张表")


# ─────────────────────────────────────────────────────────────────────────
# report subcommand
# ─────────────────────────────────────────────────────────────────────────


def _detect_deprecated_tables(tables: dict) -> list[str]:
    """Find tables marked DEPRECATED in schema source files."""
    deprecated_tables: list[str] = []
    schemas_dir = _schemas_dir()
    for tname in tables:
        for fname in _SCHEMA_FILES:
            fp = schemas_dir / fname
            if not fp.exists():
                continue
            text = fp.read_text()
            pattern = rf'name="{tname}".*?# DEPRECATED:'
            if re.search(pattern, text):
                deprecated_tables.append(tname)
                break
            pattern2 = rf"name='{tname}'.*?# DEPRECATED:"
            if re.search(pattern2, text):
                deprecated_tables.append(tname)
                break
    return deprecated_tables


def _cmd_report(args: argparse.Namespace) -> None:
    from analysis_v2.core.field_mapping import FIELD_TYPES
    from analysis_v2.core.schemas.base import TABLES

    _ensure_schemas_loaded()
    tables = TABLES.list_all()

    # ── 1. Collect all table info ──────────────────────────────────
    table_info: dict[str, dict] = {}
    for name, ct in tables.items():
        src = _get_source_file(name)
        table_info[name] = {
            "name": name,
            "schema": dict(ct.schema),
            "primary_key": list(ct.primary_key),
            "provider_method": ct.provider_method,
            "custom_storage": ct.custom_storage,
            "source_file": src,
            "frequency": ct.frequency,
            "storage_layer": ct.storage_layer,
        }

    # ── 2. Cross-table field duplication ───────────────────────────
    field_to_tables: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for tname, info in table_info.items():
        for fname, ftype in info["schema"].items():
            field_to_tables[fname].append((tname, ftype))

    # ── 3. Type inconsistency (same field name, different type) ────
    type_mismatches: list[tuple[str, set, list[tuple[str, str]]]] = []
    for fname, occurrences in field_to_tables.items():
        types = set(t for _, t in occurrences)
        if len(types) > 1:
            type_mismatches.append((fname, types, occurrences))

    # ── 4. Detect naming inconsistencies ───────────────────────────
    name_similarity_groups = {
        "_source vs source": {"_source", "source"},
        "first_time vs first_limit_time": {"first_time", "first_limit_time"},
        "last_time vs last_limit_time": {"last_time", "last_limit_time"},
        "market_cap vs total_mv": {"market_cap", "total_mv"},
        "circulating_market_cap vs circ_mv vs float_mkt_cap": {
            "circulating_market_cap",
            "circ_mv",
            "float_mkt_cap",
        },
        "net_inflow_super vs super_large_net_inflow": {
            "net_inflow_super",
            "super_large_net_inflow",
        },
        "net_inflow_large vs large_net_inflow": {
            "net_inflow_large",
            "large_net_inflow",
        },
        "hold_shares vs holding_shares": {"hold_shares", "holding_shares"},
        "hold_ratio vs holding_ratio": {"hold_ratio", "holding_ratio"},
    }

    naming_issues: dict[str, dict] = {}
    for label, names in name_similarity_groups.items():
        matched = {n: field_to_tables.get(n, []) for n in names if n in field_to_tables}
        if matched:
            naming_issues[label] = matched

    # ── 5. Detect empty tables (DEPRECATED) ────────────────────────
    deprecated_tables = _detect_deprecated_tables(tables)

    # ── 6. OHLCV field spread ─────────────────────────────────────
    ohlcv_fields = {"open", "high", "low", "close", "volume", "amount"}
    ohlcv_tables: dict[str, list[tuple[str, str]]] = {}
    for f in sorted(ohlcv_fields):
        ohlcv_tables[f] = list(field_to_tables.get(f, []))

    # ── 7. Valuation / financial cross-table fields ────────────────
    valuation_fields = {
        "pe_ratio",
        "pb_ratio",
        "ps_ratio",
        "pcf_ratio",
        "peg_ratio",
        "market_cap",
        "circulating_market_cap",
        "total_shares",
        "turnover_rate",
        "dv_ratio",
        "dv_ttm",
    }
    valuation_tables: dict[str, list[tuple[str, str]]] = {}
    for f in sorted(valuation_fields):
        if f in field_to_tables:
            valuation_tables[f] = field_to_tables[f]

    # ── 8. Financial field name overlap ──
    financial_overlap_fields = {"eps", "net_profit", "roe", "revenue"}
    financial_tables_info: dict[str, list[tuple[str, str]]] = {}
    for f in sorted(financial_overlap_fields):
        if f in field_to_tables:
            financial_tables_info[f] = field_to_tables[f]

    # ── 9. A5: same name, different entity ────────────────────────
    same_name_diff_meaning = {
        "name": [
            "stock_info",
            "etf_list",
            "limit_up_pool",
            "stock_comment",
            "esg_rating",
            "industry",
            "block_trade",
            "news_sources",
            "lof_list",
            "convert_bond_list",
        ],
        "change": ["index_spot", "top_shareholders", "stock_daily"],
        "holding_shares": ["top_shareholders", "fund_portfolio"],
        "premium_rate": ["block_trade", "ah_premium", "convert_bond_hist"],
    }

    # ── 10. FIELD_TYPES vs Schema types ──────────────────────────
    field_type_mismatches = []
    for fname, schema_type in FIELD_TYPES.items():
        if fname in ("date",):
            continue
        schema_types_for_field = set()
        for tname, info in table_info.items():
            if fname in info["schema"]:
                schema_types_for_field.add(info["schema"][fname])
        if schema_types_for_field and schema_type not in schema_types_for_field:
            field_type_mismatches.append(
                (fname, schema_type, schema_types_for_field, len(schema_types_for_field))
            )

    # ── 11. Adapter coverage ─────────────────────────────────────
    adapter_dir = _data_dir()
    adapter_files = sorted(adapter_dir.glob("*_adapter.py"))
    adapter_methods: dict[str, set[str]] = {}
    for af in adapter_files:
        text = af.read_text()
        methods = set(re.findall(r"def (get_\w+)\(", text))
        adapter_methods[af.name] = methods

    non_storage_adapters = [a for a in adapter_files if a.name != "mock_adapter.py"]
    orphan_tables: list[str] = []
    for tname, info in table_info.items():
        pm = info["provider_method"]
        if not pm:
            continue
        has_real_adapter = any(
            pm in adapter_methods.get(af.name, set()) for af in non_storage_adapters
        )
        if not has_real_adapter and tname not in deprecated_tables:
            orphan_tables.append(tname)

    # ── Generate Report ────────────────────────────────────────────
    lines: list[str] = []

    def w(s: str = ""):
        lines.append(s)

    from datetime import datetime

    w("# Schema 字段分析报告（动态生成）")
    w()
    w(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w()
    w(f"总表数: {len(tables)}")
    all_fields = set()
    for info in table_info.values():
        all_fields.update(info["schema"].keys())
    w(f"总字段名（去重）: {len(all_fields)}")
    w()
    w("---")
    w()

    # A. Cross-table duplicate fields
    w("## A. 跨表重复字段")
    w()

    w("### A1. OHLCV 基础行情字段")
    w()
    w("| 字段 | 出现表数 | 出现表 |")
    w("|------|---------|--------|")
    for f in sorted(ohlcv_fields):
        entries = ohlcv_tables.get(f, [])
        count = len(entries)
        table_names = ", ".join(t for t, _ in entries)
        w(f"| **{f}** | {count} | {table_names} |")
    w()
    w("**判定**: ✅ 正常，按不同标的和频率自然出现。")
    w()

    w("### A2. 估值/市值字段（跨表冗余）")
    w()
    w("| 字段 | 出现表数 | 出现表 |")
    w("|------|---------|--------|")
    for f in sorted(valuation_tables.keys()):
        entries = valuation_tables[f]
        count = len(entries)
        table_names = ", ".join(t for t, _ in entries)
        w(f"| **{f}** | {count} | {table_names} |")
    w()

    w("### A3. 财务字段同名不同口径")
    w()
    w("| 字段 | 出现表 |")
    w("|------|--------|")
    for f in sorted(financial_tables_info.keys()):
        entries = financial_tables_info[f]
        table_names = ", ".join(f"{t}({ty})" for t, ty in entries)
        w(f"| **{f}** | {table_names} |")
    w()

    w("### A4. 字段命名不一致")
    w()
    for label, groups in naming_issues.items():
        w(f"- **{label}**:")
        for field, occ in groups.items():
            w(f"  - `{field}` → {', '.join(t for t, _ in occ)}")
    w()

    w("### A5. 相同字段名、不同实体含义")
    w()
    w("| 字段 | 出现表 |")
    w("|------|--------|")
    for f, tables_list in same_name_diff_meaning.items():
        present = [t for t in tables_list if t in table_info]
        w(f"| **{f}** | {', '.join(present)} |")
    w()

    # B. Empty tables
    w("## B. 无数据源表（DEPRECATED - 所有 adapter 返回空 DataFrame）")
    w()
    if deprecated_tables:
        w(f"共 **{len(deprecated_tables)}** 张表：")
        w()
        w("| # | 表名 | 字段数 | 定义位置 |")
        w("|---|------|--------|---------|")
        for i, tname in enumerate(sorted(deprecated_tables), 1):
            info = table_info[tname]
            src = info.get("source_file", "?")
            w(f"| {i} | **{tname}** | {len(info['schema'])} | {src} |")
    else:
        w("（无）")
    w()

    # C. Type inconsistency
    w("## C. 类型不一致")
    w()

    w("### C1. 跨表类型不一致")
    w()
    if type_mismatches:
        w("| 字段 | 类型集合 | 出现表 |")
        w("|------|---------|--------|")
        for fname, types, occ in sorted(type_mismatches, key=lambda x: x[0]):
            type_str = ", ".join(sorted(types))
            table_str = ", ".join(f"{t}({ty})" for t, ty in occ)
            w(f"| **{fname}** | {type_str} | {table_str} |")
    else:
        w("✅ 所有字段在不同表中类型一致。")
    w()

    w("### C2. FIELD_TYPES vs Schema 类型不一致")
    w()
    w("`field_mapping.py:FIELD_TYPES` 中定义的类型与 schema 定义不一致：")
    w()
    if field_type_mismatches:
        w("| 字段 | FIELD_TYPES 类型 | Schema 类型集合 | 涉及表数 |")
        w("|------|-----------------|----------------|---------|")
        for fname, ft_type, schema_types, count in sorted(
            field_type_mismatches, key=lambda x: x[0]
        ):
            st_str = ", ".join(sorted(schema_types))
            w(f"| **{fname}** | {ft_type} | {st_str} | {count} |")
        w()
        w("**影响**: volume 写入 Parquet 时 schema 强制转为 float64，读取时也是 float64。")
        w(
            "Python 中 int64 ↔ float64 隐式转换不丢精度（int64 最大精确表示 2^53），"
            "但 DuckDB 查询可能产生类型不匹配警告。"
        )
        w("建议将 FIELD_TYPES['volume'] 改为 float64 以对齐 schema。")
    else:
        w("✅ 完全一致。")
    w()

    # D. Aliases
    w("## D. 列名别名与适配器映射")
    w()
    w("详见 `normalizers.py` 中的 `_ADAPTER_ALIASES`：")
    w()
    aliases = {
        "hold_shares → holding_shares": "north_holdings → top_shareholders/institution_holdings",
        "hold_ratio → holding_ratio": "north_holdings → top_shareholders/institution_holdings",
        "net_inflow_super → super_large_net_inflow": "money_flow schema 名为 super_large_net_inflow",
        "net_inflow_large → large_net_inflow": "同上",
        "net_inflow_medium → medium_net_inflow": "同上",
        "net_inflow_small → small_net_inflow": "同上",
        "vol → volume": "部分数据源返回 vol",
        "first_limit_time → first_time": "limit_up_pool → limit_data",
        "last_limit_time → last_time": "limit_up_pool → limit_data",
    }
    w("| 别名映射 | 说明 |")
    w("|---------|------|")
    for alias, desc in aliases.items():
        w(f"| `{alias}` | {desc} |")
    w()

    # E. Stats summary
    w("## E. 统计摘要")
    w()
    w("| 指标 | 数值 |")
    w("|------|------|")

    naming_count = len(naming_issues)
    type_mismatch_count = len(type_mismatches)
    deprecated_field_count = sum(len(table_info[t]["schema"]) for t in deprecated_tables)

    w(f"| 总表数 | {len(tables)} |")
    w(f"| 总字段名（去重） | {len(all_fields)} |")
    ohlcv_duplicate_count = sum(1 for f in ohlcv_fields if len(ohlcv_tables.get(f, [])) > 1)
    w(f"| 正常跨表重复字段（OHLCV为主） | ~{ohlcv_duplicate_count} |")
    w(f"| 命名不一致 | {naming_count} 处 |")
    w(f"| 类型不一致 | {type_mismatch_count} 处 |")
    w(f"| 整表无数据源 | {len(deprecated_tables)} 张（{deprecated_field_count} 个字段） |")

    w()
    w("---")
    w()

    # F. Insights
    w("## F. 洞察与建议")
    w()

    field_dup_counts = []
    for fname, occurrences in field_to_tables.items():
        if fname in ohlcv_fields or fname in ("symbol", "date"):
            continue
        if len(occurrences) > 1:
            field_dup_counts.append((fname, len(occurrences), occurrences))

    field_dup_counts.sort(key=lambda x: -x[1])

    if field_dup_counts:
        w("### F1. 最高跨表重复字段（非OHLCV）")
        w()
        w("| 字段 | 出现次数 | 出现表 |")
        w("|------|---------|--------|")
        for fname, count, occ in field_dup_counts[:15]:
            tables_str = ", ".join(t for t, _ in occ)
            w(f"| **{fname}** | {count} | {tables_str} |")
        w()

    if type_mismatches or field_type_mismatches:
        w("### F2. 需修复的类型不一致")
        w()
        if type_mismatches:
            w("跨表类型不一致：")
            for fname, types, _occ in sorted(type_mismatches, key=lambda x: x[0]):
                w(f"- `{fname}`: {', '.join(sorted(types))}")
        if field_type_mismatches:
            w("FIELD_TYPES vs Schema：")
            for fname, ft_type, schema_types, _ in sorted(
                field_type_mismatches, key=lambda x: x[0]
            ):
                st_str = ", ".join(sorted(schema_types))
                w(f"- `{fname}`: FIELD_TYPES={ft_type}, Schema={st_str}")
        w()

    if orphan_tables:
        w("### F2b. 可能有数据但缺少适配器实现的表")
        w()
        w("这些表的 provider_method 不在任何非 mock 适配器中实现（可能仅依赖 storage 回读）：")
        w()
        for tname in sorted(orphan_tables):
            info = table_info[tname]
            pm = info["provider_method"]
            w(f"- **{tname}** (`{pm}`) — {info.get('source_file', '?')}")
        w()

    if naming_issues:
        w("### F3. 建议统一的命名")
        w()
        for label in naming_issues:
            w(f"- {label}")
        w()

    report = "\n".join(lines)
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"Report written to {args.output}")
    else:
        print(report)


# ─────────────────────────────────────────────────────────────────────────
# register
# ─────────────────────────────────────────────────────────────────────────


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "schema",
        help="Schema 数据字典 / 质量分析报告",
    )
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    # ── dictionary ──
    pd = sub.add_parser(
        "dictionary",
        help="从 schema 定义生成数据字典 (Markdown)",
    )
    pd.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="输出文件路径（默认 docs/data_dictionary.md）",
    )
    pd.set_defaults(handler=_cmd_dictionary)

    # ── report ──
    pr = sub.add_parser(
        "report",
        help="动态生成 schema 质量分析报告",
    )
    pr.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="输出文件路径（默认 stdout）",
    )
    pr.set_defaults(handler=_cmd_report)
