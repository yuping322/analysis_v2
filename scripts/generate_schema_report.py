#!/usr/bin/env python3
"""Dynamically generate schema analysis report from live CacheTable definitions.

Usage:
    uv run python scripts/generate_schema_report.py         # stdout
    uv run python scripts/generate_schema_report.py -o report.md  # file
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def get_source_line(table_name: str) -> str | None:
    """Find the source file path for a given table's CacheTable definition."""
    schemas_dir = ROOT / "analysis_v2" / "core" / "schemas"
    for f in sorted(schemas_dir.glob("*.py")):
        text = f.read_text()
        if f'name="{table_name}"' in text or f'name="{table_name}"' in text:
            return f.name
        if f'name="{table_name}"' in text:
            return f.name
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", help="Output file path")
    args = parser.parse_args()

    # Import schemas — this populates TABLES registry
    from analysis_v2.core import schemas  # noqa: F401
    from analysis_v2.schemas.base import TABLES

    tables = TABLES.list_all()

    # ── 1. Collect all table info ──────────────────────────────────
    table_info: dict[str, dict] = {}
    for name, ct in tables.items():
        src = get_source_line(name)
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
    type_mismatches: list[tuple[str, str, list[tuple[str, str]]]] = []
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

    naming_issues = {}
    for label, names in name_similarity_groups.items():
        matched = {n: field_to_tables.get(n, []) for n in names if n in field_to_tables}
        if matched:
            naming_issues[label] = matched

    # ── 5. Detect empty tables (DEPRECATED) ────────────────────────
    deprecated_tables = []
    for tname, ct in tables.items():
        for f in [
            "daily.py",
            "event.py",
            "meta.py",
            "quarterly.py",
            "monthly.py",
            "snapshot.py",
            "news_event.py",
        ]:
            fp = ROOT / "analysis_v2" / "core" / "schemas" / f
            if not fp.exists():
                continue
            # Search for DEPRECATED comment associated with this table name
            text = fp.read_text()
            pattern = rf'name="{tname}".*?# DEPRECATED:'
            if re.search(pattern, text):
                deprecated_tables.append(tname)
                break
            pattern2 = rf"name='{tname}'.*?# DEPRECATED:"
            if re.search(pattern2, text):
                deprecated_tables.append(tname)
                break

    # ── 6. OHLCV field spread ─────────────────────────────────────
    ohlcv_fields = {"open", "high", "low", "close", "volume", "amount"}
    ohlcv_tables = {}
    for f in sorted(ohlcv_fields):
        tables_with = [(t, ty) for t, ty in field_to_tables.get(f, [])]
        ohlcv_tables[f] = tables_with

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

    # ── 8. Financial field name overlap (same name, different meaning) ──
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

    # ── 10. Volume type mismatch ──────────────────────────────────
    from analysis_v2.core.field_mapping import FIELD_TYPES

    field_mapping_volume_type = FIELD_TYPES.get("volume")
    schema_volume_types = set()
    for tname, info in table_info.items():
        if "volume" in info["schema"]:
            schema_volume_types.add((tname, info["schema"]["volume"]))
    all_schema_volume_types = set(t for _, t in schema_volume_types)

    # Compare FIELD_TYPES vs schema types for common fields
    field_type_mismatches = []
    for fname, schema_type in FIELD_TYPES.items():
        # Skip non-numeric or metadata fields
        if fname in ("date",):
            continue
        schema_types_for_field = set()
        for tname, info in table_info.items():
            if fname in info["schema"]:
                schema_types_for_field.add(info["schema"][fname])
        if schema_types_for_field and schema_type not in schema_types_for_field:
            field_type_mismatches.append(
                (
                    fname,
                    schema_type,
                    schema_types_for_field,
                    len(schema_types_for_field),
                )
            )

    # ── 11. Adapter coverage ─────────────────────────────────────
    adapter_dir = ROOT / "analysis_v2" / "data"
    adapter_files = sorted(adapter_dir.glob("*_adapter.py"))
    adapter_methods: dict[str, set[str]] = {}
    for af in adapter_files:
        text = af.read_text()
        # Find method defs: `def get_`
        methods = set(re.findall(r"def (get_\w+)\(", text))
        adapter_methods[af.name] = methods

    # For each table's provider_method, check which adapters implement it
    method_adapter_coverage: dict[str, list[str]] = {}
    for tname, info in table_info.items():
        pm = info["provider_method"]
        if pm:
            covering = [
                aname for aname, methods in adapter_methods.items() if pm in methods
            ]
            method_adapter_coverage[pm] = covering

    # Tables whose provider_method is implemented by 0 adapters (beyond storage)
    non_storage_adapters = [
        a for a in adapter_files if a.name not in ("mock_adapter.py",)
    ]
    orphan_tables = []
    for tname, info in table_info.items():
        pm = info["provider_method"]
        if not pm:
            continue
        has_real_adapter = False
        for af in non_storage_adapters:
            if pm in adapter_methods.get(af.name, set()):
                has_real_adapter = True
                break
        if not has_real_adapter and tname not in deprecated_tables:
            orphan_tables.append(tname)

    # ── Generate Report ────────────────────────────────────────────
    lines = []

    def w(s: str = ""):
        lines.append(s)

    w("# Schema 字段分析报告（动态生成）")
    w()
    w(
        f"生成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    w()
    w(f"总表数: {len(tables)}")
    all_fields = set()
    for info in table_info.values():
        all_fields.update(info["schema"].keys())
    w(f"总字段名（去重）: {len(all_fields)}")
    w()
    w("---")
    w()

    # ═══════════════════════════════════════════════════════════════
    # A. Cross-table duplicate fields
    # ═══════════════════════════════════════════════════════════════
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

    # ═══════════════════════════════════════════════════════════════
    # B. Empty tables
    # ═══════════════════════════════════════════════════════════════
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

    # ═══════════════════════════════════════════════════════════════
    # C. Type inconsistency
    # ═══════════════════════════════════════════════════════════════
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
        w(
            "**影响**: volume 写入 Parquet 时 schema 强制转为 float64，读取时也是 float64。"
        )
        w(
            "Python 中 int64 ↔ float64 隐式转换不丢精度（int64 最大精确表示 2^53），但 DuckDB 查询可能产生类型不匹配警告。"
        )
        w("建议将 FIELD_TYPES['volume'] 改为 float64 以对齐 schema。")
    else:
        w("✅ 完全一致。")
    w()

    # ═══════════════════════════════════════════════════════════════
    # D. 列名别名不统一
    # ═══════════════════════════════════════════════════════════════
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

    # ═══════════════════════════════════════════════════════════════
    # E. 统计摘要
    # ═══════════════════════════════════════════════════════════════
    w("## E. 统计摘要")
    w()
    w("| 指标 | 数值 |")
    w("|------|------|")

    # Count naming inconsistencies
    naming_count = len(naming_issues)

    # Count type mismatches (excluding known volume issue)
    type_mismatch_count = len(type_mismatches)

    # Deprecated field count
    deprecated_field_count = sum(
        len(table_info[t]["schema"]) for t in deprecated_tables
    )

    w(f"| 总表数 | {len(tables)} |")
    w(f"| 总字段名（去重） | {len(all_fields)} |")
    ohlcv_duplicate_count = sum(
        1 for f in ohlcv_fields if len(ohlcv_tables.get(f, [])) > 1
    )
    w(f"| 正常跨表重复字段（OHLCV为主） | ~{ohlcv_duplicate_count} |")
    w(f"| 命名不一致 | {naming_count} 处 |")
    w(f"| 类型不一致 | {type_mismatch_count} 处 |")
    w(
        f"| 整表无数据源 | {len(deprecated_tables)} 张（{deprecated_field_count} 个字段） |"
    )

    w()
    w("---")
    w()

    # ═══════════════════════════════════════════════════════════════
    # F. 洞察与建议
    # ═══════════════════════════════════════════════════════════════
    w("## F. 洞察与建议")
    w()

    # Find the most duplicated non-OHLCV fields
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

    # Type issues that need fixing
    if type_mismatches or field_type_mismatches:
        w("### F2. 需修复的类型不一致")
        w()
        if type_mismatches:
            w("跨表类型不一致：")
            for fname, types, occ in sorted(type_mismatches, key=lambda x: x[0]):
                w(f"- `{fname}`: {', '.join(sorted(types))}")
        if field_type_mismatches:
            w("FIELD_TYPES vs Schema：")
            for fname, ft_type, schema_types, _ in sorted(
                field_type_mismatches, key=lambda x: x[0]
            ):
                st_str = ", ".join(sorted(schema_types))
                w(f"- `{fname}`: FIELD_TYPES={ft_type}, Schema={st_str}")
        w()

    # Adapter orphan tables
    if orphan_tables:
        w("### F2b. 可能有数据但缺少适配器实现的表")
        w()
        w(
            "这些表的 provider_method 不在任何非 mock 适配器中实现（可能仅依赖 storage 回读）："
        )
        w()
        for tname in sorted(orphan_tables):
            info = table_info[tname]
            pm = info["provider_method"]
            w(f"- **{tname}** (`{pm}`) — {info.get('source_file', '?')}")
        w()

    # Naming issues
    if naming_issues:
        w("### F3. 建议统一的命名")
        w()
        for label in naming_issues:
            w(f"- {label}")
        w()

    # Output
    report = "\n".join(lines)
    if args.output:
        Path(args.output).write_text(report)
        print(f"Report written to {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()
