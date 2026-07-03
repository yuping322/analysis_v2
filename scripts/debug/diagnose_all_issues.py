#!/usr/bin/env python3
"""
Comprehensive data diagnostic: check ALL data_cache/market_data/ tables
for schema consistency, missing data, field naming issues, and type conflicts.

Output: data_cache/temp/audit/diagnosis_{timestamp}/
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from datetime import datetime

import pyarrow.parquet as pq

DATA_CACHE = "data_cache/market_data"
OUTPUT_DIR = None


def ensure_output_dir() -> str:
    global OUTPUT_DIR
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = f"data_cache/temp/audit/diagnosis_{ts}"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


def get_partition_info(base_dir: str, table: str):
    """Get partition schemas and detect conflicts."""
    d = os.path.join(base_dir, table)
    if not os.path.isdir(d):
        return {"exists": False, "partitions": 0}

    dirs = sorted(os.listdir(d))
    partitions = []
    seen_schemas = {}
    date_in_file = None
    first_date = dirs[0] if dirs else None
    last_date = dirs[-1] if dirs else None

    # Check up to 10 partitions spread across the range
    check_indices = set()
    if len(dirs) > 0:
        check_indices.add(0)
        if len(dirs) > 10:
            for p in [len(dirs)//4, len(dirs)//2, 3*len(dirs)//4]:
                check_indices.add(p)
        check_indices.add(len(dirs)-1)
    if len(dirs) <= 10:
        check_indices = set(range(len(dirs)))

    for idx in sorted(check_indices):
        subdir = dirs[idx]
        spath = os.path.join(d, subdir)
        if not os.path.isdir(spath):
            continue
        files = [f for f in os.listdir(spath) if f.endswith(".parquet")]
        for fname in files:
            try:
                pf = pq.ParquetFile(os.path.join(spath, fname))
                cols = [(col.name, str(col.type)) for col in pf.schema_arrow]
                schema_key = str(sorted(cols))
                if schema_key not in seen_schemas:
                    seen_schemas[schema_key] = {"first_at": subdir, "cols": cols}
                if "date" in [c[0] for c in cols] and subdir.startswith("date="):
                    if date_in_file is None:
                        date_in_file = subdir
                partitions.append({"date": subdir, "cols": cols, "rows": pf.metadata.num_rows})
            except Exception as e:
                partitions.append({"date": subdir, "error": str(e)})

    # Also check for non-directory files
    non_dir_files = []
    for f in os.listdir(d):
        if not os.path.isdir(os.path.join(d, f)) and f.endswith(".parquet"):
            non_dir_files.append(f)

    return {
        "exists": True,
        "partitions": len(dirs),
        "first_date": first_date,
        "last_date": last_date,
        "schema_variants": len(seen_schemas),
        "schemas": list(seen_schemas.values()),
        "date_column_embedded": date_in_file is not None,
        "date_embedded_sample": date_in_file,
        "non_dir_files": non_dir_files,
        "partition_errors": [p for p in partitions if "error" in p],
    }


def main():
    output_dir = ensure_output_dir()
    print(f"Output: {output_dir}/")

    all_issues = defaultdict(list)
    all_tables = defaultdict(dict)

    # Check all three storage layers
    for layer in ["daily", "quarterly", "event", "meta"]:
        base = os.path.join(DATA_CACHE, layer)
        if not os.path.isdir(base):
            continue
        for tname in sorted(os.listdir(base)):
            info = get_partition_info(os.path.join(DATA_CACHE, layer), tname)
            info["layer"] = layer
            info["table"] = tname
            all_tables[tname] = info

            # Collect issues
            if info.get("schema_variants", 0) > 1:
                all_issues["schema_inconsistency"].append(tname)
            if info.get("date_column_embedded", False):
                all_issues["date_embedded"].append(tname)
            if info.get("non_dir_files"):
                all_issues["stray_files"].append(tname)
            if info.get("partitions", 0) == 0:
                all_issues["empty"].append(tname)
            if info.get("partition_errors"):
                all_issues["read_errors"].append(tname)

    # Check for missing tables (referenced in schema but no data)
    schema_refs = {
        "stock_daily", "stock_valuation", "index_daily", "money_flow",
        "north_money", "north_holdings", "bond_yield", "margin_trading",
        "limit_data", "block_trade", "dragon_tiger", "dragon_tiger_detail",
        "ah_premium", "industry_daily", "index_valuation", "market_spot",
        "stock_minute", "adj_factor", "index_minute", "index_weight",
        "cpi_data", "ppi_data", "pmi_index", "gdp_data", "foreign_trade",
        "m2_supply", "social_financing", "shibor_rate", "gold_price",
        "crude_oil", "commodity_futures_daily", "currency_exchange_rate",
        "macro_series", "limit_up_pool", "limit_down_pool", "limit_stats",
        "block_deal_summary", "stock_suspend", "stk_limit_price",
        "daily_basic", "index_daily_basic",
        "finance_indicators", "financial_income", "financial_balance",
        "financial_cashflow", "shareholder", "analyst_forecast", "goodwill",
        "top_shareholders", "institution_holdings", "top10_float_shareholders",
        "fina_indicator", "income_detailed", "balance_detailed", "cashflow_detailed",
        "stock_info", "industry", "trading_calendar", "dividend", "concept_list",
        "concept_member", "name_history", "st_history",
        "etf_list", "etf_hist", "fund_nav", "convert_bond_list",
        "convert_bond_hist", "fund_portfolio", "lof_list", "fund_list",
        "news_sources",
    }

    existing = set(all_tables.keys())
    missing_from_disk = schema_refs - existing
    if missing_from_disk:
        all_issues["missing_tables"] = sorted(missing_from_disk)

    # Write report
    summary = {
        "total_tables_checked": len(all_tables),
        "total_issues": {k: len(v) for k, v in all_issues.items()},
        "issues": dict(all_issues),
        "tables": {
            tn: {
                "layer": info["layer"],
                "partitions": info.get("partitions", 0),
                "first": info.get("first_date"),
                "last": info.get("last_date"),
                "schema_variants": info.get("schema_variants", 0),
                "date_embedded": info.get("date_column_embedded", False),
                "stray_files": info.get("non_dir_files", []),
            }
            for tn, info in all_tables.items()
        },
        "generated_at": datetime.now().isoformat(),
    }

    report_path = os.path.join(output_dir, "diagnosis_report.json")
    with open(report_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    # Print summary
    print(f"\n{'='*60}")
    print(f"DATA DIAGNOSIS SUMMARY")
    print(f"{'='*60}")
    print(f"Total tables checked: {len(all_tables)}")
    print(f"\nIssues found:")
    for cat, names in sorted(all_issues.items()):
        print(f"  {cat}: {len(names)}")
        for n in names[:10]:
            print(f"    - {n}")
        if len(names) > 10:
            print(f"    ... and {len(names)-10} more")

    print(f"\nSchema variant details:")
    for tn, info in sorted(all_tables.items()):
        if info.get("schema_variants", 0) > 1:
            print(f"\n  {tn} ({info['layer']}): {info['schema_variants']} schema variants")
            for v in info.get("schemas", []):
                print(f"    at {v['first_at']}: {[c[0] for c in v['cols'][:8]]}...")

    print(f"\nReport saved to: {report_path}")
    return summary


if __name__ == "__main__":
    main()
