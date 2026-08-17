"""一次性修复 data_cache hive partition 列类型冲突。

把指定表目录下所有分区文件的分区列（如 date / ex_date / report_date）
统一重写为 date32[day]，避免 duckdb/pyarrow dataset 扫描时报
"Hive partition mismatch" / "Field X has incompatible types"。

只动「稳定数据层」(market_data/daily、quarterly、meta、snapshot)。
不在本轮范围：frozen 数据 + temp/* 输出目录 + .bak 备份目录。

Usage:
  uv run python scripts/fix/fix_hive_partition_types.py --tables stock_valuation,daily_basic
  uv run python scripts/fix/fix_hive_partition_types.py --dry-run

默认 P0 表:
  stock_valuation, daily_basic, stock_daily, index_daily, index_daily_basic,
  industry_daily, money_flow, north_money, north_holdings, macro_indicator, dividend
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pac
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_ROOT = ROOT / "data_cache" / "market_data"

# (子目录, 分区列名, 期望统一类型)
DEFAULT_TABLES: dict[str, tuple[str, str]] = {
    # daily
    "daily_basic": ("daily/daily_basic", "date"),
    "stock_valuation": ("daily/stock_valuation", "date"),
    "stock_daily": ("daily/stock_daily", "date"),
    "index_daily": ("daily/index_daily", "date"),
    "index_daily_basic": ("daily/index_daily_basic", "date"),
    "index_valuation": ("daily/index_valuation", "date"),
    "industry_daily": ("daily/industry_daily", "date"),
    "money_flow": ("daily/money_flow", "date"),
    "north_money": ("daily/north_money", "date"),
    "north_holdings": ("daily/north_holdings", "date"),
    "macro_indicator": ("daily/macro_indicator", "date"),
    "adj_factor": ("daily/adj_factor", "date"),
    "fund_nav": ("daily/fund_nav", "date"),
    "etf_hist": ("daily/etf_hist", "date"),
    "convert_bond_hist": ("daily/convert_bond_hist", "date"),
    "ah_premium": ("daily/ah_premium", "date"),
    "limit_data": ("daily/limit_data", "date"),
    # quarterly
    "financial_income": ("quarterly/financial_income", "report_date"),
    "financial_balance": ("quarterly/financial_balance", "report_date"),
    "financial_cashflow": ("quarterly/financial_cashflow", "report_date"),
    "fina_indicator": ("quarterly/fina_indicator", "report_date"),
    "finance_indicators": ("quarterly/finance_indicators", "report_date"),
    "balance_detailed": ("quarterly/balance_detailed", "report_date"),
    "income_detailed": ("quarterly/income_detailed", "report_date"),
    "cashflow_detailed": ("quarterly/cashflow_detailed", "report_date"),
    "express": ("quarterly/express", "report_date"),
    "forecast": ("quarterly/forecast", "report_date"),
    "audit_opinion": ("quarterly/audit_opinion", "report_date"),
    "goodwill": ("quarterly/goodwill", "report_date"),
    "shareholder": ("quarterly/shareholder", "report_date"),
    "institution_holdings": ("quarterly/institution_holdings", "report_date"),
    "top10_float_shareholders": ("quarterly/top10_float_shareholders", "report_date"),
    "top_shareholders": ("quarterly/top_shareholders", "report_date"),
    "analyst_forecast": ("quarterly/analyst_forecast", "report_date"),
    # meta
    "dividend": ("meta/dividend", "ex_date"),
    "industry": ("meta/industry", "fetch_date"),
    "stock_info": ("meta/stock_info", "fetch_date"),
    "trading_calendar": ("meta/trading_calendar", "fetch_date"),
    "concept_list": ("meta/concept_list", "fetch_date"),
    "concept_member": ("meta/concept_member", "fetch_date"),
    "name_history": ("meta/name_history", "effective_date"),
    "st_history": ("meta/st_history", "date"),
    "etf_list": ("meta/etf_list", "fetch_date"),
    "fund_list": ("meta/fund_list", "fetch_date"),
    "lof_list": ("meta/lof_list", "fetch_date"),
    "convert_bond_list": ("meta/convert_bond_list", "fetch_date"),
    "news_sources": ("meta/news_sources", "fetch_date"),
    # snapshot
    "index_components": ("snapshot/index_components", "date"),
    "index_spot": ("snapshot/index_spot", "date"),
}


def fix_table(table_name: str, dry_run: bool = False) -> dict:
    """返回 {"scanned": N, "fixed": N, "errors": N, "types": {...}}."""
    if table_name not in DEFAULT_TABLES:
        raise ValueError(f"unknown table: {table_name}")
    sub, part_col = DEFAULT_TABLES[table_name]
    base = CACHE_ROOT / sub
    if not base.exists():
        return {"scanned": 0, "fixed": 0, "errors": 0, "missing": 1, "types": {}}
    parts = sorted(base.glob(f"{part_col}=*/*.parquet"))
    scanned = fixed = errors = 0
    type_counter: dict[str, int] = {}
    for p in parts:
        try:
            pf = pq.ParquetFile(str(p))
            scanned += 1
            if part_col not in pf.schema_arrow.names:
                # 表的 schema 不含分区列（如 stock_valuation/stock_daily），
                # 仅依赖 hive partition 注入，跳过
                type_counter["(no_internal_col)"] = (
                    type_counter.get("(no_internal_col)", 0) + 1
                )
                continue
            f = pf.schema_arrow.field(part_col)
            ty = str(f.type)
            type_counter[ty] = type_counter.get(ty, 0) + 1
            if ty == "date32[day]":
                continue
            t = pf.read()
            col = t.column(part_col)
            if (
                pa.types.is_dictionary(col.type)
                or pa.types.is_string(col.type)
                or pa.types.is_large_string(col.type)
            ):
                casted = col.cast(pa.date32())
            elif pa.types.is_timestamp(col.type):
                casted = pac.cast(col, pa.date32())
            else:
                casted = col.cast(pa.date32())
            new_t = t.set_column(t.schema.get_field_index(part_col), part_col, casted)
            if not dry_run:
                tmp = p.with_suffix(".parquet.tmp")
                pq.write_table(new_t, tmp, compression="snappy")
                shutil.move(str(tmp), str(p))
            fixed += 1
        except Exception as e:
            errors += 1
            logging.warning("  ERR %s: %s", p.parent.name, str(e)[:80])
    return {"scanned": scanned, "fixed": fixed, "errors": errors, "types": type_counter}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tables",
        default=",".join(
            [
                "stock_valuation",
                "daily_basic",
                "stock_daily",
                "index_daily",
                "index_daily_basic",
                "industry_daily",
                "money_flow",
                "north_money",
                "north_holdings",
                "macro_indicator",
                "dividend",
            ]
        ),
        help="comma-separated table names",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    total = {"scanned": 0, "fixed": 0, "errors": 0}
    for t in args.tables.split(","):
        t = t.strip()
        if not t:
            continue
        logging.info("=== %s ===", t)
        res = fix_table(t, dry_run=args.dry_run)
        logging.info(
            "  scanned=%d fixed=%d errors=%d types=%s",
            res["scanned"],
            res["fixed"],
            res["errors"],
            res.get("types", {}),
        )
        for k in ("scanned", "fixed", "errors"):
            total[k] += res.get(k, 0)
    logging.info(
        "TOTAL scanned=%d fixed=%d errors=%d",
        total["scanned"],
        total["fixed"],
        total["errors"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
