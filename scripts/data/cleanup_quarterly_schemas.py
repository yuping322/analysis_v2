#!/usr/bin/env python3
"""清理季度财务表中的多余列（中文列名、API 原始列），只保留 schema 定义的标准列。

问题背景:
    季度财务数据 (financial_income / financial_balance / financial_cashflow)
    的 Parquet 文件中混入了中文列名（来自新浪 API）和 EM API 原始英文列名，
    因为 eastmoney/akshare adapter 在字段映射时只追加新列，没有删除原始列。

处理方式:
    - 读取每个 partition 的 data.parquet
    - 根据 schema 定义的标准列进行过滤
    - 对缺失的列填 NaN 并 cast 到正确类型
    - 写回清洗后的文件
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_CACHE = PROJECT_ROOT / "data_cache" / "market_data" / "quarterly"

# 从 quarterly.py schema 提取的标准列（按字母序）
STANDARD_SCHEMAS: dict[str, dict[str, str]] = {
    "financial_income": {
        "symbol": "string",
        "report_date": "date",
        "report_type": "string",
        "operating_revenue": "float64",
        "total_revenue": "float64",
        "operating_profit": "float64",
        "net_profit": "float64",
        "total_profit": "float64",
        "income_tax_expense": "float64",
        "net_profit_parent": "float64",
        "adjusted_net_profit": "float64",
        "operating_cost": "float64",
        "total_operating_cost": "float64",
        "sale_expense": "float64",
        "admin_expense": "float64",
        "financial_expense": "float64",
        "research_expense": "float64",
        "eps": "float64",
        "diluted_eps": "float64",
        "interest_expense": "float64",
        "interest_income": "float64",
        "non_operating_income": "float64",
        "non_operating_expense": "float64",
        "fair_value_change_income": "float64",
        "invest_income": "float64",
        "operate_net_income": "float64",
        "total_shares": "float64",
        "asset_impairment_loss": "float64",
        "minority_interest": "float64",
    },
    "financial_balance": {
        "symbol": "string",
        "report_date": "date",
        "report_type": "string",
        "total_assets": "float64",
        "total_current_assets": "float64",
        "total_non_current_assets": "float64",
        "total_liabilities": "float64",
        "total_current_liabilities": "float64",
        "total_non_current_liabilities": "float64",
        "total_equity": "float64",
        "current_assets": "float64",
        "current_liabilities": "float64",
        "equity_parent": "float64",
        "total_shares": "float64",
        "capital_reserve": "float64",
        "surplus_reserve": "float64",
        "undistributed_profit": "float64",
        "cash_equivalents": "float64",
        "long_term_debt": "float64",
        "short_term_loan": "float64",
        "bonds_payable": "float64",
        "fixed_assets": "float64",
        "notes_receivable": "float64",
        "accounts_receivable": "float64",
        "inventory": "float64",
        "prepayments": "float64",
        "other_equity_instruments": "float64",
        "construction_in_progress": "float64",
        "intangible_assets": "float64",
    },
    "financial_cashflow": {
        "symbol": "string",
        "report_date": "date",
        "report_type": "string",
        "operating_cf": "float64",
        "investing_cf": "float64",
        "financing_cf": "float64",
        "net_increase_cash": "float64",
        "goods_service_cash": "float64",
        "employee_cash": "float64",
        "tax_cash": "float64",
    },
}


def _is_chinese(s: str) -> bool:
    """Check if string contains any Chinese characters."""
    return bool(re.search(r"[一-鿿]", str(s)))


def _is_valid_col(col: str, standard_cols: set[str]) -> bool:
    """Check if a column should be kept."""
    # Always keep standard columns
    if col in standard_cols:
        return True
    # Drop Chinese-named columns
    if _is_chinese(col):
        return False
    # Drop EM API original columns (all caps / underscore)
    # These are source-specific columns like TOTAL_OPERATE_INCOME, NETCASH_OPERATE
    return False


def _cast_schema(df: pd.DataFrame, schema: dict[str, str]) -> pd.DataFrame:
    """Cast columns to target dtypes from schema, filling missing cols with NaN."""
    result = df.copy()
    for col, dtype in schema.items():
        if col not in result.columns:
            result[col] = (
                pd.NA if dtype == "string" else pd.NaT if dtype == "date" else pd.NA
            )
        try:
            result[col] = result[col].astype(dtype)
        except (ValueError, TypeError):
            result[col] = result[col]
    return result


def cleanup_table(table_name: str, dry_run: bool = True) -> dict[str, Any]:
    """Clean up a single quarterly table, removing non-standard columns."""
    schema = STANDARD_SCHEMAS[table_name]
    standard_cols = set(schema.keys())
    table_dir = DATA_CACHE / table_name

    if not table_dir.exists():
        return {"table": table_name, "status": "NOT_FOUND"}

    # Find all partition directories (report_date=*)
    partitions = sorted(table_dir.glob("report_date=*"))
    if not partitions:
        return {"table": table_name, "status": "NO_PARTITIONS"}

    total_files = 0
    total_cols_removed = 0
    total_bytes_before = 0
    total_bytes_after = 0
    partition_details = []

    for part_dir in partitions:
        parquet_files = sorted(part_dir.glob("*.parquet"))
        if not parquet_files:
            continue

        for fp in parquet_files:
            total_files += 1
            size_before = fp.stat().st_size
            total_bytes_before += size_before

            # Read all columns -> get original columns
            df = pd.read_parquet(fp)
            original_cols = set(df.columns)

            # Identify columns to drop
            cols_to_drop = [
                c for c in original_cols if not _is_valid_col(c, standard_cols)
            ]
            cols_missing = standard_cols - original_cols

            if not cols_to_drop and not cols_missing:
                # Already clean
                total_bytes_after += size_before
                continue

            total_cols_removed += len(cols_to_drop)

            # Keep only standard columns + identify missing ones
            keep_cols = standard_cols & original_cols
            df = df[list(keep_cols)] if keep_cols else pd.DataFrame()

            # Add missing columns with NaN
            for col in schema:
                if col not in df.columns:
                    df[col] = pd.NA

            # Cast to correct dtypes
            df = _cast_schema(df, schema)

            # Reorder columns
            df = df[list(schema.keys())]

            if not dry_run:
                df.to_parquet(fp, index=False)
                size_after = fp.stat().st_size
                total_bytes_after += size_after
            else:
                # Estimate: assume similar size (just fewer columns)
                total_bytes_after += size_before

            partition_details.append(
                {
                    "partition": part_dir.name,
                    "file": fp.name,
                    "cols_removed": len(cols_to_drop),
                    "cols_dropped": sorted(cols_to_drop)[:10],  # first 10
                    "size_before": size_before,
                }
            )

    status = (
        "CLEAN" if total_cols_removed == 0 else ("DRY_RUN" if dry_run else "CLEANED")
    )

    logger.info(
        "%s: %d files, %d cols removed (%.1f MB → %.1f MB) %s",
        table_name,
        total_files,
        total_cols_removed,
        total_bytes_before / 1e6,
        total_bytes_after / 1e6,
        "(dry run)" if dry_run else "",
    )

    return {
        "table": table_name,
        "status": status,
        "files": total_files,
        "cols_removed": total_cols_removed,
        "bytes_before": total_bytes_before,
        "bytes_after": total_bytes_after,
        "partitions": partition_details,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Cleanup quarterly financial parquet schemas"
    )
    parser.add_argument(
        "--table",
        choices=list(STANDARD_SCHEMAS.keys()) + ["all"],
        default="all",
        help="Table to clean (default: all)",
    )
    parser.add_argument(
        "--no-dry-run",
        action="store_true",
        help="Actually write cleaned files (default: dry-run)",
    )
    args = parser.parse_args()

    tables = list(STANDARD_SCHEMAS.keys()) if args.table == "all" else [args.table]
    dry_run = not args.no_dry_run

    logger.info("=== 季度财务表 Schema 清洗%s ===", " (DRY RUN)" if dry_run else "")

    results = []
    for table in tables:
        result = cleanup_table(table, dry_run=dry_run)
        results.append(result)
        if result["status"] == "NOT_FOUND":
            logger.warning("  ⚠  %s: 目录不存在", table)
        elif result["status"] == "NO_PARTITIONS":
            logger.warning("  ⚠  %s: 无分区数据", table)

    logger.info("")
    logger.info("=== 汇总 ===")
    for r in results:
        status_icon = "✅" if r.get("cols_removed", 0) == 0 else "⚠️"
        logger.info(
            f"  {status_icon} {r['table']}: {r.get('cols_removed', 0)} 列冗余, "
            f"{r.get('files', 0)} 文件, {r.get('bytes_before', 0) / 1e6:.1f} MB"
        )

    total_removed = sum(r.get("cols_removed", 0) for r in results)
    logger.info(f"\n总计移除冗余列: {total_removed}")


if __name__ == "__main__":
    main()
