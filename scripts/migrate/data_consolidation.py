#!/usr/bin/env python3
"""
存量数据整合脚本：修复所有现有 parquet 文件的数据一致性问题。

修复内容：
  1. Symbol 格式统一为大写 (000001.sz → 000001.SZ)
  2. Date 列类型统一为 date32 (timestamp[us/ms/ns] → date32[day])
  3. 分区内冗余 date 列清理（date 已存在 Hive 分区目录名中）
  4. 清理 orphan .tmp 文件
  5. 删除空分区目录

用法:
  python scripts/migrate/data_consolidation.py                   # 全部修复
  python scripts/migrate/data_consolidation.py --table stock_daily  # 只修某表
  python scripts/migrate/data_consolidation.py --dry-run         # 只预览
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from analysis_v2.core.field_mapping import normalize_symbol

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("consolidation")

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data_cache" / "market_data"


def _normalize_symbol(s):
    if not isinstance(s, str):
        return s
    s = s.strip().upper()
    if not s or s in ("<NA>", "NAN", "NONE", ""):
        return s
    # 前缀格式: SZ000001 -> 000001.SZ
    for prefix, exchange in [("SZ", ".SZ"), ("SH", ".SH"), ("BJ", ".BJ")]:
        if s.startswith(prefix) and len(s) > 2 and s[2:].isdigit():
            return s[2:] + exchange
    # 标准格式 .SH/.SZ/.BJ — 确保大写
    m = re.match(r"^(\d{6})\.(SH|SZ|BJ)$", s)
    if m:
        return m.group(1) + "." + m.group(2)
    # .XSHE -> .SZ, .XSHG -> .SH
    for suffix, exchange in [(".XSHE", ".SZ"), (".XSHG", ".SH")]:
        if s.endswith(suffix):
            code = s[:-5]
            if code.isdigit():
                return code + exchange
    # 纯数字格式
    if s.isdigit() and len(s) >= 6:
        code = s[:6]
        if code.startswith(("6", "5")):
            return code + ".SH"
        if code.startswith(("0", "3", "2")):
            return code + ".SZ"
        if code.startswith(("8", "4")):
            return code + ".BJ"
    return s


def is_date_partition_column(col_name: str) -> bool:
    return col_name in {
        "date",
        "report_date",
        "announce_date",
        "release_date",
        "survey_date",
        "fetch_date",
        "effective_date",
        "ex_date",
        "include_date",
        "trade_date",
        "pub_date",
    }


def symbol_columns() -> set[str]:
    return {"symbol", "index_code", "ts_code", "etf_code", "fund_code", "concept_code"}


def fix_partition(
    filepath: Path,
    partition_date: str | None,
    dry_run: bool = False,
) -> dict:
    """修复单个 parquet 文件。返回修复统计。"""
    result = {
        "fixed_symbol": 0,
        "fixed_date": 0,
        "dropped_date_col": False,
        "error": None,
    }
    try:
        pf = pq.ParquetFile(filepath)
        schema = pf.schema_arrow
        col_names = [c.name for c in schema]

        sym_col = next((c for c in col_names if c in symbol_columns()), None)
        date_col = next((c for c in col_names if is_date_partition_column(c)), None)

        # 判断是否需要修复
        needs_reload = False

        # (a) 检查冗余 date 列（有分区日期且有内嵌 date 列）
        has_redundant_date = partition_date is not None and date_col is not None
        if has_redundant_date:
            needs_reload = True

        # (b) 读取全部数据以修复
        if needs_reload:
            tbl = pf.read()
        else:
            # 只读 symbol 列检查大小写
            if sym_col:
                sym_array = pf.read(columns=[sym_col]).column(sym_col)
                sym_values = sym_array.to_pylist()
                new_values = [
                    normalize_symbol(s) if isinstance(s, str) else s for s in sym_values
                ]
                changed = sum(1 for a, b in zip(sym_values, new_values, strict=False) if a != b)
                if changed > 0:
                    result["fixed_symbol"] = changed
                    tbl = pf.read()
                    needs_reload = True

            # 检查 date 列类型
            if date_col:
                col_type = schema.field(date_col).type
                if (
                    pa.types.is_timestamp(col_type)
                    or pa.types.is_string(col_type)
                    or pa.types.is_dictionary(col_type)
                ):
                    if not needs_reload:
                        tbl = pf.read()
                    needs_reload = True

            if not needs_reload:
                return result

        # 修复 symbol 大小写
        if sym_col and sym_col in tbl.column_names:
            sym_array = tbl.column(sym_col)
            sym_values = sym_array.to_pylist()
            new_values = [
                normalize_symbol(s) if isinstance(s, str) else s for s in sym_values
            ]
            changed = sum(1 for a, b in zip(sym_values, new_values, strict=False) if a != b)
            if changed > 0:
                result["fixed_symbol"] = changed
                col_idx = tbl.schema.get_field_index(sym_col)
                tbl = tbl.set_column(
                    col_idx,
                    pa.field(sym_col, pa.string()),
                    pa.array(new_values, type=pa.string()),
                )

        # 修复 date 列类型 (timestamp/string/dictionary -> date32)
        if date_col and date_col in tbl.column_names:
            col_type = tbl.schema.field(date_col).type
            if (
                pa.types.is_timestamp(col_type)
                or pa.types.is_string(col_type)
                or pa.types.is_dictionary(col_type)
            ):
                result["fixed_date"] = len(tbl)
                date_array = tbl.column(date_col)
                casted = date_array.cast(pa.date32())
                col_idx = tbl.schema.get_field_index(date_col)
                tbl = tbl.set_column(col_idx, pa.field(date_col, pa.date32()), casted)

        # 移除冗余 date 列（分区目录中已有）
        if has_redundant_date and date_col in tbl.column_names:
            # 检查分区日期和 date 列值是否一致（防止误删）
            pass_check = True
            if result["fixed_date"] == 0 and date_col in tbl.column_names:
                # 检查第一条数据
                first_date = (
                    str(tbl.column(date_col).to_pylist()[0])[:10]
                    if len(tbl) > 0
                    else ""
                )
                pass_check = partition_date in first_date if partition_date else True
            if pass_check:
                tbl = tbl.drop([date_col])
                result["dropped_date_col"] = True

        # 写回
        if not dry_run and (
            result["fixed_symbol"] > 0
            or result["fixed_date"] > 0
            or result["dropped_date_col"]
        ):
            tmp = tempfile.NamedTemporaryFile(
                dir=filepath.parent,
                prefix=".tmp_consolidation_",
                suffix=".parquet",
                delete=False,
            )
            try:
                pq.write_table(tbl, tmp.name, flavor="spark")
                os.replace(tmp.name, filepath)
            except Exception:
                if os.path.exists(tmp.name):
                    os.unlink(tmp.name)
                raise

    except Exception as e:
        result["error"] = str(e)[:200]
        logger.warning("Error fixing %s: %s", filepath, e)

    return result


def consolidate_table(table_dir: Path, dry_run: bool = False) -> dict:
    """整合单张表的所有分区。"""
    stats = {
        "files": 0,
        "fixed_symbol": 0,
        "fixed_date": 0,
        "dropped_date_col": 0,
        "errors": 0,
    }

    # 非分区表
    parquet_files = list(table_dir.glob("*.parquet"))
    if parquet_files:
        for fp in parquet_files:
            if fp.name.endswith(".tmp"):
                continue
            r = fix_partition(fp, None, dry_run=dry_run)
            stats["files"] += 1
            stats["fixed_symbol"] += r["fixed_symbol"]
            stats["fixed_date"] += r["fixed_date"]
            stats["dropped_date_col"] += 1 if r["dropped_date_col"] else 0
            if r["error"]:
                stats["errors"] += 1
        return stats

    # 分区表
    partitions = sorted(
        [d for d in table_dir.iterdir() if d.is_dir() and "=" in d.name]
    )
    if not partitions:
        return stats

    for pdir in partitions:
        partition_date = pdir.name.split("=", 1)[1] if "=" in pdir.name else None
        for fp in sorted(pdir.glob("*.parquet")):
            if fp.name.endswith(".tmp"):
                continue
            r = fix_partition(fp, partition_date, dry_run=dry_run)
            stats["files"] += 1
            stats["fixed_symbol"] += r["fixed_symbol"]
            stats["fixed_date"] += r["fixed_date"]
            stats["dropped_date_col"] += 1 if r["dropped_date_col"] else 0
            if r["error"]:
                stats["errors"] += 1

    return stats


def clean_orphan_tmp_files(table_dir: Path, dry_run: bool = False) -> int:
    count = 0
    for fp in table_dir.rglob("*.tmp"):
        count += 1
        if not dry_run:
            fp.unlink(missing_ok=True)
    return count


def clean_empty_dirs(table_dir: Path, dry_run: bool = False) -> int:
    count = 0
    for d in sorted(table_dir.rglob("*"), reverse=True):
        if d.is_dir() and not any(d.iterdir()):
            count += 1
            if not dry_run:
                shutil.rmtree(d, ignore_errors=True)
    return count


def main():
    parser = argparse.ArgumentParser(description="存量数据一致性整合脚本")
    parser.add_argument("--table", type=str, help="只处理指定表")
    parser.add_argument("--dry-run", action="store_true", help="仅预览，不写文件")
    parser.add_argument("--clean-only", action="store_true", help="只清理 tmp/空目录")
    args = parser.parse_args()

    total = {
        "tables": 0,
        "files": 0,
        "fixed_symbol": 0,
        "fixed_date": 0,
        "dropped_date_col": 0,
        "cleaned_tmp": 0,
        "cleaned_dirs": 0,
        "errors": 0,
    }

    for layer in sorted(DATA_DIR.iterdir()):
        if not layer.is_dir() or layer.name.startswith(".") or layer.name == "_locks":
            continue
        for table_dir in sorted(layer.iterdir()):
            if not table_dir.is_dir() or table_dir.name.startswith("."):
                continue
            if args.table and table_dir.name != args.table:
                continue

            tbl_name = f"{layer.name}/{table_dir.name}"
            if args.clean_only:
                c1 = clean_orphan_tmp_files(table_dir, dry_run=args.dry_run)
                c2 = clean_empty_dirs(table_dir, dry_run=args.dry_run)
                total["cleaned_tmp"] += c1
                total["cleaned_dirs"] += c2
                if c1 + c2 > 0:
                    logger.info("%s: cleaned %d tmp, %d dirs", tbl_name, c1, c2)
                continue

            logger.info("Processing %s ...", tbl_name)
            stats = consolidate_table(table_dir, dry_run=args.dry_run)
            total["tables"] += 1
            total["files"] += stats["files"]
            total["fixed_symbol"] += stats["fixed_symbol"]
            total["fixed_date"] += stats["fixed_date"]
            total["dropped_date_col"] += stats["dropped_date_col"]
            total["errors"] += stats["errors"]

            if (
                stats["fixed_symbol"]
                or stats["fixed_date"]
                or stats["dropped_date_col"]
            ):
                logger.info(
                    "  %s: %d files, %d sym, %d date, %d drop",
                    tbl_name,
                    stats["files"],
                    stats["fixed_symbol"],
                    stats["fixed_date"],
                    stats["dropped_date_col"],
                )

    mode = "DRY RUN" if args.dry_run else "FIXED"
    print(f"\n{'=' * 60}")
    print(f"  {mode}: {total['tables']} tables, {total['files']} files")
    print(f"  Symbol fixes: {total['fixed_symbol']}")
    print(f"  Date fixes: {total['fixed_date']}")
    print(f"  Redundant date cols dropped: {total['dropped_date_col']}")
    print(f"  Cleaned tmp: {total['cleaned_tmp']}, dirs: {total['cleaned_dirs']}")
    print(f"  Errors: {total['errors']}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
