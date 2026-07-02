#!/usr/bin/env python3
"""临时脚本：统一 data_cache/market_data/daily/ 中各数据集的一致性

发现的问题：
1. stock_daily 分区目录使用 date=YYYYMMDD（其他数据集使用 YYYY-MM-DD）
2. _source 列存在 None/'nan'/'None' 等不一致值
3. industry 使用 source 而非 _source
4. 部分数据集存在类型变体（string vs large_string，int64 vs double）
5. north_money 部分列类型为 null
"""

from __future__ import annotations

import os
import shutil
import sys
from datetime import datetime

import pyarrow as pa
import pyarrow.parquet as pq

BASE_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily"

STOP_FILE = os.path.join(BASE_DIR, "../.fix_in_progress")


def touch_stop():
    with open(STOP_FILE, "w"):
        pass


def check_stop():
    return os.path.exists(STOP_FILE)


# ==========================================================================
# Part 1: stock_daily 分区目录格式修复
# ==========================================================================


def check_partition_date_format_issue() -> list[str]:
    path = os.path.join(BASE_DIR, "stock_daily")
    issues = []
    for entry in sorted(os.listdir(path)):
        if entry.startswith("date="):
            part = entry[5:]
            if "-" not in part and part.isdigit() and len(part) == 8:
                issues.append(entry)
    return issues


def _date_is_compact(date_str: str) -> bool:
    return "-" not in date_str and date_str.isdigit() and len(date_str) == 8


def fix_stock_daily_partition_format() -> dict:
    """Fix stock_daily partition directories from YYYYMMDD to YYYY-MM-DD."""
    path = os.path.join(BASE_DIR, "stock_daily")
    renamed = 0
    errors = []
    skipped = []

    entries = sorted(os.listdir(path))
    for i, entry in enumerate(entries):
        if check_stop():
            break
        if not entry.startswith("date="):
            continue
        part = entry[5:]
        if not _date_is_compact(part):
            continue

        try:
            dt = datetime.strptime(part, "%Y%m%d")
            new_part = dt.strftime("%Y-%m-%d")
            new_entry = f"date={new_part}"
        except ValueError:
            errors.append(f"{entry}: invalid date")
            continue

        old_path = os.path.join(path, entry)
        new_path = os.path.join(path, new_entry)
        if os.path.exists(new_path):
            skipped.append(entry)
            continue

        try:
            os.rename(old_path, new_path)
            renamed += 1
        except OSError as e:
            errors.append(f"{entry} -> {new_entry}: {e}")

        if (i + 1) % 500 == 0:
            print(f"  stock_daily: {i+1}/{len(entries)} processed")

    return {"renamed": renamed, "errors": len(errors), "skipped": len(skipped)}


# ==========================================================================
# Part 2: _source 值清洗
# ==========================================================================

SOURCE_FIX_MAP = {
    "None": None,
    "nan": None,
    "null": None,
    "": None,
}


def fix_source_values_in_dataset(ds_name: str) -> dict:
    path = os.path.join(BASE_DIR, ds_name)
    if not os.path.isdir(path):
        return {"fixed": 0, "errors": 0, "skipped": 0}

    fixed = 0
    errors = 0
    skipped = 0

    dirs = sorted(os.listdir(path))
    has_subdirs = any(d.startswith("date=") for d in dirs)

    if has_subdirs:
        for entry in dirs:
            if check_stop():
                break
            if not entry.startswith("date="):
                continue
            fp = os.path.join(path, entry, "data.parquet")
            if not os.path.exists(fp):
                continue
            try:
                pf = pq.ParquetFile(fp)
                arrow_schema = pf.schema_arrow
                col_names = [f.name for f in arrow_schema]
                if "_source" not in col_names:
                    continue
                table = pf.read()
                col = table.column("_source")
                vals = col.to_pylist()
                has_bad = any(v in SOURCE_FIX_MAP for v in vals if v is not None)
                if not has_bad:
                    continue

                new_vals = []
                any_changed = False
                for v in vals:
                    if v is not None and str(v) in SOURCE_FIX_MAP:
                        new_vals.append(None)
                        any_changed = True
                    else:
                        new_vals.append(v)

                if not any_changed:
                    continue

                new_col = pa.array(new_vals, type=col.type)
                table = table.set_column(
                    col_names.index("_source"), "_source", new_col
                )
                pq.write_table(table, fp)
                fixed += 1
            except Exception as e:
                errors += 1
                if errors <= 3:
                    print(f"  ERROR {ds_name}/{entry}: {e}")
    else:
        for entry in dirs:
            if not entry.endswith(".parquet"):
                continue
            fp = os.path.join(path, entry)
            try:
                pf = pq.ParquetFile(fp)
                arrow_schema = pf.schema_arrow
                col_names = [f.name for f in arrow_schema]
                source_col = None
                for cn in ("_source", "source", "source_count"):
                    if cn in col_names:
                        source_col = cn
                        break
                if source_col is None:
                    continue
                table = pf.read()
                col = table.column(source_col)
                vals = col.to_pylist()
                has_bad = any(v in SOURCE_FIX_MAP for v in vals if v is not None)
                if not has_bad:
                    continue
                new_vals = []
                for v in vals:
                    if v is not None and str(v) in SOURCE_FIX_MAP:
                        new_vals.append(None)
                    else:
                        new_vals.append(v)
                new_col = pa.array(new_vals, type=col.type)
                table = table.set_column(
                    col_names.index(source_col), source_col, new_col
                )
                pq.write_table(table, fp)
                fixed += 1
            except Exception as e:
                errors += 1
                if errors <= 3:
                    print(f"  ERROR {ds_name}/{entry}: {e}")

    return {"fixed": fixed, "errors": errors}


def fix_all_source_values() -> dict:
    totals = {"fixed": 0, "errors": 0}
    source_ds = [
        "dragon_tiger",
        "index_daily",
        "limit_data",
        "limit_up_pool",
        "money_flow",
        "north_money",
        "stock_daily",
        "stock_valuation",
        "adj_factor",
    ]
    for ds in source_ds:
        print(f"  cleaning _source in {ds}...")
        result = fix_source_values_in_dataset(ds)
        totals["fixed"] += result["fixed"]
        totals["errors"] += result["errors"]
    return totals


# ==========================================================================
# Part 3: industry source -> _source 列名修复
# ==========================================================================


def fix_industry_source_column() -> bool:
    path = os.path.join(BASE_DIR, "industry", "data.parquet")
    if not os.path.exists(path):
        print("  industry/data.parquet not found")
        return False

    try:
        table = pq.read_table(path)
        if "source" in table.column_names and "_source" not in table.column_names:
            idx = table.column_names.index("source")
            col = table.column("source")
            new_col = col.cast(pa.string()) if col.type != pa.string() else col
            table = table.set_column(idx, "_source", new_col)
            pq.write_table(table, path)
            return True
        return False
    except Exception as e:
        print(f"  ERROR industry: {e}")
        return False


# ==========================================================================
# Part 4: 类型统一
# ==========================================================================


def _fix_partitioned_types(
    ds_name: str,
    standard_schema: pa.schema,
    dry_run: bool = False,
) -> dict:
    path = os.path.join(BASE_DIR, ds_name)
    if not os.path.isdir(path):
        return {"fixed": 0, "errors": 0, "skipped": 0}

    fixed = 0
    errors = 0
    skipped = 0

    std_col_names = [f.name for f in standard_schema]

    for entry in sorted(os.listdir(path)):
        if check_stop():
            break
        if not entry.startswith("date="):
            continue
        fp = os.path.join(path, entry, "data.parquet")
        if not os.path.exists(fp):
            continue
        try:
            pf = pq.ParquetFile(fp)
            arrow_schema = pf.schema_arrow
            file_col_names = [f.name for f in arrow_schema]

            if set(file_col_names) != set(std_col_names):
                skipped += 1
                continue

            needs_fix = False
            for f in arrow_schema:
                stype = standard_schema.field(f.name).type
                if f.type != stype:
                    needs_fix = True
                    break

            if not needs_fix:
                continue

            if dry_run:
                fixed += 1
                continue

            table = pf.read()
            casted_cols = []
            for i, col_name in enumerate(file_col_names):
                col = table.column(i)
                target_type = standard_schema.field(col_name).type
                if col.type != target_type:
                    col = col.cast(target_type)
                casted_cols.append(col)

            new_table = pa.table(
                {col_name: casted_cols[i] for i, col_name in enumerate(file_col_names)}
            )
            pq.write_table(new_table, fp)
            fixed += 1
        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"  ERROR {ds_name}/{entry}: {e}")

    return {"fixed": fixed, "errors": errors, "skipped": skipped}


def _fix_column_null_types(ds_name: str) -> dict:
    path = os.path.join(BASE_DIR, ds_name)
    if not os.path.isdir(path):
        return {"fixed": 0, "errors": 0}

    fixed = 0
    errors = 0

    for entry in sorted(os.listdir(path)):
        if check_stop():
            break
        if not entry.startswith("date="):
            continue
        fp = os.path.join(path, entry, "data.parquet")
        if not os.path.exists(fp):
            continue
        try:
            pf = pq.ParquetFile(fp)
            arrow_schema = pf.schema_arrow
            null_cols = [f.name for f in arrow_schema if f.type == pa.null()]
            if not null_cols:
                continue

            table = pf.read()
            needs_write = False
            for col_name in null_cols:
                idx = table.column_names.index(col_name)
                table = table.set_column(
                    idx, col_name, pa.array([None] * table.num_rows, type=pa.float64())
                )
                needs_write = True

            if needs_write:
                pq.write_table(table, fp)
                fixed += 1
        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"  ERROR fixing null types {ds_name}/{entry}: {e}")

    return {"fixed": fixed, "errors": errors}


# ==========================================================================
# Various dataset fixes
# ==========================================================================

BLOCK_TRADE_STANDARD_SCHEMA = pa.schema(
    [
        pa.field("symbol", pa.string()),
        pa.field("date", pa.date32()),
        pa.field("price", pa.float64()),
        pa.field("close", pa.float64()),
        pa.field("change_pct", pa.float64()),
        pa.field("volume", pa.float64()),
        pa.field("amount", pa.float64()),
        pa.field("amount_to_float_ratio", pa.float64()),
        pa.field("trade_count", pa.int64()),
        pa.field("premium_rate", pa.float64()),
        pa.field("buyer_broker", pa.string()),
        pa.field("seller_broker", pa.string()),
        pa.field("rank", pa.int64()),
        pa.field("name", pa.string()),
    ]
)

INDUSTRY_DAILY_STANDARD_SCHEMA = pa.schema(
    [
        pa.field("industry_code", pa.string()),
        pa.field("industry_name", pa.string()),
        pa.field("date", pa.date32()),
        pa.field("open", pa.float64()),
        pa.field("high", pa.float64()),
        pa.field("low", pa.float64()),
        pa.field("close", pa.float64()),
        pa.field("volume", pa.float64()),
        pa.field("amount", pa.float64()),
        pa.field("change_pct", pa.float64()),
    ]
)


def fix_other_type_issues() -> dict:
    totals = {"fixed": 0, "errors": 0}

    print("  north_money: fixing null type columns...")
    result = _fix_column_null_types("north_money")
    totals["fixed"] += result["fixed"]
    totals["errors"] += result["errors"]
    print(f"    result: {result}")

    print("  block_trade: unifying schemas...")
    result = _fix_partitioned_types("block_trade", BLOCK_TRADE_STANDARD_SCHEMA)
    totals["fixed"] += result["fixed"]
    totals["errors"] += result["errors"]
    print(f"    result: {result}")

    print("  industry_daily: unifying schemas...")
    result = _fix_partitioned_types("industry_daily", INDUSTRY_DAILY_STANDARD_SCHEMA)
    totals["fixed"] += result["fixed"]
    totals["errors"] += result["errors"]
    print(f"    result: {result}")

    return totals


# ==========================================================================
# Main
# ==========================================================================


def main():
    print("=" * 60)
    print("data_cache/market_data/daily 数据一致性修复")
    print("started at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 60)

    # Step 1: Check stock_daily partition format
    print("\n[1/5] 检查 stock_daily 分区格式...")
    compact_dates = check_partition_date_format_issue()
    print(f"  发现 {len(compact_dates)} 个紧凑格式日期分区")

    if compact_dates:
        print("  → 修复: 重命名分区目录 date=YYYYMMDD -> date=YYYY-MM-DD")
        result = fix_stock_daily_partition_format()
        print(f"  结果: 重命名 {result['renamed']}, "
              f"错误 {result['errors']}, "
              f"跳过 {result['skipped']}")

    # Step 2: Clean source values
    print("\n[2/5] 清洗 _source 列值...")
    result = fix_all_source_values()
    print(f"  清理: {result['fixed']} 个分区, 错误 {result['errors']}")

    # Step 3: Fix industry source column name
    print("\n[3/5] 修复 industry source -> _source...")
    if fix_industry_source_column():
        print("  ✓ industry: source -> _source 重命名成功")
    else:
        print("  - industry: 无需修复或处理失败")

    # Step 4: Fix type inconsistencies
    print("\n[4/5] 修复类型不一致...")
    result = fix_other_type_issues()
    print(f"  修复: {result['fixed']} 个文件, 错误 {result['errors']}")

    # Step 5: Verify
    print("\n[5/5] 验证...")
    remaining = check_partition_date_format_issue()
    if remaining:
        print(f"  ⚠ stock_daily 仍有 {len(remaining)} 个紧凑日期分区")
    else:
        print("  ✓ stock_daily 分区格式已全部修复")

    print("\n" + "=" * 60)
    print("修复完成 at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 60)


if __name__ == "__main__":
    main()
