#!/usr/bin/env python3
"""
终极数据统一修复脚本 — v2：处理列类型不兼容问题

处理以下问题：
1. 列漂移：移除泄露的分区键、添加缺失的分区键（处理 timestamp/dictionary/date32 类型不兼容）
2. 空/损坏分区：删除 0 行分区、空文件、异常的 .tmp 分区
3. 孤儿目录：删除根目录的 limit_up_pool（非标准格式）、未注册表、.DS_Store
4. 字段重命名：index_spot/disclosure_date 从 Tushare 命名→规范命名
5. 添加缺失的 _source 列
6. 生成完整审计报告

用法:
    uv run python scripts/debug/fix_unified.py          # dry-run
    uv run python scripts/debug/fix_unified.py --fix     # 执行修复
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import dotenv

dotenv.load_dotenv()

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fix_unified")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data"
CACHE_TEMP = PROJECT_ROOT / "data_cache" / "temp"
REPORT_DIR = CACHE_TEMP / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

from analysis_v2.core.schemas.base import TABLES, CacheTable
import analysis_v2.core.schemas.daily as _ds
import analysis_v2.core.schemas.event as _es
import analysis_v2.core.schemas.meta as _ms
import analysis_v2.core.schemas.monthly as _mn
import analysis_v2.core.schemas.news_event as _ns
import analysis_v2.core.schemas.quarterly as _qs
import analysis_v2.core.schemas.snapshot as _ss

VALID_CATEGORIES = {"daily", "event", "meta", "monthly", "news_event", "quarterly", "snapshot"}

report_sections = []
stats = {
    "fixed_drift": 0, "removed_empty": 0, "orphan_deleted": 0,
    "field_renamed": 0, "field_repaired": 0,
    "partition_renamed": 0, "partition_leak_fixed": 0,
    "errors": 0,
}


def add_report(section: str, title: str, detail: str | list):
    report_sections.append({"section": section, "title": title, "detail": detail})


def rm_path(p: Path):
    if p.is_dir():
        shutil.rmtree(p)
    elif p.exists():
        p.unlink()


def _read_table_safe(pq_file: Path) -> pa.Table | None:
    """
    Read a parquet file handling type incompatibilities across row groups.
    Uses pandas as fallback for mixed-schema files (e.g. dictionary<string> vs timestamp).
    """
    try:
        pf = pq.ParquetFile(pq_file)
        if pf.metadata.num_rows == 0:
            # Empty file, return None or empty table
            return None
        # Read batch by batch to handle per-row-group schema
        batches = []
        for batch in pf.iter_batches(batch_size=65536):
            batches.append(batch)
        if batches:
            return pa.Table.from_batches(batches)
        # No batches but non-zero rows? Shouldn't happen, but handle
        return None
    except pa.lib.ArrowInvalid as e:
        # Schema merge failure - fall back to pandas which handles it
        try:
            df = pd.read_parquet(pq_file)
            if df.empty:
                return None
            return pa.Table.from_pandas(df, preserve_index=False)
        except Exception as e2:
            logger.warning("  ⚠ %s: pandas fallback failed: %s", pq_file.name, e2)
            return None
    except Exception as e:
        logger.warning("  ⚠ %s: read failed: %s", pq_file.name, e)
        return None


def _cast_to_date32(tbl: pa.Table, col: str) -> pa.Table:
    """Cast a column to date32[day] if it's timestamp or string."""
    if col not in tbl.schema.names:
        return tbl
    idx = tbl.schema.get_field_index(col)
    col_type = tbl.schema.field(idx).type
    if col_type.equals(pa.date32()):
        return tbl  # Already date32
    if str(col_type).startswith("timestamp"):
        # timestamp → date32 via cast
        casted = tbl.column(col).cast(pa.date32())
        return tbl.set_column(idx, col, casted)
    if col_type.equals(pa.string()) or str(col_type).startswith("dictionary") or col_type.equals(pa.large_string()):
        # string/dict → date32 via pandas
        import datetime
        def parse_dt(v):
            if v is None:
                return None
            try:
                return datetime.datetime.strptime(str(v)[:10], "%Y-%m-%d").date()
            except ValueError:
                return None
        arr = [parse_dt(v.as_py()) if hasattr(v, 'as_py') else parse_dt(v) for v in tbl.column(col)]
        new_col = pa.array(arr, type=pa.date32())
        return tbl.set_column(idx, col, new_col)
    return tbl


# ─── Fix 1: Column drift ────────────────────────────────────────────


def fix_column_drift(args):
    """
    Fixes:
    - Remove leaked partition date column from stock_daily, fund_nav, index_daily, limit_down_pool
    - Add missing date column to index_weight partitions that don't have it
    """
    fixes = []

    # Remove leaked 'date' (partition column) from data
    for tbl_name in ["stock_daily", "fund_nav", "index_daily", "limit_down_pool"]:
        try:
            schema_def = TABLES.get(tbl_name)
        except KeyError:
            continue
        td = MARKET_DATA / schema_def.storage_layer / tbl_name
        if not td.exists():
            continue
        part_col = "date"
        count = 0
        all_parts = sorted([p for p in td.iterdir() if p.is_dir()])
        for p in all_parts:
            pq_file = p / "data.parquet"
            if not pq_file.exists():
                continue
            tbl = _read_table_safe(pq_file)
            if tbl is None:
                continue
            if part_col in tbl.schema.names:
                count += 1
                if args.fix:
                    try:
                        tbl = tbl.drop([part_col])
                        pq.write_table(tbl, pq_file)
                    except Exception as e:
                        logger.warning("  ⚠ %s/%s: drop failed: %s", tbl_name, p.name, e)
        if count:
            action = "移除" if args.fix else "将移除"
            msg = f"{tbl_name}: {action} 冗余列 {part_col} ({count} 分区)"
            fixes.append(msg)
            stats["fixed_drift"] += 1
            logger.info("  ✓ %s", msg)

    # Add missing 'date' column to index_weight
    try:
        schema_def_w = TABLES.get("index_weight")
    except KeyError:
        schema_def_w = None
    if schema_def_w:
        td = MARKET_DATA / schema_def_w.storage_layer / "index_weight"
        if td.exists():
            part_col = "date"
            missing_parts = []
            for p in sorted(td.iterdir()):
                if not p.is_dir():
                    continue
                pq_file = p / "data.parquet"
                if not pq_file.exists():
                    continue
                tbl = _read_table_safe(pq_file)
                if tbl is None:
                    continue
                if part_col not in tbl.schema.names:
                    missing_parts.append(p.name)
                    if args.fix:
                        try:
                            date_val = p.name.split("=", 1)[1]
                            # Parse as date32
                            import datetime
                            dt = datetime.datetime.strptime(date_val, "%Y-%m-%d").date()
                            date_arr = pa.array([dt] * len(tbl), type=pa.date32())
                            tbl = tbl.append_column(part_col, date_arr)
                            # Reorder: put date after index_code
                            cols = tbl.schema.names
                            if "index_code" in cols:
                                new_order = ["index_code", part_col] + [c for c in cols if c not in ("index_code", part_col)]
                            else:
                                new_order = [part_col] + [c for c in cols if c != part_col]
                            tbl = tbl.select(new_order)
                            pq.write_table(tbl, pq_file)
                        except Exception as e:
                            logger.warning("  ⚠ index_weight/%s: add date failed: %s", p.name, e)
            if missing_parts:
                action = "添加" if args.fix else "将添加"
                msg = f"index_weight: {action} 缺失列 {part_col} ({len(missing_parts)} 分区)"
                fixes.append(msg)
                stats["fixed_drift"] += 1
                logger.info("  ✓ %s", msg)

    add_report("fix", "列漂移修复", fixes if fixes else ["无"])


# ─── Fix 2: Remove empty/corrupt partitions ─────────────────────────


def fix_empty_partitions(args):
    """Remove empty or corrupted partitions + stray files."""
    fixes = []
    empty_parts = []

    for tbl_name in sorted(TABLES.list_all().keys()):
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue
        for p in sorted(td.iterdir()):
            if not p.is_dir():
                # Remove stray files inside table directory
                if p.name.startswith(".") or not p.name.endswith(".parquet"):
                    if args.fix:
                        p.unlink()
                        stats["removed_empty"] += 1
                        fixes.append(f"{tbl_name}: 删除多余文件 {p.name}")
                    else:
                        logger.info("  [DRY-RUN] 将删除多余文件 %s/%s", tbl_name, p.name)
                continue

            pq_file = p / "data.parquet"
            should_remove = False
            reason = ""
            if not pq_file.exists():
                should_remove = True
                reason = "无 data.parquet"
            else:
                try:
                    pf = pq.ParquetFile(pq_file)
                    if pf.metadata.num_rows == 0 and len(pf.schema_arrow.names) == 0:
                        should_remove = True
                        reason = "空 (0 行, 0 列)"
                except Exception as e:
                    should_remove = True
                    reason = f"损坏: {e}"

            if should_remove:
                empty_parts.append(f"{tbl_name}/{p.name} ({reason})")
                if args.fix:
                    rm_path(p)
                    stats["removed_empty"] += 1
                    logger.info("  ✓ 删除 %s/%s (%s)", tbl_name, p.name, reason)

    # Also remove _tmp partitions
    for tbl_name in sorted(TABLES.list_all().keys()):
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue
        for p in sorted(td.iterdir()):
            if p.is_dir() and "_tmp" in p.name:
                empty_parts.append(f"{tbl_name}/{p.name} (临时)")
                if args.fix:
                    rm_path(p)
                    stats["removed_empty"] += 1
                    logger.info("  ✓ 删除临时分区 %s/%s", tbl_name, p.name)

    if empty_parts:
        add_report("fix", "空/损坏分区清理", empty_parts)
    else:
        add_report("fix", "空/损坏分区清理", ["无"])


# ─── Fix 3: Orphan directories ──────────────────────────────────────


def fix_orphan_dirs(args):
    """Remove unregistered tables and orphan directories."""
    schema_tables = set(TABLES.list_all().keys())
    fixes = []

    # Remove unregistered tables within valid categories
    for cat in VALID_CATEGORIES:
        cat_dir = MARKET_DATA / cat
        if not cat_dir.exists():
            continue
        for tbl_dir in sorted(cat_dir.iterdir()):
            if not tbl_dir.is_dir():
                continue
            if tbl_dir.name not in schema_tables:
                if args.fix:
                    rm_path(tbl_dir)
                    logger.info("  ✓ 删除未注册表 %s/%s", cat, tbl_dir.name)
                    fixes.append(f"删除未注册表 {cat}/{tbl_dir.name}")
                    stats["orphan_deleted"] += 1
                else:
                    logger.info("  [DRY-RUN] 将删除未注册表 %s/%s", cat, tbl_dir.name)

    # Remove orphan top-level directories (not in VALID_CATEGORIES)
    for d in sorted(MARKET_DATA.iterdir()):
        if not d.is_dir() or d.name.startswith("_") or d.name in VALID_CATEGORIES:
            continue
        if args.fix:
            rm_path(d)
            logger.info("  ✓ 删除顶层孤儿目录 %s", d.name)
            fixes.append(f"删除顶层孤儿目录 {d.name}")
            stats["orphan_deleted"] += 1
        else:
            logger.info("  [DRY-RUN] 将删除顶层孤儿目录 %s", d.name)

    add_report("fix", "孤儿目录清理", fixes if fixes else ["无"])


# ─── Fix 4: Field renaming ──────────────────────────────────────────

# Tables downloaded raw from Tushare need field renaming
FIELD_MAPS: dict[str, dict[str, str]] = {
    "index_spot": {
        "ts_code": "index_code",
        "trade_date": "date",
        "pct_chg": "change_pct",
        "vol": "volume",
    },
    "disclosure_date": {
        "ts_code": "symbol",
        "end_date": "report_date",
    },
}


def fix_field_rename(args):
    """Rename fields to canonical names."""
    fixes = []

    storage_layer_map = {n: ct.storage_layer for n, ct in TABLES.list_all().items()}

    for tbl_name, mapping in FIELD_MAPS.items():
        sl = storage_layer_map.get(tbl_name)
        if sl is None:
            continue
        td = MARKET_DATA / sl / tbl_name
        if not td.exists():
            continue

        renamed_count = 0
        for p in sorted(td.iterdir()):
            if not p.is_dir():
                continue
            pq_file = p / "data.parquet"
            if not pq_file.exists():
                continue
            tbl = _read_table_safe(pq_file)
            if tbl is None:
                continue
            names = tbl.schema.names
            rename_map = {k: v for k, v in mapping.items() if k in names}
            if not rename_map:
                continue
            new_names = [rename_map.get(c, c) for c in names]
            if args.fix:
                try:
                    tbl = tbl.rename_columns(new_names)
                    # Also handle date column type if needed
                    if "date" in tbl.schema.names:
                        tbl = _cast_to_date32(tbl, "date")
                    pq.write_table(tbl, pq_file)
                except Exception as e:
                    logger.warning("  ⚠ %s/%s: rename failed: %s", tbl_name, p.name, e)
            renamed_count += 1

        if renamed_count:
            action = "重命名" if args.fix else "将重命名"
            msg = f"{tbl_name}: {action} ({renamed_count} 分区)"
            fixes.append(msg)
            stats["field_renamed"] += 1
            logger.info("  ✓ %s", msg)

    add_report("fix", "字段重命名", fixes if fixes else ["无"])


# ─── Fix 5: Field repair ───────────────────────────────────────────


def fix_field_repair(args):
    """Add missing canonical columns (e.g., _source)."""
    fixes = []
    for tbl_name in sorted(TABLES.list_all().keys()):
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue

        expected_schema = ct.schema
        if "_source" not in expected_schema:
            continue

        table_count = 0
        for p in sorted(td.iterdir()):
            if not p.is_dir():
                continue
            pq_file = p / "data.parquet"
            if not pq_file.exists():
                continue
            try:
                pf = pq.ParquetFile(pq_file)
                names = pf.schema_arrow.names
            except:
                continue
            if "_source" not in names:
                if args.fix:
                    tbl = _read_table_safe(pq_file)
                    if tbl is not None:
                        tbl = tbl.append_column("_source", pa.array(["unknown"] * len(tbl), type=pa.string()))
                        pq.write_table(tbl, pq_file)
                        table_count += 1

        if table_count:
            msg = f"{tbl_name}: 添加 _source ({table_count} 分区)"
            fixes.append(msg)
            logger.info("  ✓ %s", msg)
        stats["field_repaired"] += table_count

    add_report("fix", "字段修复", fixes if fixes else ["无"])



# ─── Fix 6: Duplicate column fix ────────────────────────────────────


DUPLICATE_COLUMN_FIXES: dict[str, dict] = {
    "disclosure_date": {
        "columns_to_drop": [3],    # duplicate 'symbol' (lowercase)
        "column_rename": {2: "disclosure_date"},  # second report_date→disclosure_date
        "add_missing": ["actual_date", "report_type"],
    },
    "index_spot": {
        "columns_to_drop": [],     # no duplicates - date appears once, don't drop _source
        "column_rename": {},
        "add_missing": ["name"],   # name is in canonical schema but missing from data
    },
}


def fix_duplicate_columns(args):
    """Fix tables with duplicate column names (from rename that created duplicates)."""
    fixes = []

    for tbl_name, fix_spec in DUPLICATE_COLUMN_FIXES.items():
        ct = TABLES.get(tbl_name)
        if ct is None:
            continue
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue

        expected_schema = ct.schema
        table_count = 0
        for p in sorted(td.iterdir()):
            if not p.is_dir():
                continue
            pq_file = p / "data.parquet"
            if not pq_file.exists():
                continue

            # Read schema to check if fix is needed
            try:
                pf = pq.ParquetFile(pq_file)
                names = pf.schema_arrow.names
            except Exception:
                continue

            # Check for duplicates or missing required columns
            has_duplicates = len(names) != len(set(names))
            missing_cols = {c for c in fix_spec.get("add_missing", []) if c not in names}

            if not has_duplicates and not missing_cols:
                continue

            if args.fix:
                # Read via iter_batches (handles duplicate column names)
                batches = list(pf.iter_batches())
                tbl = pa.Table.from_batches(batches)

                # Phase A: Drop designated duplicate columns by index (reverse order)
                drop_idx = sorted(fix_spec.get("columns_to_drop", []), reverse=True)
                for di in drop_idx:
                    if di < tbl.num_columns:
                        tbl = tbl.remove_column(di)

                # Phase A2: After removing duplicates, drop ALL columns named 'date'
                # (These are partition columns that leaked into data - they conflict with
                #  hive partitioning when reading via ds.dataset/read_table)
                while "date" in tbl.schema.names:
                    date_idx = tbl.schema.get_field_index("date")
                    tbl = tbl.remove_column(date_idx)

                # Phase B: Rename misnamed columns by index
                for col_idx, new_name in fix_spec.get("column_rename", {}).items():
                    if col_idx < tbl.num_columns:
                        cur = list(tbl.schema.names)
                        cur[col_idx] = new_name
                        tbl = tbl.rename_columns(cur)

                # Phase C: Add missing canonical columns as nulls
                for col_name in sorted(fix_spec.get("add_missing", [])):
                    if col_name not in tbl.schema.names:
                        col_type_str = expected_schema.get(col_name, "string")
                        arrow_type = pa.string() if col_type_str == "string" else pa.date32()
                        null_arr = pa.nulls(len(tbl), type=arrow_type)
                        tbl = tbl.append_column(col_name, null_arr)

                # Phase D: Cast date columns to proper types
                for col_name in tbl.schema.names:
                    if col_name in expected_schema and expected_schema[col_name] == "date":
                        tbl = _cast_to_date32(tbl, col_name)

                # Phase E: Fix columns with null type - cast to canonical type
                for col_idx in range(tbl.num_columns):
                    col_name = tbl.schema.field(col_idx).name
                    col_type = str(tbl.schema.field(col_idx).type)
                    if col_type == "null" and col_name in expected_schema:
                        canonical_type_str = expected_schema[col_name]
                        if canonical_type_str == "float64":
                            new_col = pa.nulls(len(tbl), type=pa.float64())
                        elif canonical_type_str in ("string", "date"):
                            new_col = pa.nulls(len(tbl), type=pa.string())
                        elif canonical_type_str == "int64":
                            new_col = pa.nulls(len(tbl), type=pa.int64())
                        else:
                            new_col = pa.nulls(len(tbl), type=pa.string())
                        tbl = tbl.set_column(col_idx, col_name, new_col)

                # Phase F: Normalize large_string to string (canonical type)
                for col_idx in range(tbl.num_columns):
                    col_name = tbl.schema.field(col_idx).name
                    col_type = str(tbl.schema.field(col_idx).type)
                    if col_type.startswith("large_string") and col_name in expected_schema:
                        canon_type = expected_schema[col_name]
                        if canon_type == "string":
                            # large_string -> string
                            casted = tbl.column(col_idx).cast(pa.string())
                            tbl = tbl.set_column(col_idx, col_name, casted)

                pq.write_table(tbl, pq_file)
                table_count += 1

        if table_count:
            reasons = []
            if any(fix_spec.get("columns_to_drop")) or tbl_name == "index_spot":
                reasons.append("删除复制列")
            if any(fix_spec.get("add_missing")):
                reasons.append("添加缺失列")
            if any(fix_spec.get("column_rename")):
                reasons.append("重命名字段")
            reason_str = ", ".join(reasons) if reasons else "修复重复列"
            msg = f"{tbl_name}: {reason_str} ({table_count} 分区)"
            fixes.append(msg)
            logger.info("  ✓ %s", msg)

    add_report("fix", "重复列修复", fixes if fixes else ["无"])


# ─── Report generation ──────────────────────────────────────────────


def generate_report(args, elapsed):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Compute current state
    registered = len(TABLES.list_all())
    with_data = []
    for n, ct in TABLES.list_all().items():
        td = MARKET_DATA / ct.storage_layer / n
        if td.exists() and any(td.iterdir()):
            with_data.append(n)
    missing = sorted(set(TABLES.list_all().keys()) - set(with_data))

    lines = [
        f"# 数据统一审计与修复报告",
        f"",
        f"**时间**: {now}  |  **模式**: {'fix' if args.fix else 'audit'}  |  **耗时**: {elapsed:.1f}s",
        f"",
        f"---",
        f"",
        f"## 摘要",
        f"",
        f"- **列漂移修复**: {stats['fixed_drift']}",
        f"- **删除空/损坏分区**: {stats['removed_empty']}",
        f"- **删除未注册表/孤儿目录**: {stats['orphan_deleted']}",
        f"- **字段重命名**: {stats['field_renamed']}",
        f"- **字段修复**: {stats['field_repaired']}",
        f"- **错误**: {stats['errors']}",
        f"",
    ]

    for s in report_sections:
        lines.append(f"\n## {s['title']}\n")
        detail = s["detail"]
        if isinstance(detail, list):
            if len(detail) == 1 and detail[0] == "无":
                lines.append("- 无")
            else:
                for d in detail:
                    lines.append(f"- {d}")
        else:
            lines.append(str(detail))

    # State summary
    lines.append(f"\n## 当前状态\n")
    lines.append(f"- 注册表: {registered}")
    lines.append(f"- 有数据: {len(with_data)}")
    lines.append(f"- 缺失: {len(missing)}")
    if missing:
        lines.append("")
        for m in missing:
            lines.append(f"- {m}")

    lines.append(f"\n---\n*由 fix_unified.py 生成*")

    report_path = REPORT_DIR / f"data_unify_report_{now.replace(' ', '_').replace(':', '')}.md"
    report_path.write_text("\n".join(lines))
    logger.info("报告已写入: %s", report_path)

    # Print summary
    print(f"\n{'='*50}")
    print(f"报告: {report_path}")
    print(f"注册表: {registered} | 有数据: {len(with_data)} | 缺失: {len(missing)}")
    print(f"列漂移修复: {stats['fixed_drift']}")
    print(f"空分区删除: {stats['removed_empty']}")
    print(f"孤儿目录: {stats['orphan_deleted']}")
    print(f"字段重命名: {stats['field_renamed']}")
    print(f"字段修复: {stats['field_repaired']}")
    print(f"分区重命名: {stats['partition_renamed']}")
    print(f"分区列溢出修复: {stats['partition_leak_fixed']}")
    print(f"耗时: {elapsed:.1f}s")
    print(f"{'='*50}")


# ─── Fix 7: disclosure_date partition rename ────────────────────────────


def fix_disclosure_date_partition_rename(args):
    """Fix disclosure_date partition naming bug: report_date=X → disclosure_date=X.
    
    The partitions were created using disclosure_date values (announcement date)
    but the directory was named report_date=XXXX. This creates a type conflict
    when pyarrow reads the dataset because report_date appears both as a hive
    partition column (from the path) and as a data column (in the parquet files).
    """
    fixes = []
    td = MARKET_DATA / "event" / "disclosure_date"
    if not td.exists():
        return

    # Count first
    dirs = sorted(td.iterdir())
    to_rename = [p for p in dirs if p.is_dir() and p.name.startswith("report_date=")]
    
    action = "将重命名" if not args.fix else "已重命名"
    for p in to_rename:
        old_value = p.name.split("=", 1)[1]
        new_name = f"disclosure_date={old_value}"
        new_path = td / new_name
        if args.fix and not new_path.exists():
            p.rename(new_path)
            stats["partition_renamed"] += 1
        elif not args.fix:
            stats["partition_renamed"] += 1

    if to_rename:
        msg = f"disclosure_date: {action} {len(to_rename)} 分区 (report_date= → disclosure_date=)"
        fixes.append(msg)
        logger.info("  ✓ %s", msg)

    add_report("fix", "disclosure_date 分区重命名", fixes if fixes else ["无"])


# ─── Fix 8: Partition column leak fix for all tables ────────────────


def fix_partition_column_leak(args):
    """Remove partition columns from data for ALL tables.
    
    Many tables have their partition column (e.g., date, report_date, pub_date)
    stored both as a Hive partition directory key AND as a data column in the
    parquet files. When pyarrow reads the full dataset, it attempts to merge
    these two sources of the same column, which fails if types are incompatible.
    
    The fix: remove the partition column from the data since pyarrow will
    reconstruct it from the directory path when reading via dataset/read_table.
    """
    fixes = []
    total_fixed = 0

    for tbl_name in sorted(TABLES.list_all().keys()):
        ct = TABLES.get(tbl_name)
        if ct is None or not ct.partition_by:
            continue
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue

        partition_cols = [c.strip() for c in ct.partition_by.split(",") if c.strip()]
        table_count = 0

        for p in sorted(td.iterdir()):
            if not p.is_dir():
                continue
            pq_file = p / "data.parquet"
            if not pq_file.exists():
                continue

            try:
                pf = pq.ParquetFile(pq_file)
                names = pf.schema_arrow.names
            except Exception:
                continue

            # Check if any partition column still exists in data
            cols_in_data = [c for c in partition_cols if c in names]
            if not cols_in_data:
                continue

            if args.fix:
                tbl = pf.read()
                for pc in cols_in_data:
                    while pc in tbl.schema.names:
                        idx = tbl.schema.get_field_index(pc)
                        tbl = tbl.remove_column(idx)
                pq.write_table(tbl, pq_file)
                total_fixed += 1
                table_count += 1

        if table_count:
            cols_str = ", ".join(partition_cols)
            msg = f"{tbl_name}: 移除分区列 [{cols_str}] ({table_count} 分区)"
            fixes.append(msg)
            logger.info("  ✓ %s", msg)
            stats["partition_leak_fixed"] += 1

    add_report("fix", "分区列溢出修复", fixes if fixes else ["无"])


# ─── Main ───────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="数据统一修复脚本")
    parser.add_argument("--fix", action="store_true", help="执行修复 (默认 dry-run)")
    args = parser.parse_args()

    t0 = time.time()

    logger.info("=" * 50)
    logger.info("开始数据统一修复 (%s)", "FIX MODE" if args.fix else "DRY-RUN MODE")
    logger.info("=" * 50)

    logger.info("\n--- Phase 1: 列漂移修复 ---")
    fix_column_drift(args)

    logger.info("\n--- Phase 2: 空/损坏分区清理 ---")
    fix_empty_partitions(args)

    logger.info("\n--- Phase 3: 孤儿目录清理 ---")
    fix_orphan_dirs(args)

    logger.info("\n--- Phase 4: 字段重命名 ---")
    fix_field_rename(args)

    logger.info("\n--- Phase 5: 字段修复 ---")
    fix_field_repair(args)

    logger.info("\n--- Phase 6: 重复列修复 ---")
    fix_duplicate_columns(args)

    logger.info("\n--- Phase 7: disclosure_date 分区重命名 ---")
    fix_disclosure_date_partition_rename(args)

    logger.info("\n--- Phase 8: 分区列溢出修复 ---")
    fix_partition_column_leak(args)

    elapsed = time.time() - t0
    generate_report(args, elapsed)

    logger.info("\n耗时: %.1fs", elapsed)
    if not args.fix:
        logger.info("使用 --fix 参数执行实际修复")


if __name__ == "__main__":
    main()
