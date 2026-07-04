#!/usr/bin/env python3
"""
全面数据修复脚本 — 一次性修复所有已知问题

Phases:
  0: 修复 stock_daily 重复 date 列 (全部 3274 文件)
  1: 修复 large_string→string 类型 (9 张表)
  2: 修复 news_sources 多余列
  3: 清理 bad/empty 分区 (etf_list, lof_list, 错位 limit_up_pool)
  4: 修复 disclosure_date 分区格式 (YYYYMMDD → YYYY-MM-DD) + 类型修复
  5: 下载 14 张缺失表
  6: 最终验证

用法:
    uv run python scripts/debug/fix_data_complete.py               # dry-run
    uv run python scripts/debug/fix_data_complete.py --fix         # 执行
    uv run python scripts/debug/fix_data_complete.py --fix --phases 0,1,2  # 指定阶段
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import re
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import dotenv
dotenv.load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fix_complete")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from analysis_v2.core.schemas.base import TABLES, CacheTable
import analysis_v2.core.schemas.daily as _ds
import analysis_v2.core.schemas.event as _es
import analysis_v2.core.schemas.meta as _ms
import analysis_v2.core.schemas.monthly as _mn
import analysis_v2.core.schemas.news_event as _ns
import analysis_v2.core.schemas.quarterly as _qs
import analysis_v2.core.schemas.snapshot as _ss

MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data"
CACHE_TEMP = PROJECT_ROOT / "data_cache" / "temp"
REPORT_DIR = CACHE_TEMP / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ---- 报告收集 ----
report_lines: list[str] = []
stats: dict[str, int] = {}


def add_line(text: str = ""):
    report_lines.append(text)


def add_h(text: str, level: int = 2):
    add_line(f"\n{'#' * level} {text}")


def _find_parquets(tbl_dir: str | Path) -> list[str]:
    td = Path(tbl_dir)
    return sorted(str(f) for f in td.rglob("*.parquet") if f.suffix == ".parquet")


# ══════════════════════════════════════════════════
# Phase 0: Fix duplicate columns (stock_daily)
# ══════════════════════════════════════════════════

def _detect_duplicates(pf: pq.ParquetFile) -> list[int]:
    """Return indices of duplicate-named columns or empty list."""
    schema = pf.schema_arrow
    seen: set[str] = set()
    dupes: list[int] = []
    for i in range(len(schema)):
        name = schema.field(i).name
        if name in seen:
            dupes.append(i)
        else:
            seen.add(name)
    return dupes


def _fix_duplicates(pf: pq.ParquetFile):
    """Remove duplicate columns. Returns (table, schema) or None."""
    dupes = _detect_duplicates(pf)
    if not dupes:
        return None
    table = pf.read()
    seen: set[str] = set()
    keep: list[int] = []
    for i in range(table.num_columns):
        name = table.schema.field(i).name
        if name not in seen:
            keep.append(i)
            seen.add(name)
    names = [table.schema.field(i).name for i in keep]
    types = [table.schema.field(i).type for i in keep]
    cols = [table.column(i) for i in keep]
    new_schema = pa.schema([pa.field(n, t) for n, t in zip(names, types)])
    new_table = pa.Table.from_arrays(cols, schema=new_schema)
    return new_table, new_schema


def fix_duplicate_columns(dry_run: bool = True):
    add_h(f"Phase 0: 修复重复列 {'[DRY-RUN]' if dry_run else '[FIX]'}")
    total_fixed = 0
    total_checked = 0
    for tbl_name in sorted(TABLES.list_all().keys()):
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue
        for fp in _find_parquets(td):
            total_checked += 1
            try:
                pf = pq.ParquetFile(fp)
                dupes = _detect_duplicates(pf)
                if dupes:
                    if dry_run:
                        total_fixed += 1
                        if total_fixed <= 3:
                            rel = os.path.relpath(fp, str(PROJECT_ROOT))
                            logger.info(f"  Dupe in {rel}: indices={dupes}")
                    else:
                        result = _fix_duplicates(pf)
                        if result is not None:
                            pq.write_table(result[0], fp)
                            total_fixed += 1
            except Exception as e:
                logger.warning(f"  Cannot read {fp}: {e}")
    stats["dupes_fixed"] = total_fixed
    add_line(f"  Checked {total_checked} files, fixed {total_fixed}")
    return total_fixed


# ══════════════════════════════════════════════════
# Phase 1: large_string → string
# ══════════════════════════════════════════════════

def _fix_large_strings(pf: pq.ParquetFile):
    table = pf.read()
    modified = False
    for i in range(table.num_columns):
        t = str(table.schema.field(i).type)
        if "large_string" in t:
            table = table.set_column(i, table.schema.field(i).name,
                                      table.column(i).cast(pa.string()))
            modified = True
    if not modified:
        return None
    return table, table.schema


def fix_large_string_types(dry_run: bool = True):
    add_h(f"Phase 1: 修复 large_string→string {'[DRY-RUN]' if dry_run else '[FIX]'}")
    total_fixed = 0
    for tbl_name in sorted(TABLES.list_all().keys()):
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue
        parquets = _find_parquets(td)
        tbl_fixed = 0
        for fp in parquets:
            if dry_run:
                try:
                    pf = pq.ParquetFile(fp)
                    has_large = any("large_string" in str(pf.schema_arrow.field(i).type)
                                    for i in range(len(pf.schema_arrow)))
                    if has_large:
                        tbl_fixed += 1
                except Exception:
                    pass
            else:
                result = _fix_large_strings(pq.ParquetFile(fp))
                if result is not None:
                    pq.write_table(result[0], fp)
                    tbl_fixed += 1
        if tbl_fixed:
            add_line(f"  {tbl_name}: {tbl_fixed} files fixed")
            total_fixed += tbl_fixed
    stats["types_fixed"] = total_fixed
    add_line(f"  Total: {total_fixed} files fixed" if not dry_run else f"  Total: {total_fixed} files to fix")
    return total_fixed


# ══════════════════════════════════════════════════
# Phase 2: Fix news_sources extra columns
# ══════════════════════════════════════════════════

def fix_news_sources(dry_run: bool = True):
    add_h(f"Phase 2: 修复 news_sources 多余列 {'[DRY-RUN]' if dry_run else '[FIX]'}")
    tbl_name = "news_sources"
    ct = TABLES.get_or_none(tbl_name)
    if ct is None:
        return 0
    td = MARKET_DATA / ct.storage_layer / tbl_name
    if not td.exists():
        return 0
    expected_cols = set(ct.schema.keys())
    parquets = _find_parquets(td)
    fixed = 0
    for fp in parquets:
        try:
            pf = pq.ParquetFile(fp)
            names = set(pf.schema_arrow.names)
            extra = names - expected_cols
            if not extra:
                continue
            if dry_run:
                fixed += 1
                logger.info(f"  {os.path.relpath(fp, str(PROJECT_ROOT))}: extra cols = {extra}")
                continue
            table = pf.read()
            keep = [c for c in table.schema.names if c in expected_cols]
            keep_cols = [table.column(table.schema.get_field_index(c)) for c in keep]
            keep_types = [table.schema.field(table.schema.get_field_index(c)).type for c in keep]
            new_schema = pa.schema([pa.field(n, t) for n, t in zip(keep, keep_types)])
            new_table = pa.Table.from_arrays(keep_cols, schema=new_schema)
            pq.write_table(new_table, fp)
            fixed += 1
        except Exception as e:
            logger.warning(f"  {fp}: {e}")
    stats["news_fixed"] = fixed
    add_line(f"  {fixed} files fixed" if not dry_run else f"  {fixed} files to fix")
    return fixed


# ══════════════════════════════════════════════════
# Phase 3: Clean bad partitions
# ══════════════════════════════════════════════════

def clean_bad_partitions(dry_run: bool = True):
    add_h(f"Phase 3: 清理坏分区 {'[DRY-RUN]' if dry_run else '[FIX]'}")
    deleted = 0

    # 3.1 Empty partitions in etf_list / lof_list
    for tbl_name in ["etf_list", "lof_list"]:
        ct = TABLES.get_or_none(tbl_name)
        if ct is None:
            continue
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue
        for p in sorted(td.iterdir()):
            if not p.is_dir() or "=" not in p.name:
                continue
            parqs = list(p.glob("*.parquet"))
            if not parqs:
                continue
            try:
                pf = pq.ParquetFile(parqs[0])
                if len(pf.schema_arrow) == 0:
                    if dry_run:
                        add_line(f"  {tbl_name}/{p.name}: empty, would delete")
                        deleted += 1
                    else:
                        shutil.rmtree(p)
                        add_line(f"  {tbl_name}/{p.name}: deleted")
                        deleted += 1
            except Exception:
                pass

    # 3.2 Misplaced limit_up_pool at root
    misplaced = MARKET_DATA / "limit_up_pool"
    if misplaced.exists():
        if dry_run:
            n = len([d for d in misplaced.iterdir() if d.is_dir()])
            add_line(f"  limit_up_pool (misplaced): {n} parts, would delete")
            deleted += 1
        else:
            shutil.rmtree(misplaced)
            add_line(f"  limit_up_pool (misplaced): deleted")
            deleted += 1

    stats["bad_deleted"] = deleted
    add_line(f"  Total: {deleted}" if not dry_run else f"  Total: {deleted} to delete")
    return deleted


# ══════════════════════════════════════════════════
# Phase 4: Fix disclosure_date
# ══════════════════════════════════════════════════

def fix_disclosure_date(dry_run: bool = True):
    add_h(f"Phase 4: 修复 disclosure_date 分区格式+类型 {'[DRY-RUN]' if dry_run else '[FIX]'}")
    tbl_name = "disclosure_date"
    ct = TABLES.get_or_none(tbl_name)
    if ct is None:
        return 0
    td = MARKET_DATA / ct.storage_layer / tbl_name
    if not td.exists():
        return 0

    wrong_parts = []
    for p in sorted(td.iterdir()):
        if not p.is_dir() or "=" not in p.name:
            continue
        val = p.name.split("=", 1)[1]
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", val):
            wrong_parts.append(p)

    if not wrong_parts:
        add_line("  No wrong-format partitions found")
        return 0

    add_line(f"  Found {len(wrong_parts)} wrong-format parts (e.g. {wrong_parts[0].name})")

    if dry_run:
        stats["disc_fixed"] = len(wrong_parts)
        return len(wrong_parts)

    fixed = 0
    for p in wrong_parts:
        parqs = list(p.glob("*.parquet"))
        if not parqs:
            continue
        try:
            pf = pq.ParquetFile(parqs[0])
            table = pf.read()
            old_val = p.name.split("=", 1)[1]
            new_val = f"{old_val[:4]}-{old_val[4:6]}-{old_val[6:8]}"

            # Fix types
            for i in range(table.num_columns):
                t = str(table.schema.field(i).type)
                if "large_string" in t:
                    table = table.set_column(i, table.schema.field(i).name,
                                              table.column(i).cast(pa.string()))

            # Fix report_date: string → date32
            ri = table.schema.get_field_index("report_date")
            if ri >= 0:
                rt = str(table.schema.field(ri).type)
                if "string" in rt:
                    dates = []
                    for val in table.column(ri).to_pylist():
                        if val is None:
                            dates.append(None)
                        else:
                            s = str(val)[:10]
                            try:
                                dates.append(datetime.strptime(s, "%Y-%m-%d").date())
                            except ValueError:
                                try:
                                    dates.append(datetime.strptime(s, "%Y%m%d").date())
                                except ValueError:
                                    dates.append(None)
                    table = table.set_column(ri, "report_date",
                                             pa.array(dates, type=pa.date32()))

            # Write to new partition
            new_part = td / f"disclosure_date={new_val}"
            new_part.mkdir(exist_ok=True)
            pq.write_table(table, new_part / "data.parquet")
            shutil.rmtree(p)
            fixed += 1
        except Exception as e:
            logger.warning(f"  {p.name}: {e}")

    stats["disc_fixed"] = fixed
    add_line(f"  Fixed {fixed} partitions")
    return fixed


# ══════════════════════════════════════════════════
# Phase 5: Download missing tables
# ══════════════════════════════════════════════════

MISSING_TABLES = [
    "call_auction", "dividend_detail", "fina_indicator",
    "index_minute", "interactive_qa", "macro_series",
    "news_flash", "policy_news", "share_structure",
    "stock_hot_rank", "stock_news", "stock_pledge_detail",
    "theme_meta", "theme_stock",
]


def download_missing_tables(dry_run: bool = True):
    add_h(f"Phase 5: 下载缺失表 {'[DRY-RUN]' if dry_run else '[FIX]'}")
    from analysis_v2.data_download.fetcher import DataFetcher

    missing = []
    for tbl in MISSING_TABLES:
        ct = TABLES.get_or_none(tbl)
        if ct is None:
            continue
        td = MARKET_DATA / ct.storage_layer / tbl
        if td.exists() and any(td.iterdir()):
            continue
        missing.append(tbl)

    if not missing:
        add_line("  All tables already exist!")
        stats["dl_ok"] = 0
        stats["dl_fail"] = 0
        return (0, 0)

    add_line(f"  Tables to download: {missing}")

    if dry_run:
        stats["dl_ok"] = 0
        stats["dl_fail"] = 0
        return (0, 0)

    fetcher = DataFetcher()
    ok = 0
    fail = 0
    for tbl in missing:
        ct = TABLES.get(tbl)
        symbols = "all" if ct.storage_entity_col is not None else None
        add_line(f"  {tbl}: downloading...")
        try:
            fetcher.fetch(
                tables=[tbl],
                symbols=symbols,
                start_date="2018-01-01",
                end_date=datetime.now().strftime("%Y-%m-%d"),
                force=True,
                max_workers=1,
            )
            add_line(f"    -> OK")
            ok += 1
        except Exception as e:
            add_line(f"    -> FAIL: {e}")
            logger.warning(f"Download {tbl} failed: {e}")
            fail += 1

    stats["dl_ok"] = ok
    stats["dl_fail"] = fail
    add_line(f"  OK: {ok}, FAIL: {fail}")
    return (ok, fail)


# ══════════════════════════════════════════════════
# Phase 6: Final verification
# ══════════════════════════════════════════════════

def final_verify(dry_run: bool = True):
    add_h("Phase 6: 最终验证")
    all_tables = sorted(TABLES.list_all().keys())
    results: list[tuple[str, str, str]] = []

    for tbl_name in all_tables:
        ct = TABLES.get_or_none(tbl_name)
        if ct is None:
            results.append((tbl_name, "MISSING", "Not in registry"))
            continue
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            results.append((tbl_name, "MISSING", "No directory"))
            continue
        parts = sorted([p for p in td.iterdir() if p.is_dir() and "=" in p.name])
        if not parts:
            results.append((tbl_name, "MISSING", "Empty directory"))
            continue

        total_rows = 0
        issues: list[str] = []
        checked = 0
        for p in parts[:5]:
            parqs = list(p.glob("*.parquet"))
            if not parqs:
                continue
            try:
                pf = pq.ParquetFile(parqs[0])
                if len(pf.schema_arrow) == 0:
                    issues.append(f"{p.name}: empty schema")
                    continue
                names = set(pf.schema_arrow.names)
                total_rows += pf.metadata.num_rows if pf.metadata else 0
                checked += 1

                # Duplicates?
                name_list = [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))]
                if len(name_list) != len(set(name_list)):
                    issues.append(f"{p.name}: duplicate columns")

                # Types?
                for i in range(len(pf.schema_arrow)):
                    t = str(pf.schema_arrow.field(i).type)
                    if "large_string" in t:
                        issues.append(f"{p.name}: {pf.schema_arrow.field(i).name} is {t}")
                        break

                # Columns?
                expected = set(ct.schema.keys())
                part_col = p.name.split("=")[0]
                expected_no_part = expected - {part_col}
                missing_cols = expected_no_part - names
                extra_cols = names - expected
                if missing_cols and missing_cols not in ({"_source"}, {"date"}, {"_source", "date"}):
                    issues.append(f"{p.name}: missing {missing_cols}")
                if extra_cols:
                    issues.append(f"{p.name}: extra {extra_cols}")

            except Exception as e:
                issues.append(f"{p.name}: {str(e)[:60]}")

        if not checked:
            results.append((tbl_name, "BROKEN", "No readable partitions"))
        elif issues:
            unique = list(dict.fromkeys(issues))
            results.append((tbl_name, "WARN", f"{total_rows} rows: {'; '.join(unique[:3])}"))
        else:
            results.append((tbl_name, "OK", f"{total_rows} rows across {len(parts)} parts"))

    ok = sum(1 for _, s, _ in results if s == "OK")
    warn = sum(1 for _, s, _ in results if s == "WARN")
    miss = sum(1 for _, s, _ in results if s == "MISSING")
    broken = sum(1 for _, s, _ in results if s == "BROKEN")

    add_line(f"\n## 验证结果")
    add_line(f"- 注册: {len(all_tables)} | OK: {ok} | WARN: {warn} | MISSING: {miss} | BROKEN: {broken}")

    for label, status in [("MISSING", miss), ("WARN", warn), ("BROKEN", broken)]:
        if status:
            add_line(f"\n### {label}")
            for n, s, d in results:
                if s == label:
                    add_line(f"- **{n}**: {d}")

    return ok, warn, miss, broken


# ══════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="全面数据修复")
    parser.add_argument("--fix", action="store_true", help="实际执行")
    parser.add_argument("--phases", type=str, default="0123456", help="阶段 (0-6)")
    args = parser.parse_args()
    dry = not args.fix
    phases = set(args.phases)

    add_h("全面数据修复报告", 1)
    add_line(f"模式: {'DRY-RUN' if dry else 'FIX'}")
    add_line(f"阶段: {args.phases}")
    add_line(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    start_total = time.time()
    pipeline = [
        ("0", "修复重复列",        fix_duplicate_columns),
        ("1", "修复类型",          fix_large_string_types),
        ("2", "修复 news_sources", fix_news_sources),
        ("3", "清理坏分区",        clean_bad_partitions),
        ("4", "修复 disclosure_date", fix_disclosure_date),
        ("5", "下载缺失表",        download_missing_tables),
        ("6", "最终验证",          final_verify),
    ]

    for pid, pname, pfn in pipeline:
        if pid not in phases:
            continue
        logger.info(f"=== Phase {pid}: {pname} ===")
        t0 = time.time()
        try:
            pfn(dry)
        except Exception as e:
            logger.error(f"Phase {pid} failed: {e}")
            import traceback
            traceback.print_exc()
        add_line(f"\nPhase {pid}: {time.time() - t0:.1f}s")

    total = time.time() - start_total
    add_line(f"\n---\n**Total: {total:.1f}s**")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rp = REPORT_DIR / f"data_complete_fix_{ts}.md"
    rp.write_text("\n".join(report_lines))

    print(f"\nReport: {rp}")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
