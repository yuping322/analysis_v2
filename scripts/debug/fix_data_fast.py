#!/usr/bin/env python3
"""
快速数据修复 — 处理类型兼容性、坏分区、缺失表

策略（不做全量分区列重写，因为 dataset API 会自动从目录添加分区列）：

Phase A: 修复 9 张表的 large_string/dictionary→string 类型转换
Phase B: 删除 etf_list, lof_list 的坏分区（错误的列）
Phase C: 修复 news_sources 的额外列
Phase D: 尝试下载 14 张缺失表（Tushare 优先）
Phase E: 运行最终验证

用法:
    uv run python scripts/debug/fix_data_fast.py             # dry-run
    uv run python scripts/debug/fix_data_fast.py --fix       # 执行
    uv run python scripts/debug/fix_data_fast.py --phase A   # 单阶段
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from datetime import date, datetime
from pathlib import Path

import dotenv
dotenv.load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("fix_fast")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as pds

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

report_lines = []
stats = {"types_fixed": 0, "bad_deleted": 0, "news_fixed": 0,
         "downloaded_ok": 0, "downloaded_fail": 0, "errors": 0}

def add_line(l=""):
    report_lines.append(l)

def add_h(text, lv=2):
    add_line(f"\n{'#'*lv} {text}\n")

# ==================== Phase A: Fix types ====================

def fix_type_mismatches(dry_run=True):
    """Fix large_string→string and dictionary→string"""
    add_h(f"Phase A: 类型修复 {'[DRY-RUN]' if dry_run else '[FIX]'}")
    tables_with_issues = [
        "analyst_report", "concept_member", "convert_bond_hist",
        "disclosure_date", "fund_list", "index_weight",
        "industry_daily", "lof_list", "news_sources",
    ]
    fixed = 0
    for tbl in tables_with_issues:
        ct = TABLES.get(tbl)
        if ct is None:
            continue
        td = MARKET_DATA / ct.storage_layer / tbl
        if not td.exists():
            continue
        partitions = sorted([p for p in td.iterdir() if p.is_dir() and "=" in p.name])
        if not partitions:
            continue
        tbl_fixed = 0
        for p in partitions:
            f = p / "data.parquet"
            if not f.exists():
                continue
            try:
                pf = pq.ParquetFile(f)
                needs_cast = False
                for i in range(pf.schema_arrow.num_fields):
                    field = pf.schema_arrow.field(i)
                    t = str(field.type)
                    if "large_string" in t or "dictionary" in t.lower():
                        needs_cast = True
                        break
                if needs_cast:
                    if dry_run:
                        tbl_fixed += 1
                        continue
                    table = pq.read_table(f)
                    modified = False
                    for col_name in table.schema.names:
                        col_idx = table.schema.get_field_index(col_name)
                        if col_idx < 0:
                            continue
                        pa_type = table.schema.field(col_idx).type
                        t = str(pa_type)
                        if "large_string" in t:
                            table = table.set_column(col_idx, col_name, table.column(col_idx).cast(pa.string()))
                            modified = True
                        elif "dictionary" in t.lower():
                            table = table.set_column(col_idx, col_name, table.column(col_idx).cast(pa.string()))
                            modified = True
                    if modified:
                        pq.write_table(table, f)
                        tbl_fixed += 1
            except Exception as e:
                logger.warning(f"  {tbl}/{p.name}: {e}")
        if tbl_fixed:
            add_line(f"  {tbl}: {tbl_fixed} partitions fixed")
            fixed += tbl_fixed
    stats["types_fixed"] = fixed
    add_line(f"\nTotal: {fixed} partitions fixed" if not dry_run else f"Total: {fixed} partitions to fix")

# ==================== Phase B: Delete bad partitions ====================

def fix_bad_partitions(dry_run=True):
    add_h(f"Phase B: 清除坏分区 {'[DRY-RUN]' if dry_run else '[FIX]'}")
    deleted = 0
    for tbl_name in ["etf_list", "lof_list"]:
        ct = TABLES.get(tbl_name)
        if ct is None:
            continue
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue
        expected_cols = set(ct.schema.keys())
        partitions = sorted([p for p in td.iterdir() if p.is_dir() and "=" in p.name])
        for p in partitions:
            f = p / "data.parquet"
            if not f.exists():
                continue
            try:
                pf = pq.ParquetFile(f)
                names = set(pf.schema_arrow.names)
                extra = names - expected_cols
                partition_col = p.name.split("=")[0]
                extra = extra - {partition_col}
                # Also allow _source
                extra = extra - {"_source"}
                if extra:
                    add_line(f"  {tbl_name}/{p.name}: extra cols {extra}")
                    if dry_run:
                        add_line(f"    → would delete ({pf.metadata.num_rows} rows)")
                    else:
                        shutil.rmtree(p)
                        add_line(f"    → deleted ({pf.metadata.num_rows} rows)")
                        deleted += 1
            except Exception as e:
                logger.warning(f"  {tbl_name}/{p.name}: {e}")
    stats["bad_deleted"] = deleted
    add_line(f"\n{deleted} bad partitions deleted" if not dry_run else f"{deleted} bad partitions to delete")

# ==================== Phase C: Fix news_sources ====================

def fix_news_sources(dry_run=True):
    add_h(f"Phase C: 修复 news_sources {'[DRY-RUN]' if dry_run else '[FIX]'}")
    tbl_name = "news_sources"
    ct = TABLES.get(tbl_name)
    if ct is None:
        add_line("  news_sources not registered")
        return
    td = MARKET_DATA / ct.storage_layer / tbl_name
    if not td.exists():
        add_line("  news_sources directory doesn't exist")
        return
    f = td / "data.parquet"
    if not f.exists():
        add_line("  news_sources/data.parquet doesn't exist")
        return
    try:
        table = pq.read_table(f)
        expected_cols = set(ct.schema.keys())
        extra = set(table.schema.names) - expected_cols
        if extra:
            add_line(f"  Extra columns: {extra}")
            if not dry_run:
                keep = [c for c in table.schema.names if c in expected_cols]
                fixed = table.select(keep)
                pq.write_table(fixed, f)
                add_line(f"  → Removed extra columns, kept: {keep}")
                stats["news_fixed"] = 1
        else:
            add_line("  No extra columns found")
    except Exception as e:
        logger.warning(f"  {tbl_name}: {e}")

# ==================== Phase D: Download missing ====================

def download_missing(dry_run=True):
    add_h(f"Phase D: 下载缺失表 {'[DRY-RUN]' if dry_run else '[FIX]'}")
    missing = [
        "call_auction", "dividend_detail", "fina_indicator",
        "index_minute", "interactive_qa", "macro_series",
        "news_flash", "policy_news", "share_structure",
        "stock_hot_rank", "stock_news", "stock_pledge_detail",
        "theme_meta", "theme_stock",
    ]
    from analysis_v2.data_download.fetcher import DataFetcher
    fetcher = DataFetcher()
    for tbl in missing:
        ct = TABLES.get(tbl)
        if ct is None:
            add_line(f"  {tbl}: not registered")
            continue
        td = MARKET_DATA / ct.storage_layer / tbl
        if td.exists():
            add_line(f"  {tbl}: already exists")
            continue
        if dry_run:
            add_line(f"  {tbl}: would try (layer={ct.storage_layer})")
            continue
        add_line(f"  {tbl}: trying download...")
        try:
            symbols = "all" if ct.storage_entity_col is not None else None
            fetcher.fetch(
                tables=[tbl],
                symbols=symbols,
                start_date="2018-01-01",
                end_date=datetime.now().strftime("%Y-%m-%d"),
                force=True, max_workers=1,
            )
            add_line(f"    → OK")
            stats["downloaded_ok"] += 1
        except Exception as e:
            add_line(f"    → FAIL: {e}")
            stats["downloaded_fail"] += 1
    add_line(f"\nOK: {stats['downloaded_ok']}, FAIL: {stats['downloaded_fail']}")

# ==================== Phase E: Final verify ====================

def final_verify():
    """Verify with partition column awareness (ignore partition col in schema check)"""
    add_h("Phase E: 最终验证")
    all_tables = sorted(TABLES.list_all().keys())
    results = []
    for tbl_name in all_tables:
        ct = TABLES.get(tbl_name)
        if ct is None:
            results.append((tbl_name, "MISSING", "Not in registry"))
            continue
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            results.append((tbl_name, "MISSING", "No directory"))
            continue
        # Check partitions
        partitions = sorted([p for p in td.iterdir() if p.is_dir() and "=" in p.name])
        if not partitions:
            results.append((tbl_name, "MISSING", "Empty directory"))
            continue
        total_rows = 0
        issues = []
        checked = 0
        for p in partitions[:5]:
            f = p / "data.parquet"
            if not f.exists():
                continue
            try:
                table = pq.read_table(f)
                total_rows += len(table)
                checked += 1
                actual = set(table.schema.names)
                expected = set(ct.schema.keys())
                partition_col = p.name.split("=")[0]
                # Remove partition column from expected set (it's available via directory path)
                expected_no_part = expected - {partition_col}
                missing = expected_no_part - actual
                extra = actual - expected
                if missing:
                    issues.append(f"{p.name}: missing {missing}")
                if extra:
                    issues.append(f"{p.name}: extra {extra}")
            except Exception as e:
                issues.append(f"{p.name}: {e}")
        if not checked:
            results.append((tbl_name, "BROKEN", "No readable partitions"))
        elif issues:
            results.append((tbl_name, "WARN", f"{total_rows} rows: {'; '.join(issues[:2])}"))
        else:
            results.append((tbl_name, "OK", f"{total_rows} rows across {len(partitions)} partitions"))

    ok = sum(1 for _, s, _ in results if s == "OK")
    warn = sum(1 for _, s, _ in results if s == "WARN")
    miss = sum(1 for _, s, _ in results if s == "MISSING")
    broken = sum(1 for _, s, _ in results if s == "BROKEN")

    add_line(f"\n## 验证结果\n")
    add_line(f"- 注册: {len(all_tables)} | ✅ OK: {ok} | ⚠️ WARN: {warn} | ❌ MISSING: {miss} | 💔 BROKEN: {broken}")
    if warn:
        add_line(f"\n### ⚠️ WARN")
        for n, s, d in results:
            if s == "WARN":
                add_line(f"- **{n}**: {d}")
    if miss:
        add_line(f"\n### ❌ MISSING")
        for n, s, d in results:
            if s == "MISSING":
                add_line(f"- **{n}**: {d}")
    return ok, warn, miss, broken

# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fix", action="store_true", help="实际执行")
    parser.add_argument("--phase", type=str, default="ABCDE", help="阶段: A/B/C/D/E")
    args = parser.parse_args()
    dry = not args.fix
    phases = set(args.phase.upper())
    
    add_h("快速数据修复报告", 1)
    add_line(f"模式: {'DRY-RUN' if dry else 'FIX'}")
    add_line(f"阶段: {args.phase}")
    add_line(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    if 'A' in phases: fix_type_mismatches(dry)
    if 'B' in phases: fix_bad_partitions(dry)
    if 'C' in phases: fix_news_sources(dry)
    if 'D' in phases: download_missing(dry)
    if 'E' in phases: final_verify()
    
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    rp = REPORT_DIR / f"data_fast_fix_{ts}.md"
    rp.write_text("\n".join(report_lines))
    print(f"\nReport: {rp}")
    print(f"Types fixed: {stats['types_fixed']}, Bad deleted: {stats['bad_deleted']}, News fixed: {stats['news_fixed']}, DL ok: {stats['downloaded_ok']}, DL fail: {stats['downloaded_fail']}")

if __name__ == "__main__":
    main()
