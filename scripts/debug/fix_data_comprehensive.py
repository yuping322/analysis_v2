#!/usr/bin/env python3
"""
全面数据修复脚本 — 处理字段一致性、分区列、类型兼容、下载缺失表

多阶段执行:
  Phase 1: 扫描所有现有表的字段类型一致性 (large_string/dictionary/date 问题)
  Phase 2: 修复分区列丢失问题 (从目录名恢复分区列到数据中)
  Phase 3: 修复类型不兼容 (large_string→string, dictionary→string)
  Phase 4: 修复特定表 (etf_list, lof_list, news_sources)
  Phase 5: 尝试下载缺失表 (Tushare 优先)
  Phase 6: 最终验证报告

用法:
    uv run python scripts/debug/fix_data_comprehensive.py          # 仅 Phase 1 (扫描)
    uv run python scripts/debug/fix_data_comprehensive.py --fix    # 执行所有修复
    uv run python scripts/debug/fix_data_comprehensive.py --phases 1,2,3  # 指定阶段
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

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fix_comprehensive")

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

# ============================================================
# 报告收集
# ============================================================

report_lines: list[str] = []
stats = {
    "partition_fixed": 0,
    "type_fixed": 0,
    "bad_partition_deleted": 0,
    "missing_downloaded": 0,
    "missing_failed": 0,
    "errors": 0,
}


def add_line(line: str = ""):
    report_lines.append(line)


def add_heading(text: str, level: int = 2):
    add_line(f"\n{'#' * level} {text}\n")


def get_partition_col(td: Path) -> str | None:
    """从目录的第一个分区推断分区列名"""
    partitions = sorted([p for p in td.iterdir() if p.is_dir() and "=" in p.name])
    if not partitions:
        return None
    return partitions[0].name.split("=")[0]


# ============================================================
# Phase 1: 字段一致性扫描
# ============================================================

def scan_type_consistency():
    """扫描所有表的字段类型一致性，不做修改"""
    add_heading("Phase 1: 字段类型一致性扫描")
    
    all_tables = sorted(TABLES.list_all().keys())
    issues = []
    
    for tbl_name in all_tables:
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / ct.storage_layer / tbl_name
        
        if not td.exists():
            continue
        
        partitions = sorted([p for p in td.iterdir() if p.is_dir() and "=" in p.name])
        if not partitions:
            continue
        
        # 检查每个分区的数据类型
        type_issues_found = False
        for p in partitions[:10]:  # 检查前10个分区
            pq_file = p / "data.parquet"
            if not pq_file.exists():
                continue
            try:
                pf = pq.ParquetFile(pq_file)
                names = pf.schema_arrow.names
                pa_types = {n: str(pf.schema_arrow.field(n).type) for n in names}
                
                for col_name, expected_type_str in ct.schema.items():
                    if col_name not in pa_types:
                        continue
                    actual_type = pa_types[col_name]
                    
                    # 检查 large_string 当 expected string
                    if expected_type_str == "string" and "large_string" in actual_type:
                        if not type_issues_found:
                            issues.append(f"- **{tbl_name}**:")
                            type_issues_found = True
                        issues.append(f"  - {p.name}/{col_name}: actual={actual_type}, expected=string")
                    
                    # 检查 dictionary 当 expected string
                    if expected_type_str == "string" and "dictionary" in actual_type.lower():
                        if not type_issues_found:
                            issues.append(f"- **{tbl_name}**:")
                            type_issues_found = True
                        issues.append(f"  - {p.name}/{col_name}: actual={actual_type}, expected=string")
                    
                    # 检查 string 当 expected date
                    if expected_type_str in ("date", "date32") and "string" in actual_type:
                        if not type_issues_found:
                            issues.append(f"- **{tbl_name}**:")
                            type_issues_found = True
                        issues.append(f"  - {p.name}/{col_name}: actual={actual_type}, expected=date")
            except Exception as e:
                pass  # Skip unreadable partitions
    
    if issues:
        add_line(f"发现 {len([l for l in issues if l.startswith('- **')])} 张表有类型问题:")
        for line in issues:
            add_line(line)
    else:
        add_line("未发现类型兼容性问题")


# ============================================================
# Phase 2: 修复分区列丢失问题
# ============================================================

def fix_partition_columns(dry_run: bool = True):
    """修复分区列从数据中丢失的问题 — 从目录名恢复分区列"""
    add_heading(f"Phase 2: 修复分区列丢失 {'[DRY RUN]' if dry_run else ''}")
    
    all_tables = sorted(TABLES.list_all().keys())
    fixed_tables = 0
    fixed_partitions = 0
    parquet_count = 0
    
    for tbl_name in all_tables:
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / ct.storage_layer / tbl_name
        
        if not td.exists():
            continue
        
        partitions = sorted([p for p in td.iterdir() if p.is_dir() and "=" in p.name])
        if not partitions:
            continue
        
        # 确定分区列名
        partition_col = partitions[0].name.split("=")[0]
        
        # 检查这个列是否在规范 schema 中
        if partition_col not in ct.schema:
            # 分区列不需要在数据中（未在 schema 中注册）
            continue
        
        table_fixed = False
        for p in partitions:
            pq_file = p / "data.parquet"
            if not pq_file.exists():
                continue
            
            partition_value = p.name.split("=", 1)[1]
            
            try:
                pf = pq.ParquetFile(pq_file)
                names = pf.schema_arrow.names
                
                if partition_col not in names:
                    # 分区列不在数据中，需要添加
                    if dry_run:
                        parquet_count += 1
                    else:
                        # 读取数据并添加分区列
                        table_data = pq.read_table(pq_file)
                        
                        # 解析分区值为正确的类型
                        partition_value_clean = partition_value
                        try:
                            import pandas as pd
                            if ct.schema.get(partition_col) in ("date", "date32"):
                                # 干净的日期格式
                                pv = partition_value.replace("-", "")
                                if len(pv) == 8:
                                    partition_value_clean = f"{pv[:4]}-{pv[4:6]}-{pv[6:8]}"
                                # 尝试转换
                                pd_val = pd.Timestamp(partition_value_clean)
                            elif ct.schema.get(partition_col) == "int64":
                                pd_val = int(float(partition_value))
                            else:
                                pd_val = partition_value_clean
                        except (ValueError, TypeError):
                            pd_val = partition_value_clean
                        
                        if ct.schema.get(partition_col) in ("date", "date32"):
                            val = pd_val.date() if hasattr(pd_val, 'date') else pd_val
                            col_arr = pa.array([val] * len(table_data), type=pa.date32())
                        elif ct.schema.get(partition_col) == "int64":
                            col_arr = pa.array([int(float(partition_value))] * len(table_data), type=pa.int64())
                        else:
                            col_arr = pa.array([str(partition_value)] * len(table_data), type=pa.string())
                        
                        new_table = table_data.append_column(partition_col, col_arr)
                        # 按 schema 列排序
                        expected_order = list(ct.schema.keys())
                        actual_cols = new_table.schema.names
                        ordered_cols = [c for c in expected_order if c in actual_cols]
                        ordered_cols += [c for c in actual_cols if c not in ordered_cols]
                        new_table = new_table.select(ordered_cols)
                        
                        # 写回
                        pq.write_table(new_table, pq_file)
                        parquet_count += 1
                    
                    table_fixed = True
                    fixed_partitions += 1
            except Exception as e:
                logger.warning(f"  [{tbl_name}] {p.name}: {e}")
        
        if table_fixed:
            fixed_tables += 1
            add_line(f"  {tbl_name}: 修复 {fixed_partitions} 个分区（当前累计）")
    
    stats["partition_fixed"] = fixed_partitions
    action = "需修复" if dry_run else "已修复"
    add_line(f"\n{action} {fixed_partitions} 个分区（{fixed_tables} 张表）")
    return fixed_partitions


# ============================================================
# Phase 3: 修复类型不兼容 (large_string→string, dictionary→string)
# ============================================================

def fix_type_mismatches(dry_run: bool = True):
    """修复 large_string→string, dictionary→string 类型不兼容"""
    add_heading(f"Phase 3: 修复类型不兼容 {'[DRY RUN]' if dry_run else ''}")
    
    all_tables = sorted(TABLES.list_all().keys())
    fixed_any = False
    fixed_count = 0
    
    for tbl_name in all_tables:
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / ct.storage_layer / tbl_name
        
        if not td.exists():
            continue
        
        partitions = sorted([p for p in td.iterdir() if p.is_dir() and "=" in p.name])
        if not partitions:
            continue
        
        for p in partitions[:20]:  # 检查前20个分区
            pq_file = p / "data.parquet"
            if not pq_file.exists():
                continue
            try:
                pf = pq.ParquetFile(pq_file)
                names = pf.schema_arrow.names
                needs_fix = False
                
                for col_name, expected_type_str in ct.schema.items():
                    if col_name not in names:
                        continue
                    pa_type = pf.schema_arrow.field(col_name).type
                    actual_type_str = str(pa_type)
                    
                    # 检查 large_string / dictionary → string
                    if expected_type_str == "string":
                        if "large_string" in actual_type_str or "dictionary" in actual_type_str.lower():
                            needs_fix = True
                            break
                
                if needs_fix:
                    if dry_run:
                        fixed_count += 1
                    else:
                        table_data = pq.read_table(pq_file)
                        fixed = False
                        for col_name in names:
                            if col_name not in ct.schema:
                                continue
                            expected_type_str = ct.schema[col_name]
                            col_idx = table_data.schema.get_field_index(col_name)
                            if col_idx < 0:
                                continue
                            pa_type = table_data.schema.field(col_idx).type
                            actual_type_str = str(pa_type)
                            
                            if expected_type_str == "string" and ("large_string" in actual_type_str or "dictionary" in actual_type_str.lower()):
                                new_col = table_data.column(col_idx).cast(pa.string())
                                table_data = table_data.set_column(col_idx, col_name, new_col)
                                fixed = True
                        
                        if fixed:
                            pq.write_table(table_data, pq_file)
                            fixed_count += 1
            except Exception as e:
                pass
    
    stats["type_fixed"] = fixed_count
    action = "待修复" if dry_run else "已修复"
    add_line(f"{action} {fixed_count} 个分区")
    return fixed_count


# ============================================================
# Phase 4: 修复特定表
# ============================================================

def fix_specific_tables(dry_run: bool = True):
    """修复 etf_list, lof_list, news_sources 等特定问题"""
    add_heading(f"Phase 4: 修复特定表 {'[DRY RUN]' if dry_run else ''}")
    
    fixed = 0
    deleted = 0
    
    # 4a: etf_list — 删除坏分区（fetch_date=2026-07-04 的那批有错误列）
    for tbl_name in ["etf_list", "lof_list"]:
        ct = TABLES.get(tbl_name)
        if ct is None:
            continue
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue
        
        partitions = sorted([p for p in td.iterdir() if p.is_dir() and "=" in p.name])
        for p in partitions:
            pq_file = p / "data.parquet"
            if not pq_file.exists():
                continue
            try:
                pf = pq.ParquetFile(pq_file)
                names = set(pf.schema_arrow.names)
                expected_cols = set(ct.schema.keys())
                
                # 检查是否有超出 schema 范围的列（除了 partition 列）
                extra = names - expected_cols
                partition_col = p.name.split("=")[0]
                extra = extra - {partition_col}  # 分区列可以不在 schema 中
                
                if extra:
                    # 分区中有大量额外列（非 partition 列），说明是错误下载
                    add_line(f"  {tbl_name}/{p.name}: 发现额外列 {extra}")
                    if dry_run:
                        add_line(f"    → 待删除")
                    else:
                        shutil.rmtree(p)
                        add_line(f"    → 已删除")
                        deleted += 1
            except Exception as e:
                logger.warning(f"  [{tbl_name}] {p.name}: {e}")
    
    # 4b: news_sources — 移除额外列
    tbl_name = "news_sources"
    ct = TABLES.get(tbl_name)
    if ct is not None:
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if td.exists():
            pq_file = td / "data.parquet"
            if pq_file.exists():
                try:
                    table = pq.read_table(pq_file)
                    names = set(table.schema.names)
                    expected_cols = set(ct.schema.keys())
                    extra_cols = names - expected_cols
                    if extra_cols:
                        add_line(f"  {tbl_name}: 移除额外列 {extra_cols}")
                        if not dry_run:
                            # 只保留 schema 中的列
                            keep_cols = [c for c in table.schema.names if c in expected_cols]
                            table = table.select(keep_cols)
                            pq.write_table(table, pq_file)
                            add_line(f"    → 已修复, 保留列: {keep_cols}")
                            fixed += 1
                except Exception as e:
                    logger.warning(f"  {tbl_name}: {e}")
    
    stats["bad_partition_deleted"] = deleted
    add_line(f"\n删除 {deleted} 个坏分区, 修复 {fixed} 张表")
    return deleted + fixed


# ============================================================
# Phase 5: 下载缺失表
# ============================================================

def download_missing_tables(dry_run: bool = True):
    """尝试下载缺失的 14 张表"""
    add_heading(f"Phase 5: 下载缺失表 {'[DRY RUN]' if dry_run else ''}")
    
    missing_tables = [
        "call_auction",
        "dividend_detail",
        "fina_indicator",
        "index_minute",
        "interactive_qa",
        "macro_series",
        "news_flash",
        "policy_news",
        "share_structure",
        "stock_hot_rank",
        "stock_news",
        "stock_pledge_detail",
        "theme_meta",
        "theme_stock",
    ]
    
    from analysis_v2.data_download.downloader import DataDownloader
    
    downloader = DataDownloader()
    
    for tbl in missing_tables:
        ct = TABLES.get(tbl)
        if ct is None:
            add_line(f"  {tbl}: 未注册, 跳过")
            continue
        
        td = MARKET_DATA / ct.storage_layer / tbl
        if td.exists():
            add_line(f"  {tbl}: 已存在, 跳过")
            continue
        
        if dry_run:
            add_line(f"  {tbl}: 待下载 (layer={ct.storage_layer}, method={ct.provider_method})")
            continue
        
        add_line(f"  {tbl}: 开始下载...")
        try:
            # 尝试使用 DataFetcher 下载
            from analysis_v2.data_download.fetcher import DataFetcher
            
            fetcher = DataFetcher()
            result = fetcher.fetch(
                tables=[tbl],
                symbols="all" if ct.storage_entity_col != "none" else None,
                start_date="2018-01-01",
                end_date=datetime.now().strftime("%Y-%m-%d"),
                force=True,
                max_workers=1,
            )
            add_line(f"    → 下载完成")
            stats["missing_downloaded"] += 1
        except Exception as e:
            logger.warning(f"  {tbl}: 下载失败 - {e}")
            add_line(f"    → 失败: {e}")
            stats["missing_failed"] += 1
    
    add_line(f"\n成功: {stats['missing_downloaded']}, 失败: {stats['missing_failed']}")


# ============================================================
# Phase 6: 最终验证
# ============================================================

def run_final_verification():
    """运行最终验证并生成报告"""
    add_heading("Phase 6: 最终验证")
    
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
        
        partitions = sorted([p for p in td.iterdir() if p.is_dir() and "=" in p.name])
        if not partitions:
            results.append((tbl_name, "MISSING", "Empty directory"))
            continue
        
        total_rows = 0
        schema_issues = []
        checked = 0
        
        for p in partitions[:5]:
            pq_file = p / "data.parquet"
            if not pq_file.exists():
                schema_issues.append(f"Missing data.parquet in {p.name}")
                continue
            try:
                table = pq.read_table(pq_file)
                names = set(table.schema.names)
                total_rows += len(table)
                checked += 1
                
                expected_cols = set(ct.schema.keys())
                missing = expected_cols - names
                extra = names - expected_cols
                if missing:
                    schema_issues.append(f"Missing cols in {p.name}: {missing}")
                if extra:
                    schema_issues.append(f"Extra cols in {p.name}: {extra}")
            except Exception as e:
                schema_issues.append(f"Read error in {p.name}: {e}")
        
        if not checked:
            results.append((tbl_name, "BROKEN", "No readable partitions"))
        elif schema_issues:
            results.append((tbl_name, "WARN", f"{total_rows} rows, issues: {'; '.join(schema_issues[:2])}"))
        else:
            results.append((tbl_name, "OK", f"{total_rows} rows across {len(partitions)} partitions"))
    
    ok_count = sum(1 for _, s, _ in results if s == "OK")
    warn_count = sum(1 for _, s, _ in results if s == "WARN")
    missing_count = sum(1 for _, s, _ in results if s == "MISSING")
    broken_count = sum(1 for _, s, _ in results if s == "BROKEN")
    
    add_line(f"\n## 验证结果\n")
    add_line(f"- 注册表: {len(all_tables)}")
    add_line(f"- ✅ 正常: {ok_count}")
    add_line(f"- ⚠️ 有警告: {warn_count}")
    add_line(f"- ❌ 缺失: {missing_count}")
    add_line(f"- 💔 损坏: {broken_count}")
    
    if warn_count > 0:
        add_line(f"\n### ⚠️ 警告表")
        for n, s, d in results:
            if s == "WARN":
                add_line(f"- **{n}**: {d}")
    
    if missing_count > 0:
        add_line(f"\n### ❌ 缺失表")
        for n, s, d in results:
            if s == "MISSING":
                add_line(f"- **{n}**: {d}")
    
    return ok_count, warn_count, missing_count, broken_count


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="全面数据修复脚本")
    parser.add_argument("--fix", action="store_true", help="执行修复 (默认 dry-run)")
    parser.add_argument(
        "--phases", type=str, default="1,2,3,4,5,6",
        help="执行的阶段编号 (逗号分隔, 如 1,2,3)"
    )
    args = parser.parse_args()
    
    dry_run = not args.fix
    phases = [int(p.strip()) for p in args.phases.split(",")]
    
    add_heading("全面数据修复报告", 1)
    add_line(f"**模式**: {'READ-ONLY (dry-run)' if dry_run else 'FIX (实际修复)'}")
    add_line(f"**执行阶段**: {phases}")
    add_line(f"**时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    if 1 in phases:
        scan_type_consistency()
    
    if 2 in phases:
        fix_partition_columns(dry_run=dry_run)
    
    if 3 in phases:
        fix_type_mismatches(dry_run=dry_run)
    
    if 4 in phases:
        fix_specific_tables(dry_run=dry_run)
    
    if 5 in phases:
        download_missing_tables(dry_run=dry_run)
    
    if 6 in phases:
        ok, warn, missing, broken = run_final_verification()
    
    # 写入报告
    report_path = REPORT_DIR / f"data_fix_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    report_path.write_text("\n".join(report_lines))
    
    print(f"\n{'='*60}")
    print(f"报告已保存: {report_path}")
    print(f"统计: partition_fixed={stats['partition_fixed']}, type_fixed={stats['type_fixed']}, bad_deleted={stats['bad_partition_deleted']}, downloaded={stats['missing_downloaded']}, failed={stats['missing_failed']}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
