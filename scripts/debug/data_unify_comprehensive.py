#!/usr/bin/env python3
"""
终极数据统一脚本：清理坏分区、修复字段不一致、补充缺失数据、生成完整报告。

用法:
    uv run python scripts/debug/data_unify_comprehensive.py          # 只审计，不修改
    uv run python scripts/debug/data_unify_comprehensive.py --fix    # 执行所有修复
    uv run python scripts/debug/data_unify_comprehensive.py --fix --download  # 修复+下载缺失表

运行后查看: data_cache/temp/reports/data_unify_report_<timestamp>.md
"""

from __future__ import annotations

import argparse
import logging
import os
from analysis_v2.core.config import TUSHARE_TOKEN
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import dotenv

dotenv.load_dotenv()

import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("data_unify")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data"
CACHE_TEMP = PROJECT_ROOT / "data_cache" / "temp"
REPORT_DIR = CACHE_TEMP / "reports"
TUSHARE_TOKEN = os.environ.get(
    "ANALYSIS_TUSHARE_TOKEN",
    "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537",
)
SLEEP = 0.35

from analysis_v2.core.schemas.base import TABLES
import analysis_v2.core.schemas.daily as _ds
import analysis_v2.core.schemas.event as _es
import analysis_v2.core.schemas.meta as _ms
import analysis_v2.core.schemas.monthly as _mn
import analysis_v2.core.schemas.news_event as _ns
import analysis_v2.core.schemas.quarterly as _qs
import analysis_v2.core.schemas.snapshot as _ss

VALID_CATEGORIES = {"daily", "event", "meta", "monthly", "news_event", "quarterly", "snapshot"}

report_sections: list[dict] = []
stats = {"fixed_partitions": 0, "removed_partitions": 0, "downloaded_tables": 0, "errors": 0}


def add_report(section: str, title: str, detail: str | list):
    report_sections.append({"section": section, "title": title, "detail": detail})


# ─── Phase 0: Audit ──────────────────────────────────────────────────


def phase0_audit(args):
    logger.info("Phase 0: 审计现有数据")
    schema_tables = set(TABLES.list_all().keys())

    disk_tables = set()
    for cat_dir in MARKET_DATA.iterdir():
        if not cat_dir.is_dir() or cat_dir.name.startswith("_"):
            continue
        if cat_dir.name not in VALID_CATEGORIES:
            continue
        for tbl_dir in cat_dir.iterdir():
            if tbl_dir.is_dir() and not tbl_dir.name.startswith("_"):
                disk_tables.add(tbl_dir.name)

    missing = sorted(schema_tables - disk_tables)
    extras = sorted(disk_tables - schema_tables)

    extra_detail = []
    for t in extras:
        for cat_dir in MARKET_DATA.iterdir():
            if not cat_dir.is_dir() or cat_dir.name.startswith("_"):
                continue
            if cat_dir.name not in VALID_CATEGORIES:
                continue
            if (cat_dir / t).is_dir():
                extra_detail.append(f"{t} ({cat_dir.name})")
    # Also check orphan top-level dirs
    orphan_dirs = []
    for d in sorted(MARKET_DATA.iterdir()):
        if d.is_dir() and not d.name.startswith("_") and d.name not in VALID_CATEGORIES:
            orphan_dirs.append(d.name)
    if orphan_dirs:
        extra_detail.append(f"[顶层孤儿目录] {', '.join(orphan_dirs)}")

    add_report("audit", "缺失的表 (schema有但无数据)", missing)
    add_report("audit", "多余的表/目录 (磁盘上有但不在schema中)", extra_detail if extra_detail else ["无"])

    # Bad partitions
    bad_partitions = []
    for tbl_name in sorted(TABLES.list_all().keys()):
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue
        for p in sorted(td.iterdir()):
            if not p.is_dir():
                continue
            pq_file = p / "data.parquet"
            if not pq_file.exists():
                bad_partitions.append(f"{tbl_name}/{p.name} (无 data.parquet)")
                continue
            try:
                pf = pq.ParquetFile(pq_file)
                if pf.metadata.num_rows == 0:
                    bad_partitions.append(f"{tbl_name}/{p.name} (0 行)")
            except Exception as e:
                bad_partitions.append(f"{tbl_name}/{p.name} (损坏: {e})")

    add_report("audit", "坏分区 (空或损坏)", bad_partitions if bad_partitions else ["无"])

    # fina_indicator vs finance_indicators
    fi_detail = []
    for fi in ["fina_indicator", "finance_indicators"]:
        ct = TABLES.get_or_none(fi)
        if ct is None:
            continue
        td = MARKET_DATA / ct.storage_layer / fi
        if not td.exists():
            continue
        partitions = sorted([p for p in td.iterdir() if p.is_dir()])
        fi_detail.append(f"{fi}: {len(partitions)} 分区")
        if partitions:
            try:
                pf = pq.ParquetFile(partitions[0] / "data.parquet")
                fi_detail.append(f"  列: {sorted(pf.schema_arrow.names)}")
            except:
                pass
        total = 0
        for p in partitions:
            try:
                pf = pq.ParquetFile(p / "data.parquet")
                total += pf.metadata.num_rows
            except:
                pass
        fi_detail.append(f"  总行数: {total}")

    fi_old = TABLES.get("fina_indicator").schema
    fi_new = TABLES.get("finance_indicators").schema
    old_names = set(fi_old.keys())
    new_names = set(fi_new.keys())
    unique_old = old_names - new_names - {"report_date"}
    unique_new = new_names - old_names - {"report_date", "_source"}
    fi_detail.append(f"  共有的列: {len(old_names & new_names)}")
    fi_detail.append(f"  仅旧(fina_indicator): {sorted(unique_old)}")
    fi_detail.append(f"  仅新(finance_indicators): {sorted(unique_new)}")
    add_report("audit", "fina_indicator (旧) vs finance_indicators (新)", fi_detail)

    # Column drift
    drift_tables = []
    for tbl_name in sorted(TABLES.list_all().keys()):
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue
        partitions = sorted([p for p in td.iterdir() if p.is_dir()])
        if len(partitions) < 2:
            continue
        prev_cols = None
        for p in partitions:
            pq_file = p / "data.parquet"
            if not pq_file.exists():
                continue
            try:
                pf = pq.ParquetFile(pq_file)
                cols = set(pf.schema_arrow.names)
                if prev_cols is not None and cols != prev_cols:
                    drift_tables.append(tbl_name)
                    break
                prev_cols = cols
            except:
                pass

    add_report("audit", "存在列漂移 (不同分区列不一致)", drift_tables if drift_tables else ["无"])


# ─── Phase 1: Fix bad partitions ────────────────────────────────────


def rm_if_exists(p: Path):
    """Remove file or directory."""
    if p.is_dir():
        shutil.rmtree(p)
    elif p.exists():
        p.unlink()


def phase1_cleanup(args):
    logger.info("Phase 1: 清理坏分区")
    fixes = []

    # 1. Remove empty/0-row partitions from registered tables
    for tbl_name in sorted(TABLES.list_all().keys()):
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists():
            continue
        for p in sorted(td.iterdir()):
            if not p.is_dir():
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
                    if pf.metadata.num_rows == 0:
                        should_remove = True
                        reason = "0 行"
                except Exception as e:
                    should_remove = True
                    reason = f"损坏: {e}"

            if "_tmp" in p.name:
                should_remove = True
                reason = f"异常命名 ({p.name})"

            if should_remove:
                if args.fix:
                    rm_if_exists(p)
                    stats["removed_partitions"] += 1
                    logger.info("  ✓ 删除 %s/%s (%s)", tbl_name, p.name, reason)
                    fixes.append(f"删除 {tbl_name}/{p.name} ({reason})")
                else:
                    logger.info("  [DRY-RUN] 将删除 %s/%s (%s)", tbl_name, p.name, reason)

    # 2. Remove orphan top-level directories (not matching any category)
    for d in sorted(MARKET_DATA.iterdir()):
        if not d.is_dir() or d.name.startswith("_") or d.name in VALID_CATEGORIES:
            continue
        if args.fix:
            rm_if_exists(d)
            stats["removed_partitions"] += 1
            logger.info("  ✓ 删除顶层孤儿目录 %s", d.name)
            fixes.append(f"删除顶层孤儿目录 {d.name}")
        else:
            logger.info("  [DRY-RUN] 将删除顶层孤儿目录 %s", d.name)

    # 3. Remove unregistered tables within valid categories
    schema_tables = set(TABLES.list_all().keys())
    for cat in VALID_CATEGORIES:
        cat_dir = MARKET_DATA / cat
        if not cat_dir.exists():
            continue
        for tbl_dir in sorted(cat_dir.iterdir()):
            if not tbl_dir.is_dir():
                continue
            if tbl_dir.name not in schema_tables:
                if args.fix:
                    rm_if_exists(tbl_dir)
                    stats["removed_partitions"] += 1
                    logger.info("  ✓ 删除未注册表 %s/%s", cat, tbl_dir.name)
                    fixes.append(f"删除未注册表 {cat}/{tbl_dir.name}")
                else:
                    logger.info("  [DRY-RUN] 将删除未注册表 %s/%s", cat, tbl_dir.name)

    # 4. Remove fina_indicator partitions but keep schema
    fi_dir = MARKET_DATA / "quarterly" / "fina_indicator"
    if fi_dir.exists():
        if args.fix:
            rm_if_exists(fi_dir)
            stats["fixed_partitions"] += 1
            logger.info("  ✓ 删除 fina_indicator 分区 (旧命名)")
            fixes.append("删除 fina_indicator 分区 (改用 finance_indicators)")
        else:
            logger.info("  [DRY-RUN] 将删除 fina_indicator 分区 (旧命名)")

    add_report("fix", "清理结果", fixes if fixes else ["无 (dry-run 模式)"])


# ─── Phase 2: Fix field naming ──────────────────────────────────────


def phase2_unify_fields(args):
    logger.info("Phase 2: 统一字段命名")
    fixes = []

    for tbl_name in sorted(TABLES.list_all().keys()):
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / ct.storage_layer / tbl_name
        if not td.exists() or ct.partition_by is None:
            continue

        part_col = ct.partition_by
        partition_dirs = sorted([p for p in td.iterdir() if p.is_dir()])
        if not partition_dirs:
            continue

        sample_pq = partition_dirs[0] / "data.parquet"
        if not sample_pq.exists():
            continue

        try:
            pf = pq.ParquetFile(sample_pq)
            if part_col in pf.schema_arrow.names:
                if args.fix:
                    for p in partition_dirs:
                        pq_file = p / "data.parquet"
                        if not pq_file.exists():
                            continue
                        try:
                            tbl = pq.read_table(pq_file)
                            if part_col in tbl.schema.names:
                                tbl = tbl.drop([part_col])
                                pq.write_table(tbl, pq_file)
                        except Exception as e:
                            logger.warning("  ⚠ %s/%s: %s", tbl_name, p.name, e)
                    stats["fixed_partitions"] += 1
                    logger.info("  ✓ %s: 移除冗余分区列 %s", tbl_name, part_col)
                    fixes.append(f"{tbl_name}: 移除冗余列 {part_col}")
                else:
                    logger.info("  [DRY-RUN] %s: 将移除冗余列 %s", tbl_name, part_col)
        except Exception as e:
            logger.warning("  ⚠ %s: 跳过 (%s)", tbl_name, e)

    add_report("fix", "字段修复结果", fixes if fixes else ["无 (dry-run 模式)"])


# ─── Phase 3: Download missing tables ────────────────────────────────


def phase3_download(args):
    logger.info("Phase 3: 下载缺失数据")

    if not args.download:
        add_report("download", "下载缺失表", ["已跳过 (需 --download 参数)"])
        logger.info("  跳过下载 (需 --download 参数)")
        return

    try:
        import tushare as ts
    except ImportError:
        logger.error("tushare 未安装")
        add_report("download", "下载缺失表", ["tushare 未安装"])
        return

    ts.set_token(TUSHARE_TOKEN)
    pro = ts.pro_api(timeout=30)

    downloadable = [
        ("call_auction", "stock_opening_price", "daily", "date"),
        ("disclosure_date", "disclosure", "event", "report_date"),
        ("index_spot", "index_daily", "snapshot", "date"),
        ("interactive_qa", "irm", "event", "q_date"),
    ]

    results = []
    for tbl_name, _, storage, pk in downloadable:
        ct = TABLES.get(tbl_name)
        td = MARKET_DATA / storage / tbl_name
        if td.exists() and any(td.iterdir()):
            logger.info("  %s: 已有数据，跳过", tbl_name)
            continue

        logger.info("  下载 %s ...", tbl_name)
        try:
            df = pd.DataFrame()
            if tbl_name == "call_auction":
                logger.warning("  ⚠ %s: 需更高 Tushare API 等级 (stock_opening_price 接口不可用)", tbl_name)
                continue

            elif tbl_name == "disclosure_date":
                si_dir = MARKET_DATA / "meta" / "stock_info"
                if si_dir.exists():
                    for p in sorted(si_dir.iterdir()):
                        try:
                            stocks = pd.read_parquet(p / "data.parquet")["symbol"].tolist()
                        except:
                            continue
                        frames = []
                        for i, s in enumerate(stocks[:100]):
                            ts_code = s.upper()
                            try:
                                df_s = pro.disclosure_date(ts_code=ts_code)
                                if df_s is not None and not df_s.empty:
                                    df_s["report_date"] = df_s["actual_date"].fillna(df_s["ann_date"])
                                    df_s["symbol"] = s
                                    frames.append(df_s)
                            except:
                                pass
                            time.sleep(SLEEP)
                        if frames:
                            df = pd.concat(frames, ignore_index=True)
                            df = df.drop(columns=["ann_date", "pre_date", "actual_date"], errors="ignore")
                            break

            elif tbl_name == "index_spot":
                cal_dir = MARKET_DATA / "meta" / "trading_calendar"
                dates = ["20260701", "20260702", "20260703"]
                if cal_dir.exists():
                    for p in sorted(cal_dir.iterdir()):
                        try:
                            cal = pd.read_parquet(p / "data.parquet")
                            if "cal_date" in cal.columns:
                                dates = sorted(cal["cal_date"].dropna().astype(str).tolist())[-252:]
                        except:
                            pass
                frames = []
                for d in dates:
                    try:
                        df_d = pro.index_daily(trade_date=d.replace("-", ""))
                        if df_d is not None and not df_d.empty:
                            df_d["date"] = d
                            frames.append(df_d)
                    except:
                        pass
                    time.sleep(SLEEP)
                df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

            elif tbl_name == "interactive_qa":
                logger.warning("  ⚠ %s: 需更高 Tushare API 等级", tbl_name)
                continue
        except Exception as e:
            logger.warning("  ⚠ %s: 下载失败 (%s)", tbl_name, e)
            results.append(f"{tbl_name}: {e}")

    add_report("download", "下载缺失表", results if results else ["已完成"])


