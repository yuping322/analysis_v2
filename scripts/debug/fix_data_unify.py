"""数据统一修复脚本

修复:
1. 日期类型统一为 datetime64[us]
2. 添加缺失的 _source 字段
3. 处理空/无效数据集

用法:
    uv run python scripts/debug/fix_data_unify.py          # 执行修复
    uv run python scripts/debug/fix_data_unify.py --dry-run  # 预览
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_CACHE = PROJECT_ROOT / "data_cache"
MARKET_DATA = DATA_CACHE / "market_data"
BACKUP_ROOT = DATA_CACHE / "_backups"
DRY_RUN = True


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def backup_dataset(rel_path: str) -> str | None:
    src = MARKET_DATA / rel_path
    if not src.exists():
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = rel_path.replace("/", "_")
    bak = BACKUP_ROOT / f"{safe}_fix_{ts}"
    try:
        if src.is_dir():
            shutil.copytree(src, bak, dirs_exist_ok=True)
        else:
            bak.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, bak)
        return str(bak)
    except Exception as e:
        log(f"  WARN: Backup failed for {rel_path}: {e}")
        return None


# Known data sources (from existing _source in comparable datasets)
KNOWN_SOURCES: dict[str, str] = {
    "adj_factor": "tushare", "ah_premium": "tushare",
    "block_deal_summary": "tushare", "block_trade": "tushare",
    "bond_yield": "tushare", "concept_sentiment": "akshare",
    "cpi_data": "tushare", "crude_oil": "tushare",
    "currency_exchange_rate": "tushare", "daily_basic": "tushare",
    "dragon_tiger_detail": "tushare", "etf_hist": "tushare",
    "etf_hist_liquidity": "tushare", "foreign_trade": "tushare",
    "fund_nav": "tushare", "fund_portfolio": "tushare",
    "gdp_data": "tushare", "gold_price": "tushare",
    "index_daily": "tushare", "index_monthly": "tushare",
    "index_valuation": "tushare", "index_weekly": "tushare",
    "index_weight": "tushare", "industry": "tushare",
    "industry_daily": "tushare", "industry_news_sentiment": "akshare",
    "limit_down_pool": "akshare", "limit_list": "akshare",
    "limit_stats": "tushare", "m2_supply": "tushare",
    "macro_indicator": "tushare", "margin_trading": "tushare",
    "market_spot": "tushare", "news_sentiment_daily": "akshare",
    "north_holdings": "tushare", "north_money": "tushare",
    "pmi_index": "tushare", "ppi_data": "tushare",
    "premium": "normalized", "shibor_rate": "tushare",
    "social_financing": "tushare", "stk_limit_price": "tushare",
    "stock_daily": "tushare", "stock_minute": "tushare",
    "stock_monthly": "tushare", "stock_valuation": "tushare",
    "stock_weekly": "tushare", "limit_data": "tushare",
    "limit_up_pool": "tushare", "money_flow": "tushare",
    "dragon_tiger": "tushare",
}


def fix_dataset_hive(path: Path, name: str, fix_dates: bool, fix_source: bool) -> int:
    """Fix a Hive-partitioned dataset (date=YYYY-MM-DD/data.parquet). Returns files fixed."""
    parqs = sorted(path.rglob("*.parquet"))
    if not parqs:
        return 0

    source = KNOWN_SOURCES.get(name, "unknown")
    fixed = 0
    total = len(parqs)
    start = time.time()

    for i, f in enumerate(parqs):
        if i % 500 == 0 and i > 0:
            elapsed = time.time() - start
            log(f"  {name} [{i}/{total}] ({elapsed:.0f}s)")

        df = pd.read_parquet(f)
        modified = False

        if fix_dates and "date" in df.columns:
            dt = df["date"].dtype
            if dt in ("O", "datetime64[ns]") and dt != "datetime64[us]":
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df["date"] = df["date"].astype("datetime64[us]")
                modified = True

        if fix_source and "_source" not in df.columns:
            df["_source"] = source
            modified = True

        if fix_source and "_source" in df.columns and name in ("index_daily",) and df["_source"].isna().all():
            df["_source"] = source
            modified = True

        if modified and not DRY_RUN:
            df.to_parquet(f, index=False)
            fixed += 1
        elif modified:
            fixed += 1

    return fixed


def fix_dataset_flat(path: Path, name: str, fix_dates: bool, fix_source: bool) -> int:
    """Fix a flat (single-file) dataset."""
    parqs = sorted(path.rglob("*.parquet"))
    if not parqs:
        return 0

    source = KNOWN_SOURCES.get(name, "unknown")
    fixed = 0

    for f in parqs:
        df = pd.read_parquet(f)
        modified = False

        if fix_dates and "date" in df.columns:
            dt = df["date"].dtype
            if dt in ("O", "datetime64[ns]") and dt != "datetime64[us]":
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df["date"] = df["date"].astype("datetime64[us]")
                modified = True

        if fix_source and "_source" not in df.columns:
            df["_source"] = source
            modified = True

        if modified and not DRY_RUN:
            df.to_parquet(f, index=False)
            fixed += 1
        elif modified:
            fixed += 1

    return fixed


def scan_daily_datasets():
    """修复 daily/ 下的所有数据集。"""
    daily = MARKET_DATA / "daily"
    total_all = 0

    for name in sorted(os.listdir(daily)):
        path = daily / name
        if not path.is_dir() or name == "_locks":
            continue

        parqs = sorted(path.rglob("*.parquet"))
        if not parqs:
            if any(path.iterdir()):
                log(f"  WARN: {name} — empty dir")
            continue

        # Determine format
        is_hive = "date=" in str(parqs[0])

        # Check first file for needed repairs
        df = pd.read_parquet(parqs[0])
        needs_date_fix = ("date" in df.columns and df["date"].dtype in ("O", "datetime64[ns]"))
        needs_source_fix = "_source" not in df.columns
        # Special case: index_daily has _source but all NaN
        if "_source" in df.columns and df["_source"].isna().all() and name in ("index_daily",):
            needs_source_fix = True

        if not needs_date_fix and not needs_source_fix:
            continue

        # Backup before fixing
        if not DRY_RUN:
            bak = backup_dataset(f"daily/{name}")
            if bak:
                pass  # logged in backup_dataset

        # Apply fixes
        if is_hive:
            n = fix_dataset_hive(path, name, needs_date_fix, needs_source_fix)
        else:
            n = fix_dataset_flat(path, name, needs_date_fix, needs_source_fix)

        ops = []
        if needs_date_fix:
            ops.append("dates→us")
        if needs_source_fix:
            ops.append(f"_source={KNOWN_SOURCES.get(name, 'unknown')}")

        if DRY_RUN:
            log(f"  {name}: ⏭ 需要修复: {', '.join(ops)} ({n}/{len(parqs)} 文件)")
        else:
            log(f"  {name}: ✅ {', '.join(ops)} ({n}/{len(parqs)} 文件)")
        total_all += n

    return total_all


def fix_meta_quarterly_event():
    """修复 meta/quarterly/event 中的日期类型。"""
    total = 0
    date_cols_to_check = (
        "date", "report_date", "fetch_date", "ex_date", "listing_date",
        "pub_date", "trade_date", "survey_date", "announce_date",
        "change_date", "release_date", "effective_date", "found_date",
        "issue_date", "nav_date", "record_date",
    )

    for layer in ["meta", "quarterly", "event"]:
        layer_dir = MARKET_DATA / layer
        if not layer_dir.is_dir():
            continue
        for name in sorted(os.listdir(layer_dir)):
            path = layer_dir / name
            if not path.is_dir():
                continue
            parqs = sorted(path.rglob("*.parquet"))
            if not parqs:
                continue

            # Check if any date column needs fixing
            needs_fix = False
            date_cols_found = []
            for f in parqs[:3]:
                df = pd.read_parquet(f)
                for c in date_cols_to_check:
                    if c in df.columns and df[c].dtype in ("O", "datetime64[ns]"):
                        needs_fix = True
                        date_cols_found.append(c)
            if not needs_fix:
                continue

            # Backup
            if not DRY_RUN:
                backup_dataset(f"{layer}/{name}")

            fixed_files = 0
            for f in parqs:
                df = pd.read_parquet(f)
                modified = False
                for c in date_cols_found:
                    if c not in df.columns:
                        continue
                    if df[c].dtype != "datetime64[us]":
                        df[c] = pd.to_datetime(df[c], errors="coerce")
                        df[c] = df[c].astype("datetime64[us]")
                        modified = True
                if modified:
                    if not DRY_RUN:
                        df.to_parquet(f, index=False)
                    fixed_files += 1

            date_str = ", ".join(sorted(set(date_cols_found)))
            if DRY_RUN:
                log(f"  {layer}/{name}: ⏭ [{date_str}] ({fixed_files}/{len(parqs)})")
            else:
                log(f"  {layer}/{name}: ✅ [{date_str}] ({fixed_files}/{len(parqs)})")
            total += fixed_files

    return total


def handle_empty_datasets():
    """清理空目录。"""
    empties = [
        "daily/limit_up_pool_enriched",
        "meta/fund_ratings",
        "meta/reits_spot",
    ]
    for rel in empties:
        path = MARKET_DATA / rel
        if path.is_dir():
            parqs = list(path.rglob("*.parquet"))
            if not parqs:
                if DRY_RUN:
                    log(f"  {rel}: 空目录（可清理）")
                else:
                    shutil.rmtree(path)
                    log(f"  {rel}: 🗑 已清理空目录")

    # Check stock_minute for garbage data
    min_path = MARKET_DATA / "daily" / "stock_minute"
    if min_path.is_dir():
        parqs = sorted(min_path.rglob("*.parquet"))
        if parqs:
            df = pd.read_parquet(parqs[0])
            all_garbage = True
            if "time" in df.columns and "freq" in df.columns:
                for col in ("time", "freq"):
                    vals = df[col].dropna().unique()
                    if not all(str(v).strip() in ("nan", "__NULL__", "") for v in vals):
                        all_garbage = False
            if all_garbage:
                total = sum(pd.read_parquet(f)["symbol"].nunique() for f in parqs[:10])
                size = sum(f.stat().st_size for f in parqs)
                if DRY_RUN:
                    log(f"  daily/stock_minute: ⚠ 全量无效数据 ({len(parqs)} 文件, {size/1024:.0f}KB, 仅1天数据)")
                # Don't delete — just flag it


def main():
    global DRY_RUN
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="预览模式")
    args = parser.parse_args()
    DRY_RUN = args.dry_run

    if DRY_RUN:
        log("🔍 预览模式 — 将显示需修复的内容但不执行")
    else:
        log("🔧 修复模式 — 将直接修改数据文件")

    log("")
    log("Phase 1: 修复 daily 数据集（日期类型 + _source）")
    t1 = scan_daily_datasets()

    log("")
    log("Phase 2: 处理空/无效数据集")
    handle_empty_datasets()

    log("")
    log("Phase 3: 修复 meta/quarterly/event 日期类型")
    t3 = fix_meta_quarterly_event()

    log("")
    log("=" * 50)
    if DRY_RUN:
        log(f"预览完成。将修复 daily {t1}+ meta/q/e {t3} 文件。")
        log("运行 `uv run python scripts/debug/fix_data_unify.py` 执行。")
    else:
        log(f"✅ 修复完成! daily/ {t1} + meta/q/e {t3} 文件已更新。")
        log(f"备份位置: {BACKUP_ROOT}/")
    log("=" * 50)


if __name__ == "__main__":
    main()
