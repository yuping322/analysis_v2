"""Forward-fill stock_valuation + daily_basic 源数据, 修复两个结构问题:

1. **stock_valuation 是 Tushare 逐日增量接口** (每日只有当日变动的 symbol),
   用户期望"截至该日的全市场估值快照".
   修复: 对每个 date, 拼截至该日(含)的所有 (symbol, ...) 记录, 按 symbol 取最后一条.

2. **date / pub_date 列 100% 为空** (Tushare 接口只回 snapshot, 不带日期).
   修复: 用 partition 目录名 (date=YYYY-MM-DD) 填 date 列,
        pub_date 同样填 partition 名 (无更精确信息).

3. **pe_ttm 字段空**: Tushare stock_valuation 本身没有 pe_ttm, 从 daily_basic 拼接.

用法:
    # Dry-run: 报告需要修改的文件数和覆盖范围
    uv run python3 scripts/data/backfill_stock_valuation.py --dry-run

    # 跑 2023 全年
    uv run python3 scripts/data/backfill_stock_valuation.py --start 2023-01-01 --end 2023-12-31

    # 跑全量 (会跑很久, ~3300 个文件)
    uv run python3 scripts/data/backfill_stock_valuation.py
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("backfill_sv")

ROOT = Path("data_cache/market_data/daily")
SV_DIR = ROOT / "stock_valuation"
DB_DIR = ROOT / "daily_basic"


def list_dates(table_dir: Path) -> list[str]:
    return sorted(p.name.replace("date=", "") for p in table_dir.glob("date=*"))


def load_partition(table_dir: Path, date_str: str) -> pd.DataFrame:
    p = table_dir / f"date={date_str}" / "data.parquet"
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(p)
    except Exception as e:
        logger.warning("read %s failed: %s", p, e)
        return pd.DataFrame()


def backfill_stock_valuation(
    start: str, end: str, dry_run: bool, backup: bool
) -> dict:
    """Forward-fill stock_valuation: 截至 date 的全市场估值快照 + 填 date 列 + 拼 pe_ttm."""
    all_dates = list_dates(SV_DIR)
    target_dates = [d for d in all_dates if start <= d <= end]
    if not target_dates:
        return {"dates": 0, "files_written": 0}

    logger.info("stock_valuation: processing %d dates [%s ~ %s]",
                len(target_dates), target_dates[0], target_dates[-1])

    if backup and not dry_run:
        ts = int(datetime.now().timestamp())
        bk = SV_DIR.parent / f"stock_valuation.bak.{ts}"
        logger.info("backup stock_valuation -> %s", bk)
        shutil.copytree(SV_DIR, bk, dirs_exist_ok=False)
        backup = False

    pre_dates = [d for d in all_dates if d < start]
    all_target_dates = pre_dates + target_dates

    state: dict[str, dict] = {}

    db_all: dict[str, dict] = {}
    for d in all_target_dates:
        db = load_partition(DB_DIR, d)
        if not db.empty and "symbol" in db.columns and "pe_ttm" in db.columns:
            db_all[d] = db.set_index("symbol")["pe_ttm"].to_dict()

    files_written = 0
    files_skipped = 0
    snapshot_sizes: list[int] = []

    for d in all_target_dates:
        new_rows = load_partition(SV_DIR, d)
        if new_rows.empty or "symbol" not in new_rows.columns:
            files_skipped += 1
            continue
        for _, r in new_rows.iterrows():
            state[r["symbol"]] = r.to_dict()

        if d not in target_dates:
            continue

        snap = pd.DataFrame(list(state.values()))
        if snap.empty:
            continue
        snap["date"] = d
        if "pub_date" in snap.columns:
            snap["pub_date"] = d
        if d in db_all:
            snap["pe_ttm"] = snap["symbol"].map(db_all[d])
        cols_first = ["symbol", "date", "pub_date"]
        other_cols = [c for c in snap.columns if c not in cols_first]
        snap = snap[cols_first + other_cols]

        snapshot_sizes.append(len(snap))

        if dry_run:
            continue

        out_dir = SV_DIR / f"date={d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        snap.to_parquet(out_dir / "data.parquet", index=False)
        files_written += 1

    logger.info("stock_valuation: %d files written, %d skipped, snapshot sizes: min=%d max=%d median=%d",
                files_written, files_skipped,
                min(snapshot_sizes) if snapshot_sizes else 0,
                max(snapshot_sizes) if snapshot_sizes else 0,
                sorted(snapshot_sizes)[len(snapshot_sizes)//2] if snapshot_sizes else 0)
    return {"dates": len(target_dates), "files_written": files_written,
            "files_skipped": files_skipped,
            "snapshot_min": min(snapshot_sizes) if snapshot_sizes else 0,
            "snapshot_max": max(snapshot_sizes) if snapshot_sizes else 0}


def fill_daily_basic_dates(start: str, end: str, dry_run: bool) -> dict:
    """修 daily_basic 的 date 列 (100% 为空) —— 用 partition 名填."""
    all_dates = list_dates(DB_DIR)
    target_dates = [d for d in all_dates if start <= d <= end]
    if not target_dates:
        return {"dates": 0, "files_written": 0}

    logger.info("daily_basic: processing %d dates for date column fill", len(target_dates))

    files_written = 0
    for d in target_dates:
        p = DB_DIR / f"date={d}" / "data.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        if "date" not in df.columns:
            df["date"] = d
            if not dry_run:
                df.to_parquet(p, index=False)
            files_written += 1
            continue
        if df["date"].isna().all():
            df["date"] = d
            if not dry_run:
                df.to_parquet(p, index=False)
            files_written += 1

    logger.info("daily_basic: %d files patched (date column filled)", files_written)
    return {"dates": len(target_dates), "files_written": files_written}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", default="2013-01-04")
    parser.add_argument("--end", default="2099-12-31")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-backup", action="store_true",
                        help="跳过 .bak 备份 (重跑场景, 备份已存在)")
    parser.add_argument("--skip-db", action="store_true",
                        help="跳过 daily_basic date 列填充")
    parser.add_argument("--skip-sv", action="store_true",
                        help="跳过 stock_valuation forward-fill (仅修 date 列)")
    args = parser.parse_args()

    if args.start > args.end:
        print("Error: --start > --end")
        return 1

    backup = not args.no_backup
    summary = {}

    if not args.skip_sv:
        summary["stock_valuation"] = backfill_stock_valuation(
            args.start, args.end, args.dry_run, backup
        )

    if not args.skip_db:
        summary["daily_basic"] = fill_daily_basic_dates(
            args.start, args.end, args.dry_run
        )

    print(f"\nSummary: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
