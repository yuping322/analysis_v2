"""Backfill stock_valuation.pe_ratio / pb_ratio / market_cap from tushare daily_basic。

策略：逐日期从 tushare daily_basic 批拉全市场数据，写入 stock_valuation 缓存。

需要先删旧分区再写新数据（pyarrow 无法合并 timestamp 与 dictionary 两种 date schema）。

用法:
  # 验证 5 天
  uv run python3 scripts/data/backfill_stock_valuation.py --limit 5

  # 全量回填（后台，3 天内的 diff only）
  uv run python3 scripts/data/backfill_stock_valuation.py --mode diff

  # 全量回填（全部 3291 天，耗时 ~30min）
  uv run python3 scripts/data/backfill_stock_valuation.py

  # 仅预览
  uv run python3 scripts/data/backfill_stock_valuation.py --dry-run
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.schemas.base import TABLES

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("backfill_sv")

TARGET_TABLE = "stock_valuation"
TUSHARE_TOKEN = "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"

# tushare daily_basic 字段 → stock_valuation schema 列名映射
COL_MAP: dict[str, str] = {
    "trade_date": "date",
    "pe": "pe_ratio_static",
    "pe_ttm": "pe_ratio",
    "pb": "pb_ratio",
    "ps": "ps_ratio_static",
    "ps_ttm": "ps_ratio",
    "pcf_ttm": "pcf_ratio",
    "total_mv": "market_cap",
    "circ_mv": "circulating_market_cap",
    "turnover_rate": "turnover_ratio",
    "dv_ratio": "dv_ratio",
    "dv_ttm": "dv_ttm",
}

UNIT_CONVERT_COLS = {"market_cap", "circulating_market_cap"}  # 万→元

# schema 中需要补齐的列（从 schema 自动检测）
SCHEMA = TABLES.get_or_none(TARGET_TABLE)
if SCHEMA and SCHEMA.schema:
    SCHEMA_COLS = set(SCHEMA.schema.keys())
else:
    SCHEMA_COLS = set()


def fetch_and_write_date(date_str: str, dry_run: bool = False) -> tuple[str, int, int]:
    """抓取单日 daily_basic 并写入 stock_valuation 缓存。

    Returns:
        (date_str, rows_written, api_rows) 或 (date_str, -1, 0) on failure
    """
    import tushare as ts

    try:
        pro = ts.pro_api(TUSHARE_TOKEN)
        ts_date = date_str.replace("-", "")

        # 1. 拉取
        df = pro.daily_basic(
            trade_date=ts_date,
            fields="ts_code,trade_date,pe,pe_ttm,pb,ps,ps_ttm,pcf_ttm,total_mv,circ_mv,turnover_rate,dv_ratio,dv_ttm",
        )
        if df is None or df.empty:
            logger.warning("  [%s] tushare returned empty", date_str)
            return (date_str, -1, 0)

        n = len(df)
        has_pe = int(df["pe_ttm"].notna().sum())
        has_pb = int(df["pb"].notna().sum())

        # 2. 列映射
        df = df.rename(columns=COL_MAP)
        for col in UNIT_CONVERT_COLS:
            if col in df.columns:
                df[col] = df[col] * 10000

        df["symbol"] = df["ts_code"]  # 保持大写：000001.SZ
        df = df.drop(columns=["ts_code"])
        df["date"] = pd.to_datetime(df["date"])
        df["_source"] = "tushare"

        # 补齐 schema 中缺失的列
        for col in SCHEMA_COLS:
            if col not in df.columns:
                df[col] = None

        # 3. 写缓存
        if dry_run:
            return (date_str, n, has_pe)

        partition_dir = MARKET_DATA_DIR / "daily" / TARGET_TABLE / f"date={date_str}"
        if partition_dir.exists():
            shutil.rmtree(partition_dir)
        partition_dir.mkdir(parents=True, exist_ok=True)

        fp = partition_dir / "data.parquet"
        table = pa.Table.from_pandas(df)
        pq.write_table(table, fp)

        return (date_str, n, has_pe)

    except Exception as e:
        logger.error("  [%s] FAILED: %s: %s", date_str, type(e).__name__, e)
        return (date_str, -1, 0)


def get_all_dates() -> list[str]:
    """获取所有已有 stock_valuation 分区的日期（按时间排序）。"""
    base = MARKET_DATA_DIR / "daily" / TARGET_TABLE
    if not base.exists():
        return []
    dates = []
    for d in sorted(base.iterdir()):
        if d.is_dir() and d.name.startswith("date="):
            dates.append(d.name.split("=", 1)[1])
    return dates


def main():
    parser = argparse.ArgumentParser(
        description="Backfill stock_valuation PE/PB/market_cap from tushare daily_basic"
    )
    parser.add_argument("--dry-run", action="store_true", help="仅预览，不写入")
    parser.add_argument("--limit", type=int, default=None, help="处理日期数上限")
    parser.add_argument("--workers", type=int, default=4, help="并行 worker 数")
    parser.add_argument(
        "--after",
        type=str,
        default=None,
        help="起始日期 (YYYY-MM-DD): 跳过该日期之前的所有分区",
    )
    parser.add_argument(
        "--skip-done",
        action="store_true",
        help="跳过已有 _source='tushare' 数据的日期（避免重跑已完成的）",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "diff"],
        default="all",
        help="all=全部重拉, diff=只拉最近 3 天（增量验证用）",
    )
    args = parser.parse_args()

    dates = get_all_dates()
    if not dates:
        logger.error("No stock_valuation partitions found")
        sys.exit(1)

    logger.info(
        "Found %d stock_valuation partitions: %s ~ %s", len(dates), dates[0], dates[-1]
    )

    if args.skip_done:
        import pandas as pd

        def _is_done(d):
            fp = MARKET_DATA_DIR / "daily" / TARGET_TABLE / f"date={d}" / "data.parquet"
            if not fp.exists():
                return False
            try:
                df = pd.read_parquet(fp, columns=["_source", "pe_ratio"])
                return (
                    df["_source"].notna().sum() > len(df) * 0.5
                    and df["pe_ratio"].notna().sum() > len(df) * 0.3
                )
            except:
                return False

        pending = [d for d in dates if not _is_done(d)]
        logger.info("Skip-done: %d/%d dates remaining", len(pending), len(dates))
        dates = pending
    if args.after:
        dates = [d for d in dates if d >= args.after]
        logger.info("After mode: processing %d dates from %s", len(dates), args.after)
    elif args.mode == "diff":
        dates = dates[-3:]
        logger.info("Diff mode: processing %d dates", len(dates))
    elif args.limit:
        dates = dates[: args.limit]
        logger.info("Limited to %d dates", len(dates))

    if args.dry_run:
        logger.info("DRY RUN — would process %d dates", len(dates))
        for d in dates:
            logger.info("  would fetch + rewrite %s", d)
        logger.info("[OK] dry-run complete")
        return

    # 并行执行
    t0 = time.time()
    total_rows = 0
    total_api_rows = 0
    ok = 0
    fail = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        fut_map = {ex.submit(fetch_and_write_date, d, False): d for d in dates}

        for fut in as_completed(fut_map):
            d, rows, api_rows = fut.result()
            if rows >= 0:
                ok += 1
                total_rows += rows
                total_api_rows += api_rows
                logger.info("  [%s] OK: %d rows (pe=%d/%d)", d, rows, api_rows, rows)
            else:
                fail += 1
                logger.warning("  [%s] FAIL", d)

    elapsed = time.time() - t0
    logger.info("")
    logger.info("=" * 60)
    logger.info(
        "Done: %d OK, %d FAIL, %d total rows, %d api rows, %.1fs",
        ok,
        fail,
        total_rows,
        total_api_rows,
        elapsed,
    )
    logger.info("[OK] script complete")


if __name__ == "__main__":
    main()
