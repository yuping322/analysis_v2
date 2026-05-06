#!/usr/bin/env python3
"""批量下载缺失数据表脚本

用途：补全 validation 报告中发现的空表和过期数据。
包括：
  1. financial_income
  2. financial_balance
  3. financial_cashflow
  4. analyst_forecast
  5. north_holdings（刷新过期数据）

用法:
    python scripts/data/run_dl_missing_tables.py
    python scripts/data/run_dl_missing_tables.py --symbols 600519.SH,000001.SZ
    python scripts/data/run_dl_missing_tables.py --sample 100
"""

import logging
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from analysis_v2.data_fetch.fetcher import DataFetcher, FetchContext

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("dl_missing")

MISSING_TABLES = [
    "financial_income",
    "financial_balance",
    "financial_cashflow",
    "analyst_forecast",
    "north_holdings",
    "shareholder",
]


def get_all_stock_symbols() -> list[str]:
    try:
        from analysis_v2.core.config import MARKET_DATA_DIR
        base = Path(MARKET_DATA_DIR)
        if base.exists():
            import pandas as pd
            symbols = set()
            daily_dir = base / "daily" / "stock_daily"
            if daily_dir.exists():
                for p in list(daily_dir.glob("date=*/*.parquet"))[:20]:
                    try:
                        df = pd.read_parquet(p, columns=["symbol"])
                        symbols.update(df["symbol"].dropna().unique().tolist())
                    except Exception:
                        pass
            if symbols:
                return sorted(symbols)
    except Exception as e:
        logger.warning("get_all_stock_symbols failed: %s", e)
    return ["000001.SZ", "000002.SZ", "600519.SH", "000858.SZ", "601318.SH",
            "600036.SH", "000333.SZ", "600276.SH", "002415.SZ", "300750.SZ"]


def main():
    import argparse
    p = argparse.ArgumentParser(description="补全缺失的数据表")
    p.add_argument("--symbols", default="", help="股票代码，逗号分隔")
    p.add_argument("--sample", type=int, default=0, help="采样数量（0=全量）")
    p.add_argument("--tables", default=",".join(MISSING_TABLES), help="要下载的表，逗号分隔")
    p.add_argument("--force", action="store_true", help="强制刷新已有数据")
    p.add_argument("--workers", type=int, default=4, help="并行下载线程数")
    args = p.parse_args()

    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = get_all_stock_symbols()
        if args.sample > 0:
            import random
            random.seed(42)
            symbols = random.sample(symbols, min(args.sample, len(symbols)))

    tables = [t.strip() for t in args.tables.split(",") if t.strip()]
    now = datetime.now()
    ctx = FetchContext(
        symbols=symbols,
        start_date=None,
        end_date=now,
        force=args.force,
    )

    logger.info("=" * 60)
    logger.info("  缺失数据表批量下载")
    logger.info(f"  表: {tables}")
    logger.info(f"  标的数: {len(symbols)}")
    logger.info(f"  强制刷新: {args.force}")
    logger.info("=" * 60)

    fetcher = DataFetcher()
    from analysis_v2.data_fetch.fetcher import _table_handlers

    total_start = time.monotonic()
    for table in tables:
        if table not in _table_handlers:
            logger.warning("未知表: %s，跳过", table)
            continue
        logger.info(f"\n▸ 下载 {table} ...")
        t0 = time.monotonic()
        try:
            rows = _table_handlers[table](fetcher, ctx)
            elapsed = time.monotonic() - t0
            logger.info(f"  ✓ {table}: 存储 {rows} 行，耗时 {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.monotonic() - t0
            logger.error(f"  ✗ {table}: 失败 ({type(e).__name__}: {e})，耗时 {elapsed:.1f}s")

    total_elapsed = time.monotonic() - total_start
    logger.info(f"\n{'=' * 60}")
    logger.info(f"全部完成，总耗时 {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()