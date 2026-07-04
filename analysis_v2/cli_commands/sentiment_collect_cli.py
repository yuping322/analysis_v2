"""情绪周期数据采集 — 每日涨停池数据收集。

从 akshare 实时拉取今日涨停池（封板资金、时间、连板数等），
按 Hive 分区格式存入 data_cache/market_data/limit_up_pool/。

Usage:
    analysis-v2 market sentiment-collect    # 采集今日数据
    analysis-v2 market sentiment-collect --backfill   # 尝试回填历史
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta
from pathlib import Path


logger = logging.getLogger(__name__)

CACHE_DIR = Path("data_cache/market_data/limit_up_pool")
DAYS_HISTORY = 14  # akshare 最多保留约 15 天


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "sentiment-collect",
        help="采集涨停池数据：从 akshare 获取今日实际涨停/跌停池，缓存至本地",
        description="情绪周期数据采集\n\n从 akshare 实时拉取今日涨停池明细数据。\n输出: data_cache/market_data/limit_up_pool/",
    )
    p.add_argument(
        "--backfill",
        action="store_true",
        help="尝试回填近14日历史数据（akshare保留窗口内）",
    )
    p.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    import pandas as pd
    import akshare as ak

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today()

    def save_pool(name: str, fetch_fn, d: date) -> int:
        """Save pool data for a given date, return row count."""
        target = CACHE_DIR / f"date={d.isoformat()}" / f"{name}.parquet"
        if target.exists():
            return 0  # already collected
        try:
            df = fetch_fn(date=d.strftime("%Y%m%d"))
            if df is None or (isinstance(df, pd.DataFrame) and len(df) == 0):
                return 0
            df["date"] = d.isoformat()
            target.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(target, index=False)
            return len(df)
        except Exception as e:
            logger.warning("Fetch %s %s failed: %s", name, d, e)
            return 0

    collected = {}
    dates_to_fetch = [today]
    if args.backfill:
        dates_to_fetch = [today - timedelta(days=i) for i in range(DAYS_HISTORY)]

    for d in dates_to_fetch:
        day_label = d.strftime("%Y-%m-%d")
        n = save_pool("limit_up", ak.stock_zt_pool_em, d)
        m = save_pool("limit_down", ak.stock_zt_pool_dtgc_em, d)
        if n > 0:
            collected[day_label] = {"limit_up": n, "limit_down": m}

    print(f"\n=== 数据采集报告 ===")
    if collected:
        print(f"采集日: {len(collected)} 天")
        for d, v in sorted(collected.items()):
            print(f"  {d}: 涨停{v['limit_up']}只, 跌停{v['limit_down']}只")
    else:
        print("今日无数据（可能非交易日或无涨停股票）")

    total_days = len(list(CACHE_DIR.glob("date=*")))
    total_files = len(list(CACHE_DIR.glob("**/*.parquet")))
    print(f"\n累计: {total_days} 天, {total_files} 个 parquet 文件")
    print(f"路径: {CACHE_DIR.resolve()}")

    if not collected:
        return 1
    print("\n✅ 采集完成")
    return 0
