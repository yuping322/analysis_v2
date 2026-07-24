"""重建 stock_pledge_detail 全表（pledge_detail 事件级数据）。

背景：2026-07-24 修复 get_pledge_detail 字段映射时，旧 pledge_stat 周频汇总
分区（633 个）被质量门清空。旧数据语义与注册 schema 不符（缺 pledgor/pledgee），
本脚本用 tushare pledge_detail API 按月全市场重拉事件级明细并落盘。

用法：
    uv run python3 scripts/data/backfill_pledge_detail.py [--start 2004-01-01] [--end today]
"""

import argparse
import logging
import time

import pandas as pd

from analysis_v2.data.tushare_adapter import TushareDataSource
from analysis_v2.data_download.fetcher import DataFetcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

_ROW_LIMIT = 5000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2004-01-01")
    parser.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    args = parser.parse_args()

    fetcher = DataFetcher()
    ds = TushareDataSource()
    ds._ensure_pro()
    pro = ds._pro

    months = pd.period_range(args.start, args.end, freq="M")
    logger.info("backfill pledge_detail: %s ~ %s (%d months)", args.start, args.end, len(months))

    t0 = time.time()
    frames = []
    for period in months:
        start = period.start_time.strftime("%Y%m%d")
        end = min(period.end_time, pd.Timestamp(args.end)).strftime("%Y%m%d")
        df = pro.pledge_detail(start_date=start, end_date=end)
        if df is None or df.empty:
            continue
        if len(df) >= _ROW_LIMIT:
            logger.warning("%s: %d rows hits row limit, may be truncated", period, len(df))
        frames.append(df)
        if len(frames) % 24 == 0:
            logger.info(
                "%s: fetched %d months, %d rows, %.0fs",
                period, len(frames), sum(len(f) for f in frames), time.time() - t0,
            )
    if not frames:
        logger.info("DONE: no data")
        return
    df = pd.concat(frames, ignore_index=True)
    col_map = {
        "ts_code": "symbol",
        "ann_date": "announce_date",
        "holder_name": "pledgor",
        "pledgor": "pledgee",
        "pledged_amount": "total_shares_pledged",
        "pledge_amount": "pledge_shares",
        "holding_amount": "total_shares",
        "p_total_ratio": "pledge_ratio",
        "end_date": "pledge_end_date",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["announce_date"] = pd.to_datetime(
        df["announce_date"], format="%Y%m%d", errors="coerce"
    )
    df = df.dropna(subset=["announce_date"])
    logger.info("fetched %d rows, writing (%.0fs)...", len(df), time.time() - t0)
    fetcher._upsert_write("stock_pledge_detail", df)
    logger.info("DONE: %d rows, %.0fs", len(df), time.time() - t0)


if __name__ == "__main__":
    main()
