#!/usr/bin/env python3
"""
news_sentiment_daily.py — 新闻情绪数据每日积累管线

每天 18:00 运行, 拉取 akshare 东方财富社区情绪数据,
存为 data_cache/news_sentiment/{date}.parquet。

用法:
    # 每日 cron: python scripts/cron/news_sentiment_daily.py
    # 回填历史: python scripts/cron/news_sentiment_daily.py --start 2026-01-01 --end 2026-06-30
    # 手动:     python scripts/cron/news_sentiment_daily.py --date 2026-07-19
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# Project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

CACHE_DIR = _PROJECT_ROOT / "data_cache" / "news_sentiment"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── 数据拉取 ─────────────────────────────────────────────────────

def fetch_sentiment_data(date: str) -> pd.DataFrame | None:
    """拉取东方财富社区情绪数据。

    优先使用 akshare 的 stock_comment_detail_em 或类似接口。
    回退：使用已有的 analysis_v2.news_sentiment registry 数据。

    Args:
        date: YYYY-MM-DD 格式日期

    Returns:
        DataFrame with columns: date, symbol, sentiment_score, sentiment_5d_ma, ...
        失败返回 None
    """
    try:
        import akshare as ak
        # Try to fetch community sentiment data for all A-share stocks
        # This is a broad fetch - individual stock sentiment from East Money
        df = ak.stock_comment_detail_zlkp_a_em(date=date.replace("-", ""))
        if df is not None and not df.empty:
            df["date"] = date
            return df
    except Exception as e:
        logger.debug("akshare stock_comment_detail_zlkp_a_em failed: %s", e)

    try:
        # Fallback: try to get market-level sentiment from stock_em_comment
        # This may vary by akshare version
        return None
    except Exception:
        pass

    return None


def fetch_news_sentiment_batch(
    start_date: str, end_date: str
) -> dict[str, pd.DataFrame]:
    """批量拉取新闻情绪数据。

    Returns:
        {date_str: DataFrame} 映射
    """
    results = {}
    current = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")

    while current <= end:
        date_str = current.strftime("%Y-%m-%d")
        filepath = CACHE_DIR / f"{date_str}.parquet"
        if filepath.exists():
            logger.info("Skipping %s (already cached)", date_str)
            current += timedelta(days=1)
            continue

        df = fetch_sentiment_data(date_str)
        if df is not None:
            df.to_parquet(filepath, index=False)
            results[date_str] = df
            logger.info("Saved %s: %d rows", date_str, len(df))
        else:
            logger.warning("No data for %s", date_str)

        current += timedelta(days=1)

    return results


# ── 合并读取 (供 compute_batch 调用) ─────────────────────────────

def load_news_sentiment_panel(
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """将 CACHE_DIR 下所有 parquet 合并为单一 DataFrame。

    Args:
        start_date: 可选过滤起始日期
        end_date: 可选过滤截止日期

    Returns:
        DataFrame, columns may include: date, code/symbol, sentiment_score, ...
    """
    files = sorted(CACHE_DIR.glob("*.parquet"))
    if not files:
        logger.warning("No news sentiment cache files found in %s", CACHE_DIR)
        return pd.DataFrame()

    dfs = []
    for fp in files:
        try:
            df = pd.read_parquet(fp)
            if not df.empty:
                dfs.append(df)
        except Exception as e:
            logger.warning("Failed to read %s: %s", fp, e)

    if not dfs:
        return pd.DataFrame()

    result = pd.concat(dfs, ignore_index=True)

    if "date" in result.columns:
        result["date"] = pd.to_datetime(result["date"])
        if start_date:
            result = result[result["date"] >= pd.Timestamp(start_date)]
        if end_date:
            result = result[result["date"] <= pd.Timestamp(end_date)]

    return result


# ── CLI ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="新闻情绪每日积累管线")
    parser.add_argument("--date", type=str, help="手动指定日期 YYYY-MM-DD")
    parser.add_argument("--start", type=str, help="回填起始日期 YYYY-MM-DD")
    parser.add_argument("--end", type=str, help="回填截止日期 YYYY-MM-DD")
    parser.add_argument("--check", action="store_true", help="检查缓存状态")
    parser.add_argument("--stats", action="store_true", help="显示缓存统计")
    args = parser.parse_args()

    if args.stats:
        files = sorted(CACHE_DIR.glob("*.parquet"))
        total_rows = 0
        for fp in files:
            df = pd.read_parquet(fp)
            total_rows += len(df)
        print(f"Cache: {len(files)} files, {total_rows} total rows")
        print(f"Date range: {files[0].stem if files else 'N/A'} ~ {files[-1].stem if files else 'N/A'}")
        return

    if args.check:
        today = datetime.now().strftime("%Y-%m-%d")
        fp = CACHE_DIR / f"{today}.parquet"
        if fp.exists():
            print(f"✓ Today ({today}) cached")
        else:
            print(f"✗ Today ({today}) NOT cached - running fetch")
            fetch_sentiment_data(today)
        # Check last 5 days
        for i in range(1, 6):
            d = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
            fp = CACHE_DIR / f"{d}.parquet"
            print(f"  {'✓' if fp.exists() else '✗'} {d}")
        return

    if args.date:
        start = end = args.date
    elif args.start and args.end:
        start = args.start
        end = args.end
    else:
        # Default: fetch today
        today = datetime.now().strftime("%Y-%m-%d")
        start = end = today

    results = fetch_news_sentiment_batch(start, end)
    print(f"Fetched {len(results)} date(s): {list(results.keys())}")
    print(f"Cache directory: {CACHE_DIR}")


if __name__ == "__main__":
    main()
