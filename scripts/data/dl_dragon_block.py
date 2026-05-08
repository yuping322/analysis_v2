"""补充 dragon_tiger 和 block_trade 数据到900只股票

用法:
    python scripts/data/dl_dragon_block.py --table block_trade --symbols 900
    python scripts/data/dl_dragon_block.py --table dragon_tiger
"""
import os
import sys
import logging
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_dragon_block")

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd

from analysis_v2.data.router import AutoDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema


def get_all_symbols_from_stock_daily(base_dir="data_cache/market_data"):
    """从stock_daily获取所有股票代码"""
    sd_path = Path(base_dir) / "daily" / "stock_daily"
    syms = set()
    if sd_path.exists():
        for d in sd_path.iterdir():
            if d.is_dir() and d.name.startswith("date="):
                for f in d.glob("*.parquet"):
                    try:
                        df = pd.read_parquet(f)
                        if "symbol" in df.columns:
                            syms.update(df["symbol"].dropna().astype(str).unique())
                    except:
                        pass
    return sorted(syms)


def get_existing_symbols(table_name, base_dir="data_cache/market_data"):
    """获取表中已存在的股票代码"""
    table_path = Path(base_dir) / "daily" / table_name
    syms = set()
    if table_path.exists():
        for d in table_path.iterdir():
            if d.is_dir() and d.name.startswith("date="):
                for f in d.glob("*.parquet"):
                    try:
                        df = pd.read_parquet(f)
                        if "symbol" in df.columns:
                            syms.update(df["symbol"].dropna().astype(str).unique())
                    except:
                        pass
    return syms


def fetch_block_trade_for_symbols(symbols, start_date, end_date, ds, normalizer, fetcher, max_workers=8):
    """为多个股票获取block_trade数据"""
    total = 0
    success_count = 0

    def fetch_one(sym):
        try:
            raw = ds.get_block_deal(sym, start_date=start_date, end_date=end_date)
            if raw is not None and not raw.empty:
                df = normalizer.normalize("block_trade", raw, {"symbol": sym})
                if df is not None and not df.empty:
                    fetcher._upsert_write("block_trade", df)
                    return len(df)
        except Exception as e:
            logger.debug(f"  block_trade {sym}: {e}")
        return 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_one, sym): sym for sym in symbols}
        for future in as_completed(futures):
            sym = futures[future]
            try:
                count = future.result()
                if count > 0:
                    success_count += 1
                    total += count
            except Exception as e:
                logger.debug(f"  {sym} failed: {e}")

    return total, success_count


def main():
    import argparse
    parser = argparse.ArgumentParser(description="补充dragon_tiger和block_trade数据")
    parser.add_argument("--table", choices=["dragon_tiger", "block_trade", "both"], default="both")
    parser.add_argument("--symbols", type=int, default=900, help="目标股票数量")
    parser.add_argument("--start", type=str, default="2023-01-01", help="开始日期")
    parser.add_argument("--end", type=str, default="2026-05-08", help="结束日期")
    parser.add_argument("--workers", type=int, default=8, help="并发线程数")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[2] / "data_cache" / "market_data"

    ds = AutoDataSource(cache_ttl=300)
    DataSourceContext.set_data_source(ds)
    normalizer = DataNormalizer()
    fetcher = DataFetcher()

    if args.table in ("block_trade", "both"):
        logger.info("=" * 60)
        logger.info("补充 block_trade 数据")
        logger.info("=" * 60)

        existing = get_existing_symbols("block_trade", base_dir)
        logger.info(f"现有block_trade股票数: {len(existing)}")

        if len(existing) >= args.symbols:
            logger.info(f"block_trade已有{len(existing)}只股票，已达标")
        else:
            all_syms = get_all_symbols_from_stock_daily(base_dir)
            logger.info(f"stock_daily中共有 {len(all_syms)} 只股票")

            # 过滤出6开头和0/3开头的股票（主板和创业板）
            target_syms = [s for s in all_syms if s.startswith(("6", "0", "3"))]
            logger.info(f"目标股票池: {len(target_syms)} 只")

            # 排除已有的
            missing = [s for s in target_syms if s not in existing]
            logger.info(f"需要补充: {len(missing)} 只")

            if missing:
                to_fetch = missing[: args.symbols - len(existing)]
                logger.info(f"开始获取 {len(to_fetch)} 只股票的block_trade数据...")
                t0 = time.time()
                total, success = fetch_block_trade_for_symbols(
                    to_fetch, args.start, args.end, ds, normalizer, fetcher, args.workers
                )
                elapsed = time.time() - t0
                logger.info(
                    f"block_trade补充完成: {success}/{len(to_fetch)} 只成功, {total} 条记录, 耗时 {elapsed:.0f}s"
                )

    if args.table in ("dragon_tiger", "both"):
        logger.info("=" * 60)
        logger.info("补充 dragon_tiger 数据")
        logger.info("=" * 60)

        existing = get_existing_symbols("dragon_tiger", base_dir)
        logger.info(f"现有dragon_tiger股票数: {len(existing)}")

        if len(existing) >= args.symbols:
            logger.info(f"dragon_tiger已有{len(existing)}只股票，已达标")
        else:
            all_syms = get_all_symbols_from_stock_daily(base_dir)
            target_syms = [s for s in all_syms if s.startswith(("6", "0", "3"))]
            logger.info(f"stock_daily中共有 {len(all_syms)} 只股票，目标池: {len(target_syms)}")

            missing = [s for s in target_syms if s not in existing]
            logger.info(f"需要补充: {len(missing)} 只")

            if missing:
                to_fetch = missing[: args.symbols - len(existing)]
                logger.info(f"开始获取 {len(to_fetch)} 只股票的dragon_tiger_detail数据...")

                t0 = time.time()
                success_count = 0
                total = 0

                def fetch_one(sym):
                    try:
                        raw = ds.get_dragon_tiger_summary(sym, start_date=args.start, end_date=args.end)
                        if raw is not None and not raw.empty:
                            df = normalizer.normalize("dragon_tiger_detail", raw, {"symbol": sym})
                            if df is not None and not df.empty:
                                fetcher._upsert_write("dragon_tiger_detail", df)
                                return len(df)
                    except Exception as e:
                        logger.debug(f"  dragon_tiger_detail {sym}: {e}")
                    return 0

                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futures = {pool.submit(fetch_one, sym): sym for sym in to_fetch}
                    for future in as_completed(futures):
                        sym = futures[future]
                        try:
                            count = future.result()
                            if count > 0:
                                success_count += 1
                                total += count
                        except Exception as e:
                            logger.debug(f"  {sym} failed: {e}")

                elapsed = time.time() - t0
                logger.info(
                    f"dragon_tiger_detail补充完成: {success_count}/{len(to_fetch)} 只成功, {total} 条记录, 耗时 {elapsed:.0f}s"
                )

    logger.info("=" * 60)
    logger.info("全部完成!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()