"""
下载集合竞价数据（逐日运行）

用法:
  python download_call_auction.py --date 2026-04-30
  python download_call_auction.py --date 2026-04-30 --symbols "000001.SZ" "000002.SZ"
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.daily_job.store import StoreManager
from analysis_v2.daily_job.config import ALL_INDICES_SYMBOLS

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

STORE = StoreManager("data_cache/market_data")

def main():
    parser = argparse.ArgumentParser(description="下载集合竞价数据")
    parser.add_argument("--date", type=str, required=True, help="日期 YYYY-MM-DD")
    parser.add_argument("--symbols", type=str, nargs="*", help="股票列表，默认前50只")
    parser.add_argument("--limit", type=int, default=50, help="股票数量上限")
    args = parser.parse_args()

    ds = DataSourceContext.get_data_source()
    symbols = (args.symbols or ALL_INDICES_SYMBOLS)[:args.limit]

    logger.info(f"Downloading call auction for {args.date}, {len(symbols)} stocks")
    t0 = time.time()
    total = 0
    for sym in symbols:
        try:
            df = ds.get_call_auction(sym, args.date)
        except Exception as e:
            logger.warning(f"  {sym}: {e}")
            continue
        if df is None or df.empty:
            continue
        df = df.reset_index()
        df["symbol"] = sym
        df["date"] = args.date
        STORE.write("call_auction", df, partition_value=args.date)
        total += len(df)
        if total % 50000 == 0:
            logger.info(f"  ...{total} ticks so far")
    logger.info(f"Done: {total} ticks in {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
