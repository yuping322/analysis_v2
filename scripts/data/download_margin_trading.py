"""
下载融资融券数据到 data_cache/market_data/daily/margin_trading/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.daily_job.store import StoreManager

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

STORE = StoreManager("data_cache/market_data")
SYMBOLS = [
    "000001.SZ", "000002.SZ", "000333.SZ", "000651.SZ", "000858.SZ",
    "002415.SZ", "002475.SZ", "002594.SZ", "300059.SZ", "300124.SZ",
    "300274.SZ", "300308.SZ", "300413.SZ", "300750.SZ", "300760.SZ",
    "600000.SH", "600036.SH", "600104.SH", "600276.SH", "600519.SH",
    "600585.SH", "600690.SH", "600809.SH", "600887.SH", "600900.SH",
    "600941.SH", "601012.SH", "601166.SH", "601318.SH", "601398.SH",
    "601899.SH", "601939.SH", "603259.SH", "603288.SH", "688981.SH",
][:20]

def main():
    ds = DataSourceContext.get_data_source()
    logger.info(f"Downloading margin trading for {len(SYMBOLS)} stocks...")
    t0 = time.time()
    total = 0
    for sym in SYMBOLS:
        try:
            df = ds.get_margin_trading(sym)
        except Exception as e:
            logger.warning(f"  {sym}: {e}")
            continue
        if df is None or df.empty:
            continue
        df = df.reset_index()
        for col in df.columns:
            if col != "date" and col != "symbol" and col != sym:
                if "date" in str(col):
                    df = df.rename(columns={col: "date"})
                    break
        if "symbol" not in df.columns:
            df["symbol"] = sym
        for date_val in df["date"].unique():
            subset = df[df["date"] == date_val]
            d_str = str(date_val)[:10]
            STORE.write("margin_trading", subset, partition_value=d_str)
        total += len(df)
        logger.info(f"  {sym}: {len(df)} rows")
    logger.info(f"Done: {total} rows, {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
