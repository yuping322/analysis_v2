"""补下 financial_balance 和 financial_cashflow — 3线程避免Sina限流"""
import sys, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_rest")

import pandas as pd
import akshare as ak
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import TABLES, get_table_schema
from analysis_v2.store.manager import StoreManager


manager = StoreManager("data_cache/market_data", table_registry=TABLES)
normalizer = DataNormalizer()

symbols_path = Path(__file__).resolve().parents[2] / "all_symbols.txt"
with open(symbols_path) as f:
    all_symbols = [l.strip() for l in f if l.strip()]

sina_table = {"balance": "资产负债表", "cashflow": "现金流量表"}

for table_name, table_type in [("financial_balance", "balance"), ("financial_cashflow", "cashflow")]:
    schema = get_table_schema(table_name)
    logger.info(f"=== {table_name} ({len(all_symbols)} symbols, 3 threads) ===")
    t0 = time.time()
    all_rows = []
    lock = __import__("threading").Lock()

    def fetch_one(sym):
        try:
            code = sym.split(".")[0]
            prefix = "sh" if code.startswith("6") else "sz"
            raw = ak.stock_financial_report_sina(stock=f"{prefix}{code}", symbol=sina_table[table_type])
            if raw is not None and not raw.empty:
                raw["报告日"] = pd.to_datetime(raw["报告日"], format="%Y%m%d", errors="coerce")
                raw = raw.set_index("报告日").sort_index()
                raw.index.name = "date"
                df = normalizer.normalize(table_name, raw, {"symbol": sym})
                if not df.empty:
                    with lock:
                        all_rows.append(df)
                    return True
        except Exception as e:
            logger.debug(f"  {sym}: {e}")
        return False

    success = 0
    with ThreadPoolExecutor(max_workers=3) as ex:
        futures = {ex.submit(fetch_one, sym): sym for sym in all_symbols}
        done = 0
        for f in as_completed(futures):
            done += 1
            if f.result():
                success += 1
            if done % 500 == 0 or done == len(all_symbols):
                total = sum(len(r) for r in all_rows)
                elapsed = time.time() - t0
                logger.info(f"  [{done}/{len(all_symbols)}] ok={success}, rows={total}, {elapsed:.0f}s")

    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        combined = combined[[c for c in schema.schema.keys() if c in combined.columns]]
        manager.write_meta(table_name, combined)
        logger.info(f"{table_name}: DONE — {len(combined)} rows in {time.time()-t0:.0f}s")
    else:
        logger.warning(f"{table_name}: no data")

logger.info("ALL DONE")
