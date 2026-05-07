"""下载全部财务数据 — 并发下载 + upsert"""
import os, sys, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_fin")

# 全局移除代理，让并行线程不抢 bypass_proxy 锁
for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema

BASE = Path(__file__).resolve().parents[2]

# 预热 akshare
import akshare as ak
ak.stock_profit_sheet_by_report_em(symbol='SH600000')

ds = AutoDataSource(cache_ttl=300)
DataSourceContext.set_data_source(ds)

fetcher = DataFetcher()
normalizer = DataNormalizer()

with open(BASE / "all_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()]

def fetch_one(sym, table_name, table_type):
    try:
        raw = ds.get_financial(sym, table_type)
        if raw is not None and not raw.empty:
            df = normalizer.normalize(table_name, raw, {"symbol": sym})
            if not df.empty:
                return df
    except Exception:
        pass
    return None

for table_name, table_type in [("financial_income", "income"), ("financial_balance", "balance"), ("financial_cashflow", "cashflow")]:
    schema = get_table_schema(table_name)
    logger.info(f"Downloading {table_name} ({len(all_symbols)} symbols, workers=8)...")
    t0 = time.time()
    all_rows = []
    done = 0
    BATCH = 500
    with ThreadPoolExecutor(max_workers=8) as pool:
        for batch_start in range(0, len(all_symbols), BATCH):
            batch = all_symbols[batch_start:batch_start + BATCH]
            futures = {pool.submit(fetch_one, sym, table_name, table_type): sym for sym in batch}
            for f in as_completed(futures):
                result = f.result()
                if result is not None:
                    all_rows.append(result)
                done += 1
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            total = sum(len(r) for r in all_rows)
            logger.info(f"  [{done}/{len(all_symbols)}] {total} rows, {elapsed:.0f}s ({rate:.1f} sym/s)")
    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        keep_cols = list(schema.schema.keys())
        combined = combined[[c for c in keep_cols if c in combined.columns]]
        fetcher._upsert_write_meta(table_name, combined)
        elapsed = time.time() - t0
        logger.info(f"{table_name}: DONE — {len(combined)} rows in {elapsed:.0f}s")
    else:
        logger.warning(f"{table_name}: NO DATA")
logger.info("ALL DONE")
