"""下载 balance + cashflow — 只下载 income 已有的 symbols"""
import os, sys, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_bc")

for v in ["http_proxy","https_proxy","HTTP_PROXY","HTTPS_PROXY"]:
    os.environ.pop(v, None)

import pandas as pd
import numpy as np

from analysis_v2.data.router import AutoDataSource
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.data_fetch.schemas import TABLES

BASE = Path(__file__).resolve().parents[2]
manager = StoreManager(str(BASE / "data_cache/market_data"), table_registry=TABLES)

df_income = manager.read("financial_income")
ds = AutoDataSource()
fetcher = DataFetcher()
normalizer = DataNormalizer()
income_symbols = sorted(df_income["symbol"].dropna().unique().tolist())
logger.info(f"Income has {len(income_symbols)} symbols — downloading balance/cashflow for these")

def fetch_one(sym, table_type):
    try:
        df = ds.get_financial(sym, table=table_type, period="quarterly")
        if df is not None and not df.empty:
            table_name = f"financial_{table_type}"
            norm_df = normalizer.normalize(table_name, df, {"symbol": sym})
            if norm_df is not None and not norm_df.empty:
                return norm_df
    except Exception as e:
        logger.debug(f"{sym} {table_type}: {e}")
    return None

for table_type in ["balance", "cashflow"]:
    table_name = f"financial_{table_type}"
    schema = get_table_schema(table_name)
    logger.info(f"Downloading {table_name} ({len(income_symbols)} symbols, W=16)...")
    t0 = time.time()
    all_rows = []
    done = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = {pool.submit(fetch_one, sym, table_type): sym for sym in income_symbols}
        for f in as_completed(futures):
            result = f.result()
            if result is not None:
                all_rows.append(result)
            done += 1
            if done % 100 == 0:
                total = sum(len(r) for r in all_rows)
                elapsed = time.time() - t0
                logger.info(f"  [{done}/{len(income_symbols)}] {total} rows, {elapsed:.0f}s")
    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        keep_cols = list(schema.schema.keys())
        combined = combined[[c for c in keep_cols if c in combined.columns]]
        fetcher._upsert_write_meta(table_name, combined)
        logger.info(f"{table_name}: DONE — {len(combined)} rows in {time.time()-t0:.0f}s")
    else:
        logger.warning(f"{table_name}: NO DATA")

logger.info("ALL DONE")