"""独立下载 balance + cashflow，绕过 router"""
import os, sys, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeoutError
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

BASE = Path(__file__).resolve().parents[2]
ds = AutoDataSource()
fetcher = DataFetcher()
normalizer = DataNormalizer()

with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()]

def fetch_one(sym, table_type):
    try:
        df = ds.get_financial(sym, table=table_type, period="quarterly")
        if df is None or df.empty:
            return None, None
        table_name = f"financial_{table_type}"
        norm_df = normalizer.normalize(table_name, df, {"symbol": sym})
        if norm_df is not None and not norm_df.empty:
            return table_name, norm_df
    except Exception as e:
        logger.debug(f"{sym} {table_type} error: {e}")
    return None, None

for table_type in ["balance", "cashflow"]:
    table_name = f"financial_{table_type}"
    schema = get_table_schema(table_name)
    logger.info(f"Downloading {table_name} ({len(all_symbols)} symbols)...")
    t0 = time.time()
    all_rows = []
    done = 0
    BATCH = 200
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {}
        for i in range(0, len(all_symbols), BATCH):
            batch = all_symbols[i:i+BATCH]
            for sym in batch:
                futures[pool.submit(fetch_one, sym, table_type)] = sym
            for f in as_completed(futures):
                result = f.result()
                if result is not None:
                    tn, df = result
                    if df is not None and not df.empty:
                        all_rows.append(df)
                done += 1
            elapsed = time.time() - t0
            total = sum(len(r) for r in all_rows)
            logger.info(f"  [{done}/{len(all_symbols)}] {total} rows, {elapsed:.0f}s")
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
