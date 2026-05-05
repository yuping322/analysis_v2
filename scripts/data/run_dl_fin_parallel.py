"""Parallel financial data download using ThreadPoolExecutor"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys, os, time, logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("dl_fin_parallel")

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.store.manager import StoreManager
from analysis_v2.data_fetch.schemas import get_table_schema, TABLES

ds = AutoDataSource(cache_ttl=300)
DataSourceContext.set_data_source(ds)

symbols_path = Path(__file__).resolve().parents[2] / "all_symbols.txt"
with open(symbols_path) as f:
    all_symbols = [l.strip() for l in f if l.strip()]

normalizer = DataNormalizer()
manager = StoreManager("data_cache/market_data", table_registry=TABLES)

# Maps: table_name -> (api_method, context_key)
tables = {
    "financial_income": (lambda s: ds.get_financial(s, "income"), "symbol"),
    "financial_balance": (lambda s: ds.get_financial(s, "balance"), "symbol"),
    "financial_cashflow": (lambda s: ds.get_financial(s, "cashflow"), "symbol"),
}

for table_name, (api_fn, ctx_key) in tables.items():
    logger.info(f"{table_name}: downloading {len(all_symbols)} symbols with 8 threads...")
    t0 = time.time()
    total_rows = 0

    def fetch_one(sym):
        try:
            raw = api_fn(sym)
            if raw is not None and not raw.empty:
                df = normalizer.normalize(table_name, raw, {ctx_key: sym})
                return df
        except Exception as e:
            logger.debug(f"  {sym}: {e}")
        return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(fetch_one, sym): sym for sym in all_symbols}
        batch = []
        for i, future in enumerate(as_completed(futures)):
            result = future.result()
            if result is not None and not result.empty:
                batch.append(result)
                total_rows += len(result)
            if (i + 1) % 500 == 0:
                elapsed = time.time() - t0
                logger.info(f"  [{i+1}/{len(all_symbols)}] {total_rows} rows so far, {elapsed:.0f}s")

    # Write accumulated data
    if batch:
        combined = pd.concat(batch, ignore_index=True)
        schema = get_table_schema(table_name)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        manager.write_meta(table_name, combined)
        logger.info(f"{table_name}: wrote {len(combined)} rows ({total_rows} total fetched)")
    else:
        logger.warning(f"{table_name}: no data")

    logger.info(f"{table_name}: done in {time.time()-t0:.1f}s")

logger.info("All financial tables done!")
