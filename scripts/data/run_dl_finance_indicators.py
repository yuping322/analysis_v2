"""Download finance_indicators for all stocks — batched single write"""
import sys, os, logging, time, traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("dl_finance_indicators")

from analysis_v2.data.router import AutoDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema

ds = AutoDataSource(cache_ttl=300)
DataSourceContext.set_data_source(ds)

with open("all_symbols.txt") as f:
    symbols = [l.strip() for l in f if l.strip()]
logger.info("Loaded %d symbols", len(symbols))

fetcher = DataFetcher()
normalizer = DataNormalizer()
schema_def = get_table_schema("finance_indicators")

all_rows = []
batch_size = 500
total = 0
t0 = time.time()

for i in range(0, len(symbols), batch_size):
    batch_start = i
    batch_end = min(i + batch_size, len(symbols))
    batch = symbols[batch_start:batch_end]
    batch_rows = []
    
    logger.info("Starting batch %d-%d (%d syms)...", batch_start, batch_end-1, len(batch))
    
    for j, sym in enumerate(batch):
        try:
            raw = ds.get_finance_indicators(sym)
            if raw is not None and not raw.empty:
                df = normalizer.normalize("finance_indicators", raw, {"symbol": sym})
                if not df.empty:
                    batch_rows.append(df)
        except Exception as e:
            logger.debug("  %s failed: %s", sym, e)
        if (j+1) % 100 == 0:
            logger.info("  batch %d: %d/%d symbols done", batch_start, j+1, len(batch))

    if batch_rows:
        import pandas as pd
        batch_df = pd.concat(batch_rows, ignore_index=True)
        batch_df = batch_df.drop_duplicates(subset=["symbol", "report_date"], keep="last")
        logger.info("  writing %d rows from batch %d...", len(batch_df), batch_start)
        try:
            fetcher._upsert_write_meta("finance_indicators", batch_df)
        except Exception as e:
            logger.error("write failed: %s", e)
            traceback.print_exc()
            raise
        total += len(batch_df)
        elapsed = time.time() - t0
        rate = (batch_end) / elapsed if elapsed > 0 else 0
        logger.info("Batch %d-%d: %d rows, total %d (%.1f sym/s)",
                     batch_start, batch_end-1, len(batch_df), total, rate)
    else:
        logger.warning("Batch %d-%d: no rows fetched", batch_start, batch_end-1)
    
    logger.info("--- end of batch %d ---", batch_start)

elapsed = time.time() - t0
logger.info("Done! Total %d rows in %.1fs (%.1f sym/s)", total, elapsed, len(symbols)/elapsed)
