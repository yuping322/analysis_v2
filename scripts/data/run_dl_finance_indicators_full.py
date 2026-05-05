"""Download finance_indicators for all stocks with rate-limit avoidance"""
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

ds = AutoDataSource(cache_ttl=0)
DataSourceContext.set_data_source(ds)

with open("all_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()]
logger.info("Loaded %d symbols", len(all_symbols))

# Check which symbols already have data
import duckdb, pyarrow.parquet as pq
f = 'data_cache/market_data/quarterly/finance_indicators/data.parquet'
existing_symbols = set()
if os.path.exists(f):
    try:
        con = duckdb.connect()
        existing = con.execute(f"SELECT DISTINCT symbol FROM read_parquet('{f}')").fetchdf()
        existing_symbols = set(existing['symbol'].tolist())
        logger.info("Already have %d symbols in cache", len(existing_symbols))
    except Exception:
        pass

symbols = [s for s in all_symbols if s not in existing_symbols]
logger.info("Need to fetch %d symbols", len(symbols))
if not symbols:
    logger.info("All symbols already fetched!")
    sys.exit(0)

fetcher = DataFetcher()
normalizer = DataNormalizer()

batch_size = 200
delay_between_symbols = 0.2  # seconds between symbols
delay_between_batches = 10   # seconds between batches
total = 0
failed = 0
t0 = time.time()

for i in range(0, len(symbols), batch_size):
    batch = symbols[i:i+batch_size]
    batch_rows = []
    batch_failed = 0

    for j, sym in enumerate(batch):
        try:
            raw = ds.get_finance_indicators(sym)
            if raw is not None and not raw.empty:
                df = normalizer.normalize("finance_indicators", raw, {"symbol": sym})
                if not df.empty:
                    batch_rows.append(df)
            else:
                batch_failed += 1
        except Exception as e:
            logger.debug("  %s failed: %s", sym, e)
            batch_failed += 1

        time.sleep(delay_between_symbols)

    if batch_rows:
        import pandas as pd
        batch_df = pd.concat(batch_rows, ignore_index=True)
        batch_df = batch_df.drop_duplicates(subset=["symbol", "report_date"], keep="last")
        try:
            fetcher._upsert_write_meta("finance_indicators", batch_df)
            total += len(batch_df)
            elapsed = time.time() - t0
            logger.info("Batch %d-%d: %d rows (+%d failed), total %d (%.1f sym/s)",
                         i, i+len(batch)-1, len(batch_df), batch_failed, total,
                         (i + len(batch)) / elapsed if elapsed > 0 else 0)
        except Exception as e:
            logger.error("Write failed for batch %d: %s", i, e)
            traceback.print_exc()
            raise
    else:
        logger.warning("Batch %d-%d: ALL %d symbols failed/empty", i, i+len(batch)-1, len(batch))
        failed += len(batch)

    # If rate limited, wait longer before retrying
    if batch_failed == len(batch) and i > 0:
        logger.warning("All symbols in batch %d failed — rate limited. Waiting 120s before next attempt.", i)
        time.sleep(120)  # extended wait for rate limit window

    if i + batch_size < len(symbols):
        logger.info("Waiting %ds before next batch...", delay_between_batches)
        time.sleep(delay_between_batches)

elapsed = time.time() - t0
logger.info("Done! Total %d rows in %.1fs (%.1f sym/s)", total, elapsed, len(symbols)/elapsed if elapsed > 0 else 0)
