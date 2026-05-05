"""Download financial tables for all stocks"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys, os, time, logging
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent
os.chdir(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("dl_financial")

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data_fetch.fetcher import DataFetcher

ds = AutoDataSource(cache_ttl=300)
DataSourceContext.set_data_source(ds)
with open("all_symbols.txt") as f:
    symbols = [l.strip() for l in f if l.strip()]

tables = ["finance_indicators", "financial_income", "financial_balance", "financial_cashflow"]

fetcher = DataFetcher()
for t in tables:
    logger.info(f"Downloading {t}...")
    t0 = time.time()
    try:
        fetcher.fetch(symbols, start_date="2026-04-30", end_date="2026-04-30", tables=[t], max_workers=6)
        logger.info(f"{t}: done in {time.time()-t0:.1f}s")
    except Exception as e:
        logger.error(f"{t}: failed - {e}")

logger.info("Financial download complete!")
