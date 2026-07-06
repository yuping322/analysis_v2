"""Download commodity futures daily data for all 41 contracts."""
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(message)s")

from analysis_v2.core.config import COMMODITY_FUTURES_AKS_CODES
from analysis_v2.data_download.fetcher import DataFetcher

fetcher = DataFetcher()
ok = fetcher.fetch(
    symbols=COMMODITY_FUTURES_AKS_CODES,
    start_date="2018-01-01",
    end_date="2026-07-05",
    tables=["commodity_futures_daily"],
    force=True,
    max_workers=1,
)
sys.exit(0 if ok else 1)
