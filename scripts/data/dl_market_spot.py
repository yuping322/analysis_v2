"""补充 market_spot 数据到900只股票"""
import os
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_market_spot")

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis_v2.data.router import AutoDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer

BASE = Path(__file__).resolve().parents[2]

ds = AutoDataSource(cache_ttl=300)
DataSourceContext.set_data_source(ds)

fetcher = DataFetcher()
normalizer = DataNormalizer()

TARGET_SYMBOLS_FILE = BASE / "data_cache/ml_data/factors/commercial_symbols.txt"
with open(TARGET_SYMBOLS_FILE) as f:
    target_symbols = [l.strip() for l in f if l.strip()]

logger.info(f"Target symbols: {len(target_symbols)}")

DATE = "2026-05-08"

import akshare as ak
ak.stock_zh_a_spot()

logger.info("Fetching market_spot via AutoDataSource...")
spot_df = ds.get_market_spot(DATE)
logger.info(f"market_spot returned: {len(spot_df)} rows")

if spot_df is not None and not spot_df.empty:
    spot_df = spot_df.reset_index()
    logger.info(f"market_spot columns: {list(spot_df.columns)}")
    logger.info(f"market_spot symbols: {spot_df['symbol'].nunique() if 'symbol' in spot_df.columns else 'N/A'}")

    spot_df.to_parquet(BASE / f"data_cache/market_data/daily/market_spot/date={DATE}/data.parquet")
    logger.info(f"Saved market_spot to date={DATE}/data.parquet")
else:
    logger.warning("No market_spot data returned")