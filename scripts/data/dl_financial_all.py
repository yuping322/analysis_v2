"""下载全部财务数据（利润表+资产负债表+现金流量表）
用法: python scripts/data/dl_financial_all.py
"""
import sys, logging, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_fin")

import pandas as pd
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import TABLES, get_table_schema
from analysis_v2.store.manager import StoreManager

ds = AutoDataSource(cache_ttl=300)
manager = StoreManager("data_cache/market_data", table_registry=TABLES)
normalizer = DataNormalizer()

symbols_path = Path(__file__).resolve().parents[2] / "all_symbols.txt"
with open(symbols_path) as f:
    all_symbols = [l.strip() for l in f if l.strip()]

tables = [
    ("financial_income", "income"),
    ("financial_balance", "balance"),
    ("financial_cashflow", "cashflow"),
]

for table_name, table_type in tables:
    schema = get_table_schema(table_name)
    logger.info(f"Downloading {table_name} ({len(all_symbols)} symbols)...")
    t0 = time.time()
    all_rows = []
    for i, sym in enumerate(all_symbols):
        try:
            raw = ds.get_financial(sym, table_type)
            if raw is not None and not raw.empty:
                df = normalizer.normalize(table_name, raw, {"symbol": sym})
                if not df.empty:
                    all_rows.append(df)
        except Exception as e:
            logger.debug(f"  {sym}: {e}")
        if (i + 1) % 500 == 0:
            total = sum(len(r) for r in all_rows)
            logger.info(f"  [{i+1}/{len(all_symbols)}] {total} rows, {time.time()-t0:.0f}s")

    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        keep = list(schema.schema.keys())
        combined = combined[[c for c in keep if c in combined.columns]]
        manager.write_meta(table_name, combined)
        logger.info(f"{table_name}: DONE — {len(combined)} rows ({len(all_symbols)} symbols) in {time.time()-t0:.0f}s")
    else:
        logger.warning(f"{table_name}: NO DATA")

logger.info("ALL FINANCIAL TABLES COMPLETE")
