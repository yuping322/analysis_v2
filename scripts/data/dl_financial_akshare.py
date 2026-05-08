"""直接使用 akshare 东方财富 API 下载财务数据，绕过路由器"""
import sys, logging, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_fin")

import pandas as pd
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data_fetch.schemas import get_table_schema
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.data_fetch.schemas import TABLES

ds = AutoDataSource()
normalizer = DataNormalizer()
manager = StoreManager("data_cache/market_data", table_registry=TABLES)

BASE = Path(__file__).resolve().parents[2]
with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()]

for table_name, table_type in [("financial_income", "income"), ("financial_balance", "balance"), ("financial_cashflow", "cashflow")]:
    schema = get_table_schema(table_name)
    logger.info(f"Downloading {table_name} ({len(all_symbols)} symbols)...")
    t0 = time.time()
    all_rows = []
    for i, sym in enumerate(all_symbols):
        try:
            raw = ds.get_financial(sym, table=table_type, period="quarterly")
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
        keep_cols = list(schema.schema.keys())
        combined = combined[[c for c in keep_cols if c in combined.columns]]
        existing = manager.read(table_name)
        merged = pd.concat([existing, combined], ignore_index=True).drop_duplicates(subset=schema.primary_key, keep="last")
        merged = merged[[c for c in keep_cols if c in merged.columns]]
        manager.write_meta(table_name, merged)
        logger.info(f"{table_name}: DONE — {len(merged)} rows in {time.time()-t0:.0f}s")
    else:
        logger.warning(f"{table_name}: NO DATA")
logger.info("ALL DONE")
