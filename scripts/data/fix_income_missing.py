"""补全 financial_income — 使用 AutoDataSource（自动 akshare+eastmoney 双源），并发下载"""
import os, sys, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fix_income")

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema

BASE = Path(__file__).resolve().parents[2]

ds = AutoDataSource(cache_ttl=300)
DataSourceContext.set_data_source(ds)
fetcher = DataFetcher()
normalizer = DataNormalizer()

with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()]

# 找出缺失 income 的股票
import glob
existing = set()
for p in glob.glob(str(BASE / "data_cache/market_data/quarterly/financial_income/**/*.parquet"), recursive=True):
    try:
        df = pd.read_parquet(p)
        if "symbol" in df.columns:
            existing.update(df["symbol"].unique())
    except:
        pass

missing = [s for s in all_symbols if s not in existing]
logger.info(f"Total: {len(all_symbols)}, Existing: {len(existing)}, Missing: {len(missing)}")

if not missing:
    logger.info("All done, nothing missing")
    sys.exit(0)

schema = get_table_schema("financial_income")

def fetch_one(sym):
    try:
        raw = ds.get_financial(sym, "income")
        if raw is not None and not raw.empty:
            df = normalizer.normalize("financial_income", raw, {"symbol": sym})
            if not df.empty:
                for col, dtype in schema.schema.items():
                    if col not in df.columns:
                        continue
                    if dtype in ("float64", "float32"):
                        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
                    elif dtype in ("date", "timestamp", "datetime"):
                        df[col] = pd.to_datetime(df[col], errors="coerce")
                if "report_type" in df.columns and df["report_type"].isna().all():
                    df["report_type"] = "quarterly"
                return df
    except Exception as e:
        logger.debug(f"fetch {sym}: {e}")
    return None

BATCH = 100
t0 = time.time()
all_rows = []
done = 0

for batch_start in range(0, len(missing), BATCH):
    batch = missing[batch_start:batch_start + BATCH]
    batch_rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_one, sym): sym for sym in batch}
        for f in as_completed(futures):
            result = f.result()
            if result is not None:
                batch_rows.append(result)
                all_rows.append(result)
            done += 1
    
    if batch_rows:
        combined = pd.concat(batch_rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        keep = [c for c in schema.schema.keys() if c in combined.columns]
        combined = combined[keep]
        try:
            fetcher._upsert_write("financial_income", combined)
            logger.info(f"Batch {batch_start//BATCH+1}: {len(combined)} rows, {combined['symbol'].nunique()} symbols")
        except Exception as e:
            logger.error(f"Batch {batch_start//BATCH+1}: upsert failed: {e}")

    elapsed = time.time() - t0
    logger.info(f"  [{done}/{len(missing)}] {sum(len(r) for r in all_rows)} rows, {elapsed:.0f}s")

# Final summary
logger.info("=" * 60)
logger.info("FINAL:")
dfs = []
for p in glob.glob(str(BASE / "data_cache/market_data/quarterly/financial_income/**/*.parquet"), recursive=True):
    try:
        dfs.append(pd.read_parquet(p))
    except:
        pass
if dfs:
    fdf = pd.concat(dfs, ignore_index=True)
    fdf = fdf.drop_duplicates(subset=schema.primary_key, keep="last")
    logger.info(f"Income: {len(fdf)} rows, {fdf['symbol'].nunique()} symbols")
    with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
        target = set(l.strip() for l in f if l.strip())
    has = set(fdf["symbol"].unique())
    remaining = [s for s in target if s not in has]
    logger.info(f"Still missing: {len(remaining)} symbols")
    if remaining:
        logger.info(f"  {remaining[:20]}...")
logger.info("ALL DONE")
