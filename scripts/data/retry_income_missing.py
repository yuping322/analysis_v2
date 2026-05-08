"""重试补全 missing income — 只补缺失的109只"""
import os, sys, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("retry_income")

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
import glob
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
schema = get_table_schema("financial_income")

with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()]

# 已有数据
existing = set()
for p in glob.glob(str(BASE / "data_cache/market_data/quarterly/financial_income/**/*.parquet"), recursive=True):
    try:
        df = pd.read_parquet(p)
        if "symbol" in df.columns:
            existing.update(df["symbol"].unique())
    except:
        pass

# 后缀归一化匹配
for s in list(existing):
    if not s.endswith(".SZ") and not s.endswith(".SH"):
        as_sz = f"{s}.SZ"
        as_sh = f"{s}.SH"
        if as_sz in all_symbols:
            existing.add(as_sz)
        elif as_sh in all_symbols:
            existing.add(as_sh)

missing = [s for s in all_symbols if s not in existing]
logger.info(f"Total: {len(all_symbols)}, Existing: {len(existing)}, Missing: {len(missing)}")
if not missing:
    logger.info("全部已覆盖!")
    sys.exit(0)

t0 = time.time()
rows = []
done = 0

def fetch_one(sym):
    try:
        raw = ds.get_financial(sym, "income")
        if raw is not None and not raw.empty:
            df = normalizer.normalize("financial_income", raw, {"symbol": sym})
            if not df.empty:
                for col, dtype in schema.schema.items():
                    if col not in df.columns: continue
                    if dtype in ("float64", "float32"):
                        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
                    elif dtype in ("date", "timestamp", "datetime"):
                        df[col] = pd.to_datetime(df[col], errors="coerce")
                if "report_type" in df.columns and df["report_type"].isna().all():
                    df["report_type"] = "quarterly"
                return df
    except Exception as e:
        logger.debug(f"{sym}: {e}")
    return None

with ThreadPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(fetch_one, sym): sym for sym in missing}
    for f in as_completed(futures):
        result = f.result()
        if result is not None:
            rows.append(result)
        done += 1
        if done % 10 == 0:
            logger.info(f"  [{done}/{len(missing)}] {sum(len(r) for r in rows)} rows collected")

if rows:
    combined = pd.concat(rows, ignore_index=True)
    combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
    keep = [c for c in schema.schema.keys() if c in combined.columns]
    combined = combined[keep]
    try:
        fetcher._upsert_write("financial_income", combined)
        logger.info(f"写入: {len(combined)} rows, {combined['symbol'].nunique()} symbols")
    except Exception as e:
        logger.error(f"写入失败: {e}")

# 最终统计
all_dfs = []
for p in glob.glob(str(BASE / "data_cache/market_data/quarterly/financial_income/**/*.parquet"), recursive=True):
    try:
        all_dfs.append(pd.read_parquet(p))
    except:
        pass
if all_dfs:
    fdf = pd.concat(all_dfs, ignore_index=True)
    fdf = fdf.drop_duplicates(subset=schema.primary_key, keep="last")
    now_existing = set(fdf["symbol"].unique())
    for s in list(now_existing):
        if not s.endswith(".SZ") and not s.endswith(".SH"):
            as_sz = f"{s}.SZ"
            as_sh = f"{s}.SH"
            if as_sz in all_symbols: now_existing.add(as_sz)
            elif as_sh in all_symbols: now_existing.add(as_sh)
    still_missing = [s for s in all_symbols if s not in now_existing]
    logger.info(f"===最终===")
    logger.info(f"Income: {len(fdf)} rows, {len(now_existing)} symbols")
    logger.info(f"覆盖: {len(now_existing)}/{len(all_symbols)}")
    logger.info(f"仍缺失: {len(still_missing)}")
    if still_missing:
        logger.info(f"前10: {still_missing[:10]}")
    logger.info(f"耗时: {time.time()-t0:.0f}s")
else:
    logger.info("无数据")
logger.info("ALL DONE")
