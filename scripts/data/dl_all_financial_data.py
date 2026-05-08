"""下载全部财务数据 — finance_indicators + financial_balance/income/cashflow"""
import os, sys, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_fin_all")

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema

BASE = Path(__file__).resolve().parents[2]

import akshare as ak
ak.stock_profit_sheet_by_report_em(symbol='SH600000')

ds = AutoDataSource(cache_ttl=300)
DataSourceContext.set_data_source(ds)

fetcher = DataFetcher()
normalizer = DataNormalizer()

with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()][:900]

START_DATE = "2023-01-01"
END_DATE = "2026-05-08"

def fetch_financial(sym, table_name, table_type):
    try:
        raw = ds.get_financial(sym, table_type)
        if raw is not None and not raw.empty:
            df = normalizer.normalize(table_name, raw, {"symbol": sym})
            if not df.empty:
                schema_def = get_table_schema(table_name)
                for col, dtype in schema_def.schema.items():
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
        logger.debug(f"fetch_financial {sym} {table_type}: {e}")
    return None

def fetch_indicators(sym):
    try:
        raw = ds.get_finance_indicators(sym, start_date=START_DATE, end_date=END_DATE)
        if raw is not None and not raw.empty:
            df = normalizer.normalize("finance_indicators", raw, {"symbol": sym})
            if not df.empty:
                schema_def = get_table_schema("finance_indicators")
                for col, dtype in schema_def.schema.items():
                    if col not in df.columns:
                        continue
                    if dtype in ("float64", "float32"):
                        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
                    elif dtype in ("date", "timestamp", "datetime"):
                        df[col] = pd.to_datetime(df[col], errors="coerce")
                return df
    except Exception as e:
        logger.debug(f"fetch_indicators {sym}: {e}")
    return None

def save_combined(table_name, all_rows, schema, t0):
    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        keep_cols = list(schema.schema.keys())
        combined = combined[[c for c in keep_cols if c in combined.columns]]
        if "report_date" in combined.columns:
            combined["report_date"] = pd.to_datetime(combined["report_date"], errors="coerce")
        if "announce_date" in combined.columns:
            combined["announce_date"] = pd.to_datetime(combined["announce_date"], errors="coerce")
        if "report_type" in combined.columns and combined["report_type"].isna().all():
            combined["report_type"] = "quarterly"
        for col in combined.columns:
            if col in ("report_date", "announce_date"):
                continue
            dt = combined[col].dtype
            if hasattr(dt, 'numpy_dtype'):
                try:
                    combined[col] = combined[col].astype(dt.numpy_dtype)
                except Exception:
                    combined[col] = pd.to_numeric(combined[col], errors="coerce")
            elif dt == pd.StringDtype():
                combined[col] = combined[col].astype(object)
            elif dt == object:
                if combined[col].dtype == object and col in ("symbol", "report_type"):
                    continue
                try:
                    combined[col] = pd.to_numeric(combined[col], errors="coerce").astype("float64")
                except Exception:
                    pass
        try:
            fetcher._upsert_write_meta(table_name, combined)
            logger.info(f"{table_name}: DONE — {len(combined)} rows, {combined['symbol'].nunique()} symbols in {time.time()-t0:.0f}s")
            return combined
        except Exception as e:
            logger.error(f"{table_name}: upsert failed: {e}")
            out = Path(BASE / f"data_cache/market_data/quarterly/{table_name}/data.parquet")
            out.parent.mkdir(parents=True, exist_ok=True)
            combined.to_parquet(out)
            logger.info(f"{table_name}: saved to {out}")
            return combined
    else:
        logger.warning(f"{table_name}: NO DATA")
    return None

def download_table(table_name, table_type, fetch_fn, all_symbols):
    schema = get_table_schema(table_name)
    logger.info(f"Downloading {table_name} ({len(all_symbols)} symbols, workers=8)...")
    t0 = time.time()
    all_rows = []
    done = 0
    BATCH = 500
    with ThreadPoolExecutor(max_workers=8) as pool:
        for batch_start in range(0, len(all_symbols), BATCH):
            batch = all_symbols[batch_start:batch_start + BATCH]
            futures = {pool.submit(fetch_fn, sym): sym for sym in batch}
            for f in as_completed(futures):
                result = f.result()
                if result is not None:
                    all_rows.append(result)
                done += 1
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            total = sum(len(r) for r in all_rows)
            logger.info(f"  [{done}/{len(all_symbols)}] {total} rows, {elapsed:.0f}s ({rate:.1f} sym/s)")
    return save_combined(table_name, all_rows, schema, t0)

results = {}
results["finance_indicators"] = download_table(
    "finance_indicators", "indicators", fetch_indicators, all_symbols
)

for table_name, table_type in [("financial_balance", "balance"), ("financial_income", "income"), ("financial_cashflow", "cashflow")]:
    results[table_name] = download_table(
        table_name, table_type, lambda s, tt=table_type: fetch_financial(s, table_name, tt), all_symbols
    )

logger.info("=" * 60)
logger.info("SUMMARY:")
for name, df in results.items():
    if df is not None:
        logger.info(f"  {name}: {len(df)} rows, {df['symbol'].nunique()} symbols")
    else:
        logger.info(f"  {name}: NO DATA")
logger.info("ALL DONE")