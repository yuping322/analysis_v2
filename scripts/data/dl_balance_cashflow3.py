"""下载 balance + cashflow — 低并发 + 超时保护"""
import os, sys, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_bc")

for v in ["http_proxy","https_proxy","HTTP_PROXY","HTTPS_PROXY"]:
    os.environ.pop(v, None)

import pandas as pd
import akshare as ak
ak.stock_profit_sheet_by_report_em(symbol='SH600000')

from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema

BASE = Path(__file__).resolve().parents[2]
fetcher = DataFetcher()
normalizer = DataNormalizer()

df_income = pd.read_parquet(str(BASE / "data_cache/market_data/quarterly/financial_income/data.parquet"))
income_symbols = sorted(df_income["symbol"].dropna().unique().tolist())
logger.info(f"Income has {len(income_symbols)} symbols")

def em_symbol(sym):
    c = sym.split(".")[0]
    return f"SH{c}" if c.startswith("6") else f"SZ{c}"

_inner_pool = ThreadPoolExecutor(max_workers=4)

def call_akshare(func, symbol, timeout=150):
    future = _inner_pool.submit(func, symbol=symbol)
    try:
        return future.result(timeout=timeout)
    except TimeoutError:
        future.cancel()
        raise
    except Exception:
        raise

def fetch_one(sym, table_type):
    try:
        em_sym = em_symbol(sym)
        df = call_akshare(API_FUNCS[table_type], em_sym)
        if df is not None and not df.empty:
            table_name = f"financial_{table_type}"
            norm_df = normalizer.normalize(table_name, df, {"symbol": sym})
            if norm_df is not None and not norm_df.empty:
                return norm_df
    except Exception as e:
        pass
    return None

API_FUNCS = {
    "balance": ak.stock_balance_sheet_by_report_em,
    "cashflow": ak.stock_cash_flow_sheet_by_report_em,
}

for table_type in ["balance", "cashflow"]:
    table_name = f"financial_{table_type}"
    schema = get_table_schema(table_name)
    logger.info(f"Downloading {table_name} ({len(income_symbols)} symbols, W=4)...")
    t0 = time.time()
    all_rows = []
    done = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch_one, sym, table_type): sym for sym in income_symbols}
        for f in as_completed(futures):
            result = f.result()
            if result is not None:
                all_rows.append(result)
            done += 1
            if done % 20 == 0:
                total = sum(len(r) for r in all_rows)
                elapsed = time.time() - t0
                logger.info(f"  [{done}/{len(income_symbols)}] {total} rows, {elapsed:.0f}s ({done/elapsed:.1f} sym/s)")
    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        keep_cols = list(schema.schema.keys())
        combined = combined[[c for c in keep_cols if c in combined.columns]]
        fetcher._upsert_write_meta(table_name, combined)
        logger.info(f"{table_name}: DONE — {len(combined)} rows in {time.time()-t0:.0f}s")
    else:
        logger.warning(f"{table_name}: NO DATA")

_inner_pool.shutdown()
logger.info("ALL DONE")
