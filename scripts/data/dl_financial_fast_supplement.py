"""快速补充 financial_cashflow 和 financial_income — 只补最近4个季度 + 缺失股票，并发"""
import os, sys, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_fin_fast")

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
import pyarrow.parquet as pq
import glob
import akshare as ak
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema
from analysis_v2.data.utils import bypass_proxy

BASE = Path(__file__).resolve().parents[2]

ds = AutoDataSource(cache_ttl=300)
DataSourceContext.set_data_source(ds)
fetcher = DataFetcher()
normalizer = DataNormalizer()

with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()]

def get_existing_syms(table):
    base = f'data_cache/market_data/quarterly/{table}'
    syms = set()
    for p in glob.glob(f'{base}/report_date=*/*.parquet'):
        try:
            tbl = pq.ParquetFile(p).read()
            syms.update(tbl.column('symbol').to_pylist())
        except: pass
    dp = f'{base}/data.parquet'
    if os.path.exists(dp):
        try:
            tbl = pq.ParquetFile(dp).read()
            syms.update(tbl.column('symbol').to_pylist())
        except: pass
    return syms

def fetch_cashflow(sym):
    try:
        norm_sym = sym.split(".")[0]
        em_symbol = f"SH{norm_sym}" if norm_sym.startswith("6") else f"SZ{norm_sym}"
        with bypass_proxy():
            raw = ak.stock_cash_flow_sheet_by_report_em(symbol=em_symbol)
        if raw is None or raw.empty:
            return None
        col_map = {"REPORT_DATE": "date", "REPORT_DATE_NAME": "date"}
        for c, new in col_map.items():
            if c in raw.columns:
                raw = raw.rename(columns={c: new})
                break
        raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
        raw = raw.set_index("date").sort_index()
        # Keep only last 4 quarters
        raw = raw.tail(4).reset_index()
        if raw.empty:
            return None
        field_map = {
            "NETCASH_OPERATE": "operating_cf",
            "SALES_SERVICES": "goods_service_cash",
            "NETCASH_INVEST": "investing_cf",
            "NETCASH_FINANCE": "financing_cf",
        }
        new_cols = {new: raw[old] for old, new in field_map.items() if old in raw.columns}
        if new_cols:
            raw = pd.concat([raw, pd.DataFrame(new_cols, index=raw.index)], axis=1)
        std_cols = ["operating_cf", "investing_cf", "financing_cf", "goods_service_cash"]
        raw = raw[[c for c in std_cols if c in raw.columns] + (["date"] if "date" in raw.columns else [])]
        if all(c not in raw.columns or raw[c].isna().all() for c in std_cols):
            return None
        raw = raw.rename(columns={"date": "report_date"})
        df = normalizer.normalize("financial_cashflow", raw, {"symbol": sym})
        if df.empty:
            return None
        schema_def = get_table_schema("financial_cashflow")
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
        logger.debug(f"cf {sym}: {e}")
        return None

def fetch_income(sym):
    try:
        norm_sym = sym.split(".")[0]
        em_symbol = f"SH{norm_sym}" if norm_sym.startswith("6") else f"SZ{norm_sym}"
        with bypass_proxy():
            raw = ak.stock_profit_sheet_by_report_em(symbol=em_symbol)
        if raw is None or raw.empty:
            return None
        col_map = {"REPORT_DATE": "date", "REPORT_DATE_NAME": "date"}
        for c, new in col_map.items():
            if c in raw.columns:
                raw = raw.rename(columns={c: new})
                break
        raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
        raw = raw.set_index("date").sort_index()
        # Keep only last 4 quarters
        raw = raw.tail(4).reset_index()
        if raw.empty:
            return None
        raw = raw.rename(columns={"date": "report_date"})
        df = normalizer.normalize("financial_income", raw, {"symbol": sym})
        if df.empty:
            return None
        schema_def = get_table_schema("financial_income")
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
        logger.debug(f"inc {sym}: {e}")
        return None

def process_table(table_name, fetch_func, existing_syms, all_symbols):
    missing = [s for s in all_symbols if s not in existing_syms]
    logger.info(f"{table_name}: {len(existing_syms)} existing, {len(missing)} missing")
    if not missing:
        return
    t0 = time.time()
    all_rows = []
    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_func, sym): sym for sym in missing}
        for f in as_completed(futures):
            result = f.result()
            if result is not None and not result.empty:
                all_rows.append(result)
            done += 1
            if done % 50 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                total = sum(len(r) for r in all_rows)
                logger.info(f"  [{done}/{len(missing)}] {total} rows, {rate:.1f} sym/s")

    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=["symbol", "report_date", "report_type"], keep="last")
        try:
            fetcher._upsert_write(table_name, combined)
            logger.info(f"{table_name}: DONE — {len(combined)} rows, {combined['symbol'].nunique()} new symbols in {time.time()-t0:.0f}s")
        except Exception as e:
            logger.error(f"{table_name}: upsert failed: {e}")
            out = Path(BASE / f"data_cache/market_data/quarterly/{table_name}/data.parquet")
            out.parent.mkdir(parents=True, exist_ok=True)
            if os.path.exists(out):
                existing = pd.read_parquet(out)
                combined = pd.concat([existing, combined], ignore_index=True)
                combined = combined.drop_duplicates(subset=["symbol", "report_date", "report_type"], keep="last")
            combined.to_parquet(out)
            logger.info(f"{table_name}: saved {len(combined)} rows")

ak.stock_cash_flow_sheet_by_report_em(symbol='SH600000')
ak.stock_profit_sheet_by_report_em(symbol='SH600000')

logger.info("=" * 60)
cf_syms = get_existing_syms("financial_cashflow")
inc_syms = get_existing_syms("financial_income")

process_table("financial_cashflow", fetch_cashflow, cf_syms, all_symbols)
logger.info("=" * 60)
process_table("financial_income", fetch_income, inc_syms, all_symbols)
logger.info("ALL DONE")