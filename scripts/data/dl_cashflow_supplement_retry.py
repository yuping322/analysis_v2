"""重试最新季度缺失数据 — 低并发 + 长延迟 + 自动重试"""
import os
import sys
import logging
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeoutError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_cashflow_retry")

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
import akshare as ak
from analysis_v2.data.utils import bypass_proxy
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.config import DEFAULT_BASE_DIR

BASE = Path(__file__).resolve().parents[2]

logger.info("Warming up akshare...")
ak.stock_cash_flow_sheet_by_report_em(symbol='SH600000')

normalizer = DataNormalizer()
fetcher = DataFetcher()

with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()]

START_DATE = "2023-01-01"
END_DATE = "2026-05-08"

logger.info("Finding symbols missing from latest quarter...")
try:
    base_path = Path(DEFAULT_BASE_DIR) / "quarterly" / "financial_cashflow"
    all_dfs = []
    for d in base_path.iterdir():
        if d.is_dir():
            for f in d.glob("*.parquet"):
                df = pd.read_parquet(f)
                all_dfs.append(df)
    combined = pd.concat(all_dfs, ignore_index=True)
    combined["report_date"] = pd.to_datetime(combined["report_date"])
    latest = combined["report_date"].max()
    existing = set(combined[combined["report_date"] == latest]["symbol"].unique())
except Exception as e:
    logger.warning(f"Error: {e}")
    sys.exit(1)

symbols_to_fetch = [s for s in all_symbols if s not in existing]
logger.info(f"Missing: {len(symbols_to_fetch)} symbols")

if not symbols_to_fetch:
    logger.info("All done.")
    sys.exit(0)

schema_def = get_table_schema("financial_cashflow")

def fetch_one(sym):
    for attempt in range(3):
        try:
            norm_sym = sym.split(".")[0] if "." in sym else sym
            em_symbol = f"SH{norm_sym}" if norm_sym.startswith("6") else f"SZ{norm_sym}"
            with bypass_proxy():
                raw = ak.stock_cash_flow_sheet_by_report_em(symbol=em_symbol)
            if raw is None or raw.empty:
                return None
            if "REPORT_DATE" in raw.columns:
                raw = raw.rename(columns={"REPORT_DATE": "date"})
                raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
                raw = raw.set_index("date")
            elif "REPORT_DATE_NAME" in raw.columns:
                raw = raw.rename(columns={"REPORT_DATE_NAME": "date"})
                raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
                raw = raw.set_index("date")
            field_map = {"NETCASH_OPERATE": "operating_cf", "SALES_SERVICES": "goods_service_cash", "NETCASH_INVEST": "investing_cf", "NETCASH_FINANCE": "financing_cf"}
            for old, new in field_map.items():
                if old in raw.columns:
                    raw[new] = raw[old]
            standard_cols = ["operating_cf", "investing_cf", "financing_cf", "goods_service_cash"]
            available_cols = [c for c in standard_cols if c in raw.columns]
            if not available_cols:
                return None
            raw = raw[available_cols]
            raw = raw.reset_index()
            raw = raw[(raw["date"] >= START_DATE) & (raw["date"] <= END_DATE)]
            if raw.empty:
                return None
            df = normalizer.normalize("financial_cashflow", raw, {"symbol": sym})
            if df.empty:
                return None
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
            if attempt < 2:
                wait = (attempt + 1) * 5
                logger.debug(f"{sym} attempt {attempt+1} failed: {e}, retry in {wait}s")
                time.sleep(wait)
            else:
                logger.debug(f"{sym} failed after 3 attempts: {e}")
                return None

def write_data(all_dfs):
    if not all_dfs:
        return 0
    combined = pd.concat(all_dfs, ignore_index=True)
    combined = combined.drop_duplicates(subset=schema_def.primary_key, keep="last")
    keep_cols = [c for c in schema_def.schema.keys() if c in combined.columns]
    combined = combined[keep_cols]
    if "report_date" in combined.columns:
        combined["report_date"] = pd.to_datetime(combined["report_date"], errors="coerce")
    if "report_type" in combined.columns and combined["report_type"].isna().all():
        combined["report_type"] = "quarterly"
    for col in combined.columns:
        if col in ("report_date", "announce_date", "symbol", "report_type"):
            continue
        if combined[col].dtype == object:
            try:
                combined[col] = pd.to_numeric(combined[col], errors="coerce").astype("float64")
            except Exception:
                pass
    try:
        fetcher._upsert_write("financial_cashflow", combined)
        rows = len(combined)
        logger.info(f"WRITTEN {rows} rows for {combined['symbol'].nunique()} symbols")
        return rows
    except Exception as e:
        logger.error(f"write failed: {e}")
        return 0

all_results = []
total_written = 0
done = 0

for i, sym in enumerate(symbols_to_fetch):
    logger.info(f"[{i+1}/{len(symbols_to_fetch)}] {sym}")
    result = fetch_one(sym)
    if result is not None:
        all_results.append(result)
        done += 1
        if len(all_results) >= 5:
            written = write_data(all_results)
            total_written += written
            all_results = []
            logger.info(f"Progress: {i+1}/{len(symbols_to_fetch)}, rows written: {total_written}")
    else:
        logger.warning(f"{sym}: NO DATA")
    time.sleep(2)

if all_results:
    written = write_data(all_results)
    total_written += written

logger.info(f"=== FINAL ===")
logger.info(f"Successful: {done}/{len(symbols_to_fetch)}")
logger.info(f"Rows written: {total_written}")

try:
    base_path = Path(DEFAULT_BASE_DIR) / "quarterly" / "financial_cashflow"
    all_dfs = []
    for d in base_path.iterdir():
        if d.is_dir():
            for f in d.glob("*.parquet"):
                df = pd.read_parquet(f)
                all_dfs.append(df)
    combined = pd.concat(all_dfs, ignore_index=True)
    combined["report_date"] = pd.to_datetime(combined["report_date"])
    latest = combined["report_date"].max()
    existing = set(combined[combined["report_date"] == latest]["symbol"].unique())
    with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
        all_syms = [l.strip() for l in f if l.strip()]
    still_missing = [s for s in all_syms if s not in existing]
    logger.info(f"Final latest quarter: {len(existing)}/{len(all_syms)} symbols")
    if still_missing:
        logger.info(f"Still missing ({len(still_missing)}): {still_missing}")
except Exception as e:
    logger.warning(f"Verify failed: {e}")
logger.info("ALL DONE")
