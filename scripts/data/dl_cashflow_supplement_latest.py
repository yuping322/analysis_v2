"""补充 financial_cashflow 最新季度缺失数据 — 仅下载缺失的115只"""
import os
import sys
import logging
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeoutError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_cashflow_latest")

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
import akshare as ak
from analysis_v2.data.utils import bypass_proxy
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.core.store import StoreManager
from analysis_v2.data_fetch.schemas import TABLES
from analysis_v2.data_fetch.config import DEFAULT_BASE_DIR

BASE = Path(__file__).resolve().parents[2]

logger.info("Warming up akshare...")
ak.stock_cash_flow_sheet_by_report_em(symbol='SH600000')

normalizer = DataNormalizer()
manager = StoreManager(DEFAULT_BASE_DIR, table_registry=TABLES)
fetcher = DataFetcher()

with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()]

START_DATE = "2023-01-01"
END_DATE = "2026-05-08"
PER_SYMBOL_TIMEOUT = 60

logger.info("Finding symbols missing from latest quarter...")
existing_symbols = set()
try:
    base_path = Path(DEFAULT_BASE_DIR) / "quarterly" / "financial_cashflow"
    if base_path.exists():
        all_dfs = []
        for d in base_path.iterdir():
            if d.is_dir():
                for f in d.glob("*.parquet"):
                    df = pd.read_parquet(f)
                    all_dfs.append(df)
        if all_dfs:
            combined = pd.concat(all_dfs, ignore_index=True)
            combined["report_date"] = pd.to_datetime(combined["report_date"])
            latest = combined["report_date"].max()
            latest_data = combined[combined["report_date"] == latest]
            existing_symbols = set(latest_data["symbol"].unique())
            logger.info(f"Latest quarter: {latest}, symbols present: {len(existing_symbols)}")
except Exception as e:
    logger.warning(f"Error checking existing data: {e}")

symbols_to_fetch = [s for s in all_symbols if s not in existing_symbols]
logger.info(f"Total target: {len(all_symbols)}, Existing in latest: {len(existing_symbols)}, Missing: {len(symbols_to_fetch)}")

if not symbols_to_fetch:
    logger.info("All symbols already have latest quarter data. Nothing to do.")
    sys.exit(0)

schema_def = get_table_schema("financial_cashflow")

def fetch_one(sym):
    t0 = time.time()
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

        field_map = {
            "NETCASH_OPERATE": "operating_cf",
            "SALES_SERVICES": "goods_service_cash",
            "NETCASH_INVEST": "investing_cf",
            "NETCASH_FINANCE": "financing_cf",
        }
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

        elapsed = time.time() - t0
        logger.debug(f"{sym}: {len(df)} rows in {elapsed:.1f}s")
        return df

    except Exception as e:
        logger.debug(f"fetch_one {sym} failed: {e}")
        return None


def write_batch(batch_data, batch_idx):
    if not batch_data:
        return 0

    combined = pd.concat(batch_data, ignore_index=True)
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
        logger.info(f"Batch {batch_idx}: WRITTEN {len(combined)} rows for {combined['symbol'].nunique()} symbols")
        return len(combined)
    except Exception as e:
        logger.error(f"Batch {batch_idx}: write failed: {e}")
        return 0


BATCH_SIZE = 115
CHUNK_SIZE = 25

all_rows = []
total_written = 0
total_symbols_done = 0

for batch_idx, batch_start in enumerate(range(0, len(symbols_to_fetch), BATCH_SIZE), 1):
    batch = symbols_to_fetch[batch_start:batch_start + BATCH_SIZE]
    total_batches = (len(symbols_to_fetch) + BATCH_SIZE - 1) // BATCH_SIZE
    logger.info(f"=== Batch {batch_idx}/{total_batches}: {len(batch)} symbols ===")

    batch_rows = []
    batch_done = 0

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_one, sym): sym for sym in batch}
        for f in as_completed(futures):
            sym = futures[f]
            try:
                result = f.result(timeout=PER_SYMBOL_TIMEOUT)
                if result is not None and not result.empty:
                    batch_rows.append(result)
                    all_rows.append(result)
                batch_done += 1
                total_symbols_done += 1
            except FutureTimeoutError:
                logger.warning(f"{sym}: timeout after {PER_SYMBOL_TIMEOUT}s")
                batch_done += 1
                total_symbols_done += 1
            except Exception as e:
                logger.debug(f"{sym}: error {e}")
                batch_done += 1
                total_symbols_done += 1

            if batch_done % CHUNK_SIZE == 0 and batch_rows:
                write_batch(batch_rows, f"{batch_idx}-{batch_done}")
                total_written += sum(len(r) for r in batch_rows)
                batch_rows = []

            if total_symbols_done % 25 == 0:
                logger.info(f"  Progress: {total_symbols_done}/{len(symbols_to_fetch)} symbols done, {total_written} rows written")

    if batch_rows:
        written = write_batch(batch_rows, batch_idx)
        total_written += written

    if batch_start + BATCH_SIZE < len(symbols_to_fetch):
        logger.info(f"Sleeping 1s before next batch...")
        time.sleep(1)

logger.info("=== FINAL STATISTICS ===")
logger.info(f"Symbols processed: {total_symbols_done}/{len(symbols_to_fetch)}")
logger.info(f"Total rows written: {total_written}")

try:
    base_path = Path(DEFAULT_BASE_DIR) / "quarterly" / "financial_cashflow"
    all_dfs = []
    for d in base_path.iterdir():
        if d.is_dir():
            for f in d.glob("*.parquet"):
                df = pd.read_parquet(f)
                all_dfs.append(df)
    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined["report_date"] = pd.to_datetime(combined["report_date"])
        recent = combined[combined["report_date"] >= START_DATE]
        latest = combined[combined["report_date"] == combined["report_date"].max()]
        logger.info(f"Final coverage (2023+): {recent['symbol'].nunique()} symbols, {len(recent)} rows")
        logger.info(f"Latest quarter coverage: {latest['symbol'].nunique()} symbols, {len(latest)} rows")
        with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
            all_syms = [l.strip() for l in f if l.strip()]
        logger.info(f"Commercial symbols coverage: {latest['symbol'].nunique()}/{len(all_syms)}")
except Exception as e:
    logger.warning(f"Final verification failed: {e}")

logger.info("ALL DONE")
