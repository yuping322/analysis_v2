"""批量下载全量 money_flow 数据（per-symbol API）。

每批 500 只，线程间 0.3s 间隔，8 线程并行。
每批汇总后按 date 分区批量写入，避免 per-symbol per-partition 锁开销。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

PROJECT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

BATCH_SIZE = 500
MAX_WORKERS = 8
SYMBOL_DELAY = 0.3

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import TABLES
from analysis_v2.store import StoreManager


def load_symbols(path: str = "all_symbols.txt") -> list[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def fetch_one(symbol: str, ds, normalizer: DataNormalizer) -> pd.DataFrame | None:
    try:
        raw = ds.get_money_flow(symbol)
        if raw is None or raw.empty:
            return None
        df = normalizer.normalize("money_flow", raw, {"symbol": symbol})
        return df if not df.empty else None
    except Exception as e:
        logger.warning("Failed %s: %s", symbol, e)
        return None


def process_batch(batch: list[str]) -> tuple[pd.DataFrame, list[str]]:
    ds = DataSourceContext.get_data_source()
    normalizer = DataNormalizer()

    frames: list[pd.DataFrame] = []
    failed: list[str] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}
        for sym in batch:
            time.sleep(SYMBOL_DELAY)
            futures[executor.submit(fetch_one, sym, ds, normalizer)] = sym

        for future in as_completed(futures):
            sym = futures[future]
            try:
                df = future.result()
                if df is not None and not df.empty:
                    frames.append(df)
                else:
                    failed.append(sym) if df is None else None
            except Exception as e:
                failed.append(sym)
                logger.warning("Exception for %s: %s", sym, e)

    if not frames:
        return pd.DataFrame(), failed

    combined = pd.concat(frames, ignore_index=True)
    return combined, failed


def write_partitions(store: StoreManager, df: pd.DataFrame):
    """按 date 分区批量写入，每分区只 merge-write 一次。"""
    from analysis_v2.data_fetch.schemas import get_table_schema
    schema_def = get_table_schema("money_flow")

    for col in schema_def.schema:
        if col not in df.columns:
            df[col] = None

    for date_val in df["date"].unique():
        if pd.isna(date_val):
            continue
        date_str = str(date_val)
        subset = df[df["date"] == date_val]
        existing = store.read("money_flow", where={"date": date_str})
        if not existing.empty:
            for col in schema_def.schema:
                if col not in existing.columns:
                    existing[col] = None
            merged = pd.concat([existing, subset], ignore_index=True)
            merged = merged.drop_duplicates(subset=schema_def.primary_key, keep="last")
        else:
            merged = subset.drop_duplicates(subset=schema_def.primary_key, keep="last")
        store.write("money_flow", merged, partition_value=date_str)


def main():
    symbols = load_symbols()
    logger.info("Loaded %d symbols", len(symbols))

    total_rows = 0
    total_ok = 0
    total_fail = 0
    all_failed: list[str] = []
    store = StoreManager("data_cache/market_data", table_registry=TABLES)

    start_time = time.time()
    for batch_start in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[batch_start : batch_start + BATCH_SIZE]
        batch_idx = batch_start // BATCH_SIZE + 1
        total_batches = (len(symbols) + BATCH_SIZE - 1) // BATCH_SIZE
        logger.info(
            "=== Batch %d/%d [%d ~ %d] ===",
            batch_idx, total_batches, batch_start + 1, batch_start + len(batch),
        )

        batch_start_t = time.time()
        combined, failed = process_batch(batch)

        if not combined.empty:
            write_partitions(store, combined)
            nrows = len(combined)
        else:
            nrows = 0

        total_rows += nrows
        total_ok += len(batch) - len(failed)
        total_fail += len(failed)
        all_failed.extend(failed)

        elapsed = time.time() - start_time
        done = batch_start + len(batch)
        rate = done / elapsed if elapsed > 0 else 0
        batch_elapsed = time.time() - batch_start_t
        logger.info(
            "Batch %d done in %.1fs: %d ok, %d fail, %d rows | "
            "Cumul: %d/%d ok (%d fail), %d rows | %.1f sym/s",
            batch_idx, batch_elapsed,
            len(batch) - len(failed), len(failed), nrows,
            total_ok, done, total_fail, total_rows, rate,
        )

        if failed:
            logger.warning("Batch %d failed: %s", batch_idx, failed)

    total_elapsed = time.time() - start_time
    logger.info("=" * 60)
    logger.info("ALL DONE in %.1fs", total_elapsed)
    logger.info(
        "Success: %d, Fail: %d, Total rows: %d",
        total_ok, total_fail, total_rows,
    )
    if all_failed:
        fail_log = "money_flow_failed_symbols.txt"
        with open(fail_log, "w") as f:
            for sym in all_failed:
                f.write(sym + "\n")
        logger.warning("Failed symbols written to %s (%d)", fail_log, len(all_failed))


if __name__ == "__main__":
    main()
