"""并发拉取全量估值/财务数据到 Parquet"""
import argparse, logging, os, sys, time, gc
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
from analysis_v2.data_fetch.normalizers import DataNormalizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger()

MARKET_DIR = Path("data_cache/market_data/daily")
SYMBOLS_FILE = Path("all_symbols.txt")

TABLE_CONFIG = {
    "stock_valuation": {
        "fetch_fn": lambda ds, sym: ds.get_valuation(sym),
        "partition_col": "date",
        "dir": MARKET_DIR / "stock_valuation",
    },
    "financial_balance": {
        "fetch_fn": lambda ds, sym: ds.get_financial(sym, "balance"),
        "partition_col": "report_date",
        "dir": MARKET_DIR / "financial_balance",
    },
    "financial_income": {
        "fetch_fn": lambda ds, sym: ds.get_financial(sym, "income"),
        "partition_col": "report_date",
        "dir": MARKET_DIR / "financial_income",
    },
    "financial_cashflow": {
        "fetch_fn": lambda ds, sym: ds.get_financial(sym, "cashflow"),
        "partition_col": "report_date",
        "dir": MARKET_DIR / "financial_cashflow",
    },
}


def fetch_one(ds, norm, sym, table_name, cfg):
    try:
        raw = cfg["fetch_fn"](ds, sym)
        if raw is None or raw.empty:
            return None
        raw = raw.reset_index()
        df = norm.normalize(table_name, raw, {"symbol": sym})
        return (sym, df)
    except Exception as e:
        logger.debug("  %s %s failed: %s", table_name, sym, str(e)[:80])
        return None


def write_partitioned(all_dfs, partition_col, out_dir):
    if all_dfs.empty:
        logger.warning("  No data to write")
        return

    if partition_col == "date":
        all_dfs["date"] = pd.to_datetime(all_dfs["date"]).dt.date

    grouped = list(all_dfs.groupby(partition_col))
    logger.info("  Writing %d partitions (%.0f rows)...", len(grouped), len(all_dfs))
    out_dir.mkdir(parents=True, exist_ok=True)

    for part_val, group in grouped:
        part_str = str(part_val)
        part_dir = out_dir / f"{partition_col}={part_str}"
        part_dir.mkdir(parents=True, exist_ok=True)

        part_file = part_dir / "part_0000.parquet"
        df_to_write = group.drop(columns=[partition_col], errors="ignore")
        table = pa.Table.from_pandas(df_to_write)
        pq.write_table(table, part_file)
    logger.info("  Done: %d partitions", len(grouped))


def fetch_table(table_name, symbols, workers=10, batch_size=500):
    cfg = TABLE_CONFIG[table_name]
    ds = EastMoneyDataSource()
    norm = DataNormalizer()

    out_dir = cfg["dir"]
    partition_col = cfg["partition_col"]

    # 清空旧数据
    n_old = 0
    if out_dir.exists():
        entries = list(out_dir.iterdir())
        n_old = len(entries)
        import shutil
        for d in entries:
            shutil.rmtree(d)
    logger.info("[%s] Cleaning %d old partitions", table_name, n_old)

    total_fetched = 0
    total_symbols = 0
    batch_buf = []

    for batch_start in range(0, len(symbols), batch_size):
        batch = symbols[batch_start:batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        n_batches = (len(symbols) + batch_size - 1) // batch_size

        results = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(fetch_one, ds, norm, sym, table_name, cfg): sym
                for sym in batch
            }
            for f in as_completed(futures):
                r = f.result()
                if r is not None:
                    results.append(r)

        if not results:
            logger.info("  [batch %d/%d] 0/%d ok, skip", batch_num, n_batches, len(batch))
            continue

        all_df = pd.concat([df for _, df in results], ignore_index=True)
        batch_buf.append(all_df)
        total_fetched += len(all_df)
        total_symbols += len(results)
        logger.info("  [batch %d/%d] %d/%d symbols, %d rows", batch_num, n_batches,
                    len(results), len(batch), len(all_df))
        del results, all_df
        gc.collect()

    if not batch_buf:
        logger.warning("[%s] No data fetched!", table_name)
        return

    final_df = pd.concat(batch_buf, ignore_index=True)
    del batch_buf
    gc.collect()

    logger.info("[%s] Total: %d symbols, %d rows", table_name, total_symbols, total_fetched)
    write_partitioned(final_df, partition_col, out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", choices=list(TABLE_CONFIG.keys()) + ["all"], default="all")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="Limit symbols for testing")
    args = parser.parse_args()

    with open(SYMBOLS_FILE) as f:
        symbols = [l.strip() for l in f if l.strip()]
    if args.limit > 0:
        symbols = symbols[:args.limit]
    logger.info("Symbols: %d", len(symbols))

    tables = list(TABLE_CONFIG.keys()) if args.table == "all" else [args.table]

    t0 = time.time()
    for tbl in tables:
        logger.info("=" * 60)
        logger.info("Fetching %s ...", tbl)
        fetch_table(tbl, symbols, workers=args.workers)
        logger.info("[%s] done", tbl)

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("ALL DONE in %.1fs", elapsed)


if __name__ == "__main__":
    main()
