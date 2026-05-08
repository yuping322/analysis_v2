"""并发拉取全量估值/财务数据到 Parquet — 每个线程独立 adapter"""
import argparse, logging, os, sys, time, gc, shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis_v2.data_fetch.normalizers import DataNormalizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger()

BASE_DIR = Path("data_cache/market_data/daily")
SYMBOLS_FILE = Path("data_cache/ml_data/factors/commercial_symbols.txt")


def fetch_valuation(sym):
    """线程安全的 valuation 拉取"""
    from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
    from analysis_v2.data_fetch.normalizers import DataNormalizer
    ds = EastMoneyDataSource()
    norm = DataNormalizer()
    try:
        raw = ds.get_valuation(sym)
        if raw is None or raw.empty:
            return None
        raw = raw.reset_index()
        df = norm.normalize("stock_valuation", raw, {"symbol": sym})
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df
    except Exception as e:
        logger.debug("  val %s: %s", sym, str(e)[:80])
        return None


def fetch_financial(sym, fin_type, table_name):
    """线程安全的 financial 拉取"""
    from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
    from analysis_v2.data_fetch.normalizers import DataNormalizer
    ds = EastMoneyDataSource()
    norm = DataNormalizer()
    try:
        raw = ds.get_financial(sym, fin_type)
        if raw is None or raw.empty:
            return None
        raw = raw.reset_index()
        df = norm.normalize(table_name, raw, {"symbol": sym})
        if "report_date" in df.columns:
            df["report_date"] = pd.to_datetime(df["report_date"]).dt.date
        return df
    except Exception as e:
        logger.debug("  %s %s: %s", table_name, sym, str(e)[:80])
        return None


def write_partitioned(all_dfs, partition_col, out_dir, batch_tag="0000", is_first=False):
    if all_dfs.empty:
        logger.warning("  No data to write")
        return

    grouped = list(all_dfs.groupby(partition_col))
    logger.debug("  Writing %d partitions (%.0f rows)...", len(grouped), len(all_dfs))

    if is_first:
        # 首批次：清空旧分区，保证一致性
        if out_dir.exists():
            for d in out_dir.iterdir():
                if d.is_dir():
                    shutil.rmtree(d)
        out_dir.mkdir(parents=True, exist_ok=True)

    for part_val, group in grouped:
        part_str = str(part_val)
        part_dir = out_dir / f"{partition_col}={part_str}"
        part_dir.mkdir(parents=True, exist_ok=True)

        df_to_write = group.drop(columns=[partition_col], errors="ignore")
        table = pa.Table.from_pandas(df_to_write, preserve_index=False)
        pq.write_table(table, part_dir / f"part_{batch_tag}.parquet")


def fetch_table(table_name, symbols, workers=10, batch_size=500):
    if table_name == "stock_valuation":
        fetch_fn = fetch_valuation
        partition_col = "date"
        out_dir = BASE_DIR / "stock_valuation"
    elif table_name == "financial_balance":
        fetch_fn = lambda s: fetch_financial(s, "balance", "financial_balance")
        partition_col = "report_date"
        out_dir = BASE_DIR / "financial_balance"
    elif table_name == "financial_income":
        fetch_fn = lambda s: fetch_financial(s, "income", "financial_income")
        partition_col = "report_date"
        out_dir = BASE_DIR / "financial_income"
    elif table_name == "financial_cashflow":
        fetch_fn = lambda s: fetch_financial(s, "cashflow", "financial_cashflow")
        partition_col = "report_date"
        out_dir = BASE_DIR / "financial_cashflow"

    n_syms = len(symbols)
    total_rows = 0
    total_ok = 0

    for batch_start in range(0, n_syms, batch_size):
        batch = symbols[batch_start:batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        total_batches = (n_syms + batch_size - 1) // batch_size
        batch_ok = 0

        results = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fetch_fn, sym): sym for sym in batch}
            for f in as_completed(futures):
                df = f.result()
                if df is not None and not df.empty:
                    results.append(df)
                    batch_ok += 1

        if not results:
            logger.info("  [batch %d/%d] 0/%d ok", batch_num, total_batches, len(batch))
            continue

        batch_df = pd.concat(results, ignore_index=True)
        total_rows += len(batch_df)
        total_ok += batch_ok

        # 立即写入本批次
        t0_w = time.time()
        is_first = (batch_num == 1)
        write_partitioned(batch_df, partition_col, out_dir, batch_tag=f"{batch_num:04d}", is_first=is_first)
        logger.info("  [batch %d/%d] %d/%d ok, %d rows (cum %d sym, %d rows, write %.0fs)",
                    batch_num, total_batches, batch_ok, len(batch),
                    len(batch_df), total_ok, total_rows, time.time() - t0_w)
        del results, batch_df
        gc.collect()

    if total_ok == 0:
        logger.warning("[%s] No data fetched!", table_name)
        return

    logger.info("[%s] Done: %d symbols, %d rows", table_name, total_ok, total_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", choices=[
        "stock_valuation", "financial_balance", "financial_income",
        "financial_cashflow", "all"], default="all")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args()

    with open(SYMBOLS_FILE) as f:
        symbols = [l.strip() for l in f if l.strip()]
    if args.limit > 0:
        symbols = symbols[:args.limit]
    logger.info("Symbols: %d", len(symbols))

    tables = ["stock_valuation", "financial_balance", "financial_income",
              "financial_cashflow"] if args.table == "all" else [args.table]

    t0 = time.time()
    for tbl in tables:
        logger.info("=" * 60)
        logger.info("[%s] Starting fetch (%d workers, batch=%d)...",
                    tbl, args.workers, args.batch_size)
        fetch_table(tbl, symbols, workers=args.workers, batch_size=args.batch_size)
        logger.info("[%s] Done", tbl)

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("ALL DONE in %.0fs (%.1f min)", elapsed, elapsed / 60)


if __name__ == "__main__":
    main()
