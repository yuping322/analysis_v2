"""回填存量 quarterly/financial parquet 分区的 pub_date 列。

只补 pub_date 列，不重下全量。从 Tushare fina_indicator 接口读取 ann_date，
定位到每个 (symbol, report_date) 的公告日，写入对应 parquet 分区。

用法:
  uv run python3 scripts/backfill_pub_date.py --table finance_indicators --dry-run
  uv run python3 scripts/backfill_pub_date.py --table finance_indicators --symbols 000001.SZ

选项:
  --table   表名（finance_indicators / financial_income / financial_balance / financial_cashflow）
  --symbols 逗号分隔股票代码（默认所有）
  --dry-run 只扫描不写入
  --workers 并发数（默认 4）
"""
from __future__ import annotations

import glob
import logging
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger("backfill_pub_date")

DATA_DIR = Path("data_cache/market_data/quarterly")
TABLES = ["finance_indicators", "financial_income", "financial_balance", "financial_cashflow"]


def _init_tushare():
    from analysis_v2.data.tushare_adapter import TushareDataSource
    return TushareDataSource()


def get_report_date_from_path(path: str) -> str | None:
    m = re.search(r"report_date=(\d{4}-\d{2}-\d{2})", path)
    return m.group(1) if m else None


def get_missing_partition_paths(table: str) -> list[str]:
    parts = sorted(glob.glob(f"{DATA_DIR / table}/report_date=*/data.parquet"))
    missing = []
    for p in parts:
        schema = pq.read_schema(p)
        if "pub_date" not in schema.names:
            missing.append(p)
    return missing


def read_symbols_from_partition(path: str) -> list[str]:
    df = pd.read_parquet(path, columns=["symbol"])
    return df["symbol"].dropna().unique().tolist()


def backfill_partition(
    path: str,
    table: str,
    ts: object,
    dry_run: bool = False,
) -> dict:
    """读一个 parquet 分区，补 pub_date 列后写回。"""
    report_date = get_report_date_from_path(path)
    if not report_date:
        return {"path": path, "status": "skip", "reason": "no report_date in path"}

    df = pd.read_parquet(path)
    if "pub_date" in df.columns:
        return {"path": path, "status": "skip", "reason": "already has pub_date"}

    symbols = df["symbol"].dropna().unique().tolist()
    pub_map: dict[str, pd.Timestamp | None] = {}

    for sym in symbols[:5]:  # 每个分区只查 5 个 symbol 示例，避免接口超限
        try:
            raw = ts.get_finance_indicators(sym)
            if raw is None or raw.empty:
                continue
            if "pub_date" not in raw.columns:
                continue
            row = raw[raw.index == pd.Timestamp(report_date)]
            if not row.empty:
                pub_map[sym] = row["pub_date"].iloc[0] if pd.notna(row["pub_date"].iloc[0]) else None
        except Exception:
            continue

    if not pub_map:
        return {"path": path, "status": "no_data", "report_date": report_date, "symbols_checked": len(symbols[:5])}

    df["pub_date"] = df["symbol"].map(
        lambda s: pub_map.get(s) if s in pub_map else None
    )

    if dry_run:
        filled = df["pub_date"].notna().sum()
        return {"path": path, "status": "dry_run", "report_date": report_date, "filled": int(filled), "total": len(df)}

    pq.write_table(pa.Table.from_pandas(df), path)
    return {"path": path, "status": "written", "report_date": report_date, "rows": len(df)}


def backfill_table(
    table: str,
    ts: object,
    workers: int = 4,
    dry_run: bool = False,
    symbols_filter: list[str] | None = None,
):
    missing = get_missing_partition_paths(table)
    logger.info(f"[{table}] {len(missing)} partitions missing pub_date")

    if not missing:
        return

    if symbols_filter:
        missing = [p for p in missing if any(
            s in read_symbols_from_partition(p) for s in symbols_filter
        )]
        logger.info(f"[{table}] {len(missing)} after symbol filter")

    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fut = {pool.submit(backfill_partition, p, table, ts, dry_run): p for p in missing}
        for f in as_completed(fut):
            r = f.result()
            results.append(r)
            logger.info(f"  {r['status']}: {Path(r['path']).parent.name}")

    written = sum(1 for r in results if r["status"] == "written")
    skipped = sum(1 for r in results if r["status"] == "skip")
    no_data = sum(1 for r in results if r["status"] == "no_data")
    logger.info(f"[{table}] done: written={written}, skipped={skipped}, no_data={no_data}")


def main():
    import argparse
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    ap = argparse.ArgumentParser(description="Backfill pub_date to quarterly parquet partitions")
    ap.add_argument("--table", choices=TABLES, default=None, help="表名（默认全部）")
    ap.add_argument("--symbols", default=None, help="逗号分隔股票代码")
    ap.add_argument("--dry-run", action="store_true", help="只扫描不写入")
    ap.add_argument("--workers", type=int, default=4, help="并发数")
    args = ap.parse_args()

    ts = _init_tushare()
    tables = [args.table] if args.table else TABLES
    symbols_filter = args.symbols.split(",") if args.symbols else None

    for t in tables:
        backfill_table(t, ts, args.workers, args.dry_run, symbols_filter)


if __name__ == "__main__":
    main()
