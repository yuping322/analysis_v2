#!/usr/bin/env python3
"""
Fix fund_portfolio null weight/shares by re-fetching from tushare for fund codes
with null data, then merging into correct date partitions.

Usage:
    uv run python3 scripts/fix_fund_portfolio_null_weight.py [--batch=N/M]

Strategy:
  1. Scan all partitions, collect (fund_code, date) pairs with null weight.
  2. For each fund_code, fetch ALL quarterly data from tushare (one API call).
  3. Match fetched data to null rows by (fund_code, symbol, date).
  4. Write back fixed partitions.

--batch=N/M: process 1/M-th of fund codes (e.g. --batch=0/4 for first quarter).
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fix_fund_portfolio")

DATA_DIR = Path("data_cache/market_data/daily")
SLEEP = 0.5
MAX_RETRIES = 3
BATCH_SPEC: str | None = None


def main():
    global BATCH_SPEC
    for arg in sys.argv[1:]:
        if arg.startswith("--batch="):
            BATCH_SPEC = arg.split("=", 1)[1]

    pf_dir = DATA_DIR / "fund_portfolio"
    if not pf_dir.exists():
        logger.error("fund_portfolio not found: %s", pf_dir)
        return

    parts = sorted([d for d in pf_dir.iterdir() if d.is_dir()], key=lambda p: p.name)
    logger.info("Partitions: %d", len(parts))

    # Step 1: Scan null rows
    null_fc_dates: dict[str, set[str]] = {}
    partition_data: dict[str, pd.DataFrame] = {}

    for d in parts:
        date_str = d.name.replace("date=", "")
        try:
            pf = pq.ParquetFile(str(d / "data.parquet"))
            tbl = pf.read()
            df = tbl.to_pandas()
            partition_data[date_str] = df
            if "weight" not in df.columns:
                for fc in df["fund_code"].unique():
                    null_fc_dates.setdefault(fc, set()).add(date_str)
                continue
            null_mask = df["weight"].isna()
            if null_mask.any():
                for fc in df.loc[null_mask, "fund_code"].unique():
                    null_fc_dates.setdefault(fc, set()).add(date_str)
        except Exception as e:
            logger.warning("SKIP scan %s: %s", date_str, e)

    logger.info("Null-weight fund codes: %d", len(null_fc_dates))
    if not null_fc_dates:
        logger.info("Nothing to fix.")
        return

    # Step 2: Init tushare
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from analysis_v2.data import TushareDataSource
        ds = TushareDataSource()
        logger.info("Tushare ready")
    except Exception as e:
        logger.error("Failed to init tushare: %s", e)
        return

    # Step 3: Fetch
    fund_codes = sorted(null_fc_dates.keys())
    total_fc = len(fund_codes)

    if BATCH_SPEC and "/" in BATCH_SPEC:
        bi, bn = map(int, BATCH_SPEC.split("/"))
        chunk = total_fc // bn
        s = bi * chunk
        e = (bi + 1) * chunk if bi < bn - 1 else total_fc
        fund_codes = fund_codes[s:e]
        logger.info("Batch %d/%d: %d..%d of %d", bi, bn, s, e, total_fc)

    fetched: dict[str, pd.DataFrame] = {}
    ok, fail = 0, 0

    for i, fc in enumerate(fund_codes):
        for attempt in range(MAX_RETRIES):
            try:
                df = ds.get_fund_portfolio(fc)
                if df is not None and not df.empty:
                    # Ensure date is a regular column (may be index from adapter)
                    if df.index.name == "date":
                        df = df.reset_index()
                    if "date" in df.columns:
                        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                    fetched[fc] = df
                    ok += 1
                else:
                    fail += 1
                break
            except Exception as e:
                logger.warning("  [%d/%d] %s attempt %d: %s", i + 1, len(fund_codes), fc, attempt + 1, str(e)[:80])
                time.sleep(SLEEP * 2)
        else:
            logger.error("  [%d/%d] %s FAILED", i + 1, len(fund_codes), fc)
            fail += 1
        time.sleep(SLEEP)
        if (i + 1) % 50 == 0:
            logger.info("  [%d/%d] ok=%d fail=%d", i + 1, len(fund_codes), ok, fail)

    logger.info("Fetched: %d ok, %d fail", ok, fail)
    if not fetched:
        logger.warning("No data fetched.")
        return

    # Step 4: Merge
    total_filled = 0
    fixed_parts = 0

    for date_str, df in sorted(partition_data.items()):
        if "weight" not in df.columns or df["weight"].notna().all():
            continue
        null_mask = df["weight"].isna()
        if not null_mask.any():
            continue

        n_filled = 0
        for idx in df.index[null_mask]:
            row = df.loc[idx]
            fc = row["fund_code"]
            sym = row["symbol"]
            if fc not in fetched:
                continue
            fdf = fetched[fc]
            match = fdf[(fdf["date"] == date_str) & (fdf["symbol"] == sym)]
            if match.empty:
                continue
            nr = match.iloc[0]
            if "weight" in nr and pd.notna(nr.get("weight")):
                df.at[idx, "weight"] = nr["weight"]
                n_filled += 1
            if "shares" in nr and pd.notna(nr.get("shares")):
                df.at[idx, "shares"] = nr["shares"]

        if n_filled > 0:
            total_filled += n_filled
            fixed_parts += 1
            out = pa.Table.from_pandas(df, preserve_index=False)
            pq.write_table(out, str(pf_dir / f"date={date_str}" / "data.parquet"), compression="snappy")
            logger.info("  %s: +%d rows", date_str, n_filled)

    logger.info("=" * 50)
    logger.info("DONE: %d rows filled across %d partitions", total_filled, fixed_parts)

    remaining = sum(
        (df["weight"].isna().sum() if "weight" in df.columns else len(df))
        for df in partition_data.values()
    )
    logger.info("Remaining null-weight rows: %d", remaining)


if __name__ == "__main__":
    main()
