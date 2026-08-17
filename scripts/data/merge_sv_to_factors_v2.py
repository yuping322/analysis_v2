"""Merge stock_valuation pe/pb/market_cap into factors_financial.parquet.

Fixed: uses pq.ParquetFile, handles read-only arrays, skips dates
where factor file lacks pb_ratio column.

Usage:
  uv run python3 scripts/data/merge_sv_to_factors_v2.py --dry-run
  uv run python3 scripts/data/merge_sv_to_factors_v2.py
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("merge_sv2")

COL_MAP = {
    "pe_ratio": "pe_ratio",
    "pb_ratio": "pb_ratio",
    "market_cap": "market_cap",
    "circulating_market_cap": "circulating_market_cap",
    "ps_ratio": "ps_ratio",
    "pcf_ratio": "pcf_ratio",
    "turnover_ratio": "turnover_ratio",
}

FACTOR_ROOT = Path("data_cache/factors")
SV_ROOT = Path("data_cache/market_data/daily/stock_valuation")


def get_factor_dates() -> list[str]:
    """Get factor cache dates that HAVE pb_ratio column."""
    result = []
    if not FACTOR_ROOT.exists():
        return result
    for yr in FACTOR_ROOT.iterdir():
        if not yr.is_dir():
            continue
        try:
            int(yr.name)
        except ValueError:
            continue
        for d in sorted(yr.iterdir()):
            fp = d / "factors_financial.parquet"
            if not fp.exists():
                continue
            try:
                pf = pq.ParquetFile(str(fp))
                if "pb_ratio" in pf.schema_arrow.names and pf.metadata.num_rows > 100:
                    result.append(d.name)
            except:
                continue
    return result


def merge_one_date(date_str: str, dry_run: bool = False):
    try:
        year = date_str[:4]
        factor_fp = FACTOR_ROOT / year / date_str / "factors_financial.parquet"
        sv_dir = SV_ROOT / f"date={date_str}"
        sv_fp = sv_dir / "data.parquet"

        if not factor_fp.exists():
            return (date_str, -1, "no factor file")
        if not sv_fp.exists():
            return (date_str, -1, "no sv file")

        # Read factor file
        ff_pf = pq.ParquetFile(str(factor_fp))
        ff = ff_pf.read().to_pandas()
        ff = ff.set_index("symbol")

        # Read SV file (no 'date' col - partition key)
        sv_pf = pq.ParquetFile(str(sv_fp))
        sv_cols = ["symbol", *list(COL_MAP.keys())]
        sv_cols = [c for c in sv_cols if c in sv_pf.schema_arrow.names]
        if not sv_cols or sv_cols == ["symbol"]:
            return (date_str, 0, "no sv cols to merge")
        sv = sv_pf.read(columns=sv_cols).to_pandas()
        sv["symbol"] = sv["symbol"]
        sv = sv.set_index("symbol")

        # Merge each column, handling read-only issue
        n_updated = 0
        for sv_col, ff_col in COL_MAP.items():
            if sv_col not in sv.columns or ff_col not in ff.columns:
                continue
            ff_vals = ff[ff_col].values.copy()  # CRITICAL: copy() avoids read-only
            sv_vals = sv[sv_col].reindex(ff.index).values
            nan_mask = pd.isna(ff_vals)
            sv_filled = ~pd.isna(sv_vals)
            update = nan_mask & sv_filled
            if update.any():
                ff_vals[update] = sv_vals[update]
                ff[ff_col] = ff_vals
                n_updated += int(update.sum())

        if n_updated == 0:
            return (date_str, 0, "no updates needed")

        ff = ff.reset_index()
        if dry_run:
            return (date_str, n_updated, f"would update {n_updated} cells")

        tmp_fp = factor_fp.with_suffix(".parquet.tmp")
        tbl = pa.Table.from_pandas(ff)
        pq.write_table(tbl, str(tmp_fp))
        shutil.move(str(tmp_fp), str(factor_fp))
        return (date_str, n_updated, f"OK {n_updated} cells")

    except Exception as e:
        return (date_str, -1, f"ERROR: {type(e).__name__}: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    dates = get_factor_dates()
    if args.limit:
        dates = dates[: args.limit]

    if not dates:
        logger.info("No dates to process")
        return

    if args.dry_run:
        logger.info("DRY RUN — %d dates: %s .. %s", len(dates), dates[0], dates[-1])
        return

    t0 = time.time()
    ok, fail = 0, 0
    total_cells = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        fut_map = {ex.submit(merge_one_date, d, False): d for d in dates}
        for fut in as_completed(fut_map):
            d, n, msg = fut.result()
            if n > 0:
                ok += 1
                total_cells += n
                if ok % 50 == 0:
                    logger.info("  [%d/%d] %s: %s", ok, len(dates), d, msg)
            elif n == 0:
                ok += 1
            else:
                fail += 1
                logger.warning("  [%s] %s", d, msg)

    elapsed = time.time() - t0
    logger.info("Done: %d OK, %d FAIL, %d cells, %.0fs", ok, fail, total_cells, elapsed)


if __name__ == "__main__":
    main()
