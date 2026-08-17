"""Merge stock_valuation pe/pb/market_cap into factors_financial.parquet.

Reads stock_valuation data (now corrected) and fills NaN cells in the
factor cache's financial factors with matching values from stock_valuation.

Usage:
  uv run python3 scripts/data/merge_sv_to_factors.py --dry-run
  uv run python3 scripts/data/merge_sv_to_factors.py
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
logger = logging.getLogger("merge_sv")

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


def get_sv_dates() -> set[str]:
    result = set()
    if not SV_ROOT.exists():
        return result
    for d in SV_ROOT.iterdir():
        if not d.is_dir() or not d.name.startswith("date="):
            continue
        date_str = d.name.split("=", 1)[1]
        fp = d / "data.parquet"
        if not fp.exists():
            continue
        try:
            f = pq.ParquetFile(str(fp))
            tbl = f.read(columns=["_source", "pe_ratio"])
            has_source = tbl.column("_source").to_pylist().count("tushare")
            has_pe = tbl.column("pe_ratio").to_pylist()
            total = tbl.num_rows
            if (
                has_source > total * 0.5
                and sum(1 for v in has_pe if v is not None) > total * 0.3
            ):
                result.add(date_str)
        except Exception:
            continue
    return result


def get_factor_dates() -> set[str]:
    result = set()
    if not FACTOR_ROOT.exists():
        return result
    for yr in FACTOR_ROOT.iterdir():
        if not yr.is_dir():
            continue
        try:
            int(yr.name)
        except ValueError:
            continue
        for d in yr.iterdir():
            if (d / "factors_financial.parquet").exists():
                result.add(d.name)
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
        ff = pq.ParquetFile(str(factor_fp))
        ff_df = ff.read().to_pandas()

        # Read sv file (only needed columns, no 'date' as it's partition key)
        sv_needed = ["symbol", *list(COL_MAP.keys())]
        sv_pf = pq.ParquetFile(str(sv_fp))
        sv = sv_pf.read(
            columns=[c for c in sv_needed if c in sv_pf.schema_arrow.names]
        ).to_pandas()

        # Normalize sv symbols to lowercase
        sv["symbol"] = sv["symbol"].str.lower()

        # Map columns and update NaN cells only
        sv_indexed = sv.set_index("symbol")
        ff_indexed = ff_df.set_index("symbol")

        n_updated = 0
        for sv_col, ff_col in COL_MAP.items():
            if sv_col not in sv_indexed.columns or ff_col not in ff_indexed.columns:
                continue
            sv_vals = sv_indexed[sv_col]
            ff_vals = ff_indexed[ff_col]
            # Only fill NaN cells
            nan_mask = pd.isna(ff_vals)
            filled = nan_mask & sv_vals.notna()
            n_filled = filled.sum()
            if n_filled > 0:
                ff_vals = ff_vals.copy()
                ff_vals[filled] = sv_vals[filled]
                ff_indexed[ff_col] = ff_vals
                n_updated += n_filled

        if n_updated == 0:
            return (date_str, 0, "already complete")

        # Write back
        ff_df = ff_indexed.reset_index()
        # Keep original column order

        if dry_run:
            return (date_str, n_updated, f"would update {n_updated} cells")

        tmp_fp = factor_fp.with_suffix(".parquet.tmp")
        table = pa.Table.from_pandas(ff_df)
        pq.write_table(table, str(tmp_fp))
        shutil.move(str(tmp_fp), str(factor_fp))

        return (date_str, n_updated, f"OK {n_updated} cells")

    except Exception as e:
        return (date_str, -1, f"ERROR: {type(e).__name__}: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--after", type=str, default=None)
    args = parser.parse_args()

    sv_dates = get_sv_dates()
    factor_dates = get_factor_dates()
    common = sorted(sv_dates & factor_dates)

    logger.info("SV dates with data: %d", len(sv_dates))
    logger.info("Factor cache dates: %d", len(factor_dates))
    logger.info("Common dates: %d", len(common))

    if args.after:
        common = [d for d in common if d >= args.after]
    if args.limit:
        common = common[: args.limit]

    if not common:
        logger.info("No dates to process")
        return

    if args.dry_run:
        logger.info(
            "DRY RUN — would process %d dates: %s .. %s",
            len(common),
            common[0],
            common[-1],
        )
        return

    t0 = time.time()
    ok, fail = 0, 0
    total_cells = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        fut_map = {ex.submit(merge_one_date, d, False): d for d in common}
        for fut in as_completed(fut_map):
            d, n, msg = fut.result()
            if n >= 0:
                ok += 1
                total_cells += n
                if ok % 50 == 0:
                    logger.info("  [%d/%d] %s: %s", ok, len(common), d, msg)
            else:
                fail += 1
                logger.warning("  [%s] FAIL: %s", d, msg)

    elapsed = time.time() - t0
    logger.info("Done: %d OK, %d FAIL, %d cells, %.0fs", ok, fail, total_cells, elapsed)
    logger.info("[OK]")


if __name__ == "__main__":
    main()
