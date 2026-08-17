"""Backfill missing factor files (empty / one-row / all-NaN).

v2 adds: for `valuation` and `financial` file groups, we bypass
compute_factors_batch entirely — those factors ARE 1:1 mappings from the
stock_valuation table. Direct copy is ~1000x faster (no SessionDataSource
auto-wrap, no PanelContext build, no tushare macro loaders failing).

For all other categories, falls back to the v1 path (compute_factors_batch).

Usage:
    python3 scripts/diag/fix_empty_factors_v2.py --categories valuation --start 2026-07-06 --end 2026-07-21 --pool SMALL
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))

from analysis_v2.core.symbols import get_stock_pool
from analysis_v2.factor_batch._phase_write import _write_factors
from analysis_v2.factor_batch.config import get_file_group_for_category
from analysis_v2.factor_batch.types import BatchConfig, BatchResult
from analysis_v2.factors import FactorRegistry

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("fix_empty_v2")


# Categories that have a 1:1 mapping to stock_valuation columns
# (pe_ratio/pb_ratio/etc. are already there, no compute needed)
DIRECT_VAL_CATEGORIES = {"valuation", "financial"}

# Factor name -> stock_valuation column. Missing/derived factors handled below.
VAL_FACTOR_COL_MAP = {
    "pe_ratio": "pe_ratio",
    "pb_ratio": "pb_ratio",
    "ps_ratio": "ps_ratio",
    "pcf_ratio": "pcf_ratio",
    "market_cap": "market_cap",
    "circulating_market_cap": "circulating_market_cap",
    "turnover_ratio": "turnover_ratio",
    "capitalization": "total_shares",
    "circulating_cap": "circulating_shares",
}


def _direct_backfill_valuation(cat: str, dates: list[str], pool: str) -> int:
    """Direct backfill for valuation/financial factors from stock_valuation.

    For each date, read stock_valuation parquet, derive the factor columns,
    write factors_<cat>.parquet.

    Returns: number of dates written.
    """
    symbols = get_stock_pool(pool, date=dates[-1]) if pool != "FULL" else None

    val_dir = ROOT / "data_cache" / "market_data" / "daily" / "stock_valuation"
    factor_names = FactorRegistry.list_factors(category=cat)

    written = 0
    for d in dates:
        date_dir = val_dir / f"date={d}"
        if not date_dir.exists():
            log.warning("  %s: no stock_valuation, skip", d)
            continue
        files = sorted(date_dir.glob("*.parquet"))
        if not files:
            log.warning("  %s: stock_valuation empty, skip", d)
            continue
        try:
            import duckdb

            pattern = ",".join(f"'{p}'" for p in files)
            df = duckdb.sql(f"SELECT * FROM read_parquet([{pattern}])").df()
        except Exception as exc:
            log.error("  %s: read stock_valuation failed: %s", d, exc)
            continue
        if df.empty:
            continue

        if symbols is not None:
            df = df[df["symbol"].isin(symbols)]

        # Build per-factor output columns
        out: dict[str, pd.Series] = {}
        for fname in factor_names:
            col = VAL_FACTOR_COL_MAP.get(fname)
            if col and col in df.columns:
                out[fname] = df[col]
            elif fname == "natural_log_of_market_cap" and "market_cap" in df.columns:
                out[fname] = np.log(df["market_cap"].replace(0, np.nan))
            elif fname == "cube_of_size" and "market_cap" in df.columns:
                # residuals(z^3 ~ z) where z = zscore(ln(market_cap))
                mc = df["market_cap"].astype(float)
                log_mc = np.log(mc.replace(0, np.nan))
                z = (log_mc - log_mc.mean()) / log_mc.std(ddof=0)
                z3 = z**3
                # simple residual: subtract z projection
                coef = np.polyfit(z[z.notna()], z3[z.notna()], deg=1)
                resid = z3 - np.polyval(coef, z)
                out[fname] = resid
            elif fname == "meta_value" and "pb_ratio" in df.columns:
                # cross-section rank, needs panel context → skip
                continue
            # else: skip (cannot derive)

        if not out:
            log.warning("  %s: no factors derived for cat=%s", d, cat)
            continue

        out_df = pd.DataFrame(out)
        out_df.insert(0, "date", d)
        out_df.insert(0, "symbol", df["symbol"].values)

        # Write via standard path
        result = BatchResult()
        result.config = BatchConfig(
            start_date=dates[0], end_date=dates[-1], symbols=[], categories=[cat]
        )
        try:
            _write_factors(out_df, d, cat, result)
            written += 1
            log.info(
                "  [%s %s] direct-wrote %d rows x %d cols",
                cat,
                d,
                len(out_df),
                len(out_df.columns) - 2,
            )
        except Exception as exc:
            log.error("  %s %s: write failed: %s", cat, d, exc)
    return written


def _file_group_to_factors(file_group: str) -> list[str]:
    """Map a file name stem (e.g. 'alpha', 'valuation', 'financial') to all
    registered factors that should land in that file.
    """
    all_cats = FactorRegistry.list_categories()
    direct = [c for c in all_cats if c == file_group]
    rolled = [
        c
        for c in all_cats
        if get_file_group_for_category(c) == file_group and c not in direct
    ]
    cats = list(dict.fromkeys(direct + rolled))
    factors: list[str] = []
    for c in cats:
        factors.extend(FactorRegistry.list_factors(category=c))
    return factors


def _compute_backfill(cat: str, dates: list[str], pool: str) -> dict:
    """Original compute_factors_batch path for non-direct categories."""
    symbols = get_stock_pool(pool, date=dates[-1])
    cfg = BatchConfig(
        start_date=dates[0],
        end_date=dates[-1],
        symbols=symbols,
        categories=[cat],
        workers=1,
    )
    result = BatchResult()
    result.config = cfg
    summary = {"computed": 0, "written": 0, "errors": 0}

    registry = _file_group_to_factors(cat)
    if not registry:
        log.warning("category=%s has 0 registered factors, skip", cat)
        return summary
    t0 = time.time()
    try:
        res = FactorRegistry.compute_factors_batch(
            list(registry),
            symbols,
            start_date=dates[0],
            end_date=dates[-1],
            factor_workers=cfg.factor_workers,
            skip_panel_ctx=False,
        )
    except Exception as exc:
        log.error("[%s] compute_factors_batch failed: %s", cat, exc)
        summary["errors"] += 1
        return summary
    non_empty = sum(1 for v in res.values() if v is not None and not v.empty)
    log.info(
        "[%s] compute done: %d/%d non-empty, %.1fs",
        cat,
        non_empty,
        len(res),
        time.time() - t0,
    )
    summary["computed"] = non_empty

    for d in dates:
        ts = pd.Timestamp(d)
        row_data = {}
        for fname, panel in res.items():
            if panel is None or panel.empty:
                continue
            try:
                if (
                    isinstance(panel.index, pd.MultiIndex)
                    and "date" in panel.index.names
                    and "symbol" in panel.index.names
                ):
                    sub = panel.xs(ts, level="date", drop_level=False)
                    if sub.empty:
                        continue
                    row_data[fname] = sub.droplevel("date")
                elif "date" in panel.index.names and panel.index.nlevels == 1:
                    if ts not in panel.index:
                        continue
                    row_data[fname] = panel.loc[ts]
                elif isinstance(panel.index, pd.DatetimeIndex):
                    if ts not in panel.index:
                        continue
                    row_data[fname] = panel.loc[ts]
                else:
                    continue
            except Exception as exc:
                log.debug("  [%s] %s index-lookup failed: %s", cat, fname, exc)
                continue
        if not row_data:
            continue
        df = pd.DataFrame(row_data)
        df.index.name = "symbol"
        df = df.reset_index()
        df.insert(0, "date", d)
        df["date"] = df["date"].astype(str).str[:10]
        try:
            _write_factors(df, d, cat, result)
            summary["written"] += 1
            log.info(
                "  [%s %s] wrote %d rows x %d cols",
                cat,
                d,
                len(df),
                len(df.columns) - 2,
            )
        except Exception as exc:
            log.error("  [%s %s] write failed: %s", cat, d, exc)
            summary["errors"] += 1
    return summary


def fix_one_category(cat: str, dates: list[str], pool: str) -> dict:
    """Run backfill for one category. Picks direct or compute path."""
    if cat in DIRECT_VAL_CATEGORIES:
        written = _direct_backfill_valuation(cat, dates, pool)
        return {"path": "direct", "written": written, "computed": 0, "errors": 0}
    return {"path": "compute", **_compute_backfill(cat, dates, pool)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--pool", default="SMALL")
    args = ap.parse_args()

    dates = pd.date_range(args.start, args.end, freq="D").strftime("%Y-%m-%d").tolist()
    summary = {"direct_written": 0, "compute_written": 0, "errors": 0}
    for cat in args.categories:
        log.info("=== %s ===", cat)
        r = fix_one_category(cat, dates, args.pool)
        log.info("  result: %s", r)
        summary["direct_written"] += r.get("written", 0) if r["path"] == "direct" else 0
        summary["compute_written"] += (
            r.get("written", 0) if r["path"] == "compute" else 0
        )
        summary["errors"] += r.get("errors", 0)
    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


import numpy as np

if __name__ == "__main__":
    main()
