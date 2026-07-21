"""Backfill stock_valuation's pcf_ratio and peg_ratio columns.

Why this exists
---------------
tushare's `daily_basic` endpoint does NOT return `pcf_ttm` or `peg_ratio`.
tushare_adapter's `get_valuation()` already does the right thing (only renames
columns that exist), so the fields end up entirely empty.

This script computes:
- pcf_ratio  = close / cfps   (cfps from tushare fina_indicator)
- peg_ratio  = pe_ttm / (netprofit_yoy / 100)   (peg uses percentage growth)

It reads each stock_valuation date, joins with fina_indicator, and rewrites
the parquet.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import duckdb

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("backfill_pcf_peg")

# Importing tushare adapter just to keep token init consistent with the rest of the codebase
from analysis_v2.data.tushare_adapter import TushareDataSource


VAL_DIR = ROOT / "data_cache" / "market_data" / "daily" / "stock_valuation"


def _load_fina_indicator_cfps(tushare: TushareDataSource, symbols: list[str]) -> dict[str, float]:
    """Pull cfps (cash flow per share) and netprofit_yoy for each symbol from fina_indicator.

    Returns: {ts_code (tushare form e.g. 000001.SZ): {cfps: float, netprofit_yoy: float}}.
    """
    out: dict[str, dict[str, float]] = {}
    for sym in symbols:
        try:
            df = tushare._pro.fina_indicator(ts_code=sym, limit=1)
        except Exception as exc:
            log.debug("fina_indicator %s: %s", sym, exc)
            continue
        if df is None or df.empty:
            continue
        row = df.iloc[0]
        out[sym] = {
            "cfps": float(row.get("cfps")) if row.get("cfps") is not None else None,
            "netprofit_yoy": float(row.get("netprofit_yoy")) if row.get("netprofit_yoy") is not None else None,
        }
    return out


def _backfill_one_date(date: str, tushare: TushareDataSource) -> tuple[int, int]:
    """Backfill pcf_ratio and peg_ratio for one date. Returns (pcf_filled, peg_filled)."""
    date_dir = VAL_DIR / f"date={date}"
    if not date_dir.exists():
        return (0, 0)
    files = sorted(p for p in date_dir.glob("*.parquet"))
    if not files:
        return (0, 0)
    pattern = ",".join(str(p) for p in files)
    df = duckdb.sql(f"SELECT * FROM read_parquet('{pattern}')").df()
    if df.empty:
        return (0, 0)

    # Need symbol list and close prices
    has_pcf = "pcf_ratio" in df.columns
    has_peg = "peg_ratio" in df.columns
    if not (has_pcf or has_peg):
        return (0, 0)

    null_pcf = int(df["pcf_ratio"].isna().sum()) if has_pcf else 0
    null_peg = int(df["peg_ratio"].isna().sum()) if has_peg else 0
    if null_pcf == 0 and null_peg == 0:
        return (0, 0)

    # Fetch cfps + netprofit_yoy for symbols that have nulls
    if has_pcf and null_pcf:
        syms = df.loc[df["pcf_ratio"].isna(), "symbol"].astype(str).tolist()
    elif has_peg and null_peg:
        syms = df.loc[df["peg_ratio"].isna(), "symbol"].astype(str).tolist()
    else:
        syms = []
    if not syms:
        return (0, 0)
    tushare_form = [tushare._normalize_symbol(s) for s in syms]
    ind = _load_fina_indicator_cfps(tushare, tushare_form)

    # Map: tushare_form -> cfps, netprofit_yoy
    cfps_map = {k: v.get("cfps") for k, v in ind.items()}
    yoy_map = {k: v.get("netprofit_yoy") for k, v in ind.items()}

    close = df["close"] if "close" in df.columns else None
    pe_ttm = df["pe_ttm"] if "pe_ttm" in df.columns else (df["pe_ratio"] if "pe_ratio" in df.columns else None)
    sym_col = df["symbol"].astype(str).tolist()
    tushare_syms = [tushare._normalize_symbol(s) for s in sym_col]

    pcf_filled = 0
    peg_filled = 0
    if has_pcf and close is not None:
        new_pcf = list(df["pcf_ratio"])
        for i, ts_sym in enumerate(tushare_syms):
            if pd.notna(new_pcf[i]):
                continue
            cfps = cfps_map.get(ts_sym)
            c = close.iloc[i] if i < len(close) else None
            if cfps and cfps > 0 and c and pd.notna(c) and c > 0:
                new_pcf[i] = float(c) / float(cfps)
                pcf_filled += 1
        df["pcf_ratio"] = new_pcf

    if has_peg and pe_ttm is not None:
        new_peg = list(df["peg_ratio"])
        for i, ts_sym in enumerate(tushare_syms):
            if pd.notna(new_peg[i]):
                continue
            yoy = yoy_map.get(ts_sym)
            pe = pe_ttm.iloc[i] if i < len(pe_ttm) else None
            if yoy and yoy > 0 and pe and pd.notna(pe) and pe > 0:
                new_peg[i] = float(pe) / (float(yoy) / 100.0)
                peg_filled += 1
        df["peg_ratio"] = new_peg

    if pcf_filled or peg_filled:
        # Rewrite the parquet
        for p in files:
            p.unlink()
        out_path = date_dir / "data_0.parquet"
        df.to_parquet(out_path, index=False)
    return (pcf_filled, peg_filled)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--limit-symbols", type=int, default=0,
                    help="0 = all symbols, else per-date cap (for quick test)")
    args = ap.parse_args()

    tushare = TushareDataSource()
    tushare._ensure_pro()

    dates = sorted(p.name.replace("date=", "") for p in VAL_DIR.glob("date=*"))
    dates = [d for d in dates if args.start <= d <= args.end]
    log.info("found %d dates in [%s, %s]", len(dates), args.start, args.end)

    total_pcf = 0
    total_peg = 0
    for d in dates:
        try:
            pcf, peg = _backfill_one_date(d, tushare)
            if pcf or peg:
                log.info("  %s: pcf_filled=%d  peg_filled=%d", d, pcf, peg)
            total_pcf += pcf
            total_peg += peg
        except Exception as exc:
            log.error("  %s: ERROR %s", d, exc)
    log.info("DONE: total pcf_filled=%d  peg_filled=%d", total_pcf, total_peg)


import pandas as pd  # noqa: E402  (placed after argparse for early-import ordering)


if __name__ == "__main__":
    main()
