#!/usr/bin/env python3
"""
Fix fund_portfolio null weight/shares by cross-partition lookup from OK partitions.

Strategy:
  1. Index ALL rows from OK partitions (0% null weight) by (fund_code, symbol).
  2. For each null partition, look up each null row in the index.
  3. If found, fill weight/shares from the index entry closest to the target date.

Usage:
    uv run python3 scripts/fix_fund_portfolio_nulls_from_ok.py
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path

import dotenv
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fix_fund_portfolio_nulls")

DATA_DIR = Path("data_cache/market_data/daily")


def get_null_status(parts: list[Path]) -> tuple[list[str], list[str], list[str]]:
    ok, partial, full = [], [], []
    for d in parts:
        date_str = d.name.replace("date=", "")
        try:
            pf = pq.ParquetFile(str(d / "data.parquet"))
            tbl = pf.read()
            if "weight" not in tbl.schema.names:
                full.append(date_str)
                continue
            wc = tbl.column("weight").null_count or 0
            n = len(tbl)
            if wc == 0:
                ok.append(date_str)
            elif wc == n:
                full.append(date_str)
            else:
                partial.append(date_str)
        except Exception as e:
            logger.warning("  skip %s: %s", d.name, e)
    return ok, partial, full


def build_index_from_ok(parts: list[Path], ok_dates: set[str]) -> dict:
    idx: dict[str, dict[str, list[tuple[str, float, float]]]] = {}
    total_rows = 0
    for d in parts:
        date_str = d.name.replace("date=", "")
        if date_str not in ok_dates:
            continue
        try:
            pf = pq.ParquetFile(str(d / "data.parquet"))
            tbl = pf.read()
            df = tbl.to_pandas()
            for _, row in df.iterrows():
                fc = str(row.get("fund_code", ""))
                sym = str(row.get("symbol", "")).lower()
                w = row.get("weight")
                s = row.get("shares")
                if pd.notna(w) and pd.notna(s) and fc and sym:
                    idx.setdefault(fc, {}).setdefault(sym, []).append((date_str, float(w), float(s)))
                    total_rows += 1
        except Exception as e:
            logger.warning("  skip index %s: %s", d.name, e)
    logger.info("Index built: %d fund_codes, %d entries from %d OK rows",
                len(idx), total_rows, total_rows)
    return idx


def closest_date_idx(dates: list[tuple[str, float, float]], target: str) -> tuple:
    target_dt = datetime.strptime(target, "%Y-%m-%d")
    best_w, best_s, best_dist = None, None, None
    for dt_str, w, s in dates:
        dt = datetime.strptime(dt_str, "%Y-%m-%d")
        dist = abs((dt - target_dt).days)
        if best_dist is None or dist < best_dist:
            best_w, best_s, best_dist = w, s, dist
    return best_w, best_s


def fix_via_lookup(parts: list[Path], null_dates: set[str],
                   idx: dict) -> tuple[int, int]:
    total_filled = 0
    fixed_partitions = 0
    for d in parts:
        date_str = d.name.replace("date=", "")
        if date_str not in null_dates:
            continue
        try:
            pf = pq.ParquetFile(str(d / "data.parquet"))
            tbl = pf.read()
            df = tbl.to_pandas()
            if "weight" not in df.columns or df["weight"].notna().all():
                continue
            null_mask = df["weight"].isna()
            if not null_mask.any():
                continue
            n_filled = 0
            for idx_row in df.index[null_mask]:
                row = df.loc[idx_row]
                fc = str(row.get("fund_code", ""))
                sym = str(row.get("symbol", "")).lower()
                if fc not in idx or sym not in idx[fc]:
                    continue
                w, s = closest_date_idx(idx[fc][sym], date_str)
                if w is not None:
                    df.at[idx_row, "weight"] = w
                    df.at[idx_row, "shares"] = s
                    n_filled += 1
            if n_filled > 0:
                out = pa.Table.from_pandas(df, preserve_index=False)
                pq.write_table(out, str(d / "data.parquet"), compression="snappy")
                total_filled += n_filled
                fixed_partitions += 1
                logger.info("  %s: +%d rows", date_str, n_filled)
        except Exception as e:
            logger.warning("  skip fix %s: %s", d.name, e)
    logger.info("Fixed via lookup: %d rows across %d partitions",
                total_filled, fixed_partitions)
    return total_filled, fixed_partitions


def fix_via_tushare_period(parts: list[Path],
                           partial_dates: set[str]) -> int:
    import tushare as ts
    import os
    dotenv.load_dotenv(Path.cwd() / ".env")
    token = os.environ.get("ANALYSIS_TUSHARE_TOKEN", "")
    if not token:
        logger.warning("No tushare token, skipping period-based fix")
        return 0
    ts.set_token(token)
    pro = ts.pro_api(timeout=30)

    total_filled = 0
    for d in parts:
        date_str = d.name.replace("date=", "")
        if date_str not in partial_dates:
            continue
        period = date_str.replace("-", "")
        try:
            df = pro.fund_portfolio(period=period)
            if df is None or df.empty:
                continue
            pf = pq.ParquetFile(str(d / "data.parquet"))
            tbl = pf.read()
            existing = tbl.to_pandas()
            null_mask = existing["weight"].isna()
            if not null_mask.any():
                continue
            lookup: dict[tuple[str, str], tuple[float, float]] = {}
            for _, row in df.iterrows():
                fc = row.get("ts_code", "")
                sym = row.get("symbol", "").lower()
                w = row.get("stk_mkv_ratio")
                s = row.get("amount")
                if fc and sym and pd.notna(w) and pd.notna(s):
                    lookup[(fc, sym)] = (float(w), float(s))
            n_filled = 0
            for idx_row in existing.index[null_mask]:
                row = existing.loc[idx_row]
                key = (str(row["fund_code"]), str(row["symbol"]).lower())
                if key in lookup:
                    w, s = lookup[key]
                    existing.at[idx_row, "weight"] = w
                    existing.at[idx_row, "shares"] = s
                    n_filled += 1
            if n_filled > 0:
                out = pa.Table.from_pandas(existing, preserve_index=False)
                pq.write_table(out, str(d / "data.parquet"), compression="snappy")
                total_filled += n_filled
                logger.info("  %s: +%d rows from tushare", date_str, n_filled)
            time.sleep(0.5)
        except Exception as e:
            logger.warning("  error for %s: %s", period, e)
    logger.info("Fixed via tushare: %d rows", total_filled)
    return total_filled


def main():
    pf_dir = DATA_DIR / "fund_portfolio"
    if not pf_dir.exists():
        logger.error("fund_portfolio not found: %s", pf_dir)
        return

    parts = sorted([d for d in pf_dir.iterdir() if d.is_dir()],
                   key=lambda p: p.name)
    logger.info("Partitions: %d", len(parts))

    ok_dates, partial_dates, full_dates = get_null_status(parts)
    logger.info("OK: %d, Partial: %d, Full: %d",
                len(ok_dates), len(partial_dates), len(full_dates))

    # Stage 1: Cross-partition lookup
    logger.info("Building index from %d OK partitions...", len(ok_dates))
    idx = build_index_from_ok(parts, set(ok_dates))
    null_for_lookup = set(partial_dates) | set(full_dates)
    logger.info("Stage 1: Looking up %d partitions...", len(null_for_lookup))
    n1, _ = fix_via_lookup(parts, null_for_lookup, idx)

    # Re-scan
    ok_dates2, partial_dates2, full_dates2 = get_null_status(parts)
    logger.info("After lookup: OK=%d Partial=%d Full=%d",
                len(ok_dates2), len(partial_dates2), len(full_dates2))

    # Stage 2: Period-based download for remaining partial
    remaining = set(partial_dates2)
    logger.info("Stage 2: Tushare for %d partial partitions...", len(remaining))
    n2 = fix_via_tushare_period(parts, remaining)

    total = n1 + n2
    logger.info("=" * 50)
    logger.info("TOTAL fixed: %d rows", total)

    # Final scan
    total_rows = 0
    null_weight = 0
    for d in sorted(pf_dir.iterdir()):
        try:
            tbl = pq.ParquetFile(str(d / "data.parquet")).read()
            n = len(tbl)
            total_rows += n
            wc = tbl.column("weight").null_count or 0
            null_weight += wc
        except:
            pass
    pct = null_weight / total_rows * 100 if total_rows else 0
    logger.info("Final null weight: %d/%d = %.1f%%", null_weight, total_rows, pct)


if __name__ == "__main__":
    main()
