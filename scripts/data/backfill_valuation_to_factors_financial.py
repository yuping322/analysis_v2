"""Backfill valuation factor columns in factors_financial.parquet from stock_valuation.

问题：
  data_cache/factors/<year>/<date>/factors_financial.parquet 中 valuation 类因子
  (pb_ratio/pe_ratio/ps_ratio/natural_log_of_market_cap/cube_of_size/dividend_yield_ratio)
  在 2026-07-02 之后大量日期全 NaN placeholder。原因：factor-batch 流水线在
  financial category 走 PanelContext 慢路径，对 22 天 backfill 卡死，没有写出真值。

修复：
  直接读 data_cache/market_data/daily/stock_valuation/date=*/data.parquet
  (PIT 估值表，tushare 来源), 把 pe_ratio/pb_ratio/ps_ratio/market_cap/dv_ratio/
  dv_ttm 列直接 merge 进 factors_financial.parquet 的 NaN 列。

  derived 列:
    natural_log_of_market_cap = log(market_cap)
    cube_of_size = market_cap ** (1/3)
    non_linear_size = cube_of_size - natural_log_of_market_cap (proxy; 严格定义需要 barra)
    dividend_yield_ratio = dv_ratio / 100 (dv_ratio 是百分数)

用法:
  uv run python3 scripts/data/backfill_valuation_to_factors_financial.py --dry-run
  uv run python3 scripts/data/backfill_valuation_to_factors_financial.py
  uv run python3 scripts/data/backfill_valuation_to_factors_financial.py --start 2026-07-02 --end 2026-07-23
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("backfill_val")

FACTORS_ROOT = Path("data_cache/factors")
STOCK_VAL_ROOT = Path("data_cache/market_data/daily/stock_valuation")

# Direct-mapping: source col in stock_valuation -> target col in factors_financial.parquet
DIRECT_MAP = {
    "pb_ratio": "pb_ratio",
    "pe_ratio": "pe_ratio",
    "ps_ratio": "ps_ratio",
}

# Derived: (target_col, source_col, formula函数)
DERIVED = {
    "natural_log_of_market_cap": ("market_cap", lambda s: np.log(s.where(s > 0))),
    "cube_of_size": ("market_cap", lambda s: np.power(s.where(s > 0), 1.0 / 3.0)),
    "dividend_yield_ratio": ("dv_ttm", lambda s: s / 100.0),  # dv_ttm 是百分数
}


def load_stock_valuation(date_str: str) -> pd.DataFrame | None:
    """读 stock_valuation 表某日的 parquet。返回 indexed by symbol 的 DataFrame。"""
    fp = STOCK_VAL_ROOT / f"date={date_str}" / "data.parquet"
    if not fp.exists():
        return None
    try:
        df = pd.read_parquet(fp)
        if "symbol" not in df.columns:
            return None
        df["symbol"] = df["symbol"].astype(str).str.lower()
        df = df.drop_duplicates(subset="symbol", keep="last")
        return df.set_index("symbol")
    except Exception as e:
        logger.warning("Error reading %s: %s", fp, e)
        return None


def backfill_one_date(date_str: str, dry_run: bool = False) -> tuple[int, int]:
    """Backfill one date's factors_financial.parquet. Returns (cells_filled, total_nan_before)."""
    # Locate factors_financial.parquet
    fp = FACTORS_ROOT / date_str[:4] / date_str / "factors_financial.parquet"
    if not fp.exists():
        logger.debug("%s: no factors_financial.parquet, skip", date_str)
        return (0, 0)

    # Load stock_valuation
    sv = load_stock_valuation(date_str)
    if sv is None:
        logger.debug("%s: no stock_valuation, skip", date_str)
        return (0, 0)

    # Read existing factors_financial.parquet
    try:
        df = pd.read_parquet(fp)
    except Exception as e:
        logger.warning("%s: error reading factors_financial.parquet: %s", date_str, e)
        return (0, 0)

    if "symbol" not in df.columns or "date" not in df.columns:
        return (0, 0)

    # Normalize symbol to lowercase for merge
    df["symbol"] = df["symbol"].astype(str).str.lower()
    # Track NaN counts before fill
    cells_filled = 0
    total_nan_before = 0

    # Direct mapping: fill NaN cells only (don't overwrite existing valid values)
    for src_col, tgt_col in DIRECT_MAP.items():
        if src_col not in sv.columns:
            continue
        if tgt_col not in df.columns:
            # Create the column with NaN
            df[tgt_col] = np.nan
        # Build lookup: symbol -> value
        src_series = sv[src_col]
        # Only fill cells that are currently NaN
        nan_mask = df[tgt_col].isna()
        total_nan_before += int(nan_mask.sum())
        if nan_mask.any():
            # Map symbol -> src value
            lookup = df.loc[nan_mask, "symbol"].map(src_series)
            actually_filled = lookup.notna().sum()
            df.loc[nan_mask, tgt_col] = lookup
            cells_filled += int(actually_filled)

    # Derived mapping
    for tgt_col, (src_col, fn) in DERIVED.items():
        if src_col not in sv.columns:
            continue
        if tgt_col not in df.columns:
            df[tgt_col] = np.nan
        nan_mask = df[tgt_col].isna()
        total_nan_before += int(nan_mask.sum())
        if nan_mask.any():
            src_val = df.loc[nan_mask, "symbol"].map(sv[src_col])
            derived = fn(src_val)
            actually_filled = derived.notna().sum()
            df.loc[nan_mask, tgt_col] = derived
            cells_filled += int(actually_filled)

    if cells_filled == 0:
        return (0, total_nan_before)

    if dry_run:
        logger.info("[dry-run] %s: would fill %d cells", date_str, cells_filled)
        return (cells_filled, total_nan_before)

    # Write back
    try:
        df.to_parquet(fp, index=False)
        logger.info("%s: filled %d cells", date_str, cells_filled)
        return (cells_filled, total_nan_before)
    except Exception as e:
        logger.warning("%s: error writing: %s", date_str, e)
        return (0, total_nan_before)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=None, help="start date YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="end date YYYY-MM-DD")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    s_dt = pd.to_datetime(args.start) if args.start else pd.Timestamp("2000-01-01")
    e_dt = pd.to_datetime(args.end) if args.end else pd.Timestamp("2030-12-31")

    # Find all date dirs in factors cache that fall in [s_dt, e_dt]
    date_dirs: list[str] = []
    for year_dir in sorted(FACTORS_ROOT.iterdir()):
        if not year_dir.is_dir():
            continue
        try:
            int(year_dir.name)
        except ValueError:
            continue
        for d in sorted(year_dir.iterdir()):
            if not d.is_dir():
                continue
            try:
                dt = pd.to_datetime(d.name)
            except Exception:
                continue
            if s_dt <= dt <= e_dt:
                date_dirs.append(d.name)

    if not date_dirs:
        logger.warning("No date dirs found in %s for %s..%s", FACTORS_ROOT, s_dt, e_dt)
        return

    logger.info(
        "Found %d dates to backfill (%s .. %s)",
        len(date_dirs),
        date_dirs[0],
        date_dirs[-1],
    )

    t0 = time.time()
    total_cells = 0
    total_nan_before = 0
    n_success = 0
    n_fail = 0
    for ds in date_dirs:
        try:
            cells, nan_before = backfill_one_date(ds, dry_run=args.dry_run)
            total_cells += cells
            total_nan_before += nan_before
            if cells > 0:
                n_success += 1
            elif nan_before > 0:
                # Had NaN but couldn't fill (no stock_valuation)
                n_fail += 1
        except Exception as e:
            logger.error("%s: unexpected error: %s", ds, e)
            n_fail += 1

    elapsed = time.time() - t0
    logger.info(
        "Done in %.1fs. Filled %d cells (across %d dates). %d dates had NaN but couldn't fill.",
        elapsed,
        total_cells,
        n_success,
        n_fail,
    )


if __name__ == "__main__":
    main()
