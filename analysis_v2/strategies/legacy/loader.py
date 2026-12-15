"""Factor loaders for unified legacy/production strategy comparison.

Loads wide factor panels (date x symbol) from 4 sources:
  1. stock_valuation daily parquets (pb_ratio, pe_ratio, market_cap, etc.)
  2. factors_financial.parquet (f_score, yoy_np_q, yoy_or_q, yoy_eps, bps, tata, gs_ret_std_20, beta_raw)
  3. consolidated_v3 yearly parquets (dim_quality, corr_c10_amt20, growth, etc.)
  4. factors_production.parquet (prod_* family)

Public API:
    load_close_panel(start, end) -> DataFrame
    load_all_factors(start, end) -> tuple[DataFrame, dict[name, DataFrame]]

Usage::

    from analysis_v2.strategies.legacy.loader import load_all_factors
    close, panels = load_all_factors("2020-01-01", "2026-07-12")
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core import FactorCache

logger = logging.getLogger(__name__)

_VAL_COLS = ["pb_ratio", "pe_ratio", "market_cap", "circulating_market_cap"]
_FIN_COLS = [
    "f_score",
    "yoy_np_q",
    "yoy_or_q",
    "yoy_eps",
    "bps",
    "tata",
    "gs_ret_std_20",
    "beta_raw",
]
_CON_COLS = [
    "dim_quality",
    "corr_c10_amt20",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
    "llr_low_corr_amt",
    "liquidity_amihud",
    "yoy_eps_q",
    "growth",
]


def load_close_panel(start: str, end: str) -> pd.DataFrame:
    """Load close price panel from FactorCache (symbols lowercased)."""
    cache = FactorCache()
    close = cache.load_market_panel(start, end)["close"]
    close.columns = close.columns.str.lower()
    logger.info("Close panel: %s", close.shape)
    return close


def _pivot_wide(rows: list, date_col: str, close: pd.DataFrame) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    raw = pd.concat(rows, ignore_index=True)
    value_col = [c for c in raw.columns if c not in (date_col, "symbol")][0]
    panel = raw.pivot_table(
        index=date_col,
        columns="symbol",
        values=value_col,
        aggfunc="first",
    )
    panel.index = pd.to_datetime(panel.index)
    panel = panel.reindex(close.index, method="ffill").ffill()
    panel.columns = panel.columns.str.lower()
    return panel


def load_stock_valuation(
    start: str,
    end: str,
    close: pd.DataFrame,
) -> dict:
    """Load valuation factors from data_cache/market_data/daily/stock_valuation/."""
    from analysis_v2.core.config import MARKET_DATA_DIR

    val_dir = MARKET_DATA_DIR / "daily" / "stock_valuation"
    if not val_dir.exists():
        logger.warning("stock_valuation directory not found: %s", val_dir)
        return {}

    factor_dfs: dict = {c: [] for c in _VAL_COLS}

    for fp in sorted(f for f in val_dir.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")):
        try:
            t = pd.read_parquet(fp)
            if "date" not in t.columns or "symbol" not in t.columns:
                continue
            t["_date"] = pd.to_datetime(t["date"])
            t = t[(t["_date"] >= pd.Timestamp(start[:10])) & (t["_date"] <= pd.Timestamp(end[:10]))]
            if t.empty:
                continue
            for col in _VAL_COLS:
                if col in t.columns:
                    sub = t[["_date", "symbol", col]].dropna(subset=[col]).copy()
                    if len(sub) > 0:
                        factor_dfs[col].append(sub)
        except Exception:
            continue

    for fp in sorted(val_dir.glob("date=*/*.parquet")):
        d = fp.parent.name.split("=")[1][:10]
        if d < start[:10] or d > end[:10]:
            continue
        try:
            t = pd.read_parquet(fp, columns=["symbol", *_VAL_COLS])
        except Exception:
            continue
        t["_date"] = pd.Timestamp(d)
        for col in _VAL_COLS:
            if col in t.columns:
                sub = t[["_date", "symbol", col]].copy()
                sub = sub.dropna(subset=[col])
                if len(sub) > 0:
                    factor_dfs[col].append(sub)

    panels: dict = {}
    for col, chunks in factor_dfs.items():
        if not chunks:
            logger.info("  %s: no data", col)
            continue
        panels[col] = _pivot_wide(chunks, "_date", close)
        logger.info("  %s: %s", col, panels[col].shape)
    return panels


def _load_date_partitioned(
    start: str,
    end: str,
    target_cols: list,
    base: Path,
) -> dict:
    """Load date-partitioned parquets under data_cache/factors/YYYY/YYYY-MM-DD/."""
    factor_chunks: dict = {c: [] for c in target_cols}
    if not base.exists():
        logger.warning("base directory not found: %s", base)
        return factor_chunks

    for yr_dir in sorted(base.iterdir()):
        if not yr_dir.is_dir():
            continue
        try:
            yr = int(yr_dir.name)
        except ValueError:
            continue
        if yr < int(start[:4]) - 1 or yr > int(end[:4]):
            continue
        for date_dir in sorted(yr_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            d = date_dir.name
            if d < start[:10] or d > end[:10]:
                continue
            for fp in sorted(date_dir.glob("*.parquet")):
                try:
                    schema = pq.read_schema(fp)
                    schema_cols = {f.name for f in schema}
                    avail = [c for c in target_cols if c in schema_cols]
                    if not avail:
                        continue
                    df = pd.read_parquet(fp, columns=["date", "symbol", *avail])
                    df["date"] = pd.to_datetime(df["date"])
                    for col in avail:
                        sub = df[["date", "symbol", col]].dropna(subset=[col])
                        if len(sub) > 0:
                            factor_chunks[col].append(sub)
                except Exception:
                    continue
    return factor_chunks


def _load_yearly_flat(
    start: str,
    end: str,
    target_cols: list,
    base: Path,
) -> dict:
    """Load yearly flat parquets under data_cache/factors/<source>/YYYY/*.parquet."""
    factor_chunks: dict = {c: [] for c in target_cols}
    if not base.exists():
        logger.warning("base directory not found: %s", base)
        return factor_chunks

    for ydir in sorted(base.iterdir()):
        if not ydir.is_dir():
            continue
        try:
            yr = int(ydir.name)
        except ValueError:
            continue
        if yr < int(start[:4]) - 1 or yr > int(end[:4]):
            continue
        for fp in sorted(ydir.glob("*.parquet")):
            try:
                schema = pq.read_schema(fp)
                schema_cols = {f.name for f in schema}
                avail = [c for c in target_cols if c in schema_cols]
                if not avail:
                    continue
                df = pd.read_parquet(fp, columns=["date", "symbol", *avail])
                df["date"] = pd.to_datetime(df["date"])
                df = df[(df["date"] >= start) & (df["date"] <= end)]
                for col in avail:
                    sub = df[["date", "symbol", col]].dropna(subset=[col])
                    if len(sub) > 0:
                        factor_chunks[col].append(sub)
            except Exception:
                continue
    return factor_chunks


def load_financial_factors(
    start: str,
    end: str,
    close: pd.DataFrame,
) -> dict:
    """Load fundamental factors from factors_financial.parquet (date-partitioned)."""
    factor_chunks = _load_date_partitioned(
        start,
        end,
        _FIN_COLS,
        Path("data_cache/factors"),
    )

    panels: dict = {}
    for col, chunks in factor_chunks.items():
        if not chunks:
            logger.info("  %s: no data", col)
            continue
        panels[col] = _pivot_wide(chunks, "date", close)
        logger.info("  %s: %s", col, panels[col].shape)
    return panels


def load_consolidated_factors(
    start: str,
    end: str,
    close: pd.DataFrame,
) -> dict:
    """Load factors from consolidated_v3 yearly parquets."""
    factor_chunks = _load_yearly_flat(
        start,
        end,
        _CON_COLS,
        Path("data_cache/factors/consolidated_v3"),
    )

    panels: dict = {}
    for col, chunks in factor_chunks.items():
        if not chunks:
            logger.info("  %s: no data", col)
            continue
        panels[col] = _pivot_wide(chunks, "date", close)
        logger.info("  %s: %s", col, panels[col].shape)
    return panels


def load_production_factors(
    start: str,
    end: str,
    close: pd.DataFrame,
    prod_cols=None,
) -> dict:
    """Load prod_* factors from factors_production.parquet.

    If prod_cols is None, auto-discovers from PRODUCTION_STRATEGIES weights.
    """
    if prod_cols is None:
        from analysis_v2.strategies.registry import PRODUCTION_STRATEGIES

        prod_cols = sorted(
            {
                fname
                for meta in PRODUCTION_STRATEGIES.values()
                for fname in meta.weights
                if fname.startswith("prod_")
            }
        )

    if not prod_cols:
        return {}

    factor_chunks = _load_date_partitioned(
        start,
        end,
        prod_cols,
        Path("data_cache/factors"),
    )

    panels: dict = {}
    for col, chunks in factor_chunks.items():
        if not chunks:
            logger.info("  %s: no data", col)
            continue
        panels[col] = _pivot_wide(chunks, "date", close)
        logger.info("  %s: %s", col, panels[col].shape)

    logger.info("Loaded %d prod factors", len(panels))
    return panels


def load_all_factors(start: str, end: str):
    """Load close price panel + all 4 source factor panels.

    Returns:
        (close_panel, factor_panels) where factor_panels maps factor name to wide DataFrame.
    """
    close = load_close_panel(start, end)

    panels: dict = {}
    logger.info("1/4 stock_valuation...")
    panels.update(load_stock_valuation(start, end, close))
    logger.info("2/4 factors_financial...")
    panels.update(load_financial_factors(start, end, close))
    logger.info("3/4 consolidated_v3...")
    panels.update(load_consolidated_factors(start, end, close))
    logger.info("4/4 factors_production...")
    panels.update(load_production_factors(start, end, close))

    logger.info("Total factor panels: %d", len(panels))
    return close, panels
