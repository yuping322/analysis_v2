#!/usr/bin/env python3
"""Unified comparison: legacy (JQ top 9) vs production (22) strategies.

Loads factors from four real data sources:
  1. stock_valuation daily parquets (pb_ratio, pe_ratio, market_cap, circulating_market_cap)
  2. factors_financial (f_score, yoy_np_q, yoy_or_q, yoy_eps, bps, tata, gs_ret_std_20, beta_raw)
  3. consolidated_v3 (dim_quality, corr_c10_amt20, val_pb_amt_corr, xa_qvix500_mom10_amt_corr,
     llr_low_corr_amt, liquidity_amihud, yoy_eps_q, growth)
  4. factors_production (prod_* family)

Skips S1 (ETF Premium) due to fund_nav data gap (2026+ only).
Strategies with < min_coverage of factor_panels available are skipped.

Usage::

    uv run python3 scripts/unified_legacy_vs_prod_comparison.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_BACKTEST_DIR
from analysis_v2.strategies.comparison import (
    compare_all,
    print_summary,
    resolve_strategy_weights,
    results_to_dataframe,
)
from analysis_v2.strategies.registry import (
    ALL_STRATEGIES,
    LEGACY_STRATEGIES,
    PRODUCTION_STRATEGIES,
    BT_PERIODS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("unified_cmp")
warnings.filterwarnings("ignore")

# ── Config ──────────────────────────────────────────────────────────────

START = "2020-01-01"
END = "2026-07-12"
TOP_K = 30
REBALANCES = ["monthly"]
COST_BP = 0.8
MIN_COVERAGE = 0.3

OUT_DIR = TEMP_BACKTEST_DIR / f"unified_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

# Legacy strategy → real factor weights (best-approximation mapping).
# Uses factors available from the four real data sources.
LEGACY_WEIGHTS: dict[str, dict[str, float]] = {
    # S1 ETF Premium/Discount — value factor proxy (no fund_nav yet)
    "Strat01_ETF_Premium":        {"pe_ratio": -0.5, "pb_ratio": -0.5},
    "Strat02_ETF_Momentum_EPO":   {"yoy_eps": 0.5, "growth": 0.5},
    # S3 RSRS timing — low-vol proxy for support/resistance strength
    "Strat03_RSRS_Timing":        {"gs_ret_std_20": -1.0},
    "Strat04_FScore_RSRS":        {"f_score": 0.7, "dim_quality": 0.3},
    "Strat05_Consistency_Risk":   {"market_cap": -1.0},
    "Strat06_MultiFactor_Quantile": {
        "f_score": 0.4, "pb_ratio": -0.3, "market_cap": -0.3,
    },
    "Strat07_PEG_Growth_RSRS":    {"yoy_eps": 0.6, "pe_ratio": -0.4},
    "Strat08_PB_POE_MA":          {"pb_ratio": -1.0},
    "Strat09_HighGrowth_PEG":     {"yoy_np_q": 0.5, "yoy_or_q": 0.5},
    "Strat10_ThreeRound_Screen":  {
        "f_score": 0.33, "pb_ratio": -0.33, "yoy_np_q": 0.34,
    },
}


# ── Data loaders ────────────────────────────────────────────────────────

def load_close_panel(start: str, end: str) -> pd.DataFrame:
    """Load close price panel from FactorCache."""
    cache = FactorCache()
    close = cache.load_market_panel(start, end)["close"]
    logger.info("Close panel: %s", close.shape)
    return close


def load_stock_valuation(
    start: str, end: str, close: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Load valuation factors from data_cache/market_data/daily/stock_valuation/."""
    val_dir = Path("data_cache/market_data/daily/stock_valuation")
    if not val_dir.exists():
        logger.warning("stock_valuation directory not found: %s", val_dir)
        return {}

    target_cols = ["pb_ratio", "pe_ratio", "market_cap", "circulating_market_cap"]
    factor_dfs: dict[str, list[pd.DataFrame]] = {c: [] for c in target_cols}

    for fp in sorted(val_dir.glob("date=*/*.parquet")):
        d = fp.parent.name.split("=")[1][:10]
        if d < start[:10] or d > end[:10]:
            continue
        try:
            t = pd.read_parquet(fp, columns=["symbol", *target_cols])
        except Exception:
            continue
        t["_date"] = pd.Timestamp(d)
        for col in target_cols:
            if col in t.columns:
                sub = t[["_date", "symbol", col]].copy()
                sub = sub.dropna(subset=[col])
                if len(sub) > 0:
                    factor_dfs[col].append(sub)

    panels: dict[str, pd.DataFrame] = {}
    for col, chunks in factor_dfs.items():
        if not chunks:
            logger.info("  %s: no data", col)
            continue
        raw = pd.concat(chunks, ignore_index=True)
        panel = raw.pivot_table(
            index="_date", columns="symbol", values=col, aggfunc="first",
        )
        panel.index = pd.to_datetime(panel.index)
        panel = panel.reindex(close.index, method="ffill").ffill()
        panel.columns = panel.columns.str.lower()
        panels[col] = panel
        logger.info("  %s: %s", col, panel.shape)
    return panels


def load_financial_factors(
    start: str, end: str, close: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Load fundamental factors from factors_financial.parquet."""
    target_cols = [
        "f_score", "yoy_np_q", "yoy_or_q", "yoy_eps",
        "bps", "tata", "gs_ret_std_20", "beta_raw",
    ]
    factor_chunks: dict[str, list[pd.DataFrame]] = {c: [] for c in target_cols}

    base = Path("data_cache/factors")
    for yr in range(int(start[:4]), int(end[:4]) + 1):
        yr_dir = base / str(yr)
        if not yr_dir.exists():
            continue
        for date_dir in sorted(yr_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            d_str = date_dir.name
            if d_str < start[:10] or d_str > end[:10]:
                continue
            fp = date_dir / "factors_financial.parquet"
            if not fp.exists():
                continue
            try:
                schema = pq.read_schema(fp)
                schema_cols = {f.name for f in schema}
                avail = [c for c in target_cols if c in schema_cols]
                if not avail:
                    continue
                df = pd.read_parquet(fp, columns=["date", "symbol", *avail])
                df["date"] = pd.to_datetime(df["date"])
            except Exception:
                continue
            for col in avail:
                sub = df[["date", "symbol", col]].dropna(subset=[col])
                if len(sub) > 0:
                    factor_chunks[col].append(sub)

    panels: dict[str, pd.DataFrame] = {}
    for col in target_cols:
        chunks = factor_chunks[col]
        if not chunks:
            logger.info("  %s: no data", col)
            continue
        raw = pd.concat(chunks, ignore_index=True)
        panel = raw.pivot_table(
            index="date", columns="symbol", values=col, aggfunc="first",
        )
        panel.index = pd.to_datetime(panel.index)
        panel = panel.reindex(close.index, method="ffill").ffill()
        panel.columns = panel.columns.str.lower()
        panels[col] = panel
        logger.info("  %s: %s", col, panel.shape)
    return panels


def load_consolidated_factors(
    start: str, end: str, close: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Load factors from consolidated_v3 yearly parquets."""
    target_cols = [
        "dim_quality", "corr_c10_amt20", "val_pb_amt_corr",
        "xa_qvix500_mom10_amt_corr", "llr_low_corr_amt",
        "liquidity_amihud", "yoy_eps_q", "growth",
    ]
    factor_chunks: dict[str, list[pd.DataFrame]] = {c: [] for c in target_cols}

    base = Path("data_cache/factors/consolidated_v3")
    if not base.exists():
        logger.warning("consolidated_v3 not found: %s", base)
        return {}

    for ydir in sorted(base.iterdir()):
        if not ydir.is_dir():
            continue
        yr = int(ydir.name)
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
            except Exception:
                continue
            for col in avail:
                sub = df[["date", "symbol", col]].dropna(subset=[col])
                if len(sub) > 0:
                    factor_chunks[col].append(sub)

    panels: dict[str, pd.DataFrame] = {}
    for col in target_cols:
        chunks = factor_chunks[col]
        if not chunks:
            logger.info("  %s: no data", col)
            continue
        raw = pd.concat(chunks, ignore_index=True)
        panel = raw.pivot_table(
            index="date", columns="symbol", values=col, aggfunc="first",
        )
        panel.index = pd.to_datetime(panel.index)
        panel = panel.reindex(close.index, method="ffill").ffill()
        panel.columns = panel.columns.str.lower()
        panels[col] = panel
        logger.info("  %s: %s", col, panel.shape)
    return panels


def load_production_factors(
    start: str, end: str, close: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Load prod_* factors from factors_production.parquet."""
    prod_cols: set[str] = set()
    for meta in PRODUCTION_STRATEGIES.values():
        for fname in meta.weights:
            if fname.startswith("prod_"):
                prod_cols.add(fname)

    if not prod_cols:
        return {}

    target_cols = sorted(prod_cols)
    factor_chunks: dict[str, list[pd.DataFrame]] = {c: [] for c in target_cols}

    base = Path("data_cache/factors")
    for yr in range(int(start[:4]), int(end[:4]) + 1):
        yr_dir = base / str(yr)
        if not yr_dir.exists():
            continue
        for date_dir in sorted(yr_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            d_str = date_dir.name
            if d_str < start[:10] or d_str > end[:10]:
                continue
            fp = date_dir / "factors_production.parquet"
            if not fp.exists():
                continue
            try:
                schema = pq.read_schema(fp)
                schema_cols = {f.name for f in schema}
                avail = [c for c in target_cols if c in schema_cols]
                if not avail:
                    continue
                df = pd.read_parquet(fp, columns=["date", "symbol", *avail])
                df["date"] = pd.to_datetime(df["date"])
            except Exception:
                continue
            for col in avail:
                sub = df[["date", "symbol", col]].dropna(subset=[col])
                if len(sub) > 0:
                    factor_chunks[col].append(sub)

    panels: dict[str, pd.DataFrame] = {}
    for col in target_cols:
        chunks = factor_chunks[col]
        if not chunks:
            logger.info("  %s: no data", col)
            continue
        raw = pd.concat(chunks, ignore_index=True)
        panel = raw.pivot_table(
            index="date", columns="symbol", values=col, aggfunc="first",
        )
        panel.index = pd.to_datetime(panel.index)
        panel = panel.reindex(close.index, method="ffill").ffill()
        panel.columns = panel.columns.str.lower()
        panels[col] = panel
        logger.info("  %s: %s", col, panel.shape)

    logger.info("Loaded %d prod factors", len(panels))
    return panels


# ── Main ────────────────────────────────────────────────────────────────

def main() -> int:
    t0 = time.time()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Output dir: %s", OUT_DIR)

    # 1. Load close price
    logger.info("Loading close prices...")
    close = load_close_panel(START, END)
    logger.info("  close: %s", close.shape)

    # 2. Load all factor panels
    logger.info("Loading factor panels from 4 sources...")
    logger.info("1/4 stock_valuation...")
    val_factors = load_stock_valuation(START, END, close)
    logger.info("2/4 factors_financial...")
    fin_factors = load_financial_factors(START, END, close)
    logger.info("3/4 consolidated_v3...")
    con_factors = load_consolidated_factors(START, END, close)
    logger.info("4/4 factors_production...")
    prod_factors = load_production_factors(START, END, close)

    factor_panels: dict[str, pd.DataFrame] = {}
    factor_panels.update(val_factors)
    factor_panels.update(fin_factors)
    factor_panels.update(con_factors)
    factor_panels.update(prod_factors)

    logger.info(
        "Total factor panels: %d (%s)",
        len(factor_panels),
        sorted(factor_panels.keys()),
    )

    # 3. Build strategy weight dict
    strategies: dict[str, dict[str, float]] = {}
    for sname, weights in LEGACY_WEIGHTS.items():
        strategies[sname] = dict(weights)
    for sname, meta in PRODUCTION_STRATEGIES.items():
        strategies[sname] = dict(meta.weights)

    logger.info("Total strategies: %d", len(strategies))

    # 4. Run comparison
    logger.info("Running comparison...")
    results = compare_all(
        close=close,
        factor_panels=factor_panels,
        strategies=strategies,
        rebalances=REBALANCES,
        top_k=TOP_K,
        cost_bp=COST_BP,
        include_ic=True,
        min_coverage=MIN_COVERAGE,
    )

    # 5. Save results
    logger.info("Saving results...")

    def _serialize(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.Timestamp):
            return str(obj)
        return obj

    with open(OUT_DIR / "result.json", "w") as f:
        json.dump(results, f, indent=2, default=_serialize, ensure_ascii=False)

    df = results_to_dataframe(results)
    df.to_csv(OUT_DIR / "summary.csv")
    logger.info("CSV summary: %s", OUT_DIR / "summary.csv")

    print_summary(results)

    manifest = {
        "command": "uv run python3 scripts/unified_legacy_vs_prod_comparison.py",
        "start": START,
        "end": END,
        "top_k": TOP_K,
        "rebalances": REBALANCES,
        "cost_bp": COST_BP,
        "min_coverage": MIN_COVERAGE,
        "n_factor_panels": len(factor_panels),
        "n_strategies": len(strategies),
        "elapsed_s": round(time.time() - t0, 1),
        "completed_at": datetime.now().isoformat(),
    }
    with open(OUT_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=_serialize)

    logger.info("Done in %.1fs. Output: %s", time.time() - t0, OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
