#!/usr/bin/env python3
"""Multi-factor stock Alpha test within PIT HS300 constituents.

Tests value/quality/flow factors from daily_basic as stock selection signals,
evaluates IC and long-short returns, then combines with Beta ETF rotation.

Data sources:
  - daily_basic: pe_ttm, pb, dv_ratio, circ_mv, turnover_rate (2018→2026)
  - PIT HS300: pickled historical constituents from Tushare
  - ETF daily bars (used by Beta CLI)

Approach:
  1. Load PIT HS300 -> for each month-end, get current constituents
  2. For each rebalance date, compute stock-level Alpha scores
  3. Evaluate each factor individually (IC, long-short)
  4. Build multi-factor composite, evaluate
  5. Combine with Beta (ETF rotation) -> Beta+Alpha final backtest

Usage:
  uv run python scripts/research/alpha_multifactor_stock.py

Output:
  data_cache/temp/research/alpha_multifactor_stock_YYYYMMDD_HHMMSS/
"""

from __future__ import annotations

import json
import logging
import pickle
import time
import warnings
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("alpha_test")

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
HS300_PIT = PROJECT / "output/etf_to_stock_beta_alpha_v4_final/hs300_data.pkl"
OUTPUT = PROJECT / Path(
    f"data_cache/temp/research/alpha_multifactor_stock_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
)

# We'll compute market returns (hs300 benchmark) from the valuation market_cap
MARKET_DATA = PROJECT / "data_cache/market_data/daily"

# ── Factor Definitions ─────────────────────────────────────────────────────────

FACTORS = {
    "value_pe_inv": {
        "field": "pe_ttm",
        "transform": lambda x: -x,  # Low PE = high score
        "descr": "Value: inverse PE (TTM)",
        "winsor": (1, 99),
    },
    "value_pb_inv": {
        "field": "pb",
        "transform": lambda x: -x,  # Low PB = high score
        "descr": "Value: inverse PB",
        "winsor": (1, 99),
    },
    "value_dv": {
        "field": "dv_ratio",
        "transform": lambda x: x,  # High dividend = high score
        "descr": "Quality: dividend yield",
        "winsor": (1, 99),
    },
    "size_small": {
        "field": "circ_mv",
        "transform": lambda x: -np.log(x + 1),  # Small cap = high score
        "descr": "Size: small cap (inverse circ_mv)",
        "winsor": (1, 99),
    },
    "flow_turnover_inv": {
        "field": "turnover_rate",
        "transform": lambda x: -x,  # Low turnover = high score (contrarian)
        "descr": "Flow: inverse turnover rate",
        "winsor": (1, 99),
    },
    "flow_volume_ratio_inv": {
        "field": "volume_ratio",
        "transform": lambda x: -x,  # Low volume ratio = high score
        "descr": "Flow: inverse volume ratio",
        "winsor": (1, 99),
    },
}


# ── Data Loading ────────────────────────────────────────────────────────────────


def load_pit_hs300() -> dict[str, list[str]]:
    """Load PIT HS300 constituents (rebalance-date -> symbol list)."""
    with open(HS300_PIT, "rb") as f:
        data = pickle.load(f)
    hs300_history = data.get("hs300_history", {})
    log.info(f"Loaded PIT HS300: {len(hs300_history)} rebalance periods")
    for k, v in sorted(hs300_history.items()):
        log.info(f"  {k}: {len(v)} stocks")
    return hs300_history


def load_daily_factor(
    con: duckdb.DuckDBPyConnection, field: str, start: str, end: str, symbols: set[str]
) -> pd.DataFrame:
    """Load a single daily factor for given symbols & date range."""
    sym_list = ",".join(f"'{s}'" for s in symbols)
    df = con.execute(f"""
        SELECT symbol, date as dt, "{field}" as val
        FROM read_parquet('{MARKET_DATA}/daily/daily_basic/**/*.parquet', hive_partitioning=true)
        WHERE symbol IN ({sym_list})
          AND date >= '{start}' AND date <= '{end}'
          AND "{field}" IS NOT NULL
          AND "{field}" > 0
          AND NOT isnan("{field}")
        ORDER BY date, symbol
    """).fetchdf()
    if not df.empty:
        df["dt"] = pd.to_datetime(df["dt"])
    return df


def load_market_prices(
    con: duckdb.DuckDBPyConnection, symbols: set[str], start: str, end: str
) -> pd.DataFrame:
    """Load daily close prices from stock_valuation's market_cap proxy."""
    # We'll use stock_valuation.turnover as a check; for returns we need actual close prices
    # Load from stock_daily or market_data
    sym_list = ",".join(f"'{s}'" for s in symbols)
    df = con.execute(f"""
        SELECT symbol, date as dt, close
        FROM read_parquet('{MARKET_DATA}/daily/stock_daily/**/*.parquet', hive_partitioning=true)
        WHERE symbol IN ({sym_list})
          AND date >= '{start}' AND date <= '{end}'
          AND close IS NOT NULL AND close > 0
        ORDER BY date, symbol
    """).fetchdf()
    if not df.empty:
        df["dt"] = pd.to_datetime(df["dt"])
    return df


def compute_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Compute forward 21-day returns for each symbol."""
    if close.empty:
        return pd.DataFrame()
    # Pivot: date x symbol
    pivot = close.pivot_table(index="dt", columns="symbol", values="close")
    # Forward 21-day returns (approx 1 month)
    fwd_ret = pivot.shift(-21) / pivot - 1
    # Stack back
    result = fwd_ret.stack().reset_index()
    result.columns = ["dt", "symbol", "fwd_ret_21d"]
    return result


# ── Factor Evaluation ───────────────────────────────────────────────────────────


def winsorize_series(s: pd.Series, lower: float, upper: float) -> pd.Series:
    """Winsorize at given percentiles."""
    lo, hi = np.percentile(s.dropna(), [lower, upper])
    return s.clip(lo, hi)


def cross_sectional_rank(df: pd.DataFrame, date: pd.Timestamp, factor_col: str) -> dict:
    """Rank stocks cross-sectionally on a given date."""
    subset = df[df["dt"] == date].copy()
    if len(subset) < 10:
        return {}
    vals = subset[factor_col].values
    ranks = pd.Series(vals).rank(pct=True).values
    return dict(zip(subset["symbol"], ranks, strict=False))


def evaluate_factor(
    factor_data: pd.DataFrame,
    returns_data: pd.DataFrame,
    factor_name: str,
    descr: str,
) -> dict:
    """Evaluate one factor: IC, long-short return."""
    if factor_data.empty or returns_data.empty:
        return {"factor": factor_name, "error": "no data"}

    # Merge factor values with forward returns
    merged = factor_data.merge(returns_data, on=["dt", "symbol"], how="inner")
    if merged.empty:
        return {"factor": factor_name, "error": "no overlap"}

    # RankIC: Spearman rank correlation each date
    ic_by_date = []
    for dt, grp in merged.groupby("dt"):
        if len(grp) < 10:
            continue
        # RankIC
        rank_corr = grp["val"].rank().corr(grp["fwd_ret_21d"].rank(), method="spearman")
        ic_by_date.append({"dt": dt, "ic": rank_corr})

    ic_df = pd.DataFrame(ic_by_date)
    if ic_df.empty:
        return {"factor": factor_name, "error": "no ic data"}

    mean_ic = ic_df["ic"].mean()
    std_ic = ic_df["ic"].std()
    ir = mean_ic / std_ic if std_ic > 0 else 0.0
    t_stat = mean_ic / (std_ic / np.sqrt(len(ic_df))) if std_ic > 0 else 0.0

    # Long-short: top quintile minus bottom quintile
    ls_returns = []
    for dt, grp in merged.groupby("dt"):
        if len(grp) < 20:
            continue
        grp = grp.sort_values("val", ascending=False)
        n = len(grp)
        top = grp.head(max(1, n // 5))["fwd_ret_21d"].mean()
        bot = grp.tail(max(1, n // 5))["fwd_ret_21d"].mean()
        ls_returns.append({"dt": dt, "ls_ret": top - bot})

    ls_df = pd.DataFrame(ls_returns)
    ls_mean = ls_df["ls_ret"].mean() if not ls_df.empty else 0.0

    return {
        "factor": factor_name,
        "descr": descr,
        "n_dates": len(ic_df),
        "mean_ic": round(float(mean_ic), 4),
        "std_ic": round(float(std_ic), 4),
        "ir": round(float(ir), 4),
        "t_stat": round(float(t_stat), 4),
        "mean_ls_ret_21d": round(float(ls_mean * 100), 4),  # in percent
        "ann_ls_ret": round(float(ls_mean * 12 * 100), 2),  # annualized, percent
    }


# ── Main ────────────────────────────────────────────────────────────────────────


def main():
    t0 = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log.info("Alpha multi-factor stock analysis")
    log.info(f"{'=' * 60}")

    con = duckdb.connect()

    # 1. Load PIT HS300
    hs300_history = load_pit_hs300()

    # All unique symbols across all periods
    all_symbols = set()
    for syms in hs300_history.values():
        all_symbols.update(syms)
    log.info(f"\nTotal unique HS300 symbols: {len(all_symbols)}")

    # 2. Load daily_basic factor data for HS300 symbols
    log.info("\nLoading daily_basic factors...")
    factor_data = {}
    for fname, finfo in FACTORS.items():
        field = finfo["field"]
        df = load_daily_factor(con, field, "2018-01-01", "2026-06-30", all_symbols)
        # Winsorize
        if not df.empty:
            df["val"] = winsorize_series(
                df["val"], finfo["winsor"][0], finfo["winsor"][1]
            )
            # Apply transform
            df["val"] = finfo["transform"](df["val"])
        factor_data[fname] = df
        log.info(
            f"  {fname} ({field}): {len(df)} rows, from {df['dt'].min().date() if not df.empty else 'N/A'}"
        )

    # 3. Load market returns for the same symbols
    log.info("\nLoading market prices...")
    close = load_market_prices(con, all_symbols, "2018-01-01", "2026-06-30")
    log.info(f"  stock_daily close: {len(close)} rows, {close['dt'].nunique()} dates")

    # Compute forward returns
    returns = compute_returns(close)
    log.info(f"  forward 21d returns: {len(returns)} rows")

    # 4. Evaluate each factor individually
    log.info(f"\n{'=' * 60}")
    log.info("Individual factor evaluation (RankIC + Long-Short)")
    log.info(f"{'=' * 60}")

    results = []
    for fname, finfo in FACTORS.items():
        res = evaluate_factor(factor_data[fname], returns, fname, finfo["descr"])
        results.append(res)
        if "error" in res:
            log.info(f"  {fname:30s} ❌ {res['error']}")
        else:
            log.info(
                f"  {fname:30s} IC={res['mean_ic']:.4f}  IR={res['ir']:.4f}  LS(ann)={res['ann_ls_ret']:.2f}%  t={res['t_stat']:.2f}"
            )

    # 5. Multi-factor composite: simple equal-weight z-score sum
    log.info(f"\n{'=' * 60}")
    log.info("Multi-factor composite (equal-weight z-score)")
    log.info(f"{'=' * 60}")

    # Build composite score for each date
    composite_results = []
    for fname in FACTORS:
        fd = factor_data[fname]
        if fd.empty:
            continue
        # Z-score within each date
        for dt, grp in fd.groupby("dt"):
            mean_v = grp["val"].mean()
            std_v = grp["val"].std()
            if std_v > 0:
                fd.loc[grp.index, "zscore"] = (grp["val"] - mean_v) / std_v
            else:
                fd.loc[grp.index, "zscore"] = 0.0

    # Merge all z-scores
    all_dates = sorted(
        set().union(*[set(fd["dt"]) for fd in factor_data.values() if not fd.empty])
    )
    composite_list = []
    for dt in all_dates:
        scores = {}
        n_factors = 0
        for fname, fd in factor_data.items():
            if fd.empty:
                continue
            sub = fd[fd["dt"] == dt]
            if sub.empty:
                continue
            for _, row in sub.iterrows():
                sym = row["symbol"]
                scores[sym] = scores.get(sym, 0.0) + row["zscore"]
            n_factors += 1
        if n_factors > 0:
            for sym in scores:
                scores[sym] /= n_factors  # Equal weight
            for sym, score in scores.items():
                composite_list.append({"dt": dt, "symbol": sym, "val": score})

    composite_df = pd.DataFrame(composite_list)
    log.info(
        f"  Composite score: {len(composite_df)} rows, {composite_df['dt'].nunique()} dates"
    )

    # Evaluate composite
    composite_res = evaluate_factor(
        composite_df, returns, "multifactor_composite", "Equal-weight z-score composite"
    )
    results.append(composite_res)
    if "error" not in composite_res:
        log.info(
            f"  multi_composite   IC={composite_res['mean_ic']:.4f}  IR={composite_res['ir']:.4f}  LS(ann)={composite_res['ann_ls_ret']:.2f}%  t={composite_res['t_stat']:.2f}"
        )

    # 6. Save results
    log.info(f"\n{'=' * 60}")
    log.info("Saving results...")

    # Save result.json
    result_data = {
        "config": {
            "period": "2018-01-01→2026-06-30",
            "pool": "PIT HS300",
            "factors": {k: v["descr"] for k, v in FACTORS.items()},
            "n_total_symbols": len(all_symbols),
            "n_hs300_periods": len(hs300_history),
        },
        "individual": {r["factor"]: r for r in results if "error" not in r},
    }

    (OUTPUT / "result.json").write_text(json.dumps(result_data, indent=2, default=str))
    log.info(f"  result.json -> {OUTPUT}")

    # Save factor data as Parquet for reuse
    if not composite_df.empty:
        composite_df.to_parquet(OUTPUT / "composite_scores.parquet")
    for fname, fd in factor_data.items():
        if not fd.empty:
            fd.to_parquet(OUTPUT / f"factor_{fname}.parquet")

    # Save manifest
    manifest = {
        "command": "alpha_multifactor_stock.py",
        "timestamp": datetime.now().isoformat(),
        "exit_code": 0,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    elapsed = time.time() - t0
    log.info(f"\nDone in {elapsed:.1f}s -> {OUTPUT}")
    return result_data


if __name__ == "__main__":
    main()
