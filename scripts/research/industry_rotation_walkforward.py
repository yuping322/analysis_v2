#!/usr/bin/env python3
"""W1: True Walk-Forward Validation for Industry Rotation Strategy.

Replaces the single IS/OOS split with purged expanding-window walk-forward
cross-validation to eliminate data snooping from the original grid search.

Architecture:
  - Loads all data and precomputes factors once (all PIT-safe: rolling window
    only, no forward-looking normalization)
  - 9 windows: expanding train, 6-month test, 5-day purge
  - Per window: grid search on train only -> best params -> test evaluation
  - Outputs: avg_oos_sharpe, stability_score, param_stability, OOS Sharpe by window

Usage:
  uv run python3 scripts/research/industry_rotation_walkforward.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import os
import pandas as pd
import talib  # noqa: F401

# Import functions from the existing research scripts
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent
                       / "docs" / "research" / "industry_rotation_research"))

from industry_multi_factor_ic import (  # type: ignore[import-not-found]
    build_l2_to_l1_mapping,
    compute_davol,
    compute_momentum_sharpe,
    zscore_cross_section,
)

warnings.filterwarnings("ignore")

# ── Config ───────────────────────────────────────────────────────────────────
START = "2020-01-01"
END = "2026-06-30"
COMM = 0.0005
SLIP = 0.001
STAMP = 0.0005
ONE_WAY_COST = COMM + SLIP + STAMP
TWO_WAY_COST = 2 * ONE_WAY_COST
OUT_ROOT = Path("data_cache/temp/research")

# Walk-forward config
N_WINDOWS = 9                # 6-month test windows
TEST_MONTHS = 6
PURGE_DAYS = 5
MIN_TRAIN_YEARS = 2          # Minimum train period before first test window

# Grid search space (locked to one variant: N_eps_dmi)
GRID_PARAMS = [
    {"n_industries": n, "top_k_per_industry": k, "rebal_days": r, "w_eps": w}
    for n in [2, 3, 4, 5]
    for k in [5, 10]
    for r in [10, 20]
    for w in [0.2, 0.3, 0.5]
]
# Total: 4 * 2 * 2 * 3 = 48 combos per window
# ── Pandas-based data loaders (replace DuckDB versions) ────────────────────

def _pd_load_industry_daily(start: str, end: str) -> "pd.DataFrame":
    """Load industry_daily parquet files with pandas (avoids DuckDB schema issues)."""
    DATA_DIR = Path("data_cache/market_data/daily/industry_daily")
    if not DATA_DIR.exists():
        return pd.DataFrame()

    datedirs = sorted(d for d in DATA_DIR.iterdir()
                      if d.is_dir() and d.name.startswith("date="))
    date_strs = [d.name.split("=", 1)[1] for d in datedirs]
    idx_start = next((i for i, ds in enumerate(date_strs) if ds >= start), 0)
    idx_end = next((i for i, ds in enumerate(date_strs) if ds > end), len(datedirs))

    datedirs = datedirs[idx_start:idx_end]
    date_strs = date_strs[idx_start:idx_end]

    if not datedirs:
        return pd.DataFrame()

    COL_NEEDED = ["industry_name", "close", "volume", "amount", "change_pct"]
    frames: list[pd.DataFrame] = []
    for pdir, ds in zip(datedirs, date_strs):
        fpath = pdir / "data.parquet"
        if not fpath.exists():
            continue
        df = pd.read_parquet(fpath, columns=COL_NEEDED)
        df["date"] = pd.to_datetime(ds)
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_industry_daily_l1_pd(start: str, end: str) -> dict:
    """Pandas-based replacement for DuckDB load_industry_daily_l1.

    Aggregates L2 industry_daily to L1 volume-weighted indices.
    """
    df = _pd_load_industry_daily(start, end)
    if df.empty:
        return {col: pd.DataFrame() for col in ["close", "volume", "amount", "change_pct"]}

    l2_to_l1 = build_l2_to_l1_mapping()
    df["l1"] = df["industry_name"].map(l2_to_l1)
    unmapped = df[df["l1"].isna()]["industry_name"].unique()
    if len(unmapped) > 0:
        print(f"  WARN: {len(unmapped)} unmapped L2 industries")
    df = df.dropna(subset=["l1"])

    panels: dict[str, pd.DataFrame] = {}
    for col in ["close", "volume", "amount", "change_pct"]:
        if col in ("volume", "amount"):
            agg_df = df.groupby(["date", "l1"])[col].sum().reset_index()
        else:
            wdf = df.copy()
            wdf["wv"] = wdf[col] * wdf["volume"]
            agg = wdf.groupby(["date", "l1"]).apply(
                lambda g: g["wv"].sum() / g["volume"].sum()
                if g["volume"].sum() > 0 else np.nan
            )
            agg_df = agg.reset_index()
            agg_df.columns = ["date", "l1", col]

        panel = agg_df.pivot(index="date", columns="l1", values=col).sort_index()
        panels[col] = panel

    return panels


def load_prosperity_l1_pd(start: str, end: str) -> pd.DataFrame:
    """Pandas-based replacement for DuckDB load_prosperity_l1.

    Industry mapping is at fetch_date=*/data.parquet (hive-partitioned, not industry.parquet).
    fina_indicator is partitioned by report_date=.
    """
    import numpy as np

    # Stock-to-L1 mapping from the latest fetch_date directory
    IND_DIR = Path("data_cache/market_data/meta/industry")
    fetch_dirs = sorted(
        [d for d in IND_DIR.iterdir() if d.is_dir() and d.name.startswith("fetch_date=")],
        key=lambda d: d.name, reverse=True,
    )
    if not fetch_dirs:
        return pd.DataFrame()
    # Read the hive-partitioned directory (not a single file)
    mapping = pd.read_parquet(str(fetch_dirs[0]))
    mapping["symbol"] = mapping["symbol"].str.upper()
    stock_to_l1 = mapping.set_index("symbol")["industry_l1"].to_dict()

    # Load fina_indicator (partitioned by report_date=)
    FINA_DIR = Path("data_cache/market_data/quarterly/fina_indicator")
    if not FINA_DIR.exists():
        return pd.DataFrame()
    rpt_dirs = sorted(d for d in FINA_DIR.iterdir()
                      if d.is_dir() and d.name.startswith("report_date="))
    frames: list[pd.DataFrame] = []
    for pdir in rpt_dirs:
        fp = pdir / "data.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp, columns=["symbol", "report_date", "netprofit_yoy"])
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["symbol"] = df["symbol"].str.upper()
    df["l1"] = df["symbol"].map(stock_to_l1)
    df = df.dropna(subset=["l1", "netprofit_yoy"])
    df["report_date"] = pd.to_datetime(df["report_date"])

    # ffill 90 days, then pivot
    all_dates = pd.date_range(start, end, freq="B")
    full_idx = pd.DatetimeIndex(all_dates)
    df_pivoted = df.pivot_table(
        index="report_date", columns="l1", values="netprofit_yoy", aggfunc="median"
    )
    df_pivoted = df_pivoted.sort_index()
    # Reindex to daily and ffill
    df_daily = df_pivoted.reindex(full_idx).ffill(limit=90)
    return df_daily



# ── Reused functions from 01_industry_rotation_v2.py ─────────────────────────


def load_market_data_pd() -> dict:
    """Load OHLCV stock data from hive-partitioned parquet, pivot per-date then concat.

    Avoids the memory explosion of concatenating all dates into one giant DataFrame
    and then pivoting. Each stock_daily/date=<date>/data.parquet is pivoted
    individually, then concatenated along the date axis.
    """
    DATA_DIR = Path("data_cache/market_data/daily/stock_daily")
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"stock_daily dir not found: {DATA_DIR}")

    datedirs = sorted(
        [d for d in DATA_DIR.iterdir() if d.is_dir() and d.name.startswith("date=")],
        key=lambda d: d.name,
    )
    date_strs = [d.name.split("=", 1)[1] for d in datedirs]
    idx_start = next((i for i, ds in enumerate(date_strs) if ds >= START), 0)
    idx_end = next((i for i, ds in enumerate(date_strs) if ds > END), len(datedirs))
    datedirs = datedirs[idx_start:idx_end]

    if not datedirs:
        raise RuntimeError(f"No stock_daily data in range {START}~{END}")

    COL_NEEDED = ["symbol", "open", "high", "low", "close", "volume"]

    # Accumulate per-date pivoted panels (date × symbol)
    close_chunks: list[pd.DataFrame] = []
    volume_chunks: list[pd.DataFrame] = []
    high_chunks: list[pd.DataFrame] = []
    low_chunks: list[pd.DataFrame] = []

    print(f"  Reading {len(datedirs)} stock_daily partitions (per-date pivot)...")
    for pdir in datedirs:
        fp = pdir / "data.parquet"
        if not fp.exists():
            continue
        dt = pd.to_datetime(pdir.name.split("=", 1)[1])
        df = pd.read_parquet(fp, columns=COL_NEEDED)
        if df.empty:
            continue
        # Drop duplicates within this date
        df = df.drop_duplicates(subset=["symbol"], keep="first")
        # Pivot to single-row DataFrames (1 row = 1 date, columns = symbols)
        for col, chunks in [
            ("close", close_chunks), ("volume", volume_chunks),
            ("high", high_chunks), ("low", low_chunks),
        ]:
            row = df.set_index("symbol")[col].to_frame(dt).T
            chunks.append(row)

    # Build panels
    panels: dict[str, pd.DataFrame] = {}
    for col, chunks in [
        ("close", close_chunks), ("volume", volume_chunks),
        ("high", high_chunks), ("low", low_chunks),
    ]:
        if not chunks:
            raise RuntimeError(f"No {col} data loaded")
        panel = pd.concat(chunks).sort_index()
        panels[col] = panel

    print(f"    Loaded: close={panels['close'].shape}")

    close = panels["close"]
    returns = close.pct_change(fill_method=None)
    volume_20d = panels["volume"].rolling(20, min_periods=5).mean()
    adv20 = close * volume_20d

    return {
        "close": close, "volume": panels["volume"],
        "high": panels["high"], "low": panels["low"],
        "returns": returns, "adv20": adv20,
    }
def load_stock_factors_pd() -> dict:
    """Load stock-level factors from hive-partitioned factor cache.

    Storage: data_cache/factors/{year}/{date}/factors_{category}.parquet
    Each file has `symbol`, `date`, plus factor value columns.

    Factor -> category mapping:
      yoy_eps           -> factors_financial.parquet
      prod_amt_std      -> factors_production.parquet
      prod_reversal_5d  -> factors_production.parquet

    Returns dict of factor_name -> DataFrame(date × symbol).
    """
    FACTOR_DIR = Path("data_cache/factors")
    if not FACTOR_DIR.exists():
        print("  WARN: factor dir not found")
        return {}

    # Check for year subdirectories
    if not any((FACTOR_DIR / y).is_dir() and y.isdigit() for y in os.listdir(FACTOR_DIR)):
        print("  WARN: no year directories in factor cache")
        return {}

    # Factor -> (category_file, column_name)
    FACTOR_TO_CATEGORY: dict[str, tuple[str, str]] = {
        "yoy_eps": ("factors_financial.parquet", "yoy_eps"),
        "prod_amt_std": ("factors_production.parquet", "prod_amt_std"),
        "prod_reversal_5d": ("factors_production.parquet", "prod_reversal_5d"),
    }

    # Collect date directories in range
    start_ts = pd.Timestamp(START)
    end_ts = pd.Timestamp(END)
    date_dirs: list[Path] = []
    for year_dir in sorted(FACTOR_DIR.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            try:
                dt = pd.Timestamp(date_dir.name)
            except (ValueError, TypeError):
                continue
            if start_ts <= dt <= end_ts:
                date_dirs.append(date_dir)

    if not date_dirs:
        print("  WARN: no factor date dirs in range")
        return {}

    # Group factor names by category file for efficient I/O
    category_to_factors: dict[str, list[str]] = {}
    for fname in ["yoy_eps", "prod_amt_std", "prod_reversal_5d"]:
        if fname not in FACTOR_TO_CATEGORY:
            continue
        cat_file, _ = FACTOR_TO_CATEGORY[fname]
        category_to_factors.setdefault(cat_file, []).append(fname)

    print(f"  Loading stock factors from {len(date_dirs)} hive partitions...")

    factors: dict[str, pd.DataFrame] = {}
    factor_frames: dict[str, list[pd.DataFrame]] = {f: [] for f in FACTOR_TO_CATEGORY}
    batch_size = 200

    for batch_start in range(0, len(date_dirs), batch_size):
        batch = date_dirs[batch_start:batch_start + batch_size]
        for cat_file, factor_names in category_to_factors.items():
            col_map: dict[str, str] = {}
            for fn in factor_names:
                _, col_name = FACTOR_TO_CATEGORY[fn]
                col_map[col_name] = fn
            read_cols = ["symbol", "date"] + list(col_map.keys())

            frames: list[pd.DataFrame] = []
            for ddir in batch:
                fp = ddir / cat_file
                if not fp.exists():
                    continue
                try:
                    df = pd.read_parquet(fp, columns=read_cols)
                except (ValueError, KeyError, OSError):
                    continue
                if df.empty:
                    continue
                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                for pc in ["freq", "_freq", "__index_level_0__"]:
                    if pc in df.columns:
                        df = df.drop(columns=[pc])
                target_cols = [c for c in col_map.keys() if c in df.columns]
                df = df.dropna(subset=target_cols)
                df = df.rename(columns=col_map)
                frames.append(df)

            if frames:
                cat_frame = pd.concat(frames, ignore_index=True)
                for fn in factor_names:
                    if fn not in cat_frame.columns:
                        continue
                    sub = cat_frame[["date", "symbol", fn]].dropna(subset=[fn])
                    if sub.empty:
                        continue
                    sub = sub.drop_duplicates(subset=["date", "symbol"], keep="first")
                    panel = sub.pivot_table(
                        index="date", columns="symbol", values=fn,
                        aggfunc="first",
                    ).sort_index()
                    panel = panel.dropna(axis=1, thresh=max(10, int(panel.shape[0] * 0.1)))
                    factor_frames[fn].append(panel)

    for fn, frame_list in factor_frames.items():
        if frame_list:
            factors[fn] = pd.concat(frame_list).sort_index()
            factors[fn] = factors[fn][~factors[fn].index.duplicated(keep="first")]

    for fn in ["yoy_eps", "prod_amt_std", "prod_reversal_5d"]:
        if fn in factors:
            print(f"    {fn}: {factors[fn].shape[0]} dates × {factors[fn].shape[1]} symbols")
        else:
            print(f"    {fn}: NOT FOUND")

    return factors
def load_stock_l1_mapping() -> dict[str, str]:
    """Load stock symbol -> SW L1 industry mapping from industry meta parquet."""
    # Use the same industry mapping path as load_prosperity_l1_pd
    IND_DIR = Path("data_cache/market_data/meta/industry")
    fetch_dirs = sorted(
        [d for d in IND_DIR.iterdir() if d.is_dir() and d.name.startswith("fetch_date=")],
        key=lambda d: d.name, reverse=True,
    )
    if not fetch_dirs:
        return {}
    meta = pd.read_parquet(str(fetch_dirs[0]))
    meta["symbol"] = meta["symbol"].str.upper()
    symbol_to_l1: dict[str, str] = {}
    for _, row in meta.iterrows():
        l1 = row.get("industry_l1")
        if l1:
            symbol_to_l1[str(row["symbol"])] = str(l1)
    return symbol_to_l1


def compute_money_flow_strength(
    close_stock: pd.DataFrame,
    volume_stock: pd.DataFrame,
    change_pct_l1: pd.DataFrame,
    stock_to_l1: dict[str, str],
    lookback: int = 20,
    top_n: int = 5,
) -> pd.DataFrame:
    """Money Flow Strength: industry resonance factor (JoinQuant 56 style).

    For each stock, find the top-N volume×return days in the lookback,
    map to the industry return on those days, and exponentially weight.
    """
    amount = close_stock * volume_stock
    common_dates = close_stock.index.intersection(amount.index)
    close = close_stock.loc[common_dates]
    amt = amount.loc[common_dates]
    rets = close.pct_change(fill_method=None)

    stock_to_ind = {s: stock_to_l1.get(s, "") for s in close.columns}
    l1_cols = change_pct_l1.columns

    result_rows: dict[str, list[float]] = {}

    for dt_i in range(lookback, len(common_dates)):
        dt = common_dates[dt_i]
        window = slice(dt_i - lookback, dt_i)
        values: dict[str, float] = {}

        for sym in close.columns:
            sym_rets = rets[sym].iloc[window]
            sym_amt = amt[sym].iloc[window]
            valid_mask = sym_rets.notna() & sym_amt.notna() & (sym_amt > 0)
            if valid_mask.sum() < top_n:
                continue
            vol_ret = (sym_rets * sym_amt).where(valid_mask)
            top_days_idx = vol_ret.nlargest(top_n).index
            if len(top_days_idx) == 0:
                continue
            l1 = stock_to_ind.get(sym, "")
            if l1 not in l1_cols:
                continue
            l1_chg = change_pct_l1[l1].reindex(top_days_idx).dropna()
            if len(l1_chg) == 0:
                continue
            weights = np.power(2, -np.arange(len(l1_chg)) / 4.0)
            weights = weights[:len(l1_chg)]
            weights = weights / weights.sum()
            values[sym] = float(np.dot(l1_chg.values, weights))
        result_rows[str(dt.date())] = values

    if not result_rows:
        return pd.DataFrame()
    result = pd.DataFrame.from_dict(result_rows, orient="index")
    result.index = pd.to_datetime(result.index)
    return result.sort_index()


def compute_dmi_panel(
    high_stock: pd.DataFrame,
    low_stock: pd.DataFrame,
    close_stock: pd.DataFrame,
    period: int = 14,
) -> pd.DataFrame:
    """DMI strong-stock factor: PDI - MDI + ADX (JoinQuant 54 style)."""
    common_dates = high_stock.index.intersection(low_stock.index).intersection(
        close_stock.index)
    common_syms = high_stock.columns.intersection(low_stock.columns).intersection(
        close_stock.columns)
    if len(common_dates) < period or len(common_syms) == 0:
        return pd.DataFrame()

    high = high_stock.loc[common_dates, common_syms]
    low = low_stock.loc[common_dates, common_syms]
    close = close_stock.loc[common_dates, common_syms]

    dmi_values: dict[str, list[float]] = {}
    for sym in common_syms:
        h = high[sym].values.astype(float)
        l = low[sym].values.astype(float)
        c = close[sym].values.astype(float)
        try:
            plus_di = talib.PLUS_DI(h, l, c, timeperiod=period)  # type: ignore[attr-defined]
            minus_di = talib.MINUS_DI(h, l, c, timeperiod=period)  # type: ignore[attr-defined]
            adx = talib.ADX(h, l, c, timeperiod=period)  # type: ignore[attr-defined]
            dmi = plus_di - minus_di + adx
        except Exception:
            dmi = np.full(len(h), np.nan)
        series = pd.Series(dmi, index=common_dates, name=sym)
        dmi_values[sym] = series

    result = pd.DataFrame(dmi_values, index=common_dates)
    return result.replace([np.inf, -np.inf], np.nan)


def compute_industry_index(
    close_stock: pd.DataFrame,
    volume_stock: pd.DataFrame,
    stock_to_l1: dict[str, str],
    min_stocks_per_industry: int = 5,
) -> pd.DataFrame:
    """Compute volume-weighted L1 industry indices from stock_daily."""
    ind_to_symbols: dict[str, list[str]] = {}
    for sym, ind in stock_to_l1.items():
        if sym not in close_stock.columns:
            continue
        ind_to_symbols.setdefault(ind, []).append(sym)

    common_dates = close_stock.index.intersection(volume_stock.index)
    close = close_stock.loc[common_dates]
    volume = volume_stock.loc[common_dates]

    panels: list[pd.DataFrame] = []
    for ind, syms in ind_to_symbols.items():
        valid_syms = [s for s in syms if s in close.columns]
        if len(valid_syms) < min_stocks_per_industry:
            continue
        c = close[valid_syms]
        v = volume[valid_syms].fillna(0)
        vw = v.rolling(60, min_periods=10).mean().fillna(method="bfill").fillna(1)
        w = vw.div(vw.sum(axis=1), axis=0)
        ind_close = (c * w).sum(axis=1)
        panels.append(ind_close.to_frame(ind))

    if not panels:
        return pd.DataFrame()
    return pd.concat(panels, axis=1).sort_index()


def compute_industry_volume(
    volume_stock: pd.DataFrame,
    stock_to_l1: dict[str, str],
    min_stocks_per_industry: int = 5,
) -> pd.DataFrame:
    """Compute sum of volumes for each L1 industry."""
    ind_to_symbols: dict[str, list[str]] = {}
    for sym, ind in stock_to_l1.items():
        if sym not in volume_stock.columns:
            continue
        ind_to_symbols.setdefault(ind, []).append(sym)

    panels: list[pd.DataFrame] = []
    for ind, syms in ind_to_symbols.items():
        valid_syms = [s for s in syms if s in volume_stock.columns]
        if len(valid_syms) < min_stocks_per_industry:
            continue
        vol_sum = volume_stock[valid_syms].sum(axis=1)
        panels.append(vol_sum.to_frame(ind))

    if not panels:
        return pd.DataFrame()
    return pd.concat(panels, axis=1).sort_index()


def select_stocks_by_variant(
    dt: pd.Timestamp,
    close: pd.DataFrame,
    stock_factors: dict,
    stock_to_l1: dict,
    valid_l1: list,
    valid_stocks: list,
    variant_name: str,
    top_k: int,
    money_flow_strength: pd.DataFrame | None = None,
    dmi_panel: pd.DataFrame | None = None,
    w_eps: float = 0.5,
    w_rev: float = 0.5,
    rev_window: int = 20,
) -> set:
    """Select stocks within selected industries using a given variant."""
    picks = set()
    if variant_name == "I_industry_only":
        return set(valid_stocks[: top_k * 3])

    for l1 in valid_l1:
        stocks_in_l1 = [s for s in valid_stocks if stock_to_l1.get(s) == l1]
        if not stocks_in_l1:
            continue

        if variant_name == "N_eps_dmi":
            eps = stock_factors.get("yoy_eps")
            eps_s = None
            dmi_s = None
            if eps is not None and dt in eps.index:
                eps_s = eps.loc[dt].reindex(stocks_in_l1).rank(pct=True)
            if dmi_panel is not None and dt in dmi_panel.index:
                dmi_s = dmi_panel.loc[dt].reindex(stocks_in_l1).rank(pct=True)
            if eps_s is not None and dmi_s is not None:
                s = (w_eps * eps_s + (1 - w_eps) * dmi_s).dropna()
                picks.update(s.nlargest(top_k).index.tolist())
            elif eps_s is not None:
                picks.update(eps_s.nlargest(top_k).index.tolist())

        elif variant_name == "H_eps_reversal":
            eps = stock_factors.get("yoy_eps")
            eps_r = pd.Series(0.0, index=stocks_in_l1)
            if eps is not None and dt in eps.index:
                eps_r = eps.loc[dt].reindex(stocks_in_l1).rank(pct=True)
            if dt in close.index:
                rev = close.pct_change(rev_window).loc[dt].rank(pct=True, ascending=True)
                rev_r = rev.reindex(stocks_in_l1)
                s = (w_eps * eps_r + w_rev * rev_r).dropna()
                picks.update(s.nlargest(top_k).index.tolist())

        elif variant_name == "O_eps_mfs_reversal":
            eps = stock_factors.get("yoy_eps")
            mfs_s = None
            if money_flow_strength is not None and dt in money_flow_strength.index:
                mfs_s = money_flow_strength.loc[dt].reindex(stocks_in_l1).rank(pct=True)
            if dt in close.index:
                rev = close.pct_change(rev_window).loc[dt].rank(pct=True, ascending=True)
                rev_r = rev.reindex(stocks_in_l1)
                eps_r_str = None
                if eps is not None and dt in eps.index:
                    eps_r_str = eps.loc[dt].reindex(stocks_in_l1).rank(pct=True)
                if eps_r_str is not None and mfs_s is not None:
                    s = (w_eps * eps_r_str + 0.3 * mfs_s + 0.2 * rev_r).dropna()
                elif eps_r_str is not None:
                    s = (w_eps * eps_r_str + w_rev * rev_r).dropna()
                else:
                    s = rev_r.fillna(0).dropna()
                picks.update(s.nlargest(top_k).index.tolist())

    return picks


def backtest_strategy(
    close_l1: pd.DataFrame,
    close_stock: pd.DataFrame,
    adv20: pd.DataFrame,
    returns: pd.DataFrame,
    stock_factors: dict,
    stock_to_l1: dict,
    variant_name: str,
    composite_3f: pd.DataFrame,
    money_flow_strength: pd.DataFrame | None = None,
    dmi_panel: pd.DataFrame | None = None,
    top_k_per_industry: int = 10,
    n_industries: int = 3,
    rebal_days: int = 20,
    w_eps: float = 0.5,
    w_rev: float = 0.5,
    rev_window: int = 20,
    min_price: float = 2.0,
    min_liq_rank: float = 0.3,
) -> dict:
    """Backtest the industry rotation + stock selection strategy."""
    all_dates = sorted(
        close_stock.index.intersection(returns.index).intersection(close_l1.index)
    )
    if len(all_dates) < 60:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": 0,
                "win_rate": 0.0, "avg_turnover": 0.0, "daily_ret": pd.Series(dtype=float)}

    daily_ret = pd.Series(index=all_dates, dtype=float)
    pos: set = set()
    rebal_cnt = 0
    turnover_sum = 0.0

    for i, dt in enumerate(all_dates):
        is_rebal = (i % rebal_days == 0)
        if is_rebal:
            if dt not in composite_3f.index:
                daily_ret[dt] = np.nan
                pos = set()
                continue
            row = composite_3f.loc[dt].dropna()
            if len(row) < n_industries:
                daily_ret[dt] = np.nan
                pos = set()
                continue
            valid_l1 = row.nsmallest(n_industries).index.tolist()

            all_liquid: set = set()
            for l1 in valid_l1:
                l1_stocks = [s for s, ind in stock_to_l1.items() if ind == l1]
                if not l1_stocks:
                    continue
                if dt in adv20.index:
                    adv_rank = adv20.loc[dt].reindex(l1_stocks).rank(pct=True)
                    l1_stocks = adv_rank[adv_rank >= min_liq_rank].dropna().index.tolist()
                if dt in close_stock.index:
                    px = close_stock.loc[dt].reindex(l1_stocks).dropna()
                    l1_stocks = px[px >= min_price].index.tolist()
                all_liquid.update(l1_stocks)
            all_liquid_list = list(all_liquid)
            if not all_liquid_list:
                daily_ret[dt] = np.nan
                pos = set()
                continue

            new_pos = select_stocks_by_variant(
                dt=dt, close=close_stock,
                stock_factors=stock_factors, stock_to_l1=stock_to_l1,
                valid_l1=valid_l1, valid_stocks=all_liquid_list,
                variant_name=variant_name,
                top_k=top_k_per_industry,
                money_flow_strength=money_flow_strength,
                dmi_panel=dmi_panel,
                w_eps=w_eps, w_rev=w_rev, rev_window=rev_window,
            )
            if not new_pos:
                daily_ret[dt] = np.nan
                pos = set()
                continue
            if pos:
                turnover_sum += len(new_pos.symmetric_difference(pos)) / 2 / max(len(new_pos), 1)
            pos = new_pos
            rebal_cnt += 1

        if not pos:
            daily_ret[dt] = np.nan
            continue
        rv = returns.loc[dt].reindex(list(pos))
        rv = rv.dropna()
        if len(rv) == 0:
            daily_ret[dt] = 0.0
        else:
            gross = float(rv.mean())
            if is_rebal and rebal_cnt > 1:
                avg_turn = turnover_sum / max(rebal_cnt - 1, 1)
                gross -= TWO_WAY_COST * avg_turn
            daily_ret[dt] = gross

    ret = daily_ret.dropna()
    n = len(ret)
    if n < 60:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": n,
                "win_rate": 0.0, "avg_turnover": 0.0, "daily_ret": ret}

    ann = float(np.exp(np.log1p(ret).sum() * 252 / n) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((ret > 0).mean())
    avg_turn = float(turnover_sum / max(rebal_cnt - 1, 1)) if rebal_cnt > 1 else 0.0
    return {"ann_ret": ann, "sharpe": sharpe, "mdd": mdd, "n_days": n,
            "win_rate": win, "avg_turnover": avg_turn, "daily_ret": ret}


def benchmark_ew(returns: pd.DataFrame, adv20: pd.DataFrame,
                 rebal_days: int = 20) -> pd.Series:
    """Equal-weight benchmark on all liquid stocks."""
    all_dates = sorted(returns.index)
    daily_ret = pd.Series(index=all_dates, dtype=float)
    pos: set = set()
    for i, dt in enumerate(all_dates):
        is_rebal = (i % rebal_days == 0)
        if is_rebal:
            if adv20 is not None and dt in adv20.index:
                adv_rank = adv20.loc[dt].rank(pct=True).fillna(0.0)
                in_pool = adv_rank[adv_rank >= 0.3].index
            else:
                in_pool = returns.columns
            pos = set(in_pool)
        if not pos:
            daily_ret[dt] = np.nan
            continue
        rv = returns.loc[dt].reindex(list(pos)).dropna()
        daily_ret[dt] = float(rv.mean()) if len(rv) > 0 else 0.0
    return daily_ret.dropna()


# ── Walk-Forward Core ────────────────────────────────────────────────────────


def generate_windows(dates: pd.DatetimeIndex, n_windows: int = N_WINDOWS,
                     test_months: int = TEST_MONTHS) -> list[dict]:
    """Generate expanding walk-forward windows with 6-month test periods."""
    start = dates[0]
    end = dates[-1]
    total_months = (end.year - start.year) * 12 + (end.month - start.month)

    windows = []
    # First test window starts after MIN_TRAIN_YEARS of data
    test_start_month = MIN_TRAIN_YEARS * 12
    for w in range(n_windows):
        test_start = start + pd.DateOffset(months=test_start_month + w * test_months)
        test_end = min(test_start + pd.DateOffset(months=test_months), end)

        # Skip if test period has insufficient data
        if test_end <= test_start:
            break
        train_dates = dates[(dates >= start) & (dates < test_start - pd.Timedelta(days=PURGE_DAYS))]
        test_dates = dates[(dates >= test_start) & (dates <= test_end)]

        # Need enough test data for at least a few rebalance cycles
        if len(test_dates) < 40:
            continue

        windows.append({
            "window_idx": w,
            "train_start": str(train_dates[0].date()),
            "train_end": str(train_dates[-1].date()),
            "test_start": str(test_dates[0].date()),
            "test_end": str(test_dates[-1].date()),
            "train_dates": train_dates,
            "test_dates": test_dates,
            "n_train": len(train_dates),
            "n_test": len(test_dates),
        })

    return windows


def grid_search_on_train(
    train_data: dict,
    variant_name: str,
    params_list: list[dict],
) -> tuple[dict | None, float]:
    """Grid search: find best params by max train Sharpe."""
    best_params = None
    best_sharpe = -float("inf")

    for params in params_list:
        try:
            result = backtest_strategy(
                variant_name=variant_name,
                **train_data,
                n_industries=params["n_industries"],
                top_k_per_industry=params["top_k_per_industry"],
                rebal_days=params["rebal_days"],
                w_eps=params["w_eps"],
                w_rev=1 - params["w_eps"],
            )
            sh = result["sharpe"]
            if sh > best_sharpe:
                best_sharpe = sh
                best_params = params
        except Exception:
            continue

    return best_params, best_sharpe


def run_walkforward() -> dict[str, Any]:
    """Main walk-forward validation entry point."""
    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"industry_wf_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  W1: Walk-Forward Validation (N_eps_dmi)")
    print("=" * 60)

    # ── Step 1: Load all data ────────────────────────────────────────────────
    print("\n[1/6] Loading data...")
    # Industry daily data (uses pandas, avoids DuckDB schema issues)
    panels = load_industry_daily_l1_pd(START, END)
    close_l1_from_db = panels["close"]
    volume_l1_from_db = panels["volume"]

    # Stock data
    stock_to_l1 = load_stock_l1_mapping()
    mkt = load_market_data_pd()
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    high_stock = mkt["high"]
    low_stock = mkt["low"]
    returns = mkt["returns"]
    adv20 = mkt["adv20"]

    # Stock factors
    stock_factors = load_stock_factors_pd()

    # Industry indices: 2020+ from DB, self-computed for pre-2020
    print("  Computing industry indices...")
    close_l1_self = compute_industry_index(close_stock, volume_stock, stock_to_l1)
    volume_l1_self = compute_industry_volume(volume_stock, stock_to_l1)

    common_l1 = set(close_l1_from_db.columns) & set(close_l1_self.columns)
    if common_l1:
        common_l1_list = sorted(common_l1)
        close_db = close_l1_from_db.loc["2020-01-01":, common_l1_list]
        close_self = close_l1_self[close_l1_self.index < "2020-01-01"]
        close_self_aligned = close_self.reindex(columns=close_db.columns)
        close_l1_all = pd.concat([close_self_aligned.dropna(how="all"), close_db])

        vol_db = volume_l1_from_db.loc["2020-01-01":, common_l1_list]
        vol_self = volume_l1_self[volume_l1_self.index < "2020-01-01"]
        vol_self_aligned = vol_self.reindex(columns=vol_db.columns)
        volume_l1_all = pd.concat([vol_self_aligned.dropna(how="all"), vol_db])
    else:
        close_l1_all = close_l1_self
        volume_l1_all = volume_l1_self

    print(f"  Industry indices: {close_l1_all.shape}")
    print(f"  Stock data: close={close_stock.shape}, returns={returns.shape}")
    print(f"  Stock-to-L1 mapping: {len(stock_to_l1)} stocks")

    # ── Step 2: Precompute factors (all PIT-safe) ────────────────────────────
    print("\n[2/6] Precomputing factors...")
    prosperity = load_prosperity_l1_pd(START, END)

    momentum_60d = compute_momentum_sharpe(close_l1_all, window=60)
    crowding_davol = compute_davol(volume_l1_all, window=20)
    mom_z = zscore_cross_section(momentum_60d)
    crowd_z = zscore_cross_section(crowding_davol)
    pros_z = zscore_cross_section(prosperity)
    composite_3f = mom_z - crowd_z + 0.5 * pros_z

    change_pct_l1 = close_l1_all.pct_change(fill_method=None)

    print("  Computing Money Flow Strength...")
    t1 = time.time()
    money_flow_strength = compute_money_flow_strength(
        close_stock, volume_stock, change_pct_l1, stock_to_l1)
    print(f"    Done in {time.time()-t1:.1f}s, shape={money_flow_strength.shape}")

    print("  Computing DMI...")
    t1 = time.time()
    dmi_panel = compute_dmi_panel(high_stock, low_stock, close_stock)
    print(f"    Done in {time.time()-t1:.1f}s, shape={dmi_panel.shape}")

    # ── Step 3: Generate walk-forward windows ────────────────────────────────
    print("\n[3/6] Generating walk-forward windows...")
    all_dates = sorted(
        close_stock.index.intersection(returns.index).intersection(close_l1_all.index)
    )
    all_dates_idx = pd.DatetimeIndex(all_dates)
    start_date = max(
        pd.Timestamp(START),
        all_dates_idx[0],
        momentum_60d.dropna(how="all").index[0],
        crowding_davol.dropna(how="all").index[0],
        prosperity.dropna(how="all").index[0],
    )
    # Only use dates where all data is available
    valid_dates: list[pd.Timestamp] = []
    for d in all_dates:
        if d < start_date:
            continue
        valid_dates.append(d)
    valid_dates_idx = pd.DatetimeIndex(valid_dates)

    windows = generate_windows(valid_dates_idx)
    print(f"  Generated {len(windows)} walk-forward windows")
    for w in windows:
        print(f"    Window {w['window_idx']}: Train {w['train_start']} -> {w['train_end']}"
              f" ({w['n_train']}d) | Test {w['test_start']} -> {w['test_end']}"
              f" ({w['n_test']}d)")

    if len(windows) == 0:
        print("ERROR: No valid walk-forward windows generated!")
        return {"status": "error", "reason": "no windows"}

    # ── Step 4: Run walk-forward for each window ─────────────────────────────
    print(f"\n[4/6] Running walk-forward ({len(windows)} windows x {len(GRID_PARAMS)} combos)...")

    # Define which strategy variants to test
    variants = ["N_eps_dmi", "H_eps_reversal", "O_eps_mfs_reversal"]

    all_window_results: list[dict] = []

    for w in windows:
        w_idx = w["window_idx"]
        train_d = w["train_dates"]
        test_d = w["test_dates"]

        print(f"\n  Window {w_idx}: Train {w['train_start']}~{w['train_end']}"
              f" ({w['n_train']}d), Test {w['test_start']}~{w['test_end']}"
              f" ({w['n_test']}d)")

        # Slice data to train period
        train_data = {
            "close_l1": close_l1_all.loc[close_l1_all.index.isin(train_d)],
            "close_stock": close_stock.loc[close_stock.index.isin(train_d)],
            "adv20": adv20.loc[adv20.index.isin(train_d)],
            "returns": returns.loc[returns.index.isin(train_d)],
            "stock_factors": stock_factors,
            "stock_to_l1": stock_to_l1,
            "composite_3f": composite_3f.loc[composite_3f.index.isin(train_d)],
            "money_flow_strength": (money_flow_strength.loc[
                money_flow_strength.index.isin(train_d)]
                if money_flow_strength is not None else None),
            "dmi_panel": (dmi_panel.loc[dmi_panel.index.isin(train_d)]
                          if dmi_panel is not None else None),
        }

        # Grid search on train for each variant
        best_result: dict[str, Any] = {"window": w_idx, "variants": {}}
        for vname in variants:
            print(f"    {vname}: grid search ({len(GRID_PARAMS)} combos)...", end=" ", flush=True)
            t_g = time.time()
            best_p, best_sh = grid_search_on_train(
                train_data, vname, GRID_PARAMS)
            if best_p is None:
                print("no valid results")
                best_result["variants"][vname] = {"error": "no valid params"}
                continue
            print(f"best={best_p} train_sh={best_sh:.3f} ({time.time()-t_g:.1f}s)")

            # Evaluate with best params on test period
            test_data = {
                "close_l1": close_l1_all.loc[close_l1_all.index.isin(test_d)],
                "close_stock": close_stock.loc[close_stock.index.isin(test_d)],
                "adv20": adv20.loc[adv20.index.isin(test_d)],
                "returns": returns.loc[returns.index.isin(test_d)],
                "stock_factors": stock_factors,
                "stock_to_l1": stock_to_l1,
                "composite_3f": composite_3f.loc[composite_3f.index.isin(test_d)],
                "money_flow_strength": (money_flow_strength.loc[
                    money_flow_strength.index.isin(test_d)]
                    if money_flow_strength is not None else None),
                "dmi_panel": (dmi_panel.loc[dmi_panel.index.isin(test_d)]
                              if dmi_panel is not None else None),
            }
            test_result = backtest_strategy(
                variant_name=vname,
                **test_data,
                n_industries=best_p["n_industries"],
                top_k_per_industry=best_p["top_k_per_industry"],
                rebal_days=best_p["rebal_days"],
                w_eps=best_p["w_eps"],
                w_rev=1 - best_p["w_eps"],
            )
            best_result["variants"][vname] = {
                "best_params": best_p,
                "train_sharpe": round(best_sh, 4),
                "test_sharpe": round(test_result["sharpe"], 4),
                "test_ann_ret": round(test_result["ann_ret"], 4),
                "test_mdd": round(test_result["mdd"], 4),
                "test_n_days": test_result["n_days"],
            }
            print(f"      Test: Sh={test_result['sharpe']:.3f}"
                  f" AR={test_result['ann_ret']:+.2%}"
                  f" MDD={test_result['mdd']:.2%}")

        all_window_results.append(best_result)

    # ── Step 5: Compute aggregate statistics ─────────────────────────────────
    print(f"\n[5/6] Computing aggregate statistics...")
    agg: dict[str, dict] = {}
    for vname in variants:
        oos_sharpes = []
        oos_returns = []
        oos_mdds = []
        train_sharpes = []
        best_params_list = []

        for wr in all_window_results:
            vdata = wr["variants"].get(vname, {})
            if "test_sharpe" in vdata:
                oos_sharpes.append(vdata["test_sharpe"])
                oos_returns.append(vdata["test_ann_ret"])
                oos_mdds.append(vdata["test_mdd"])
                train_sharpes.append(vdata["train_sharpe"])
                best_params_list.append(vdata["best_params"])

        if not oos_sharpes:
            agg[vname] = {"error": "no valid results"}
            continue

        avg_oos = float(np.mean(oos_sharpes))
        std_oos = float(np.std(oos_sharpes))
        avg_is = float(np.mean(train_sharpes))
        sharpe_drop = avg_is - avg_oos
        stability = sum(1 for s in oos_sharpes if s > 0) / len(oos_sharpes)

        # Parameter stability: most common N
        from collections import Counter
        n_counts = Counter(p.get("n_industries") for p in best_params_list if p)
        k_counts = Counter(p.get("top_k_per_industry") for p in best_params_list if p)
        r_counts = Counter(p.get("rebal_days") for p in best_params_list if p)
        w_counts = Counter(p.get("w_eps") for p in best_params_list if p)
        param_stability = {
            "n_industries_mode": n_counts.most_common(1)[0] if n_counts else None,
            "top_k_mode": k_counts.most_common(1)[0] if k_counts else None,
            "rebal_mode": r_counts.most_common(1)[0] if r_counts else None,
            "w_eps_mode": w_counts.most_common(1)[0] if w_counts else None,
        }

        agg[vname] = {
            "avg_oos_sharpe": round(avg_oos, 4),
            "oos_sharpe_std": round(std_oos, 4),
            "sharpe_drop": round(sharpe_drop, 4),
            "stability_score": round(stability, 4),
            "avg_oos_return": round(float(np.mean(oos_returns)), 4),
            "avg_oos_mdd": round(float(np.mean(oos_mdds)), 4),
            "param_stability": param_stability,
            "oos_sharpes_by_window": [round(s, 4) for s in oos_sharpes],
            "best_params_by_window": best_params_list,
        }

    # ── Step 6: Output ───────────────────────────────────────────────────────
    print(f"\n[6/6] Writing output to {out_dir}...")

    # result.json
    json_result = {
        "run_id": run_id,
        "config": {
            "start": START, "end": END,
            "n_windows": len(windows),
            "test_months": TEST_MONTHS,
            "purge_days": PURGE_DAYS,
            "min_train_years": MIN_TRAIN_YEARS,
            "grid_params_count": len(GRID_PARAMS),
            "variants_tested": variants,
            "cost_one_way": ONE_WAY_COST,
            "cost_round_trip": TWO_WAY_COST,
        },
        "windows": [
            {k: str(v) if isinstance(v, (pd.Timestamp,)) else v
             for k, v in w.items() if k not in ("train_dates", "test_dates")}
            for w in windows
        ],
        "aggregate": agg,
        "per_window_results": all_window_results,
    }
    (out_dir / "result.json").write_text(
        json.dumps(json_result, indent=2, ensure_ascii=False, default=str))

    # report.md
    lines = [
        "# Walk-Forward Validation Report",
        "",
        f"**Run ID**: {run_id}",
        f"**Variants tested**: {', '.join(variants)}",
        f"**Windows**: {len(windows)} (6-month test periods)",
        f"**Grid combos per window**: {len(GRID_PARAMS)}",
        "",
        "## Aggregate OOS Performance",
        "",
        "| Variant | Avg OOS Sharpe | OOS Sharpe Std | Sharpe Drop | Stability | Avg OOS Ret | Avg OOS MDD |",
        "|---------|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for vname in variants:
        a = agg.get(vname, {})
        if "error" in a:
            lines.append(f"| {vname} | — | — | — | — | — | — |")
        else:
            lines.append(
                f"| {vname} | {a['avg_oos_sharpe']:.3f} | {a['oos_sharpe_std']:.3f} | "
                f"{a['sharpe_drop']:.3f} | {a['stability_score']:.2%} | "
                f"{a['avg_oos_return']:+.2%} | {a['avg_oos_mdd']:.2%} |"
            )

    lines.extend(["", "## Parameter Stability", ""])
    for vname in variants:
        a = agg.get(vname, {})
        ps = a.get("param_stability", {})
        if ps:
            lines.append(f"### {vname}")
            lines.append(f"- Industry count (N) mode: {ps['n_industries_mode']}")
            lines.append(f"- Stocks/industry (K) mode: {ps['top_k_mode']}")
            lines.append(f"- Rebalance (R) mode: {ps['rebal_mode']}")
            lines.append(f"- EPS weight (w_eps) mode: {ps['w_eps_mode']}")
            lines.append("")

    lines.extend(["## Per-Window OOS Sharpe", ""])
    for vname in variants:
        a = agg.get(vname, {})
        sharpe_list = a.get("oos_sharpes_by_window", [])
        if sharpe_list:
            lines.append(f"### {vname}")
            lines.append("| Window | OOS Sharpe |")
            lines.append("|:--:|:---:|")
            for i, s in enumerate(sharpe_list):
                lines.append(f"| {i} | {s:.3f} |")
            lines.append("")

    lines.extend(["## Decision", ""])
    # Determine verdict
    for vname in variants:
        a = agg.get(vname, {})
        avg_s = a.get("avg_oos_sharpe", 0)
        stb = a.get("stability_score", 0)
        if avg_s > 0.5 and stb > 0.7:
            verdict = "PASS — OOS significant and stable"
        elif avg_s > 0.3 and stb > 0.5:
            verdict = "MARGINAL — needs regime conditioning or narrower scope"
        else:
            verdict = "FAIL — strategy does not hold up under true OOS"
        lines.append(f"- **{vname}**: {verdict} (avg OOS Sharpe={avg_s:.3f}, stability={stb:.1%})")
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines))

    # manifest.json
    git_sha = "unknown"
    try:
        import subprocess
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        pass

    manifest = {
        "run_id": run_id,
        "script": "scripts/research/industry_rotation_walkforward.py",
        "start": START, "end": END,
        "git_sha": git_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  WALK-FORWARD SUMMARY")
    print(f"{'='*60}")
    for vname in variants:
        a = agg.get(vname, {})
        if "error" in a:
            print(f"  {vname}: NO VALID RESULTS")
        else:
            print(f"  {vname}: avg OOS Sharpe={a['avg_oos_sharpe']:.3f}"
                  f" std={a['oos_sharpe_std']:.3f}"
                  f" drop={a['sharpe_drop']:.3f}"
                  f" stability={a['stability_score']:.1%}"
                  f" ret={a['avg_oos_return']:+.2%}"
                  f" mdd={a['avg_oos_mdd']:.2%}")
    print(f"\n  Output: {out_dir}")
    print(f"  Elapsed: {time.time() - t0:.1f}s")

    return json_result


if __name__ == "__main__":
    run_walkforward()
