#!/usr/bin/env python3
"""
Compute Strategy A defense factors for ALL symbols using DuckDB + pandas.
Caches to data_cache/factors/YYYY/YYYY-MM-DD/factors_strategy_a.parquet

Changes from v1:
  - 2026-07-04: adjust fallback (none → hfq) + flow_net_mom_20 added
  - 2026-07-04: warmup margin (loads extra history so rolling windows work)

Usage:
    python scripts/compute_all_defense_factors.py --start-date 2024-01-01 --end-date 2026-07-03
    python scripts/compute_all_defense_factors.py --verify-only
"""

import argparse
import time
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

FACTOR_CACHE = Path("data_cache/factors")
FACTOR_COLS = [
    "defense_profitability",
    "defense_quality_raw",
    "defense_price_stability",
    "dim_quality",
    "liquidity_amihud",
    "defense_accrual_proxy",
    "flow_net_mom_20",
]
WARMUP_DAYS = 850  # 60 sessions of volatility plus two nested rolling MAD scores

warnings.filterwarnings("ignore", category=FutureWarning)


def robust_zscore_series(s: pd.Series) -> pd.Series:
    """Match the rolling MAD calculation used by strategy_a at each date."""
    s = s.astype(float)
    median = s.rolling(120, min_periods=20).median()
    mad = (s - median).abs().rolling(120, min_periods=20).median() * 1.4826
    std = s.rolling(120, min_periods=20).std()
    return (s - median) / (mad.where(mad > 1e-12, std) + 1e-12)


def load_panel(start_date, end_date):
    import duckdb

    where = ""
    if start_date:
        where += f" AND date >= CAST('{start_date}' AS DATE)"
    if end_date:
        where += f" AND date <= CAST('{end_date}' AS DATE)"

    sql = f"""
        SELECT date, LOWER(symbol) as symbol, open, high, low, close, volume, amount
        FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY date, LOWER(symbol)
                ORDER BY CASE adjust WHEN 'none' THEN 0 WHEN 'hfq' THEN 1 ELSE 2 END
            ) AS rn
            FROM read_parquet(
                'data_cache/market_data/daily/stock_daily/date=*/*.parquet',
                hive_partitioning=true, filename=false
            )
            WHERE adjust IN ('none', 'hfq') {where}
        )
        WHERE rn = 1
        ORDER BY date, symbol
    """

    con = duckdb.connect()
    df = con.sql(sql).fetchdf()
    con.close()
    df["date"] = pd.to_datetime(df["date"])
    df["symbol"] = df["symbol"].str.lower()
    df = (
        df.sort_values(["symbol", "date"])
        .drop_duplicates(subset=["symbol", "date"], keep="first")
        .set_index(["symbol", "date"])
    )
    return df.astype(float)


def load_money_flow(start_date, end_date):
    import duckdb

    mf_dir = Path("data_cache/market_data/daily/money_flow")
    if not mf_dir.exists():
        return pd.DataFrame()

    where = ""
    if start_date:
        where += f" AND date >= CAST('{start_date}' AS DATE)"
    if end_date:
        where += f" AND date <= CAST('{end_date}' AS DATE)"

    sql = f"""
        SELECT LOWER(symbol) AS symbol, date, net_inflow
        FROM read_parquet(
            '{mf_dir}/date=*/*.parquet',
            hive_partitioning=true, filename=false
        )
        WHERE net_inflow IS NOT NULL {where}
        ORDER BY date, symbol
    """

    con = duckdb.connect()
    df = con.sql(sql).fetchdf()
    con.close()
    df["date"] = pd.to_datetime(df["date"])
    df["symbol"] = df["symbol"].str.lower()
    return (
        df.sort_values(["symbol", "date"])
        .drop_duplicates(subset=["symbol", "date"], keep="first")
        .set_index(["symbol", "date"])
    )


def compute_factors_per_symbol(grp: pd.DataFrame) -> pd.DataFrame:
    close = grp["close"]
    amount = grp["amount"]
    vol = grp["volume"]

    # ── defense_profitability (40%) ──
    # Formula: % of days with positive returns over 20 days (no centering)
    rets = close.pct_change()
    dp = (rets > 0).rolling(window=20, min_periods=5).mean()

    # vol_60 for defense_quality_raw and defense_price_stability
    vol_60 = close.pct_change().rolling(window=60).std(ddof=0)
    v60_ffill = vol_60.ffill().fillna(0)

    # ── defense_quality_raw (sub-factor of dim_quality) ──
    # Formula: -robust_zscore(vol_60.ffill().fillna(0)) — low vol = high quality
    dqr = -robust_zscore_series(v60_ffill)

    # ── defense_price_stability (sub-factor of dim_quality) ──
    # Formula: 1/(1+|robust_zscore(vol_60.ffill().fillna(0))|) — stable vol = good
    z = robust_zscore_series(v60_ffill)
    dps = 1.0 / (1.0 + z.abs())

    # ── dim_quality (30%): equal-weight z-score composite of dp, dqr, dps ──
    dim_q = pd.DataFrame(
        {
            "dp": robust_zscore_series(dp.ffill().fillna(0)),
            "dqr": robust_zscore_series(dqr.ffill()),
            "dps": robust_zscore_series(dps.ffill()),
        }
    ).mean(axis=1, skipna=True)

    # ── liquidity_amihud (15%) ──
    ret_abs = close.pct_change().abs()
    safe_amt = amount.replace(0, np.nan)
    liq = ret_abs / safe_amt * 1e8
    mom_20 = close.pct_change(20, fill_method=None)
    vol_ma20 = vol.rolling(20).mean()
    price_rank = mom_20.rolling(120, min_periods=20).rank(pct=True)
    vol_rank = (vol / vol_ma20.replace(0, np.nan)).rolling(120, min_periods=20).rank(pct=True)
    accrual = price_rank - vol_rank

    result = pd.DataFrame(
        {
            "defense_profitability": dp,
            "defense_quality_raw": dqr,
            "defense_price_stability": dps,
            "dim_quality": dim_q,
            "liquidity_amihud": liq,
            "defense_accrual_proxy": accrual,
        }
    )

    # flow_net_mom_20 (from net_inflow column, added via join)
    if "net_inflow" in grp.columns:
        inflow = grp["net_inflow"].fillna(0)
        result["flow_net_mom_20"] = inflow.rolling(window=20, min_periods=5).sum()
    else:
        result["flow_net_mom_20"] = np.nan

    return result


def compute_all(start_date, end_date):
    t0 = time.time()

    # Compute warmup start: load extra history so rolling windows work
    if start_date:
        warmup_start = (
            pd.Timestamp(start_date) - timedelta(days=WARMUP_DAYS)
        ).strftime("%Y-%m-%d")
    else:
        warmup_start = None

    # ── Load stock panel with warmup ──
    print(f"Loading stock panel (warmup from {warmup_start})...")
    raw = load_panel(warmup_start, end_date)
    if raw.empty:
        print("  No data — exiting.")
        return

    # Trim to output range only: keep warmup for computation but discard from results
    if start_date:
        mask = raw.index.get_level_values("date") >= pd.Timestamp(start_date)
        panel = raw[mask]
    else:
        panel = raw

    nunique_sym = panel.index.get_level_values("symbol").nunique()
    nunique_dt = panel.index.get_level_values("date").nunique()
    min_dt = panel.index.get_level_values("date").min()
    max_dt = panel.index.get_level_values("date").max()
    print(
        f"  Output panel: {len(panel)} rows, {nunique_sym} symbols, {nunique_dt} dates"
    )
    print(f"  Date range: {min_dt} -> {max_dt}")

    # ── Load money flow panel ──
    print("Loading money flow panel...")
    mf = load_money_flow(warmup_start, end_date)
    if not mf.empty:
        # Extend panel with net_inflow for the full computation range,
        # then trim to output range
        raw = raw.join(mf[["net_inflow"]], how="left")
        panel = raw[mask] if start_date else raw
        mf_sym = panel.index.get_level_values("symbol").nunique()
        mf_dt = panel.index.get_level_values("date").nunique()
        mf_has = panel["net_inflow"].notna().sum()
        print(f"  Money flow joined: {mf_has}/{len(panel)} rows with net_inflow")
    else:
        print("  Money flow data not found — skipping flow_net_mom_20")
        panel["net_inflow"] = np.nan

    # ── Compute factors per symbol (on raw data with warmup) ──
    print("\nComputing factors per symbol (with warmup)...")
    factors_list = []
    sym_iter = raw.groupby("symbol")
    total = len(sym_iter)
    for i, (sym, grp) in enumerate(sym_iter):
        f = compute_factors_per_symbol(grp)
        if f.empty:
            continue
        f = f.reset_index()
        f["symbol"] = sym
        f = f.set_index(["symbol", "date"])
        factors_list.append(f)
        if (i + 1) % 500 == 0:
            print(f"  [{i + 1}/{total}] symbols done")

    print(f"  [{total}/{total}] symbols done")
    all_factors = pd.concat(factors_list)
    # Trim to output range (warmup dates were only needed for rolling windows + robust_zscore)
    if start_date:
        all_factors = all_factors[
            all_factors.index.get_level_values("date") >= pd.Timestamp(start_date)
        ]
    t1 = time.time()
    print(f"  Compute time: {t1 - t0:.1f}s")

    # ── Cache by date ──
    print("\nCaching by date...")
    write_count = 0
    write_t0 = time.time()
    for dt, group in all_factors.groupby("date"):
        dt_str = dt.strftime("%Y-%m-%d")
        yr = dt_str[:4]
        cache_dir = FACTOR_CACHE / yr / dt_str
        cache_dir.mkdir(parents=True, exist_ok=True)
        out = group.reset_index()
        out["date"] = dt_str
        cols = sorted(out.columns)
        out = out[cols]
        out.to_parquet(cache_dir / "factors_strategy_a.parquet", index=False)
        write_count += 1

    print(f"  Wrote {write_count} date files in {time.time() - write_t0:.1f}s")
    print(f"\n{'=' * 50}")
    print(f"  Total time: {time.time() - t0:.1f}s")
    print(f"  Factors computed: {len(all_factors)} rows across {write_count} dates")
    print(f"{'=' * 50}")

    # ── Summary stats ──
    for col in FACTOR_COLS:
        if col in all_factors.columns:
            valid = all_factors[col].notna().sum()
            print(
                f"  {col}: {valid}/{len(all_factors)} non-null ({100 * valid / len(all_factors):.0f}%)"
            )
        else:
            print(f"  {col}: MISSING")


def verify():
    files = sorted(Path(FACTOR_CACHE).rglob("factors_strategy_a.parquet"))
    if not files:
        print("No cached files found.")
        return

    dates_info = []
    for f in files:
        df = pd.read_parquet(f)
        dt = f.parent.name
        n_sym = df.symbol.nunique()
        n_cols = len([c for c in FACTOR_COLS if c in df.columns])
        dates_info.append((dt, len(df), n_sym, n_cols))

    print(f"Total cached files: {len(files)}")
    print(f"\nDate range: {dates_info[0][0]} -> {dates_info[-1][0]}")
    print("Last 3 dates:")
    for dt, rows, nsym, ncols in dates_info[-3:]:
        print(f"  {dt}: {rows} rows, {nsym} stocks, {ncols} factors")

    avg_sym = np.mean([nsym for _, _, nsym, _ in dates_info])
    print(f"\n  Average stocks/day: {avg_sym:.0f}")

    # Check coverage on latest date
    print(f"\nFactor coverage (last date: {dates_info[-1][0]}):")
    latest = pd.read_parquet(files[-1])
    for col in FACTOR_COLS:
        if col in latest.columns:
            pct = latest[col].notna().mean() * 100
            print(f"  {col}: {pct:.0f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Compute all defense factors (v2 with warmup)"
    )
    parser.add_argument("--start-date", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", help="End date (YYYY-MM-DD)")
    parser.add_argument("--verify-only", action="store_true", help="Only verify cache")
    args = parser.parse_args()
    if args.verify_only:
        verify()
        return
    compute_all(args.start_date, args.end_date)
    print("\nVerification:")
    verify()


if __name__ == "__main__":
    main()
