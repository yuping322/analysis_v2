#!/usr/bin/env python3
"""
Compute strategy_a_novel factors and cache to data_cache/factors/.

Uses DuckDB for fast data loading (same approach as compute_all_defense_factors.py).

Changes from v1:
  - 2026-07-04: DuckDB-based loading (replaces slow glob-based _load_panel)
  - 2026-07-04: warmup margin (loads extra history so rolling windows work)

Output: data_cache/factors/YYYY/YYYY-MM-DD/factors_strategy_a_novel.parquet
  Columns: date (str), symbol (str), corr_c10_amt20, ..., v34a_simple (float64)

Usage:
    python scripts/cache_strategy_a_novel_factors.py --start-date 2024-01-01 --end-date 2026-07-04
    python scripts/cache_strategy_a_novel_factors.py --verify-only
"""

from __future__ import annotations

import argparse
import time
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

FACTOR_CACHE = Path("data_cache/factors")
NOVEL_FACTOR_NAMES = [
    "corr_c10_amt20",
    "corr_c10_only",
    "corr_c10_vol60",
    "val_pb_amt_corr",
    "val_pb_corr_only",
    "xa_qvix500_mom10_amt_corr",
    "llr_low_corr_amt",
    "v34a_simple",
]
WARMUP_DAYS = 130  # enough for 60-day rolling windows + padding

warnings.filterwarnings("ignore", category=FutureWarning)


def _load_stock_panel(start_date, end_date):
    """Load stock_daily and daily_basic + money_flow via DuckDB, return a flat DataFrame."""
    import duckdb

    where = ""
    if start_date:
        where += f" AND date >= CAST('{start_date}' AS DATE)"
    if end_date:
        where += f" AND date <= CAST('{end_date}' AS DATE)"

    # stock_daily: close, volume, amount, high, low
    sql_sd = f"""
        SELECT date, LOWER(symbol) AS symbol, close, volume, amount, high, low
        FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY date, symbol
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

    # daily_basic: pb, circ_mv, turnover_rate_f
    sql_db = f"""
        SELECT date, LOWER(symbol) AS symbol, pb, circ_mv, turnover_rate_f
        FROM read_parquet(
            'data_cache/market_data/daily/daily_basic/date=*/*.parquet',
            hive_partitioning=true, filename=false
        )
        WHERE 1=1 {where}
        ORDER BY date, symbol
    """

    # money_flow: large_net_inflow
    sql_mf = f"""
        SELECT date, LOWER(symbol) AS symbol, large_net_inflow
        FROM read_parquet(
            'data_cache/market_data/daily/money_flow/date=*/*.parquet',
            hive_partitioning=true, filename=false
        )
        WHERE large_net_inflow IS NOT NULL {where}
        ORDER BY date, symbol
    """

    con = duckdb.connect()
    sd = con.sql(sql_sd).fetchdf()
    db = con.sql(sql_db).fetchdf()
    mf = con.sql(sql_mf).fetchdf()
    con.close()

    sd["date"] = pd.to_datetime(sd["date"])
    db["date"] = pd.to_datetime(db["date"])
    mf["date"] = pd.to_datetime(mf["date"])

    # Merge
    merged = sd.merge(db, on=["date", "symbol"], how="left")
    merged = merged.merge(mf, on=["date", "symbol"], how="left")
    return merged.sort_values(["symbol", "date"]).reset_index(drop=True)



def _load_index_series(start_date, end_date, index_code="000905.SH"):
    """Load CSI 500 close series via DuckDB."""
    import duckdb

    where = ""
    if start_date:
        where += f" AND date >= CAST('{start_date}' AS DATE)"
    if end_date:
        where += f" AND date <= CAST('{end_date}' AS DATE)"

    sql = f"""
        SELECT date, close
        FROM read_parquet(
            'data_cache/market_data/daily/index_daily/date=*/*.parquet',
            hive_partitioning=true, filename=false
        )
        WHERE LOWER(index_code) = '{index_code.lower()}' {where}
        ORDER BY date
    """

    con = duckdb.connect()
    df = con.sql(sql).fetchdf()
    con.close()

    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")["close"].sort_index()


def _load_industry_map():
    """Load industry map from meta/industry."""
    ind_path = Path("data_cache/market_data/meta/industry")
    fetch_dirs = sorted(ind_path.glob("fetch_date=*"))
    if not fetch_dirs:
        return {}
    latest = fetch_dirs[-1]
    parquet_files = sorted(latest.glob("*.parquet"))
    if not parquet_files:
        return {}
    meta = pd.read_parquet(parquet_files[0])
    meta["symbol"] = meta["symbol"].str.lower()
    meta["industry_l2"] = (
        meta.get("industry_l2", meta.get("industry_code", "OTHER"))
        .fillna("OTHER")
        .astype(str)
    )
    return dict(zip(meta["symbol"], meta["industry_l2"], strict=False))


def _pivot(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Pivot a flat DataFrame (date, symbol, col) into a wide panel (date × symbol)."""
    panel = df.pivot_table(index="date", columns="symbol", values=col, aggfunc="first")
    panel = panel.sort_index().astype(float)
    panel.columns = panel.columns.str.lower()
    return panel


def compute_all_factors(
    merged_df: pd.DataFrame, close_index: pd.Series, ind_map: dict
) -> dict:
    """Compute all 8 novel factors from merged flat DataFrame."""
    # Pivot into wide panels
    close = _pivot(merged_df, "close")
    volume = _pivot(merged_df, "volume")
    amount = _pivot(merged_df, "amount")
    high = _pivot(merged_df, "high")
    low = _pivot(merged_df, "low")
    pb = _pivot(merged_df, "pb")
    circ_mv = _pivot(merged_df, "circ_mv")
    turnover_rate_f = _pivot(merged_df, "turnover_rate_f")
    money_flow = _pivot(merged_df, "large_net_inflow")

    factors = {}

    ts_corr_10 = close.T.rolling(10).corr(volume.T).T
    log_amt_1 = np.log(amount + 1)
    ts_amt_std_20 = log_amt_1.T.rolling(20).std().T
    log_vol_1 = np.log(volume + 1)
    ts_vol_std_60 = log_vol_1.T.rolling(60).std().T

    def _cross_zscore(fp):
        return fp.subtract(fp.mean(axis=1), axis=0).div(
            fp.std(axis=1).replace(0, np.nan), axis=0
        )

    def _cross_rank(fp):
        return fp.rank(axis=1, pct=True, na_option="keep")

    def _negate(fp):
        return -fp

    # Shared intermediates
    ts_mean_60 = close.T.rolling(60).mean().T
    ts_std_60 = close.T.rolling(60).std(ddof=0).T
    ret_idx = close_index.pct_change().fillna(0)
    rv20 = ret_idx.rolling(20).std(ddof=0) * np.sqrt(252)
    rv20 = rv20.reindex(close.index).ffill()
    ts_mom = close - close.shift(10)

    # 1. corr_c10_amt20
    val1 = _cross_zscore(_negate(ts_corr_10)) + _cross_zscore(_negate(ts_amt_std_20))
    factors["corr_c10_amt20"] = _cross_rank(val1).fillna(0.5)

    # 2. corr_c10_only
    val2 = _cross_zscore(_negate(ts_corr_10))
    factors["corr_c10_only"] = _cross_rank(val2).fillna(0.5)

    # 3. corr_c10_vol60
    val3 = _cross_zscore(_negate(ts_corr_10)) + _cross_zscore(_negate(ts_vol_std_60))
    factors["corr_c10_vol60"] = _cross_rank(val3).fillna(0.5)

    # 4. val_pb_amt_corr
    val4 = (
        _cross_zscore(_negate(pb))
        + _cross_zscore(_negate(ts_amt_std_20))
        + _cross_zscore(_negate(ts_corr_10))
    )
    factors["val_pb_amt_corr"] = _cross_rank(val4).fillna(0.5)

    # 5. val_pb_corr_only
    val5 = _cross_zscore(_negate(pb)) + _cross_zscore(_negate(ts_corr_10))
    factors["val_pb_corr_only"] = _cross_rank(val5).fillna(0.5)

    # 6. xa_qvix500_mom10_amt_corr
    qvix_term = ts_mom.mul(-rv20, axis=0)
    val6 = (
        _cross_zscore(qvix_term)
        + _cross_zscore(_negate(ts_amt_std_20))
        + _cross_zscore(_negate(ts_corr_10))
    )
    factors["xa_qvix500_mom10_amt_corr"] = _cross_rank(val6).fillna(0.5)

    # 7. llr_low_corr_amt
    ts_z = (close - ts_mean_60) / ts_std_60.replace(0, np.nan)
    val7 = (
        _cross_zscore(_negate(ts_z))
        + _cross_zscore(_negate(ts_corr_10))
        + _cross_zscore(_negate(ts_amt_std_20))
    )
    factors["llr_low_corr_amt"] = _cross_rank(val7).fillna(0.5)

    # 8. v34a_simple
    narrow = ((high - low) / close).T.rolling(20).mean().T
    llr = (close - ts_mean_60) / ts_std_60.replace(0, np.nan)
    comp_a = (
        _cross_zscore(_negate(ts_corr_10)) * 0.40
        + _cross_zscore(_negate(narrow)) * 0.30
        + _cross_zscore(_negate(llr)) * 0.30
    )
    val8 = (
        _cross_zscore(comp_a) * 0.55
        + _cross_zscore(_negate(circ_mv)) * 0.15
        + _cross_zscore(_negate(turnover_rate_f)) * 0.15
        + _cross_zscore(_negate(money_flow)) * 0.15
    )
    raw8 = _cross_rank(val8).fillna(0.5)
    if ind_map:
        raw8 = _fast_ind_neutralize(raw8, ind_map)
        raw8 = raw8.fillna(0.5)
    factors["v34a_simple"] = raw8.sort_index()

    return factors


def _fast_ind_neutralize(factor: pd.DataFrame, ind_map: dict) -> pd.DataFrame:
    """Cross-sectional industry neutralization via OLS (no re-ranking)."""
    result = factor.copy() * np.nan
    for date, row in factor.iterrows():
        valid = row.dropna()
        if len(valid) < 50:
            result.loc[date] = row
            continue
        symbols = valid.index
        ind_codes = [ind_map.get(s, "OTHER") for s in symbols]
        unique_inds = sorted(set(ind_codes))
        if len(unique_inds) <= 1:
            result.loc[date, symbols] = valid.values
            continue
        Y = valid.values
        dummies = pd.get_dummies(ind_codes).drop(
            columns=[unique_inds[0]], errors="ignore"
        )
        X = dummies.values.astype(float)
        try:
            beta = np.linalg.lstsq(X, Y, rcond=None)[0]
            resid = Y - X @ beta
            result.loc[date, symbols] = resid
        except np.linalg.LinAlgError:
            result.loc[date, symbols] = valid.values
    return result


def compute_all(start_date: str | None, end_date: str | None):
    t0 = time.time()

    # Compute warmup start: load extra history so rolling windows work
    if start_date:
        warmup_start = (
            pd.Timestamp(start_date) - timedelta(days=WARMUP_DAYS)
        ).strftime("%Y-%m-%d")
    else:
        warmup_start = None

    # ── Load data ──
    print(f"Loading stock data (warmup from {warmup_start})...")
    merged = _load_stock_panel(warmup_start, end_date)
    if merged.empty:
        print("  No data — exiting.")
        return

    # Trim to output range only
    if start_date:
        mask = merged["date"] >= pd.Timestamp(start_date)
        output_df = merged[mask]
    else:
        output_df = merged

    nunique_sym = output_df["symbol"].nunique()
    nunique_dt = output_df["date"].nunique()
    min_dt = output_df["date"].min()
    max_dt = output_df["date"].max()
    print(f"  Output: {len(output_df)} rows, {nunique_sym} symbols, {nunique_dt} dates")
    print(f"  Date range: {min_dt} -> {max_dt}")

    # ── Load index series (CSI 500) ──
    print("Loading CSI 500 index...")
    close_index = _load_index_series(warmup_start, end_date)
    print(f"  Index: {len(close_index)} days")

    # ── Load industry map ──
    print("Loading industry map...")
    ind_map = _load_industry_map()
    print(f"  Industry map: {len(ind_map)} symbols")

    # ── Compute factors ──
    print("\nComputing 8 novel factors...")
    t1 = time.time()
    factors = compute_all_factors(merged, close_index, ind_map)
    for name, panel in factors.items():
        if panel.empty:
            print(f"  {name:30s}: EMPTY")
        else:
            print(
                f"  {name:30s}: {panel.shape}  "
                f"mean={panel.mean().mean():.4f}  nan={panel.isna().sum().sum()}"
            )
    print(f"  Compute time: {time.time() - t1:.1f}s")

    # ── Cache by date ──
    print("\nCaching by date...")
    write_count = 0
    write_t0 = time.time()

    all_dates = sorted(set.union(*[set(f.index) for f in factors.values()]))
    fnames = list(factors.keys())
    for dt in all_dates:
        date_str = str(dt.date())
        yr = date_str[:4]
        cache_dir = FACTOR_CACHE / yr / date_str
        cache_dir.mkdir(parents=True, exist_ok=True)

        out_path = cache_dir / "factors_strategy_a_novel.parquet"
        if out_path.exists():
            continue

        rows = []
        for fname in fnames:
            panel = factors[fname]
            if dt in panel.index:
                ser = panel.loc[dt].dropna()
                for sym, val in ser.items():
                    rows.append({"date": date_str, "symbol": sym, fname: val})

        if not rows:
            continue

        df = pd.DataFrame(rows)
        pivoted = df.pivot_table(
            index=["date", "symbol"], values=fnames, aggfunc="first"
        ).reset_index()
        cols = ["date", "symbol"] + [f for f in fnames if f in pivoted.columns]
        pivoted = pivoted[cols]
        pivoted.to_parquet(out_path, index=False)
        write_count += 1

    print(f"  Wrote {write_count} date files in {time.time() - write_t0:.1f}s")
    print(f"\n{'=' * 50}")
    print(f"  Total time: {time.time() - t0:.1f}s")
    print(f"  Factors computed: {len(fnames)} factors across {len(all_dates)} dates")
    print(f"{'=' * 50}")

    # ── Summary stats ──
    for name in fnames:
        panel = factors[name]
        if panel.empty:
            continue
        total_possible = len(all_dates) * panel.shape[1]
        valid = panel.notna().sum().sum()
        print(
            f"  {name}: {valid}/{total_possible} non-null ({100 * valid / max(total_possible, 1):.0f}%)"
        )


def verify():
    files = sorted(Path(FACTOR_CACHE).rglob("factors_strategy_a_novel.parquet"))
    if not files:
        print("No cached files found for strategy_a_novel.")
        return

    dates_info = []
    for f in files:
        df = pd.read_parquet(f)
        dt = f.parent.name
        n_sym = df.symbol.nunique()
        n_cols = len([c for c in NOVEL_FACTOR_NAMES if c in df.columns])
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
    for col in NOVEL_FACTOR_NAMES:
        if col in latest.columns:
            pct = latest[col].notna().mean() * 100
            print(f"  {col}: {pct:.0f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Cache strategy_a_novel factors to data_cache/factors/"
    )
    parser.add_argument("--start-date", help="Start date (YYYY-MM-DD)")
    parser.add_argument(
        "--end-date", default="2026-07-04", help="End date (YYYY-MM-DD)"
    )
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
