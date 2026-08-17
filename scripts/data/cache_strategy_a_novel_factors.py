#!/usr/bin/env python3
"""
Compute strategy_a_novel factors and cache to data_cache/factors/.

Output: data_cache/factors/YYYY/YYYY-MM-DD/factors_strategy_a_novel.parquet
  Columns: date (str), symbol (str), corr_c10_amt20, ..., v34a_simple (float64)

Usage:
  uv run python scripts/cache_strategy_a_novel_factors.py
  uv run python scripts/cache_strategy_a_novel_factors.py --end-date 2026-07-03
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ANALYSIS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ANALYSIS_DIR))

PROJECT_ROOT = ANALYSIS_DIR
MARKET_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
CACHE_DIR = PROJECT_ROOT / "data_cache"
FACTOR_CACHE_DIR = CACHE_DIR / "factors"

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


def _load_panel(subdir, start_ymd, end_ymd, value_col):
    import glob as _glob

    base = MARKET_DIR / subdir
    files = sorted(_glob.glob(str(base / "date=*/data.parquet")))
    filtered = [
        f
        for f in files
        if start_ymd <= Path(f).parent.name.replace("date=", "") <= end_ymd
    ]
    if not filtered:
        return pd.DataFrame()
    parts = [pd.read_parquet(f) for f in filtered]
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= start_ymd) & (df["date"] <= end_ymd)]
    panel = df.pivot_table(
        index="date", columns="symbol", values=value_col, aggfunc="first"
    )
    panel = panel.sort_index().astype(float)
    panel.columns = panel.columns.str.lower()
    return panel


def _load_index_series(start_ymd, end_ymd, index_code="000905.SH"):
    import glob as _glob

    base = MARKET_DIR / "index_daily"
    files = sorted(_glob.glob(str(base / "date=*/data.parquet")))
    filtered = [
        f
        for f in files
        if start_ymd <= Path(f).parent.name.replace("date=", "") <= end_ymd
    ]
    if not filtered:
        return pd.Series(dtype=float)
    parts = [pd.read_parquet(f) for f in filtered]
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= start_ymd) & (df["date"] <= end_ymd)]
    match = df[df["index_code"].str.lower() == index_code.lower()]
    if match.empty:
        return pd.Series(dtype=float)
    return match.set_index("date")["close"].sort_index()


def _load_industry_map():
    ind_path = CACHE_DIR / "market_data" / "meta" / "industry"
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


def _cross_zscore(fp):
    return fp.subtract(fp.mean(axis=1), axis=0).div(
        fp.std(axis=1).replace(0, np.nan), axis=0
    )


def _cross_rank(fp):
    return fp.rank(axis=1, pct=True, na_option="keep")


def _negate(fp):
    return -fp


def _ind_neutralize(factor, ind_map):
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


def compute_all_factors(
    close,
    volume,
    amount,
    high,
    low,
    pb,
    circ_mv,
    turnover_rate_f,
    money_flow,
    close_index,
    ind_map,
):
    """Compute all 8 novel factors from pre-loaded panels."""
    factors = {}

    ts_corr_10 = close.T.rolling(10).corr(volume.T).T
    log_amt_1 = np.log(amount + 1)
    ts_amt_std_20 = log_amt_1.T.rolling(20).std().T
    log_vol_1 = np.log(volume + 1)
    ts_vol_std_60 = log_vol_1.T.rolling(60).std().T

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
    ret_idx = close_index.pct_change().fillna(0)
    rv20 = ret_idx.rolling(20).std(ddof=0) * np.sqrt(252)
    rv20 = rv20.reindex(close.index).ffill()
    ts_mom = close - close.shift(10)
    qvix_term = ts_mom.mul(-rv20, axis=0)
    val6 = (
        _cross_zscore(qvix_term)
        + _cross_zscore(_negate(ts_amt_std_20))
        + _cross_zscore(_negate(ts_corr_10))
    )
    factors["xa_qvix500_mom10_amt_corr"] = _cross_rank(val6).fillna(0.5)

    # 7. llr_low_corr_amt
    ts_mean_60 = close.T.rolling(60).mean().T
    ts_std_60 = close.T.rolling(60).std(ddof=0).T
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
        raw8 = _ind_neutralize(raw8, ind_map)
        raw8 = raw8.fillna(0.5)
    factors["v34a_simple"] = raw8.sort_index()

    return factors


def _write_factor_panels(factors, start_ymd=None, end_ymd=None):
    """Write factor panels to data_cache/factors/ in daily parquet files."""
    all_dates = sorted(set.union(*[set(f.index) for f in factors.values()]))
    if start_ymd:
        all_dates = [d for d in all_dates if str(d.date()) >= start_ymd]
    if end_ymd:
        all_dates = [d for d in all_dates if str(d.date()) <= end_ymd]

    print(
        f"  Writing {len(factors)} factors x {len(all_dates)} dates to {FACTOR_CACHE_DIR}/"
    )

    fnames = list(factors.keys())
    written = 0
    for dt in all_dates:
        date_str = str(dt.date())
        date_dir = FACTOR_CACHE_DIR / date_str[:4] / date_str
        date_dir.mkdir(parents=True, exist_ok=True)

        out_path = date_dir / "factors_strategy_a_novel.parquet"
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
        written += 1

    print(f"  Written: {written} date files")
    return written


def main():
    parser = argparse.ArgumentParser(
        description="Cache strategy_a_novel factors to data_cache/factors/"
    )
    parser.add_argument("--start-date", default="2023-10-09")
    parser.add_argument("--end-date", default="2026-07-03")
    parser.add_argument(
        "--dry-run", action="store_true", help="Compute but skip writing"
    )
    args = parser.parse_args()

    t_global = time.time()
    print("=" * 80)
    print("  Strategy A Novel — Factor Cache Builder")
    print(f"  Date range: {args.start_date} ~ {args.end_date}")
    print("=" * 80)

    start_ymd, end_ymd = args.start_date, args.end_date

    print("\n[1/3] Loading market data...")
    t0 = time.time()
    close = _load_panel("stock_daily", start_ymd, end_ymd, "close")
    volume = _load_panel("stock_daily", start_ymd, end_ymd, "volume")
    amount = _load_panel("stock_daily", start_ymd, end_ymd, "amount")
    high = _load_panel("stock_daily", start_ymd, end_ymd, "high")
    low = _load_panel("stock_daily", start_ymd, end_ymd, "low")
    pb = _load_panel("daily_basic", start_ymd, end_ymd, "pb")
    circ_mv = _load_panel("daily_basic", start_ymd, end_ymd, "circ_mv")
    turnover_rate_f = _load_panel("daily_basic", start_ymd, end_ymd, "turnover_rate_f")
    money_flow = _load_panel("money_flow", start_ymd, end_ymd, "large_net_inflow")
    close_index = _load_index_series(start_ymd, end_ymd, "000905.SH")
    ind_map = _load_industry_map()
    print(f"  close={close.shape} volume={volume.shape}")
    print(f"  pb={pb.shape} circ_mv={circ_mv.shape}")
    print(f"  money_flow={money_flow.shape} index={len(close_index)}")
    print(f"  industry_map: {len(ind_map)} symbols")
    print(f"  Data loaded: {time.time() - t0:.1f}s")

    print("\n[2/3] Computing 8 factors...")
    t0 = time.time()
    factors = compute_all_factors(
        close,
        volume,
        amount,
        high,
        low,
        pb,
        circ_mv,
        turnover_rate_f,
        money_flow,
        close_index,
        ind_map,
    )
    for name, panel in factors.items():
        print(
            f"  {name:30s}: {panel.shape}  "
            f"mean={panel.mean().mean():.4f}  nan={panel.isna().sum().sum()}"
        )
    print(f"  Factors computed: {time.time() - t0:.1f}s")

    if args.dry_run:
        print("\n[Dry-run] Skipping write.")
        print(
            f"  Would write {len(factors)} factors x {len(factors['corr_c10_amt20'])} dates"
        )
        return 0

    print("\n[3/3] Writing to data_cache/factors/...")
    t0 = time.time()
    n_written = _write_factor_panels(factors, start_ymd, end_ymd)
    print(f"  Cache written: {n_written} date files ({time.time() - t0:.1f}s)")

    print(f"\n{'=' * 80}")
    print(f"  Done! Total time: {time.time() - t_global:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
