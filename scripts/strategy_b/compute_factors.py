#!/usr/bin/env python3
"""
Strategy B — 从 raw market_data 计算 8 个新因子
"""

from __future__ import annotations

import warnings

warnings.warn(
    "scripts/strategy_b/compute_factors.py is deprecated. Use analysis_v2.ml.platform.components.factors.strategy_b_factors instead.",
    DeprecationWarning,
    stacklevel=2,
)


import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
MARKET = PROJECT_ROOT / "data_cache/market_data/daily"
CACHE = PROJECT_ROOT / "data_cache"
OUTPUT = Path(__file__).resolve().parent / "factors_cache"
OUTPUT.mkdir(parents=True, exist_ok=True)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _load_daily(
    subdir: str, start_ymd: str = "2023-10-01", end_ymd: str = "2026-07-03"
) -> pd.DataFrame:
    import glob as _glob

    base = MARKET / subdir
    p = str(base / "date=*/data.parquet")
    files = sorted(_glob.glob(p))
    if not files:
        raise FileNotFoundError(f"No data found in {base}")
    parts = [pd.read_parquet(f) for f in files]
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    if start_ymd:
        df = df[df["date"] >= start_ymd]
    if end_ymd:
        df = df[df["date"] <= end_ymd]
    return df


def _to_panel(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    return df.pivot_table(index="date", columns="symbol", values=value_col).sort_index()


def _ensure_lower(df: pd.DataFrame) -> pd.DataFrame:
    if "symbol" in df.columns:
        df = df.copy()
        df["symbol"] = df["symbol"].str.lower()
    return df


def _cross_zscore(p: pd.DataFrame) -> pd.DataFrame:
    return p.subtract(p.mean(axis=1), axis=0).div(
        p.std(axis=1).replace(0, np.nan), axis=0
    )


def _cross_rank(p: pd.DataFrame) -> pd.DataFrame:
    return p.rank(axis=1, pct=True, na_option="keep")


def _negate(p: pd.DataFrame) -> pd.DataFrame:
    return -p


# ── Data loading ─────────────────────────────────────────────────────────────


def load_all_raw(csi1000_only: bool = False) -> dict:
    t0 = time.time()
    print("[data] Loading stock_daily ...", end=" ", flush=True)
    sdf = _load_daily("stock_daily")
    sdf = _ensure_lower(sdf)
    print(f"{sdf.shape} ({time.time() - t0:.1f}s)")

    t0 = time.time()
    print("[data] Loading daily_basic ...", end=" ", flush=True)
    bdf = _load_daily("daily_basic")
    bdf = _ensure_lower(bdf)
    print(f"{bdf.shape} ({time.time() - t0:.1f}s)")

    t0 = time.time()
    print("[data] Loading money_flow ...", end=" ", flush=True)
    mdf = _load_daily("money_flow")
    mdf = _ensure_lower(mdf)
    print(f"{mdf.shape} ({time.time() - t0:.1f}s)")

    t0 = time.time()
    print("[data] Loading index_daily ...", end=" ", flush=True)
    idf = _load_daily("index_daily")
    idf = _ensure_lower(idf)
    print(f"{idf.shape} ({time.time() - t0:.1f}s)")

    t0 = time.time()
    print("[data] Loading industry meta ...", end=" ", flush=True)
    ind_df = pd.read_parquet(
        CACHE / "market_data" / "meta" / "industry" / "data.parquet"
    )
    ind_df = _ensure_lower(ind_df)
    print(f"{ind_df.shape} ({time.time() - t0:.1f}s)")

    # Build panels
    close = _to_panel(sdf, "close")
    high = _to_panel(sdf, "high")
    low = _to_panel(sdf, "low")
    volume = _to_panel(sdf, "volume")
    amount = _to_panel(sdf, "amount")
    pb = _to_panel(bdf, "pb")
    circ_mv = _to_panel(bdf, "circ_mv")
    turnover_rate_f = _to_panel(bdf, "turnover_rate_f")
    large_net_inflow = _to_panel(mdf, "large_net_inflow")

    # CSI500 close → qvix_500 substitute
    # Note: _ensure_lower only lowercases "symbol" column, not "index_code".
    # Use case-insensitive match.
    csi500 = idf[idf["index_code"].str.upper() == "000905.SH"].copy()
    close_index = csi500.set_index("date")["close"]
    close_index = close_index.reindex(close.index).ffill()

    panels = {
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
        "amount": amount,
        "pb": pb,
        "circ_mv": circ_mv,
        "turnover_rate_f": turnover_rate_f,
        "large_net_inflow": large_net_inflow,
    }
    if csi1000_only:
        snap = pd.read_parquet(
            CACHE
            / "market_data"
            / "snapshot"
            / "index_components"
            / "date=2025-12-31"
            / "data.parquet"
        )
        snap = _ensure_lower(snap)
        csi1000 = set(snap[snap["index_code"] == "000906.SH"]["symbol"].unique())
        common = sorted(set(close.columns) & csi1000)
        print(f"[data] CSI1000 ∩ universe: {len(common)} stocks")
        for name in panels:
            panels[name] = panels[name].reindex(columns=common)

    # Unpack panels back to locals
    close = panels["close"]
    high = panels["high"]
    low = panels["low"]
    volume = panels["volume"]
    amount = panels["amount"]
    pb = panels["pb"]
    circ_mv = panels["circ_mv"]
    turnover_rate_f = panels["turnover_rate_f"]
    large_net_inflow = panels["large_net_inflow"]

    return {
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
        "amount": amount,
        "pb": pb,
        "circ_mv": circ_mv,
        "turnover_rate_f": turnover_rate_f,
        "large_net_inflow": large_net_inflow,
        "industry_df": ind_df,
        "close_index": close_index,
    }


# ── Industry Neutralization ──────────────────────────────────────────────────


def _ind_neutralize(factor: pd.DataFrame, industry_df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional industry neutralization via OLS.

    For each date, regress factor ranks against industry dummies,
    return residuals (matching ind_neutralize() in the original formula).
    """
    ind_map = dict(zip(industry_df["symbol"].str.lower(), industry_df["industry_code"], strict=False))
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


# ── Factor 实现 ───────────────────────────────────────────────────────────────


def factor_corr_c10_amt20(close, volume, amount) -> pd.DataFrame:
    ts_corr = close.T.rolling(10).corr(volume.T).T
    ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
    val = _cross_zscore(_negate(ts_corr)) + _cross_zscore(_negate(ts_amt_std))
    return _cross_rank(val).fillna(0.5)


def factor_val_pb_amt_corr(close, volume, amount, pb) -> pd.DataFrame:
    ts_corr = close.T.rolling(10).corr(volume.T).T
    ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
    val = (
        _cross_zscore(_negate(pb))
        + _cross_zscore(_negate(ts_amt_std))
        + _cross_zscore(_negate(ts_corr))
    )
    return _cross_rank(val).fillna(0.5)


def factor_xa_qvix500_mom10_amt_corr(
    close, volume, amount, close_index
) -> pd.DataFrame:
    # qvix_500 proxy: CSI500 20d realized vol
    ret = close_index.pct_change().fillna(0)
    rv20 = ret.rolling(20).std(ddof=0) * np.sqrt(252)
    rv20 = rv20.reindex(close.index).ffill()
    # mul(negate(rv20), ts_delta(close,10))
    ts_mom = close - close.shift(10)
    qvix_term = ts_mom.mul(-rv20, axis=0)

    ts_corr = close.T.rolling(10).corr(volume.T).T
    ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
    val = (
        _cross_zscore(qvix_term)
        + _cross_zscore(_negate(ts_amt_std))
        + _cross_zscore(_negate(ts_corr))
    )
    return _cross_rank(val).fillna(0.5)


def factor_val_pb_corr_only(close, volume, pb) -> pd.DataFrame:
    ts_corr = close.T.rolling(10).corr(volume.T).T
    val = _cross_zscore(_negate(pb)) + _cross_zscore(_negate(ts_corr))
    return _cross_rank(val).fillna(0.5)


def factor_corr_c10_only(close, volume) -> pd.DataFrame:
    ts_corr = close.T.rolling(10).corr(volume.T).T
    val = _cross_zscore(_negate(ts_corr))
    return _cross_rank(val).fillna(0.5)


def factor_corr_c10_vol60(close, volume) -> pd.DataFrame:
    ts_corr = close.T.rolling(10).corr(volume.T).T
    ts_vol_std = np.log(volume + 1).T.rolling(60).std().T
    val = _cross_zscore(_negate(ts_corr)) + _cross_zscore(_negate(ts_vol_std))
    return _cross_rank(val).fillna(0.5)


def factor_llr_low_corr_amt(close, volume, amount) -> pd.DataFrame:
    ts_mean = close.T.rolling(60).mean().T
    ts_std = close.T.rolling(60).std(ddof=0).T
    ts_z = (close - ts_mean) / ts_std.replace(0, np.nan)
    ts_corr = close.T.rolling(10).corr(volume.T).T
    ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
    val = (
        _cross_zscore(_negate(ts_z))
        + _cross_zscore(_negate(ts_corr))
        + _cross_zscore(_negate(ts_amt_std))
    )
    return _cross_rank(val).fillna(0.5)


def factor_v34a_simple(
    close,
    volume,
    amount,
    high,
    low,
    circ_mv,
    turnover_rate_f,
    large_net_inflow,
    industry_df=None,
) -> pd.DataFrame:
    """
    v34a_ind_neutral_champion (近似版, 带可选行业中性化).
    """
    ts_corr = close.T.rolling(10).corr(volume.T).T
    narrow = ((high - low) / close).T.rolling(20).mean().T
    ts_mean = close.T.rolling(60).mean().T
    ts_std = close.T.rolling(60).std(ddof=0).T
    llr = (close - ts_mean) / ts_std.replace(0, np.nan)
    # Composite A: corr*0.40 + narrow*0.30 + llr*0.30
    comp_a = (
        _cross_zscore(_negate(ts_corr)) * 0.40
        + _cross_zscore(_negate(narrow)) * 0.30
        + _cross_zscore(_negate(llr)) * 0.30
    )
    # Full: comp_a*0.55 + circ_mv*0.15 + turnover*0.15 + outflow*0.15
    val = (
        _cross_zscore(comp_a) * 0.55
        + _cross_zscore(_negate(circ_mv)) * 0.15
        + _cross_zscore(_negate(turnover_rate_f)) * 0.15
        + _cross_zscore(_negate(large_net_inflow)) * 0.15
    )
    raw = _cross_rank(val).fillna(0.5)
    # Apply industry neutralization (matching v34a_ind_neutral_champion formula)
    if industry_df is not None and not industry_df.empty:
        raw = _ind_neutralize(raw, industry_df)
        raw = raw.fillna(0.5)
    return raw


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Strategy B — 因子计算")
    parser.add_argument("--pool", choices=["csi1000", "all"], default="csi1000")
    parser.add_argument(
        "--factors",
        nargs="+",
        default=[
            "corr_c10_amt20",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "val_pb_corr_only",
            "corr_c10_only",
            "corr_c10_vol60",
            "llr_low_corr_amt",
            "v34a_simple",
        ],
    )
    args = parser.parse_args()

    t_global = time.time()
    print("=" * 80)
    print(f"  Strategy B — Factor Computation ({args.pool})")
    print("=" * 80)

    raw = load_all_raw(csi1000_only=(args.pool == "csi1000"))
    close = raw["close"]
    print(
        f"\n  Close panel: {close.shape}, dates {close.index[0].date()} ~ {close.index[-1].date()}"
    )

    FACTOR_FN = {
        "corr_c10_amt20": lambda: factor_corr_c10_amt20(
            close, raw["volume"], raw["amount"]
        ),
        "val_pb_amt_corr": lambda: factor_val_pb_amt_corr(
            close, raw["volume"], raw["amount"], raw["pb"]
        ),
        "xa_qvix500_mom10_amt_corr": lambda: factor_xa_qvix500_mom10_amt_corr(
            close, raw["volume"], raw["amount"], raw["close_index"]
        ),
        "val_pb_corr_only": lambda: factor_val_pb_corr_only(
            close, raw["volume"], raw["pb"]
        ),
        "corr_c10_only": lambda: factor_corr_c10_only(close, raw["volume"]),
        "corr_c10_vol60": lambda: factor_corr_c10_vol60(close, raw["volume"]),
        "llr_low_corr_amt": lambda: factor_llr_low_corr_amt(
            close, raw["volume"], raw["amount"]
        ),
        "v34a_simple": lambda: factor_v34a_simple(
            close,
            raw["volume"],
            raw["amount"],
            raw["high"],
            raw["low"],
            raw["circ_mv"],
            raw["turnover_rate_f"],
            raw["large_net_inflow"],
            industry_df=raw["industry_df"],
        ),
    }

    for fname in args.factors:
        if fname not in FACTOR_FN:
            print(f"  [SKIP] Unknown factor: {fname}")
            continue
        t0 = time.time()
        print(f"  Computing {fname} ...", end=" ", flush=True)
        try:
            fp = FACTOR_FN[fname]()
            fp.to_parquet(OUTPUT / f"{fname}.parquet")
            print(
                f"done ({time.time() - t0:.1f}s) {fp.shape}, "
                f"mean={fp.mean().mean():.4f} nan={fp.isna().sum().sum()}"
            )
        except Exception as e:
            import traceback

            traceback.print_exc()
            print(f"ERROR: {e}")

    # Save close for backtest
    close.to_parquet(OUTPUT / "close.parquet")
    print(f"\n  [save] close.parquet ({close.shape})")

    print(f"\n{'=' * 80}")
    print(f"  All done! Total: {time.time() - t_global:.1f}s")
    print(f"  Output: {OUTPUT}/")
    for f in sorted(OUTPUT.glob("*.parquet")):
        print(f"    {f.name}")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
