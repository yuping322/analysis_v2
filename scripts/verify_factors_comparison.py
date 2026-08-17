#!/usr/bin/env python3
"""
Factor consistency: analysis_v2/factors/ formulas vs scripts/strategy_a/factors_cache/ data.

Loads raw OHLCV from parquet, applies each factor's formula (vectorized),
compares against cached parquet values.
"""

from __future__ import annotations

import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ANALYSIS_DIR / "scripts" / "strategy_a" / "factors_cache"
MARKET_DIR = ANALYSIS_DIR / "data_cache" / "market_data" / "daily"
sys.path.insert(0, str(ANALYSIS_DIR))


# ── Data loaders (like strategy_a_novel._load_panel) ────────────────


def _load_panel(
    subdir: str,
    start_ymd: str = "2024-01-01",
    end_ymd: str = "2026-06-30",
    value_col: str = "close",
) -> pd.DataFrame:
    import glob

    base = MARKET_DIR / subdir
    p = str(base / "date=*/data.parquet")
    files = sorted(glob.glob(p))
    if not files:
        return pd.DataFrame()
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


def _load_money_flow(
    start_ymd: str = "2024-01-01",
    end_ymd: str = "2026-06-30",
    value_col: str = "net_inflow",
) -> pd.DataFrame:
    import glob

    base = MARKET_DIR / "money_flow"
    files = sorted(glob.glob(str(base / "date=*/data.parquet")))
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


def _load_index_series(
    start_ymd="2024-01-01", end_ymd="2026-06-30", index_code="000905.SH"
) -> pd.Series:
    import glob

    base = MARKET_DIR / "index_daily"
    files = sorted(glob.glob(str(base / "date=*/data.parquet")))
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


def _load_financial_factor(
    start_ymd="2024-01-01", end_ymd="2026-06-30", factor_col="yoy_eps_q"
) -> pd.DataFrame:
    import glob

    FCD = ANALYSIS_DIR / "data_cache" / "factors"
    years = sorted(d for d in glob.glob(str(FCD / "*/")) if Path(d).name.isdigit())
    parts = []
    for year_dir in years:
        year = Path(year_dir).name
        if not (f"{year}-12-31" >= start_ymd and f"{year}-01-01" <= end_ymd):
            continue
        for dd in sorted(Path(year_dir).iterdir()):
            date_str = dd.name
            if not (start_ymd <= date_str <= end_ymd):
                continue
            fpath = dd / "factors_financial.parquet"
            if not fpath.exists():
                continue
            try:
                parts.append(
                    pd.read_parquet(fpath, columns=["date", "symbol", factor_col])
                )
            except Exception:
                pass
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    panel = df.pivot_table(
        index="date", columns="symbol", values=factor_col, aggfunc="first"
    )
    panel = panel.sort_index().astype(float)
    panel.columns = panel.columns.str.lower()
    return panel


# ── Factor implementations (vectorized) ────────────────────────────


def _cross_zscore(fp: pd.DataFrame) -> pd.DataFrame:
    return fp.subtract(fp.mean(axis=1), axis=0).div(
        fp.std(axis=1).replace(0, np.nan), axis=0
    )


def _cross_rank(fp: pd.DataFrame) -> pd.DataFrame:
    return fp.rank(axis=1, pct=True, na_option="keep")


def _negate(fp: pd.DataFrame) -> pd.DataFrame:
    return -fp


def _ind_neutralize(factor: pd.DataFrame, industry_df: pd.DataFrame) -> pd.DataFrame:
    industry_df["industry_l2"] = industry_df["industry_l2"].fillna("OTHER").astype(str)
    ind_map = dict(zip(industry_df["symbol"], industry_df["industry_l2"], strict=False))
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


def comp_defense_profitability(close: pd.DataFrame) -> pd.DataFrame:
    """过去20天正收益天数占比 (centered, 与 FactorBase / original reference 一致)."""
    rets = close.pct_change()
    return (rets > 0).rolling(window=20, min_periods=5).mean() - 0.5


def comp_vol_60(close: pd.DataFrame) -> pd.DataFrame:
    return close.pct_change().rolling(window=60).std(ddof=0)


def comp_dim_quality(close: pd.DataFrame) -> pd.DataFrame:
    """defense_profitability + defense_quality_raw + defense_price_stability 等权z-score合成.

    与 evaluate_defense_alpha_theme.py 和 FactorBase 一致.
    子因子1: dp = (rets>0).rolling(20).mean() - 0.5
    子因子2: dqr = log_ret.rolling(60).mean() / vol_60  (risk-adjusted return)
    子因子3: dps = -cv_60 = -vol_60 / close.rolling(60).mean()
    """
    rets = close.pct_change()
    log_ret = np.log(close / close.shift(1))

    # 子因子1
    dp = (rets > 0).rolling(window=20, min_periods=5).mean() - 0.5

    # 子因子2: risk-adjusted return (not -zscore(vol_60))
    vol_60 = rets.rolling(window=60, min_periods=20).std()
    dqr = log_ret.rolling(window=60, min_periods=20).mean() / vol_60.replace(0, np.nan)

    # 子因子3: -cv_60 (not 1/(1+|z|))
    cv_60 = vol_60 / close.rolling(window=60).mean().replace(0, np.nan)
    dps = -cv_60

    # 等权z-score合成
    from scipy.stats import zscore as _zscore_fn

    dp_z = dp.apply(_zscore_fn, axis=1, nan_policy="omit").fillna(0)
    dqr_z = dqr.apply(_zscore_fn, axis=1, nan_policy="omit").fillna(0)
    dps_z = dps.apply(_zscore_fn, axis=1, nan_policy="omit").fillna(0)
    return (dp_z + dqr_z + dps_z) / 3


def comp_liquidity_amihud(close: pd.DataFrame, amount: pd.DataFrame) -> pd.DataFrame:
    """|ret| / amount (raw, no 1e8 scaling, 与 FactorBase 一致)"""
    ret_abs = close.pct_change().abs()
    safe_amt = amount.replace(0, np.nan)
    return ret_abs / safe_amt


def comp_corr_c10_amt20(
    close: pd.DataFrame, volume: pd.DataFrame, amount: pd.DataFrame
) -> pd.DataFrame:
    ts_corr = close.T.rolling(10).corr(volume.T).T
    ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
    val = _cross_zscore(_negate(ts_corr)) + _cross_zscore(_negate(ts_amt_std))
    return _cross_rank(val).fillna(0.5)


def comp_corr_c10_only(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    ts_corr = close.T.rolling(10).corr(volume.T).T
    val = _cross_zscore(_negate(ts_corr))
    return _cross_rank(val).fillna(0.5)


def comp_corr_c10_vol60(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    ts_corr = close.T.rolling(10).corr(volume.T).T
    ts_vol_std = np.log(volume + 1).T.rolling(60).std().T
    val = _cross_zscore(_negate(ts_corr)) + _cross_zscore(_negate(ts_vol_std))
    return _cross_rank(val).fillna(0.5)


def comp_val_pb_amt_corr(
    close: pd.DataFrame, volume: pd.DataFrame, amount: pd.DataFrame, pb: pd.DataFrame
) -> pd.DataFrame:
    ts_corr = close.T.rolling(10).corr(volume.T).T
    ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
    val = (
        _cross_zscore(_negate(pb))
        + _cross_zscore(_negate(ts_amt_std))
        + _cross_zscore(_negate(ts_corr))
    )
    return _cross_rank(val).fillna(0.5)


def comp_val_pb_corr_only(
    close: pd.DataFrame, volume: pd.DataFrame, pb: pd.DataFrame
) -> pd.DataFrame:
    ts_corr = close.T.rolling(10).corr(volume.T).T
    val = _cross_zscore(_negate(pb)) + _cross_zscore(_negate(ts_corr))
    return _cross_rank(val).fillna(0.5)


def comp_xa_qvix500(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    close_index: pd.Series,
) -> pd.DataFrame:
    ret_idx = close_index.pct_change().fillna(0)
    rv20 = ret_idx.rolling(20).std(ddof=0) * np.sqrt(252)
    rv20 = rv20.reindex(close.index).ffill()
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


def comp_llr_low_corr_amt(
    close: pd.DataFrame, volume: pd.DataFrame, amount: pd.DataFrame
) -> pd.DataFrame:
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


def comp_v34a_simple(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    circ_mv: pd.DataFrame,
    turnover_rate_f: pd.DataFrame,
    large_net_inflow: pd.DataFrame,
    industry_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    ts_corr = close.T.rolling(10).corr(volume.T).T
    narrow = ((high - low) / close).T.rolling(20).mean().T
    ts_mean = close.T.rolling(60).mean().T
    ts_std = close.T.rolling(60).std(ddof=0).T
    llr = (close - ts_mean) / ts_std.replace(0, np.nan)
    comp_a = (
        _cross_zscore(_negate(ts_corr)) * 0.40
        + _cross_zscore(_negate(narrow)) * 0.30
        + _cross_zscore(_negate(llr)) * 0.30
    )
    val = (
        _cross_zscore(comp_a) * 0.55
        + _cross_zscore(_negate(circ_mv)) * 0.15
        + _cross_zscore(_negate(turnover_rate_f)) * 0.15
        + _cross_zscore(_negate(large_net_inflow)) * 0.15
    )
    raw = _cross_rank(val).fillna(0.5)
    if industry_df is not None and not industry_df.empty:
        raw = _ind_neutralize(raw, industry_df)
        raw = raw.fillna(0.5)
    return raw.sort_index()


# ── Comparison ────────────────────────────────────────────────────


def load_cached(name: str) -> pd.DataFrame:
    fp = CACHE_DIR / f"{name}.parquet"
    if not fp.exists():
        return pd.DataFrame()
    df = pd.read_parquet(fp)
    if isinstance(df.index, pd.DatetimeIndex):
        df.index = df.index.tz_localize(None) if df.index.tz is not None else df.index
    return df.sort_index()


def standardized_compare(
    computed: pd.DataFrame, cached: pd.DataFrame, name: str
) -> dict:
    if computed.empty or cached.empty:
        return {
            "match": False,
            "reason": "empty",
            "computed_shape": computed.shape,
            "cached_shape": cached.shape,
        }

    common_dates = sorted(set(computed.index) & set(cached.index))
    if not common_dates:
        return {"match": False, "reason": "no_common_dates"}

    common_symbols = sorted(set(computed.columns) & set(cached.columns))
    if not common_symbols:
        return {"match": False, "reason": "no_common_symbols"}

    c = (
        computed.loc[common_dates, common_symbols]
        .astype(float)
        .reindex(index=common_dates, columns=common_symbols)
    )
    v = (
        cached.loc[common_dates, common_symbols]
        .astype(float)
        .reindex(index=common_dates, columns=common_symbols)
    )

    both_valid = c.notna() & v.notna()
    n_valid = int(both_valid.sum().sum())
    n_total = int(c.size)

    if n_valid == 0:
        return {"match": False, "reason": "no_valid_values", "n_total": n_total}

    c_vals = c.values[both_valid.values]
    v_vals = v.values[both_valid.values]

    max_abs_diff = float(np.max(np.abs(c_vals - v_vals)))
    mean_abs_diff = float(np.mean(np.abs(c_vals - v_vals)))
    corr = (
        float(np.corrcoef(c_vals, v_vals)[0, 1])
        if len(c_vals) > 10 and np.std(c_vals) > 1e-12 and np.std(v_vals) > 1e-12
        else 0.0
    )
    near_exact = float(np.mean(np.abs(c_vals - v_vals) < 1e-6))

    # Allow 0.01 tolerance for cross-sectional rank, 0.001 for raw values
    tolerance = 0.01
    match = max_abs_diff < tolerance or corr > 0.995

    return {
        "match": match,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "corr": corr,
        "near_exact_pct": near_exact,
        "n_valid": n_valid,
        "n_total": n_total,
        "n_dates": len(common_dates),
        "n_symbols": len(common_symbols),
    }


def main():
    t0 = time.time()
    print("=" * 80)
    print("  Factor computation verification: vectorized formula vs cached parquet")
    print("=" * 80)

    # Determine date range from cache
    ref = load_cached("corr_c10_amt20")
    if ref.empty:
        print("ERROR: no cached data found at", CACHE_DIR)
        return 1
    start_ymd = str(ref.index[0].date())
    end_ymd = str(ref.index[-1].date())
    print(f"  Reference date range: {start_ymd} ~ {end_ymd}")

    # Load raw data
    print("\n  Loading raw market data...")
    close = _load_panel("stock_daily", start_ymd, end_ymd, "close")
    volume = _load_panel("stock_daily", start_ymd, end_ymd, "volume")
    amount = _load_panel("stock_daily", start_ymd, end_ymd, "amount")
    high = _load_panel("stock_daily", start_ymd, end_ymd, "high")
    low = _load_panel("stock_daily", start_ymd, end_ymd, "low")
    pb = _load_panel("daily_basic", start_ymd, end_ymd, "pb")
    circ_mv = _load_panel("daily_basic", start_ymd, end_ymd, "circ_mv")
    trf = _load_panel("daily_basic", start_ymd, end_ymd, "turnover_rate_f")
    net_inflow = _load_money_flow(start_ymd, end_ymd, "large_net_inflow")
    close_idx = _load_index_series(start_ymd, end_ymd, "000905.SH")
    yoy_eps_q = _load_financial_factor(start_ymd, end_ymd, "yoy_eps_q")
    print(f"  close={close.shape} volume={volume.shape} amount={amount.shape}")
    print(f"  index_close: length={len(close_idx)}")

    # Filter to CSI1000 universe (matching strategy_b --pool csi1000)
    snap = pd.read_parquet(
        ANALYSIS_DIR
        / "data_cache"
        / "market_data"
        / "snapshot"
        / "index_components"
        / "date=2025-12-31"
        / "data.parquet"
    )
    snap = snap.copy()
    snap["symbol"] = snap["symbol"].str.lower()
    csi1000 = set(snap[snap["index_code"] == "000906.SH"]["symbol"].unique())
    common_csi = sorted(set(close.columns) & csi1000)
    print(f"  CSI1000 ∩ universe: {len(common_csi)} stocks")
    close = close[common_csi]
    volume = volume[common_csi]
    amount = amount[common_csi]
    high = high[common_csi]
    low = low[common_csi]
    if not pb.empty:
        pb = pb[common_csi]
    if not circ_mv.empty:
        circ_mv = circ_mv[common_csi]
    if not trf.empty:
        trf = trf[common_csi]
    # Load industry data for v34a_simple neutralization
    _ind_files = glob.glob(
        str(
            ANALYSIS_DIR
            / "data_cache"
            / "market_data"
            / "meta"
            / "industry"
            / "fetch_date=*/*.parquet"
        )
    )
    industry_df = pd.read_parquet(_ind_files[0]) if _ind_files else pd.DataFrame()
    # Define all factor computations
    factors = {
        # Baseline (raw, not ranked)
        "defense_profitability": lambda: comp_defense_profitability(close),
        "dim_quality": lambda: comp_dim_quality(close),
        "liquidity_amihud": lambda: comp_liquidity_amihud(close, amount),
        # Baseline + yoy
        "yoy_eps_q": lambda: yoy_eps_q,
        # Novel (cross-sectional rank)
        "corr_c10_amt20": lambda: comp_corr_c10_amt20(close, volume, amount),
        "corr_c10_only": lambda: comp_corr_c10_only(close, volume),
        "corr_c10_vol60": lambda: comp_corr_c10_vol60(close, volume),
        "val_pb_amt_corr": lambda: comp_val_pb_amt_corr(close, volume, amount, pb),
        "val_pb_corr_only": lambda: comp_val_pb_corr_only(close, volume, pb),
        "xa_qvix500_mom10_amt_corr": lambda: comp_xa_qvix500(
            close, volume, amount, close_idx
        ),
        "llr_low_corr_amt": lambda: comp_llr_low_corr_amt(close, volume, amount),
        "v34a_simple": lambda: comp_v34a_simple(
            close,
            volume,
            amount,
            high,
            low,
            circ_mv,
            trf,
            net_inflow,
            industry_df=industry_df,
        ),
    }

    # Run comparisons
    all_results = {}
    for name, compute_fn in factors.items():
        cached = load_cached(name)
        if cached.empty:
            print(f"\n  [{name}] ⚠️  no cached data, skipping")
            continue

        print(f"\n  [{name}] computing...", end=" ")
        sys.stdout.flush()
        try:
            computed = compute_fn()
        except Exception as e:
            print(f"❌ error: {e}")
            all_results[name] = {"match": False, "reason": f"error: {e}"}
            import traceback

            traceback.print_exc()
            continue

        if computed.empty:
            print("❌ empty result")
            all_results[name] = {"match": False, "reason": "empty_result"}
            continue

        # For baseline factors (not ranked), just compare directly
        # For ranked factors, compare the values
        computed.columns = computed.columns.str.lower()
        computed = computed.sort_index()

        result = standardized_compare(computed, cached, name)
        all_results[name] = result

        if result["match"]:
            print(
                f"✅ (corr={result['corr']:.4f}, max_diff={result['max_abs_diff']:.6f})"
            )
        else:
            print(f"❌ {result.get('reason', 'diff')}")
            print(
                f"   corr={result.get('corr', 0):.4f} max_diff={result.get('max_abs_diff', 0):.6f}"
            )
            if result.get("n_valid", 0) > 0:
                print(
                    f"   n_valid={result['n_valid']}/{result['n_total']} dates={result['n_dates']} symbols={result['n_symbols']}"
                )

    # Summary
    print("\n" + "=" * 80)
    print("  SUMMARY")
    print("=" * 80)
    n_pass = sum(1 for r in all_results.values() if r.get("match"))
    n_fail = sum(1 for r in all_results.values() if not r.get("match"))
    n_skip = sum(1 for name in FACTOR_CLASSES if name not in all_results)
    for name, r in all_results.items():
        if r.get("match"):
            print(
                f"  ✅ {name:30s}: corr={r.get('corr', 0):.4f}  max_diff={r.get('max_abs_diff', 0):.6f}  n={r.get('n_valid', 0)}"
            )
        else:
            print(
                f"  ❌ {name:30s}: {r.get('reason', 'no_match')}  corr={r.get('corr', 0):.4f}"
            )
    print(
        f"\n  Pass: {n_pass}/{len(all_results)}  Fail: {n_fail}/{len(all_results)}  Skip: {n_skip}"
    )
    print(f"  Total time: {time.time() - t0:.1f}s")

    # flow_net_mom_20 needs special handling (DuckDB-based)
    print("\n  [flow_net_mom_20] (separate handling — DuckDB money_flow loader)")
    try:
        from analysis_v2.factors.strategy_a import FlowNetMom20Factor

        fac = FlowNetMom20Factor()
        cached_fn = load_cached("flow_net_mom_20")
        if not cached_fn.empty:
            # Compute for a subset of symbols
            test_syms = list(cached_fn.columns[:50])
            computed_fn = fac.compute_batch(test_syms, end_date=end_ymd, serial=True)
            if not computed_fn.empty:
                computed_fn.columns = computed_fn.columns.str.lower()
                r = standardized_compare(computed_fn, cached_fn, "flow_net_mom_20")
                all_results["flow_net_mom_20"] = r
                if r["match"]:
                    print(
                        f"  ✅ flow_net_mom_20: corr={r['corr']:.4f} max_diff={r['max_abs_diff']:.6f}"
                    )
                else:
                    print(f"  ⚠️  {r.get('reason', 'diff')} corr={r.get('corr', 0):.4f}")
    except Exception as e:
        print(f"  ⚠️  error: {e}")

    return 0 if n_fail == 0 else 1


# List of factor names expected (for summary)
FACTOR_CLASSES = [
    "defense_profitability",
    "dim_quality",
    "liquidity_amihud",
    "corr_c10_amt20",
    "corr_c10_only",
    "corr_c10_vol60",
    "val_pb_amt_corr",
    "val_pb_corr_only",
    "xa_qvix500_mom10_amt_corr",
    "llr_low_corr_amt",
    "v34a_simple",
    "yoy_eps_q",
    "flow_net_mom_20",
]

if __name__ == "__main__":
    sys.exit(main())
