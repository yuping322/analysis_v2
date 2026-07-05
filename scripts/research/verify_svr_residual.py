#!/usr/bin/env python3
"""
Verify Gyro's SVR residual neutralization method vs WLS neutralization.

Compares IC(WLS residual) vs IC(SVR residual) for factors.
SVR with RBF kernel captures non-linear relationships between factor
and exposure variables (industry, market cap, fundamentals).

Usage:
    uv run python3 scripts/research/verify_svr_residual.py
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from statsmodels.regression.linear_model import WLS

from analysis_v2.core.cli_output import (
    done,
    header,
    kv,
    print_table,
    subheader,
    summary,
)
from analysis_v2.core.factor_cache import FactorCache

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)

START = "2025-01-01"
END = "2026-06-01"

TEST_FACTORS = [
    "market_leverage",
    "roa1",
    "f_score",
    "altman_z",
    "price_1m",
    "raw_daily_close_lag0",
    "sue",
    "yoy_roe",
    "liquidity_amihud",
    "flow_net_mom_20",
]

FIN_FEATURES = [
    "raw_financial_balance_equity_parent",
    "raw_financial_balance_total_shares",
    "raw_financial_balance_total_liabilities",
    "raw_financial_balance_total_assets",
]

CACHE_DIR = Path("data_cache")
FACTORS_DIR = CACHE_DIR / "factors"


def load_industry_data(start: str, end: str) -> dict[str, str]:
    """Load {symbol: industry_name} from the first available date's parquet."""
    s_dt = pd.to_datetime(start)
    e_dt = pd.to_datetime(end)
    for yr_dir in sorted(FACTORS_DIR.iterdir()):
        if not yr_dir.is_dir():
            continue
        for subdir in sorted(yr_dir.iterdir()):
            try:
                dt = pd.to_datetime(subdir.name)
            except Exception:  # noqa: S112
                continue
            if dt < s_dt or dt > e_dt:
                continue
            fp = subdir / "factors_raw.parquet"
            if not fp.exists():
                continue
            try:
                df = pd.read_parquet(fp, columns=["symbol", "raw_industry_industry"])
            except Exception:  # noqa: S112
                continue
            df["symbol"] = df["symbol"].str.lower()
            mapping = {}
            for _, row in df.iterrows():
                ind = row["raw_industry_industry"]
                if pd.notna(ind):
                    mapping[row["symbol"]] = str(ind)
            logger.info(
                "Loaded %d industry mappings from %s", len(mapping), subdir.name
            )
            return mapping
    logger.warning("No industry data found")
    return {}


def sample_dates(dates: list[pd.Timestamp], n: int = 60) -> list[pd.Timestamp]:
    if len(dates) <= n:
        return dates
    step = len(dates) // n
    return dates[::step]


def build_x(
    date: pd.Timestamp,
    close: pd.DataFrame,
    fin: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    min_industry_stocks: int = 10,
) -> pd.DataFrame:
    """Build exposure matrix x for one date.

    Returns DataFrame(index=symbol, columns=features) with complete rows.
    """
    close_s = close.loc[date].dropna()

    mkt_cap_raw: pd.Series | None = None
    fin_data: dict[str, pd.Series] = {}
    for name in FIN_FEATURES:
        panel = fin.get(name)
        if panel is not None and date in panel.index:
            s = panel.loc[date].dropna()
            fin_data[name] = s

    shares = fin_data.get("raw_financial_balance_total_shares")
    if shares is not None:
        common = close_s.index.intersection(shares.index)
        raw = close_s[common] * shares[common]
        raw = raw.replace(0, np.nan).dropna()
        mkt_cap_raw = raw

    if mkt_cap_raw is None or len(mkt_cap_raw) < 50:
        return pd.DataFrame()

    equity = fin_data.get("raw_financial_balance_equity_parent", pd.Series(dtype=float))
    liabilities = fin_data.get(
        "raw_financial_balance_total_liabilities", pd.Series(dtype=float)
    )
    assets = fin_data.get("raw_financial_balance_total_assets", pd.Series(dtype=float))

    mkt_cap_raw.clip(lower=1)
    log_mc = np.log(mkt_cap_raw)

    eq = equity[equity > 0].dropna()
    log_eq = np.log(eq.clip(lower=1))

    lev = (liabilities / assets).replace([np.inf, -np.inf], np.nan).dropna().clip(0, 10)

    cont = pd.DataFrame(
        {"log_market_cap": log_mc, "log_net_assets": log_eq, "leverage": lev}
    )
    cont = cont.dropna()

    ind_series = pd.Series(industry_map)
    ind_series = ind_series[ind_series.index.isin(cont.index)]

    counts = ind_series.value_counts()
    valid = counts[counts >= min_industry_stocks].index
    ind_series = ind_series[ind_series.isin(valid)]

    ind_dummies = pd.get_dummies(ind_series, prefix="ind")

    common_idx = cont.index.intersection(ind_dummies.index)
    cont = cont.loc[common_idx]
    ind_dummies = ind_dummies.loc[common_idx]

    return pd.concat([cont, ind_dummies], axis=1)


def _align_y_x(y: pd.Series, x_mat: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Align y and x by common index, drop NA."""
    common = y.index.intersection(x_mat.index)
    y_a = y[common].dropna()
    x_a = x_mat.loc[y_a.index]
    common2 = y_a.index.intersection(x_a.index)
    y_a = y_a[common2]
    x_a = x_a.loc[common2]
    return y_a, x_a


def neutralize_wls(y: pd.Series, x_mat: pd.DataFrame) -> pd.Series:
    """WLS neutralization: regress y on x with sqrt(market_cap) weights."""
    y_a, x_a = _align_y_x(y, x_mat)
    if len(y_a) < 50:
        return pd.Series(dtype=float)

    x_a = x_a.loc[:, x_a.notna().all(axis=0)]
    if x_a.shape[1] < 2:
        return pd.Series(dtype=float)

    ind_cols = [c for c in x_a.columns if c.startswith("ind_")]
    if ind_cols:
        x_a = x_a.drop(columns=[ind_cols[0]])

    x_a = x_a.astype(np.float64)
    y_a = y_a.astype(np.float64)

    weights = x_a.get("log_market_cap", pd.Series(1.0, index=y_a.index))
    weights = weights.abs().clip(lower=1e-6).astype(np.float64)

    const_cols = [c for c in x_a.columns if x_a[c].dropna().nunique() <= 1]  # noqa: PD101
    x_a = x_a.drop(columns=const_cols)

    try:
        model = WLS(y_a, x_a, weights=weights, missing="drop")
        results = model.fit()
        return pd.Series(y_a.values - results.predict(x_a).values, index=y_a.index)
    except Exception as e:
        logger.warning("WLS error (n=%d): %s", len(y_a), e)
        return pd.Series(dtype=float)


def neutralize_svr(y: pd.Series, x_mat: pd.DataFrame) -> pd.Series:
    """SVR neutralization: fit SVR(RBF), return residual = y - predict(x)."""
    y_a, x_a = _align_y_x(y, x_mat)
    if len(y_a) < 50:
        return pd.Series(dtype=float)

    x_a = x_a.loc[:, x_a.notna().all(axis=0)].astype(np.float64)
    y_a = y_a.astype(np.float64)
    if x_a.shape[1] < 2:
        return pd.Series(dtype=float)

    try:
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_a.values)
        svr = SVR(kernel="rbf", gamma="scale", tol=0.01, max_iter=10000)
        svr.fit(x_scaled, y_a.values)
        pred = svr.predict(x_scaled)
        return pd.Series(y_a.values - pred, index=y_a.index)
    except Exception as e:
        logger.warning("SVR error (n=%d): %s", len(y_a), e)
        return pd.Series(dtype=float)


def _compute_date_ics(  # noqa: PLR0913
    date: pd.Timestamp,
    factor_panel: pd.DataFrame,
    returns: pd.DataFrame,
    close: pd.DataFrame,
    fin: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    ic_store: dict[str, dict[str, float]],
) -> int:
    """Compute raw, WLS, SVR IC for one date. Returns number of successful neutralizations."""
    if (
        date not in factor_panel.index
        or date not in close.index
        or date not in returns.index
    ):
        return 0
    y = factor_panel.loc[date].dropna()
    if len(y) < 50:
        return 0
    x_mat = build_x(date, close, fin, industry_map)
    if x_mat.empty:
        return 0

    r_day = returns.loc[date].dropna()

    raw_common = r_day.index.intersection(y.index)
    if len(raw_common) >= 30:
        ic_store.setdefault("raw", {})[str(date.date())] = float(
            spearmanr(y[raw_common], r_day[raw_common])[0]
        )

    n_ok = 0
    for method, neutralizer in [("wls", neutralize_wls), ("svr", neutralize_svr)]:
        res = neutralizer(y, x_mat)
        if not res.empty:
            common_sym = r_day.index.intersection(res.index)
            if len(common_sym) >= 30:
                ic_store.setdefault(method, {})[str(date.date())] = float(
                    spearmanr(res[common_sym], r_day[common_sym])[0]
                )
            n_ok += 1
    return n_ok


def _build_result_dict(
    ic_store: dict[str, dict[str, float]], n_ok: int, elapsed: float
) -> dict:
    """Build result dict from stored IC values."""
    if "raw" not in ic_store:
        ic_store["raw"] = {}

    result = {}
    for label in ["raw", "wls", "svr"]:
        vals = list(ic_store.get(label, {}).values())
        if not vals:
            result[label] = {
                "mean_ic": np.nan,
                "std_ic": np.nan,
                "ir": np.nan,
                "n_days": 0,
            }
            if label != "raw":
                result[f"{label}_ic_diff"] = np.nan
                result[f"{label}_ir_diff"] = np.nan
            continue

        arr = np.array([v for v in vals if not np.isnan(v)])
        if len(arr) < 2:
            result[label] = {
                "mean_ic": float(np.nanmean(arr)) if len(arr) > 0 else np.nan,
                "std_ic": np.nan,
                "ir": np.nan,
                "n_days": len(arr),
            }
        else:
            mean_ic = float(np.mean(arr))
            std_ic = float(np.std(arr, ddof=1))
            ir = float(mean_ic / std_ic * np.sqrt(len(arr))) if std_ic > 0 else np.nan
            result[label] = {
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "ir": ir,
                "n_days": len(arr),
            }

        if label != "raw":
            r_mean = result["raw"].get("mean_ic", np.nan)
            m_mean = result[label].get("mean_ic", np.nan)
            result[f"{label}_ic_diff"] = (
                m_mean - r_mean
                if not (np.isnan(m_mean) or np.isnan(r_mean))
                else np.nan
            )
            r_ir = result["raw"].get("ir", np.nan)
            m_ir = result[label].get("ir", np.nan)
            result[f"{label}_ir_diff"] = (
                m_ir - r_ir if not (np.isnan(m_ir) or np.isnan(r_ir)) else np.nan
            )

    result["n_dates_processed"] = n_ok
    result["elapsed"] = elapsed
    return result


def neutralize_factor(  # noqa: PLR0913
    factor_panel: pd.DataFrame,
    returns: pd.DataFrame,
    close: pd.DataFrame,
    fin: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    dates: list[pd.Timestamp],
) -> dict:
    """Neutralize factor and compute IC for each method."""
    ic_store: dict[str, dict[str, float]] = {}
    n_ok = 0
    t0 = time.time()

    for date in dates:
        n_ok += _compute_date_ics(
            date, factor_panel, returns, close, fin, industry_map, ic_store
        )

    return _build_result_dict(ic_store, n_ok, time.time() - t0)


def print_results(results: dict[str, dict]) -> None:
    rows = []
    for fname in sorted(results):
        r = results[fname]
        rows.append(
            {
                "factor": fname[:24],
                "raw_ic": r.get("raw", {}).get("mean_ic", np.nan),
                "wls_ic": r.get("wls", {}).get("mean_ic", np.nan),
                "svr_ic": r.get("svr", {}).get("mean_ic", np.nan),
                "wls_ir": r.get("wls", {}).get("ir", np.nan),
                "svr_ir": r.get("svr", {}).get("ir", np.nan),
                "wls_\u0394ic": r.get("wls_ic_diff", np.nan),
                "svr_\u0394ic": r.get("svr_ic_diff", np.nan),
                "dates": r.get("raw", {}).get("n_days", 0),
            }
        )

    df = pd.DataFrame(rows)
    print_table(df, "IC Comparison: Raw vs WLS vs SVR")

    valid = df.dropna(subset=["wls_\u0394ic", "svr_\u0394ic"])
    summary(
        {
            "factors": len(valid),
            "avg raw IC": f"{valid['raw_ic'].mean():.6f}",
            "avg WLS IC": f"{valid['wls_ic'].mean():.6f}",
            "avg SVR IC": f"{valid['svr_ic'].mean():.6f}",
            "avg WLS IR": f"{valid['wls_ir'].mean():.4f}",
            "avg SVR IR": f"{valid['svr_ir'].mean():.4f}",
            "WLS wins": int((valid["wls_\u0394ic"] > valid["svr_\u0394ic"]).sum()),
            "SVR wins": int((valid["svr_\u0394ic"] > valid["wls_\u0394ic"]).sum()),
        },
        "Overall Summary",
    )


def main():
    header("SVR Residual Neutralization vs WLS", width=72)
    kv("Period", f"{START} \u2192 {END}")
    kv("Factors", ", ".join(TEST_FACTORS))
    print()

    t0 = time.time()
    cache = FactorCache()

    subheader("Loading factors and returns")
    factors, returns = cache.with_returns(TEST_FACTORS, START, END, ffill_days=5)
    print(f"  Factors loaded: {len(factors)}, returns: {returns.shape}")

    subheader("Loading market data")
    market = cache.load_market_panel(START, END, columns=["close"])
    close = market.get("close", pd.DataFrame())
    print(f"  Close panel: {close.shape}")

    subheader("Loading financial neutralization features")
    fin = cache.get_many(FIN_FEATURES, START, END, ffill_days=10, ohlcv_fallback=False)
    print(f"  Financial panels loaded: {len(fin)}")
    for name, panel in fin.items():
        nona = panel.notna().sum(axis=1).dropna()
        print(f"    {name}: dates={len(panel)}, symbols={nona.max():.0f}")

    subheader("Loading industry mapping")
    industry_map = load_industry_data(START, END)
    print(f"  Industries: {len(set(industry_map.values()))}")
    print(f"  Stocks with industry: {len(industry_map)}")

    factor_date_sets = [set(f.index) for f in factors.values()]
    common_dates = sorted(
        set(close.index)
        & set(returns.index)
        & (set.intersection(*factor_date_sets) if factor_date_sets else set())
    )
    print(f"  Common dates: {len(common_dates)}")

    sample_dts = sample_dates(common_dates, n=60)
    print(
        f"  Processing dates: {len(sample_dts)} ({sample_dts[0].date()} \u2192 {sample_dts[-1].date()})"
    )

    kv("Data loading time", f"{time.time() - t0:.1f}s")

    results: dict[str, dict] = {}

    header("Per-Factor Neutralization", width=72)

    for i, fname in enumerate(TEST_FACTORS):
        if fname not in factors:
            print(
                f"  [{i + 1}/{len(TEST_FACTORS)}] {fname} \u2014 not available, skipping"
            )
            continue

        factor_panel = factors[fname]
        res = neutralize_factor(
            factor_panel, returns, close, fin, industry_map, sample_dts
        )
        results[fname] = res

        r = res.get("raw", {})
        w = res.get("wls", {})
        s = res.get("svr", {})
        r_ic = r.get("mean_ic", np.nan)
        w_ic = w.get("mean_ic", np.nan)
        s_ic = s.get("mean_ic", np.nan)
        w_d = res.get("wls_ic_diff", np.nan)
        s_d = res.get("svr_ic_diff", np.nan)
        r_nd = r.get("n_days", 0)
        print(
            f"  [{i + 1}/{len(TEST_FACTORS)}] {fname:<30s}"
            f"raw={r_ic:.4f}  wls={w_ic:.4f}({w_d:+.4f})  "
            f"svr={s_ic:.4f}({s_d:+.4f})  n_day={r_nd}"
        )

    header("Summary", width=72)
    print_results(results)

    done("Verification complete")


if __name__ == "__main__":
    main()
