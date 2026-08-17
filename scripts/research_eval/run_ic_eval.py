#!/usr/bin/env python3
"""IC evaluation for cross-asset factors.

Two IC modes:
  1. Cross-sectional IC (across hs300/csi500/sz50 each date)
     For each date, rank 3 pools by factor value and by forward return (ETF-based),
     compute Spearman correlation. Average over all dates.

  2. Per-pool full-sample IC (for each pool separately)
     Full-sample Spearman correlation between factor(t) and forward_return(t+h)
     within each pool's time series, with p-value.
     For basis-family factors, also runs raw (unranked) basis evaluation.

No scipy.optimize. No portfolio optimization.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from factors.cross_asset_momentum import FACTOR_REGISTRY as MOM_REGISTRY
from factors.cross_asset_momentum import POOLS

ROOT = Path(__file__).resolve().parent.parent
ETF_DIR = ROOT / "data_cache" / "etf"

ETF_FILES = {
    "hs300": "510300.parquet",
    "csi500": "510500.parquet",
    "sz50": "510050.parquet",
}


def load_etf_returns() -> dict[str, pd.DataFrame]:
    result = {}
    for pool, fname in ETF_FILES.items():
        df = pd.read_parquet(ETF_DIR / fname)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        df["ret_1d"] = df["close"].pct_change(1).shift(-1)
        df["ret_5d"] = df["close"].pct_change(5).shift(-5)
        df["ret_20d"] = df["close"].pct_change(20).shift(-20)
        result[pool] = df.set_index("date")[["close", "ret_1d", "ret_5d", "ret_20d"]]
    return result


def _get_raw_basis_df() -> pd.DataFrame:
    """Return raw (unranked) basis values: index=date, columns=pool."""
    from factors.cross_asset_momentum import _aligned

    raw = {}
    for pool in POOLS:
        m = _aligned(pool)
        raw[pool] = m.set_index("date")["basis"]
    return pd.DataFrame(raw).sort_index()


def cross_sectional_ic(
    factor_df: pd.DataFrame,
    etf_returns: dict[str, pd.DataFrame],
    horizon: str = "ret_5d",
) -> dict:
    """Cross-sectional IC across pools per date."""
    common_dates = factor_df.index
    ic_list: list[float] = []
    for dt in common_dates:
        factor_row = factor_df.loc[dt]
        fwd_rets = {}
        for pool in POOLS:
            if pool in etf_returns and dt in etf_returns[pool].index:
                fwd_rets[pool] = etf_returns[pool].loc[dt, horizon]
            else:
                fwd_rets[pool] = np.nan
        valid_pools = [
            p
            for p in POOLS
            if p in factor_row.index
            and not pd.isna(factor_row[p])
            and not pd.isna(fwd_rets.get(p, np.nan))
        ]
        if len(valid_pools) < 2:
            continue
        x = factor_row[valid_pools].values.astype(float)
        y = np.array([fwd_rets[p] for p in valid_pools], dtype=float)
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            continue
        rho, _ = spearmanr(x, y, nan_policy="omit")
        ic_list.append(rho)

    ic_series = pd.Series(ic_list).dropna()
    if len(ic_series) == 0:
        return {"mean_ic": np.nan, "ic_ir": np.nan, "win_rate": np.nan, "n_dates": 0}
    mean_ic = ic_series.mean()
    ic_std = ic_series.std()
    ic_ir = mean_ic / ic_std if ic_std > 1e-12 else 0.0
    win_rate = (ic_series > 0).mean()
    return {
        "mean_ic": round(float(mean_ic), 6),
        "ic_ir": round(float(ic_ir), 4),
        "win_rate": round(float(win_rate), 4),
        "n_dates": len(ic_series),
    }


def per_pool_full_sample_ic(
    factor_df: pd.DataFrame,
    etf_returns: dict[str, pd.DataFrame],
    horizon: str = "ret_5d",
) -> dict[str, dict]:
    """Full-sample Spearman IC for each pool: factor(t) ~ forward_return(t+h)."""
    results = {}
    for pool in POOLS:
        if pool not in factor_df.columns:
            results[pool] = _nan_result()
            continue
        fv = factor_df[pool].dropna()
        if not isinstance(fv.index, pd.DatetimeIndex):
            try:
                fv.index = pd.to_datetime(fv.index)
            except Exception:
                results[pool] = _nan_result()
                continue
        if pool not in etf_returns:
            results[pool] = _nan_result()
            continue
        rets = etf_returns[pool][horizon].dropna()
        common = fv.index.intersection(rets.index)
        if len(common) < 10:
            results[pool] = {
                "mean_ic": np.nan,
                "p_value": np.nan,
                "n_dates": len(common),
            }
            continue
        x = fv.loc[common].values.astype(float)
        y = rets.loc[common].values.astype(float)
        mask = ~np.isnan(x) & ~np.isnan(y)
        if mask.sum() < 10:
            results[pool] = {
                "mean_ic": np.nan,
                "p_value": np.nan,
                "n_dates": int(mask.sum()),
            }
            continue
        rho, pval = spearmanr(x[mask], y[mask])
        results[pool] = {
            "mean_ic": round(float(rho), 6),
            "p_value": round(float(pval), 6),
            "n_dates": int(mask.sum()),
        }
    return results


def _nan_result() -> dict:
    return {"mean_ic": np.nan, "p_value": np.nan, "n_dates": 0}


def _get_raw_basis_mom_df() -> pd.DataFrame:
    """Raw (unranked) 5-day basis change per pool."""
    from factors.cross_asset_momentum import _aligned

    raw = {}
    for pool in POOLS:
        m = _aligned(pool)
        m["basis_mom"] = m["basis"].diff(5)
        raw[pool] = m.set_index("date")["basis_mom"]
    return pd.DataFrame(raw).sort_index()


def _get_raw_basis_z_df() -> pd.DataFrame:
    """Raw (unranked) basis z-score (20d rolling) per pool."""
    from factors.cross_asset_momentum import _aligned

    raw = {}
    for pool in POOLS:
        m = _aligned(pool)
        m["basis_mean"] = m["basis"].rolling(20).mean()
        m["basis_std"] = m["basis"].rolling(20).std().replace(0, np.nan)
        m["basis_z"] = (m["basis"] - m["basis_mean"]) / m["basis_std"]
        raw[pool] = m.set_index("date")["basis_z"]
    return pd.DataFrame(raw).sort_index()


_RAW_BASIS_FN = {
    "futures_basis": _get_raw_basis_df,
    "futures_basis_mom": _get_raw_basis_mom_df,
    "futures_basis_z": _get_raw_basis_z_df,
}


# ---------------------------------------------------------------------------
# Main evaluation entry
# ---------------------------------------------------------------------------


def evaluate_factor(
    factor_name: str,
    horizons: list[str] | None = None,
    verbose: bool = True,
) -> dict:
    if horizons is None:
        horizons = ["ret_5d", "ret_20d"]

    fd = MOM_REGISTRY[factor_name]
    if verbose:
        print(f"\n{'=' * 70}")
        print(f"  {fd.name}  ({fd.label})  |  family={fd.family}")
        print(f"  {fd.description}")
        print(f"{'=' * 70}")

    factor_df = fd.compute()
    etf_returns = load_etf_returns()
    raw_basis_df = None
    if fd.family == "basis":
        raw_fn = _RAW_BASIS_FN.get(fd.name, _get_raw_basis_df)
        raw_basis_df = raw_fn()

    result: dict = {
        "factor_name": fd.name,
        "label": fd.label,
        "family": fd.family,
        "description": fd.description,
        "cross_sectional": {},
        "per_pool_ranked": {},
        "per_pool_raw_basis": {},
    }

    for horizon in horizons:
        if verbose:
            print(f"\n  --- {horizon} ---")

        # 1) Cross-sectional IC (ranked factor, N=3 pools)
        cs = cross_sectional_ic(factor_df, etf_returns, horizon=horizon)
        result["cross_sectional"][horizon] = cs
        if verbose and cs["n_dates"] > 0:
            print(
                f"    Cross-sectional (N=3): IC={cs['mean_ic']:+.4f}  "
                f"IR={cs['ic_ir']:+.3f}  win={cs['win_rate']:.2%}  n={cs['n_dates']}"
            )

        # 2) Per-pool full-sample IC (ranked factor)
        pool_ics = per_pool_full_sample_ic(factor_df, etf_returns, horizon=horizon)
        result["per_pool_ranked"][horizon] = pool_ics
        if verbose:
            print("    Per-pool (ranked):")
            for pool in POOLS:
                pi = pool_ics[pool]
                sig = _star(pi.get("p_value"))
                print(
                    f"      {pool:6s}: IC={pi['mean_ic']:+.6f}  "
                    f"p={pi['p_value']:.6f}  n={pi['n_dates']} {sig}"
                )

        # 3) Per-pool raw-basis IC (basis-family only)
        if raw_basis_df is not None:
            raw_ics = per_pool_full_sample_ic(
                raw_basis_df, etf_returns, horizon=horizon
            )
            result["per_pool_raw_basis"][horizon] = raw_ics
            if verbose:
                print("    Per-pool (RAW basis):")
                for pool in POOLS:
                    pi = raw_ics[pool]
                    sig = _star(pi.get("p_value"))
                    print(
                        f"      {pool:6s}: IC={pi['mean_ic']:+.6f}  "
                        f"p={pi['p_value']:.6f}  n={pi['n_dates']} {sig}"
                    )

    if verbose and raw_basis_df is not None:
        print("\n    Raw basis stats:")
        for pool in POOLS:
            b = raw_basis_df[pool].dropna()
            fmt = ".6f" if abs(b.mean()) > 100 or abs(b.mean()) < 0.0001 else ".4%"
            print(
                f"      {pool:6s}: mean={b.mean():{fmt}}  "
                f"std={b.std():{fmt}}  [{b.min():{fmt}}, {b.max():{fmt}}]"
            )

    return result


def _star(pval) -> str:
    if pval is None or np.isnan(pval):
        return ""
    p = float(pval)
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# Evaluate all & summary
# ---------------------------------------------------------------------------


def evaluate_all_factors(
    factor_names: list[str] | None = None,
    horizons: list[str] | None = None,
    output_json: str | None = None,
) -> list[dict]:
    if factor_names is None:
        factor_names = list(MOM_REGISTRY.keys())
    if horizons is None:
        horizons = ["ret_5d", "ret_20d"]

    results = [
        evaluate_factor(n, horizons=horizons, verbose=True) for n in factor_names
    ]

    # --- Summary: Raw basis per-pool IC ---
    basis_results = [r for r in results if r["family"] == "basis"]
    if basis_results:
        print(f"\n{'=' * 90}")
        print("SUMMARY: Raw basis per-pool IC (full-sample Spearman)")
        print(
            "Expected: higher basis => lower returns => neg IC  (✓=sig correct, ~=neg, ✗=wrong)"
        )
        print(f"{'=' * 90}")
        header = f"{'Factor':<25s} {'Pool':<8s} {'5d IC':>10s} {'5d p':>12s} {'20d IC':>10s} {'20d p':>12s} {'Dir':>6s}"
        print(header)
        print("-" * len(header))
        for r in basis_results:
            rbp = r.get("per_pool_raw_basis", {})
            for pool in POOLS:
                ic5 = rbp.get("ret_5d", {}).get(pool, {}).get("mean_ic", np.nan)
                p5 = rbp.get("ret_5d", {}).get(pool, {}).get("p_value", np.nan)
                ic20 = rbp.get("ret_20d", {}).get(pool, {}).get("mean_ic", np.nan)
                p20 = rbp.get("ret_20d", {}).get(pool, {}).get("p_value", np.nan)
                ok = (
                    "\u2713"
                    if (
                        not np.isnan(ic20)
                        and ic20 < 0
                        and not np.isnan(p20)
                        and p20 < 0.05
                    )
                    else ("~" if (not np.isnan(ic20) and ic20 < 0) else "\u2717")
                )
                print(
                    f"{r['factor_name']:<25s} {pool:<8s} {ic5:+.4f}     {p5!s:>12s} {ic20:+.4f}     {p20!s:>12s} {ok:>6s}"
                )

    # --- Summary: Cross-sectional IC ---
    print(f"\n{'=' * 90}")
    print("SUMMARY: Cross-sectional IC (rank, N=3 pools per day)")
    print(f"{'=' * 90}")
    header = f"{'Factor':<25s} {'5d IC':>10s} {'5d IR':>10s} {'5d Win':>10s} {'20d IC':>10s} {'20d IR':>10s} {'20d Win':>10s}"
    print(header)
    print("-" * len(header))
    for r in results:
        cs = r["cross_sectional"]
        ic5 = f"{cs.get('ret_5d', {}).get('mean_ic', 0):+.4f}"
        ir5 = f"{cs.get('ret_5d', {}).get('ic_ir', 0):+.3f}"
        wr5 = f"{cs.get('ret_5d', {}).get('win_rate', 0):.2%}"
        ic20 = f"{cs.get('ret_20d', {}).get('mean_ic', 0):+.4f}"
        ir20 = f"{cs.get('ret_20d', {}).get('ic_ir', 0):+.3f}"
        wr20 = f"{cs.get('ret_20d', {}).get('win_rate', 0):.2%}"
        print(
            f"{r['factor_name']:<25s} {ic5:>10s} {ir5:>10s} {wr5:>10s} {ic20:>10s} {ir20:>10s} {wr20:>10s}"
        )

    # --- Summary: Per-pool ranked IC ---
    print(f"\n{'=' * 90}")
    print("SUMMARY: Per-pool full-sample IC (ranked factor)")
    print(f"{'=' * 90}")
    header = f"{'Factor':<25s} {'Pool':<8s} {'5d IC':>10s} {'5d p':>12s} {'20d IC':>10s} {'20d p':>12s}"
    print(header)
    print("-" * len(header))
    for r in results:
        pr = r.get("per_pool_ranked", {})
        for pool in POOLS:
            ic5 = pr.get("ret_5d", {}).get(pool, {}).get("mean_ic", np.nan)
            p5 = pr.get("ret_5d", {}).get(pool, {}).get("p_value", np.nan)
            ic20 = pr.get("ret_20d", {}).get(pool, {}).get("mean_ic", np.nan)
            p20 = pr.get("ret_20d", {}).get(pool, {}).get("p_value", np.nan)
            print(
                f"{r['factor_name']:<25s} {pool:<8s} {ic5:+.4f}     {p5!s:>12s} {ic20:+.4f}     {p20!s:>12s}"
            )

    if output_json is not None:
        with open(output_json, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nSaved to {output_json}")

    return results


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Cross-asset factor IC evaluation")
    ap.add_argument(
        "--factors",
        nargs="*",
        default=None,
        help="Factor names (default: all momentum)",
    )
    ap.add_argument(
        "--horizons",
        nargs="*",
        default=["ret_5d", "ret_20d"],
        help="Forward return horizons",
    )
    ap.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = ap.parse_args()
    evaluate_all_factors(
        factor_names=args.factors, horizons=args.horizons, output_json=args.output
    )
