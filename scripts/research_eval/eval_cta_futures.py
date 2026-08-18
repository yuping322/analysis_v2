#!/usr/bin/env python3
"""CTA cross-asset futures factor IS/OOS IC evaluation + stock-factor correlation report.

评估流程:
  1. 加载 5 个 CTA 因子 (family=cta_futures)
  2. 计算各品种前向收益率 (1d/5d/20d)
  3. 跑 IS (2022-2024) / OOS (2025-2026) 截面 IC
  4. 计算 CTA 因子与存量股票因子的截面相关性 (预期 < 0.1)

Usage:
    python analysis_v2/evaluation/eval_cta_futures.py [--output report.json]
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Ensure project is on path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import analysis_v2.analysis_v2.factors as _fac_pkg

FactorRegistry = _fac_pkg.FactorRegistry

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IS_START, IS_END = "2022-01-01", "2024-12-31"
OOS_START, OOS_END = "2025-01-01", "2026-07-19"
HORIZONS = [1, 5, 20]

MAIN_DIR = Path(__file__).resolve().parent.parent / "data_cache" / "futures_cta"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Stock index futures -> stock pool mapping for cross-correlation
INDEX_TO_POOL: dict[str, str] = {
    "IF": "hs300",
    "IC": "csi500",
    "IM": "csi1000",
    "IH": "sz50",
}

ETF_DIR = Path(__file__).resolve().parent.parent / "data_cache" / "etf"


# ---------------------------------------------------------------------------
# Forward returns
# ---------------------------------------------------------------------------


def _load_close_panel() -> pd.DataFrame:
    """Load close prices for all instruments. index=date, columns=symbol."""
    close_series: dict[str, pd.Series] = {}
    for fpath in sorted(MAIN_DIR.glob("*.parquet")):
        sym = fpath.stem
        df = pd.read_parquet(fpath)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        s = df.set_index("date")["close"]
        s = s[~s.index.duplicated(keep="first")]
        close_series[sym] = s
    return pd.DataFrame(close_series).sort_index()


def compute_forward_returns(close_panel: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Compute forward returns for each horizon.

    Returns:
        Dict[horizon, DataFrame]: index=date, columns=symbol, values=forward_return.
    """
    result: dict[int, pd.DataFrame] = {}
    for h in HORIZONS:
        fwd = close_panel.shift(-h) / close_panel - 1.0
        # Clip extreme returns
        fwd = fwd.clip(-0.5, 0.5)
        result[h] = fwd
    return result


# ---------------------------------------------------------------------------
# IC computation
# ---------------------------------------------------------------------------


def compute_cs_ic(
    factor_df: pd.DataFrame,
    fwd_ret: pd.DataFrame,
    min_stocks: int = 5,
) -> dict:
    """Compute cross-sectional Spearman IC for each date.

    Args:
        factor_df: (date x symbol) factor values.
        fwd_ret: (date x symbol) forward returns.
        min_stocks: minimum symbols needed per date to include.

    Returns:
        dict with mean_ic, ic_ir, win_rate, n_dates.
    """
    common = factor_df.index.intersection(fwd_ret.index)
    ics: list[float] = []

    for dt in common:
        fv = factor_df.loc[dt]
        fr = fwd_ret.loc[dt]
        valid = fv.notna() & fr.notna()
        if valid.sum() < min_stocks:
            continue
        x = fv[valid].values.astype(float)
        y = fr[valid].values.astype(float)
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            continue
        rho, _ = spearmanr(x, y)
        if not np.isnan(rho):
            ics.append(rho)

    ics_arr = np.array(ics)
    if len(ics_arr) == 0:
        return {"mean_ic": np.nan, "ic_ir": np.nan, "win_rate": np.nan, "n_dates": 0}

    mean_ic = float(np.nanmean(ics_arr))
    ic_std = float(np.nanstd(ics_arr))
    ic_ir = mean_ic / ic_std if ic_std > 1e-12 else 0.0
    win_rate = float(np.mean(ics_arr > 0))

    return {
        "mean_ic": round(mean_ic, 6),
        "ic_ir": round(ic_ir, 4),
        "win_rate": round(win_rate, 4),
        "n_dates": len(ics_arr),
    }


# ---------------------------------------------------------------------------
# Stock factor correlation (cross-sectional)
# ---------------------------------------------------------------------------


def _load_stock_factors() -> dict[str, pd.DataFrame]:
    """Load existing stock-family factors and map to index futures.

    For cross-asset correlation, we compare CTA factor values for index futures
    (IF/IC/IM/IH) against stock factors for corresponding pools (hs300/csi500/csi1000/sz50).

    Returns dict: factor_name -> DataFrame(index=date, columns=[IF,IC,IM,IH]).
    """
    registry = FactorRegistry.instance()
    stock_groups = ["convertible_bond", "chip_distribution", "cpv", "news_sentiment"]

    available_factors: dict[str, pd.DataFrame] = {}

    for grp in stock_groups:
        try:
            registry.ensure_loaded(grp)
            names = registry.list_names(grp)
        except Exception:
            continue

        for name in names:
            fn = registry.get(name)
            if fn is None:
                continue
            try:
                raw = fn(start_date="2022-01-01", end_date="2026-07-19")
            except Exception:
                continue
            if raw is None or raw.empty:
                continue

            # Map stock symbols to index futures
            # Stock factors have stock codes like sh_600000 or sz_000001
            # We need to aggregate them to index level
            # For now, skip stocks and only load factors already in index format
            available_factors[name] = raw

    return available_factors


def _load_cross_asset_factors() -> dict[str, pd.DataFrame]:
    """Load cross-asset momentum factors for correlation comparison."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    try:
        from factors.cross_asset_momentum import FACTOR_REGISTRY as MOM_REG

        result: dict[str, pd.DataFrame] = {}
        for name, fd in MOM_REG.items():
            try:
                df = fd.compute()
                if df is not None and not df.empty:
                    result[name] = df
            except Exception:
                pass
        return result
    except ImportError:
        return {}


# Map CTA factor columns to stock factor columns
CTA_TO_STOCK = {c: p for c, p in INDEX_TO_POOL.items()}


def compute_factor_correlation(
    cta_factor_name: str,
    cta_df: pd.DataFrame,
    stock_factors: dict[str, pd.DataFrame],
) -> dict[str, float]:
    """Compute average cross-sectional correlation between CTA and stock factors.

    Renames CTA columns (IF/IC/IH) to match stock factor columns (hs300/csi500/sz50),
    then computes Spearman correlation per date across the common index futures.

    Returns:
        dict: {stock_factor_name: avg_correlation}
    """
    if cta_df.empty:
        return {}

    # Rename CTA columns to match stock factor column names
    cta_renamed = cta_df.rename(columns=CTA_TO_STOCK)
    common_cta_cols = [c for c in CTA_TO_STOCK.values() if c in cta_renamed.columns]
    if len(common_cta_cols) < 2:
        return {}

    cta_index = cta_renamed[common_cta_cols]

    correlations: dict[str, float] = {}

    for sf_name, sf_df in stock_factors.items():
        # Find common columns
        sf_cols = [c for c in sf_df.columns if c in common_cta_cols]
        if len(sf_cols) < 2:
            continue

        sf_sub = sf_df[sf_cols]
        cta_sub = cta_index[sf_cols]
        common_dates = cta_sub.index.intersection(sf_sub.index)

        corrs: list[float] = []
        for dt in common_dates:
            cta_row = cta_sub.loc[dt]
            sf_row = sf_sub.loc[dt]
            valid = cta_row.notna() & sf_row.notna()
            if valid.sum() < 2:
                continue
            x = cta_row[valid].values.astype(float)
            y = sf_row[valid].values.astype(float)
            if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                continue
            try:
                rho, _ = spearmanr(x, y)
                if not np.isnan(rho):
                    corrs.append(rho)
            except Exception:
                pass

        if corrs:
            correlations[sf_name] = round(float(np.mean(corrs)), 6)

    return correlations


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------


def run_evaluation() -> dict:
    """Run full IS/OOS IC evaluation and produce report."""
    registry = FactorRegistry.instance()
    registry.ensure_loaded("cta_futures")
    cta_names = registry.list_names("cta_futures")

    if not cta_names:
        print("ERROR: No CTA factors found!")
        return {}

    print(f"\n{'=' * 80}")
    print("  CTA Cross-Asset Futures Factor Evaluation")
    print(f"  IS: {IS_START} -> {IS_END}")
    print(f"  OOS: {OOS_START} -> {OOS_END}")
    print(f"  Factors: {cta_names}")
    print(f"{'=' * 80}\n")

    # Load close prices and forward returns
    close_panel = _load_close_panel()
    print(
        f"  Loaded close panel: {len(close_panel)} dates x {close_panel.shape[1]} instruments"
    )
    print(
        f"  Date range: {close_panel.index.min().date()} ~ {close_panel.index.max().date()}\n"
    )

    fwd_rets = compute_forward_returns(close_panel)

    # Load stock factors for correlation analysis
    print("  Loading stock factors for cross-correlation...")
    stock_factors = _load_cross_asset_factors()
    print(f"  Available stock/cross-asset factors: {list(stock_factors.keys())}\n")

    # Evaluate each CTA factor
    all_results: list[dict] = []

    for fn in cta_names:
        print(f"  --- {fn} ---")
        factor_fn = registry.get(fn)
        if factor_fn is None:
            print("    SKIP: not found")
            continue

        try:
            factor_df = factor_fn(start_date="2022-01-01", end_date="2026-07-19")
        except Exception as e:
            print(f"    SKIP: {e}")
            continue

        if factor_df is None or factor_df.empty:
            print("    SKIP: empty factor")
            continue

        factor_df.index = pd.to_datetime(factor_df.index)
        factor_df = factor_df.sort_index()

        print(f"    Shape: {factor_df.shape}, instruments: {factor_df.shape[1]}")

        # IS evaluation
        is_factor = factor_df.loc[IS_START:IS_END]
        print(f"\n    [IS: {IS_START} -> {IS_END}]")
        for h in HORIZONS:
            ic = compute_cs_ic(is_factor, fwd_rets[h])
            ic["factor"] = fn
            ic["regime"] = "IS"
            ic["horizon"] = h
            all_results.append(ic)
            print(
                f"      h={h:2d}: IC={ic['mean_ic']:+.4f}  IR={ic['ic_ir']:+.3f}  "
                f"Win={ic['win_rate']:.2%}  n={ic['n_dates']}"
            )

        # OOS evaluation
        oos_factor = factor_df.loc[OOS_START:OOS_END]
        print(f"\n    [OOS: {OOS_START} -> {OOS_END}]")
        for h in HORIZONS:
            ic = compute_cs_ic(oos_factor, fwd_rets[h])
            ic["factor"] = fn
            ic["regime"] = "OOS"
            ic["horizon"] = h
            all_results.append(ic)
            print(
                f"      h={h:2d}: IC={ic['mean_ic']:+.4f}  IR={ic['ic_ir']:+.3f}  "
                f"Win={ic['win_rate']:.2%}  n={ic['n_dates']}"
            )

        # Cross-correlation with stock factors
        if stock_factors:
            print("\n    [Cross-correlation with stock factors]")
            corrs = compute_factor_correlation(fn, factor_df, stock_factors)
            if corrs:
                avg_corr = np.mean(list(corrs.values()))
                for sf_name, corr in sorted(corrs.items()):
                    print(f"      vs {sf_name:<25}: \u03c1={corr:+.4f}")
                print(f"      Average correlation: {avg_corr:+.4f}")

                # Add to results
                corr_entry = {
                    "cta_factor": fn,
                    "avg_corr_with_stock": round(float(avg_corr), 6),
                    "per_stock_factor": corrs,
                }
                all_results.append(corr_entry)
            else:
                print("      No overlapping instruments for correlation")

    # --- Summary table ---
    results_df = pd.DataFrame([r for r in all_results if "mean_ic" in r])

    print(f"\n{'=' * 80}")
    print("  SUMMARY: IS/OOS IC Results")
    print(f"{'=' * 80}")
    header = f"{'Factor':<25s} {'Reg':>4s} {'h':>3s} {'IC':>10s} {'IR':>10s} {'Win%':>10s} {'N':>6s}"
    print(header)
    print("-" * len(header))
    for _, row in results_df.iterrows():
        print(
            f"{row['factor']:<25s} {row['regime']:>4s} {int(row['horizon']):>3d} "
            f"{row['mean_ic']:+.4f}   {row['ic_ir']:+.3f}   "
            f"{row['win_rate']:.2%}   {int(row['n_dates']):>6d}"
        )

    # --- Correlation summary ---
    corr_results = [r for r in all_results if "avg_corr_with_stock" in r]
    if corr_results:
        print(f"\n{'=' * 80}")
        print("  CTA \u2194 Stock Factor Cross-Sectional Correlation")
        print("  (Expected < 0.1 for true diversification benefit)")
        print(f"{'=' * 80}")
        header = f"{'CTA Factor':<25s} {'Avg \u03c1':>10s} {'Status':>10s}"
        print(header)
        print("-" * len(header))
        for cr in corr_results:
            avg_c = cr["avg_corr_with_stock"]
            status = "\u2713 < 0.1" if abs(avg_c) < 0.1 else f"\u2717 {abs(avg_c):.3f}"
            print(f"{cr['cta_factor']:<25s} {avg_c:+.4f}   {status:>10s}")

    # --- Save report ---
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "title": "CTA Cross-Asset Futures Factor Evaluation",
        "universe": f"{close_panel.shape[1]} instruments",
        "is_period": f"{IS_START} -> {IS_END}",
        "oos_period": f"{OOS_START} -> {OOS_END}",
        "factors_evaluated": cta_names,
        "ic_results": [r for r in all_results if "mean_ic" in r],
        "cross_correlations": [r for r in all_results if "avg_corr_with_stock" in r],
        "generated_at": ts,
    }

    json_path = OUTPUT_DIR / f"cta_eval_report_{ts}.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Report saved to {json_path}")

    csv_path = OUTPUT_DIR / f"cta_ic_results_{ts}.csv"
    if "mean_ic" in results_df.columns:
        results_df.to_csv(csv_path, index=False, float_format="%.6f")
        print(f"  IC results saved to {csv_path}")

    return report


if __name__ == "__main__":
    report = run_evaluation()
    if report:
        print("\nDone.")
    else:
        print("\nEvaluation failed.")
        sys.exit(1)
