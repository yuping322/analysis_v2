#!/usr/bin/env python3
"""Long-term IC stability analysis — 3 years, 14 core factors × 7 transforms.

Finds the most STABLE factor transformations by analyzing rolling IC_IR.
Builds a low-correlation ensemble from the stable candidates.

Usage:
    python scripts/mining/ic_stability_analysis.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["PYTHONWARNINGS"] = "ignore"
logging.basicConfig(level=logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

output_dir = Path("output/ic_analysis")
output_dir.mkdir(parents=True, exist_ok=True)

# ── 14 core factors available across 3 years ────────────────────────────
CORE_FACTORS = [
    "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
    "market_cap", "circulating_market_cap", "natural_log_of_market_cap", "cube_of_size",
    "ema_5", "ema_12", "ema_26",
    "macd_dif", "macd_dea", "macd_hist",
]

# Transforms to apply (None = raw)
TRANSFORMS: list[tuple[str | None, str]] = [
    (None, "raw"),
    ("abs", "abs"),
    ("log", "log"),
    ("sqrt", "sqrt"),
    ("rank", "rank"),
    ("zscore", "zscore"),
]


def load_panel(start: str, end: str, symbols: int = 800) -> pd.DataFrame:
    """Read factor panel for a date range using only 14 common columns."""
    from analysis_v2.mining.factor_panel import build_factor_panel as bfp
    return bfp(start, end, max_symbols=symbols, return_horizon=1,
               winsorize=True, standardize=True)


def compute_transform(expr: str, panel: pd.DataFrame) -> pd.Series:
    """Evaluate a single-factor transform expression."""
    safe = {c: panel[c] for c in panel.columns}
    safe.update({
        "np": np, "pd": pd,
        "log": lambda x: np.log(x.abs().clip(lower=1e-12)),
        "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
        "abs": np.abs,
        "rank": lambda x: x.rank(pct=True),
        "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
    })
    try:
        r = eval(expr, {"__builtins__": {}}, safe)
        return r.replace([np.inf, -np.inf], np.nan) if isinstance(r, pd.Series) else pd.Series(r, index=panel.index)
    except Exception:
        return pd.Series(np.nan, index=panel.index)


def compute_daily_ic(factor_vals: pd.Series, returns: pd.Series) -> pd.Series:
    """Compute daily cross-sectional Spearman IC."""
    from scipy.stats import spearmanr
    df = pd.DataFrame({"f": factor_vals, "r": returns}).dropna()
    by_date = df.groupby(level="date")
    ics = {}
    for date, grp in by_date:
        if len(grp) < 30:
            continue
        fv = grp["f"].values
        rv = grp["r"].values
        # Check for constant inputs
        if np.all(fv == fv[0]) or np.all(rv == rv[0]):
            continue
        try:
            ic, _ = spearmanr(fv, rv)
            ics[date] = ic if not np.isnan(ic) else None
        except Exception:
            continue
    s = pd.Series(ics).dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index)
    return s


def rolling_ic_ir(ic_series: pd.Series, window: int = 60) -> pd.Series:
    """Rolling IC_IR = rolling_mean / rolling_std * sqrt(window)."""
    rm = ic_series.rolling(window, min_periods=window // 2).mean()
    rs = ic_series.rolling(window, min_periods=window // 2).std().clip(lower=1e-10)
    return rm / rs * np.sqrt(window)


def main():
    t0 = time.time()

    # ── 1. Build panel ──────────────────────────────────────────────
    print("=" * 70)
    print("  IC STABILITY ANALYSIS — 3 years, 14 core factors × 6 transforms")
    print("=" * 70)
    print(f"\n  Period: 2023-01-01 → 2025-12-31")
    print(f"  Factors: {len(CORE_FACTORS)} core × {len(TRANSFORMS)} transforms = {len(CORE_FACTORS) * len(TRANSFORMS)} candidates")
    print()

    panel = load_panel("2023-01-01", "2025-12-31", symbols=800)
    print(f"  Panel: {panel.shape[0]} rows × {panel.shape[1]} cols")
    print(f"  Symbols: {panel.index.get_level_values('symbol').nunique()}")
    print(f"  Dates:   {panel.index.get_level_values('date').nunique()}")
    print(f"  Returns non-null: {panel['returns'].notna().sum()} / {len(panel)}")

    # ── 2. Compute IC for each candidate ────────────────────────────
    print(f"\n{'─'*70}")
    print(f"  Computing IC series for each factor transform...")
    print(f"{'─'*70}")

    results = []
    cache_series: dict[str, pd.Series] = {}  # cache IC series to reuse

    for i, factor in enumerate(CORE_FACTORS):
        if factor not in panel.columns:
            continue
        raw_series = panel[factor]

        for transform_fn, transform_name in TRANSFORMS:
            name = f"{transform_name}({factor})" if transform_name != "raw" else factor

            t1 = time.time()

            if transform_name == "raw":
                transformed = raw_series
            elif transform_name == "sq":
                transformed = raw_series ** 2
            else:
                expr = f"{transform_fn}({factor})"
                transformed = compute_transform(expr, panel)

            ic_series = compute_daily_ic(transformed, panel["returns"])
            elapsed = time.time() - t1

            if len(ic_series) < 20:
                continue

            # ── Compute IC stability metrics ────────────────────────
            ic_mean = float(ic_series.mean())
            ic_std = float(ic_series.std())
            ic_ir_global = float(ic_mean / (ic_std + 1e-10) * np.sqrt(len(ic_series)))

            # Rolling 60-day IC_IR
            roll_icir = rolling_ic_ir(ic_series, window=60).dropna()
            roll_mean_icir = float(roll_icir.mean())
            roll_std_icir = float(roll_icir.std())
            roll_min_icir = float(roll_icir.min())
            roll_max_icir = float(roll_icir.max())

            # Stability: how often is rolling IC_IR > 0?
            pos_pct = float((roll_icir > 0).mean()) * 100

            # Half-life of IC (number of days for autocorrelation to drop to 0.5)
            autocorr = ic_series.autocorr()
            half_life = -np.log(2) / np.log(max(abs(autocorr), 0.01)) if abs(autocorr) > 0.01 else 999

            results.append({
                "name": name,
                "factor": factor,
                "transform": transform_name,
                "ic_mean": round(ic_mean, 5),
                "ic_std": round(ic_std, 5),
                "ic_ir": round(ic_ir_global, 3),
                "roll_icir_mean": round(roll_mean_icir, 3),
                "roll_icir_std": round(roll_std_icir, 3),
                "roll_icir_min": round(roll_min_icir, 3),
                "roll_icir_max": round(roll_max_icir, 3),
                "pos_pct": round(pos_pct, 1),
                "autocorr": round(autocorr, 3),
                "half_life_days": round(half_life, 1),
                "n_dates": len(ic_series),
            })

            if (len(results)) % 10 == 0:
                print(f"  Computed {len(results)}/{len(CORE_FACTORS) * len(TRANSFORMS)}...")

    df = pd.DataFrame(results)
    print(f"\n  Completed: {len(df)} valid candidates")

    # ── 3. Rank by IC stability ────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"  TOP 20 — Ranked by Stability (IC_IR × sign_consistency)")
    print(f"{'─'*70}")
    print(f"  {'Rank':<5} {'Name':<30} {'IC_mean':<8} {'Roll_ICIR':<10} {'Roll_std':<9} {'Pos%':<6} {'AutoCorr':<9} {'HL(d)':<7}")
    print(f"  {'─'*5} {'─'*30} {'─'*8} {'─'*10} {'─'*9} {'─'*6} {'─'*9} {'─'*7}")

    # Score: stability = |roll_icir_mean| * pos_pct / roll_icir_std
    df["stability_score"] = df.apply(
        lambda r: abs(r["roll_icir_mean"]) * (r["pos_pct"] / 100) / max(r["roll_icir_std"], 0.01),
        axis=1,
    )
    df = df.sort_values("stability_score", ascending=False).reset_index(drop=True)

    for i, r in df.head(20).iterrows():
        print(f"  {i+1:<5} {r['name']:<30} {r['ic_mean']:<8.5f} {r['roll_icir_mean']:<10.3f} "
              f"{r['roll_icir_std']:<9.3f} {r['pos_pct']:<6.1f} {r['autocorr']:<9.3f} {r['half_life_days']:<7.0f}")

    # ── 4. Build ensemble: find low-correlation stable factors ──────
    print(f"\n{'─'*70}")
    print(f"  ENSEMBLE CONSTRUCTION — Low-correlation stable factors")
    print(f"{'─'*70}")

    # Take top N by stability
    top_n = 20
    top_candidates = df.head(top_n)
    print(f"\n  Computing IC correlations for top {top_n} candidates...")

    # Compute IC series for top candidates
    ic_map: dict[str, pd.Series] = {}
    for _, row in top_candidates.iterrows():
        factor, transform = row["factor"], row["transform"]
        if factor not in panel.columns:
            continue
        raw = panel[factor]
        if transform == "raw":
            tv = raw
        else:
            tv = compute_transform(f"{transform}({factor})", panel)
        ic_map[row["name"]] = compute_daily_ic(tv, panel["returns"])

    # Build correlation matrix
    ic_df = pd.DataFrame(ic_map)
    corr = ic_df.corr(method="spearman")

    # Greedy selection: pick most stable, then add ones with low avg correlation
    selected = []
    remaining = list(top_candidates["name"])
    ranked = top_candidates.sort_values("stability_score", ascending=False)["name"].tolist()

    for cand in ranked:
        if cand not in remaining:
            continue
        selected.append(cand)
        remaining.remove(cand)
        # Remove highly correlated ones
        if cand in corr.columns:
            high_corr = corr[cand][corr[cand].abs() > 0.5].index.tolist()
            for hc in high_corr:
                if hc in remaining:
                    remaining.remove(hc)

    print(f"\n  Selected {len(selected)} ensemble members:")
    print(f"  {'Name':<35} {'Stability':<10} {'Roll_ICIR':<10} {'IC_mean':<10}")
    print(f"  {'─'*35} {'─'*10} {'─'*10} {'─'*10}")
    for name in selected:
        r = df[df["name"] == name].iloc[0]
        print(f"  {name:<35} {r['stability_score']:<10.2f} {r['roll_icir_mean']:<10.3f} {r['ic_mean']:<10.5f}")

    # Pairwise correlations within ensemble
    if len(selected) >= 2:
        ec = ic_df[selected].corr(method="spearman")
        avg_corr = (ec.sum().sum() - len(ec)) / (len(ec) * (len(ec) - 1)) if len(ec) > 1 else 0
        print(f"\n  Avg pairwise IC correlation within ensemble: {avg_corr:.3f}")

    # Save results
    df.to_csv(output_dir / "ic_stability_full.csv", index=False)
    with open(output_dir / "ensemble.json", "w") as f:
        json.dump({"selected": selected, "avg_corr": avg_corr if len(selected) >= 2 else 0}, f, indent=2)

    total = time.time() - t0
    print(f"\n  Saved to {output_dir}/")
    print(f"  Total: {total:.0f}s ({total/60:.1f} min)")


if __name__ == "__main__":
    main()
