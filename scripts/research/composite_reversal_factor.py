#!/usr/bin/env python3
"""Composite Reversal × Volatility factor research.

Tests if combining short-term reversal signals with low-volatility, low-turnover,
and volume-stability filters improves IC vs 5d/10d forward returns.

Note: The originally-specified production factors (prod_reversal_5d, etc.)
were not found in the cache. Available substitutes are used instead:

  Original                → Actual (mapped)
  ─────────────────────────────────────────────────
  prod_reversal_5d        → reverse_1m (1-month reversal, negated for short-term)
  computed_rev5           → factor_momentum (negated = short-term reversal)
  prod_low_close_var      → -residual_volatility (negated = low volatility)
  prod_low_turnover_20d   → -turnover_mean_1m (negated = low turnover)
  prod_amt_std            → -gs_ret_std_20 (negated = return std stability)

Usage:
  uv run python3 scripts/research/composite_reversal_factor.py
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core.factor_cache import FactorCache

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
warnings.filterwarnings("ignore")

START = "2018-01-01"
END = "2026-07-01"
EVAL_PERIODS = [5, 10]  # 5d and 10d forward returns


def zscore(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score at each date."""
    return (
        panel.subtract(panel.mean(axis=1), axis=0)
        .div(panel.std(axis=1), axis=0)
        .fillna(0)
    )


def nan_zscore(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score preserving NaN positions."""
    mean_ = panel.mean(axis=1)
    std_ = panel.std(axis=1)
    z = panel.subtract(mean_, axis=0).div(std_.replace(0, np.nan), axis=0)
    return z.replace([np.inf, -np.inf], np.nan)


def compute_rolling_opt_weights(
    panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    window: int = 60,
    periods: int = 5,
) -> pd.Series:
    """60d rolling IC-IR maximization: weight per factor = mean_IC / std_IC * sqrt(n)."""
    names = list(panels.keys())
    n = len(names)
    if n == 0:
        return pd.Series(dtype=float)

    fwd_ret = returns.shift(-periods)
    common_dates = sorted(
        set.intersection(
            *(set(p.index) for p in panels.values()),
            set(fwd_ret.index),
        )
    )
    if len(common_dates) < window:
        return pd.Series(dict.fromkeys(names, 1.0 / n))

    eval_ = FactorEval()
    ic_series: dict[str, pd.Series] = {}
    for name in names:
        common = common_dates
        f = panels[name].loc[common]
        r = fwd_ret.loc[common]
        ic = eval_.ic(f, r, method="rank", min_stocks=30)
        ic_series[name] = ic

    last_weights: dict[str, float] = {}
    for name in names:
        ic = ic_series[name].dropna()
        if len(ic) < window // 2:
            last_weights[name] = 1.0 / n
            continue
        roll_ic = ic.tail(window)
        mean_ic = roll_ic.mean()
        std_ic = roll_ic.std()
        if std_ic > 0:
            ir_contrib = mean_ic / std_ic
        else:
            ir_contrib = 0.0
        last_weights[name] = max(ir_contrib, 0.0)

    total = sum(last_weights.values())
    if total <= 0:
        return pd.Series(dict.fromkeys(names, 1.0 / n))
    return pd.Series({name: w / total for name, w in last_weights.items()})


def build_composite(
    panels: dict[str, pd.DataFrame],
    name: str,
    weights: list[str | None],
    fn: str = "linear",
    znames: list[str] | None = None,
) -> pd.DataFrame:
    """Build a composite factor.

    Args:
        panels: {name: date×symbol panel}
        name: composite name (not used for logic, only reference)
        weights: list of (pname, sign) or None to skip
        fn: "linear" or "ew"
        znames: only used for z-score reference
    """
    if znames is None:
        znames = [str(w[0]) for w in weights if w is not None and w[0] in panels]

    components = []
    for pname, sign in [w for w in weights if w is not None and w[0] in panels]:
        p = panels[pname].copy()
        if sign == -1:
            p = -p
        components.append(nan_zscore(p))

    if not components:
        return pd.DataFrame()

    names = [f"{'neg_' if s == -1 else ''}{n}" for n, s in weights if n in panels]
    result = components[0].copy()
    for c in components[1:]:
        result = result.add(c, fill_value=0)
    return result / len(components)


def main():
    cache = FactorCache()
    eval_ = FactorEval()

    # ── 1. Load factors ────────────────────────────────────────────
    # Mapped from original spec to actual available factors:
    # reverse_1m → short-term reversal (negated for positive = reversal)
    # factor_momentum → reversal signal (negated)
    # -residual_volatility → low volatility
    # -turnover_mean_1m → low turnover
    # -gs_ret_std_20 → return std stability
    factor_names = [
        "reverse_1m",
        "factor_momentum",
        "residual_volatility",
        "turnover_mean_1m",
        "gs_ret_std_20",
    ]
    labels = {
        "reverse_1m": "reverse_1m",
        "factor_momentum": "momentum",
        "residual_volatility": "resid_vol",
        "turnover_mean_1m": "turnover_1m",
        "gs_ret_std_20": "ret_std_20",
    }

    print("=" * 78)
    print("Composite Reversal × Volatility Factor Research")
    print(f"Period: {START} → {END}")
    print(f"Forward returns: {EVAL_PERIODS}d")
    print("=" * 78)

    print("\n[1] Loading factors...")
    raw_panels = cache.get_many(factor_names, START, END, ffill_days=3)
    for name in factor_names:
        p = raw_panels.get(name)
        status = f"OK {p.shape}" if p is not None and not p.empty else "NOT FOUND"
        print(f"  {labels.get(name, name)}: {status}")

    # Drop missing
    panels = {n: p for n, p in raw_panels.items() if p is not None and not p.empty}
    panel_names = list(panels.keys())
    print(f"  Loaded {len(panel_names)}/{len(factor_names)} factors")

    # ── 2. Load close and compute forward returns ──────────────────
    print("\n[2] Loading market data for forward returns...")
    ohlcv = cache.load_market_panel(START, END, columns=["close"])
    close = ohlcv["close"]
    common_symbols = set.intersection(*(set(p.columns) for p in panels.values())) & set(
        close.columns
    )
    common_symbols = sorted(common_symbols)
    print(f"  Common symbols: {len(common_symbols)}")

    # Align all panels
    aligned: dict[str, pd.DataFrame] = {}
    for name, p in panels.items():
        common_dates = sorted(set(p.index) & set(close.index))
        aligned[name] = p.loc[common_dates, common_symbols]
    close_aligned = close.loc[common_dates, common_symbols]
    print(f"  Common dates: {len(common_dates)}")

    # Forward returns via FactorCache
    fwd = cache.forward_returns(close_aligned, periods=EVAL_PERIODS)
    fwd_5d = fwd[5]
    fwd_10d = fwd[10]

    # ── 3. Build composite factors ─────────────────────────────────
    print("\n[3] Building composite factors...")

    composites: dict[str, pd.DataFrame] = {}
    single_factors: dict[str, pd.DataFrame] = {}

    # Single-factor baselines (with reversal sign flipped)
    for name in panel_names:
        short_label = labels.get(name, name)
        reversal_sign = -1 if name in ("reverse_1m", "factor_momentum") else 1
        single_factors[f"single_{short_label}"] = panels[name] * reversal_sign

    composites["A"] = build_composite(
        panels,
        "A",
        [("reverse_1m", -1), ("residual_volatility", -1)],
    )
    composites["B"] = build_composite(
        panels,
        "B",
        [("reverse_1m", -1), ("turnover_mean_1m", -1)],
    )
    composites["C"] = build_composite(
        panels,
        "C",
        [("reverse_1m", -1), ("gs_ret_std_20", -1)],
    )
    # Weighted version of C
    c_rev = nan_zscore(-panels["reverse_1m"])
    c_std = nan_zscore(-panels["gs_ret_std_20"])
    composites["C_weighted"] = 0.6 * c_rev + 0.4 * c_std

    # D: equal-weighted composite of all 5 (reversal-flipped)
    composites["D"] = build_composite(
        panels,
        "D",
        [
            ("reverse_1m", -1),
            ("factor_momentum", -1),
            ("residual_volatility", -1),
            ("turnover_mean_1m", -1),
            ("gs_ret_std_20", -1),
        ],
    )

    # E: rolling optimized weights
    weights_e = compute_rolling_opt_weights(
        panels, cache.daily_returns(START, END), window=60, periods=5
    )
    print("  Composite E optimized weights:")
    for name, w in weights_e.items():
        sig = (
            "(-)"
            if name in ("reverse_1m", "factor_momentum")
            else "(-)"
            if name in ("residual_volatility", "turnover_mean_1m", "gs_ret_std_20")
            else "(+)"
        )
        print(f"    {labels.get(name, name)} {sig}: {w:.4f}")
    components_e = []
    for name in panel_names:
        w = weights_e.get(name, 0.0)
        if w <= 0:
            continue
        p = panels[name].copy()
        if name in (
            "reverse_1m",
            "factor_momentum",
            "residual_volatility",
            "turnover_mean_1m",
            "gs_ret_std_20",
        ):
            p = -p  # all are flipped for positive=good
        components_e.append(w * nan_zscore(p))
    composites["E"] = components_e[0].copy() if components_e else pd.DataFrame()
    for c in components_e[1:]:
        composites["E"] = composites["E"].add(c, fill_value=0)

    # Also: composite F = just reversal + momentum (pure reversal)
    composites["F"] = build_composite(
        panels,
        "F",
        [("reverse_1m", -1), ("factor_momentum", -1)],
    )

    # ── 4. Evaluate all factors ────────────────────────────────────
    print("\n[4] Evaluating IC for all composites vs baselines...")

    all_factors: dict[str, pd.DataFrame] = {}
    all_factors.update(single_factors)
    all_factors.update(composites)

    results: list[dict] = []
    for name, panel in all_factors.items():
        if panel.empty:
            continue
        # Each forward-return period has different last-N dates dropped.
        # Intersect panel dates with each fwd period's available dates.
        dates_5 = sorted(set(panel.index) & set(fwd[5].index))
        dates_10 = sorted(set(panel.index) & set(fwd[10].index))

        panel_5 = panel.loc[dates_5]
        fwd_5 = fwd[5].loc[dates_5]
        panel_10 = panel.loc[dates_10]
        fwd_10 = fwd[10].loc[dates_10]

        # IC for 5d
        ic5 = eval_.ic(panel_5, fwd_5, method="rank", min_stocks=30)
        s5 = eval_.ic_summary(ic5)

        # IC for 10d
        ic10 = eval_.ic(panel_10, fwd_10, method="rank", min_stocks=30)
        s10 = eval_.ic_summary(ic10)

        row = {
            "factor": name,
            "ic_5d": s5.get("mean_ic", np.nan),
            "ir_5d": s5.get("ir", np.nan),
            "pos_pct_5d": s5.get("pos_pct", np.nan),
            "n_5d": s5.get("n_days", 0),
            "ic_10d": s10.get("mean_ic", np.nan),
            "ir_10d": s10.get("ir", np.nan),
            "pos_pct_10d": s10.get("pos_pct", np.nan),
            "n_10d": s10.get("n_days", 0),
        }
        results.append(row)

    result_df = pd.DataFrame(results)
    is_composite = ~result_df["factor"].str.startswith("single_")
    result_df["type"] = np.where(is_composite, "composite", "baseline")
    result_df["avg_ic"] = result_df[["ic_5d", "ic_10d"]].abs().mean(axis=1)

    # ── 5. Rolling IC stability ────────────────────────────────────
    print("\n[5] Computing rolling 60d IC stability...")

    stability_rows = []
    for name, panel in all_factors.items():
        if panel.empty:
            continue
        dates_5 = sorted(set(panel.index) & set(fwd[5].index))
        panel_a = panel.loc[dates_5]
        fwd_5 = fwd[5].loc[dates_5]

        ic5 = eval_.ic(panel_a, fwd_5, method="rank", min_stocks=30)
        roll = eval_.rolling_ic_stats(ic5, window=60)

        stability_rows.append(
            {
                "factor": name,
                "roll_ic_mean": roll["roll_ic_mean"].mean(),
                "roll_ic_std": roll["roll_ic_std"].mean(),
                "roll_ir_mean": roll["roll_ir"].mean(),
                "roll_ir_std": roll["roll_ir"].std(),
                "roll_ir_last": roll["roll_ir"].dropna().iloc[-1]
                if roll["roll_ir"].notna().any()
                else np.nan,
            }
        )

    stability_df = pd.DataFrame(stability_rows)

    # ── 6. Report ──────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print(" RESULTS")
    print("=" * 78)

    print("\n--- Single-Factor Baselines ---")
    baselines = result_df[result_df["type"] == "baseline"]
    for _, row in baselines.sort_values("ic_5d", ascending=False).iterrows():
        print(
            f"  {row['factor']:30s}  IC5d={row['ic_5d']:+.5f}  IR5d={row['ir_5d']:+.3f}  "
            f"IC10d={row['ic_10d']:+.5f}  IR10d={row['ir_10d']:+.3f}"
        )

    print("\n--- Composite Factors ---")
    composites_rows = result_df[result_df["type"] == "composite"]
    for _, row in composites_rows.sort_values("ic_5d", ascending=False).iterrows():
        print(
            f"  {row['factor']:20s}  IC5d={row['ic_5d']:+.5f}  IR5d={row['ir_5d']:+.3f}  "
            f"IC10d={row['ic_10d']:+.5f}  IR10d={row['ir_10d']:+.3f}"
        )

    # Best composite vs best single
    best_baseline_ic5 = baselines["ic_5d"].max() if not baselines.empty else 0
    best_baseline_name = (
        baselines.loc[baselines["ic_5d"].idxmax(), "factor"]
        if not baselines.empty
        else "?"
    )
    best_comp_ic5 = composites_rows["ic_5d"].max() if not composites_rows.empty else 0
    best_comp_name = (
        composites_rows.loc[composites_rows["ic_5d"].idxmax(), "factor"]
        if not composites_rows.empty
        else "?"
    )

    print("\n--- Best Configurations ---")
    print(
        f"  Best single factor: {best_baseline_name:20s}  IC5d={best_baseline_ic5:+.5f}"
    )
    print(f"  Best composite:     {best_comp_name:20s}  IC5d={best_comp_ic5:+.5f}")
    improvement = best_comp_ic5 - best_baseline_ic5
    pct = (
        abs(improvement / best_baseline_ic5 * 100)
        if best_baseline_ic5 != 0
        else float("inf")
    )
    print(f"  Improvement: {improvement:+.5f} ({pct:.1f}%)")

    # ── Summary ────────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print(" SUMMARY")
    print("=" * 78)

    composites_5d_mean = (
        composites_rows["ic_5d"].mean() if not composites_rows.empty else 0
    )
    baselines_5d_mean = baselines["ic_5d"].mean() if not baselines.empty else 0
    print(
        f"  Avg IC5d: baselines={baselines_5d_mean:.5f}, composites={composites_5d_mean:.5f}"
    )

    # Stability comparison for top factors
    print("\n--- Rolling 60d IC Stability (top factors only) ---")
    top_factors = [best_baseline_name, best_comp_name, "D", "F"]
    top_factors = [f for f in top_factors if f in stability_df["factor"].values]
    stab_view = stability_df[stability_df["factor"].isin(top_factors)]
    for _, row in stab_view.sort_values("roll_ir_mean", ascending=False).iterrows():
        print(
            f"  {row['factor']:25s}  roll_IC_mean={row['roll_ic_mean']:.5f}  "
            f"roll_IR_mean={row['roll_ir_mean']:.3f}  "
            f"roll_IR_std={row['roll_ir_std']:.3f}  "
            f"roll_IR_last={row['roll_ir_last']:.3f}"
        )

    # Full summary table
    print("\n--- Complete IC Summary Table ---")
    print(
        result_df[
            ["factor", "type", "ic_5d", "ir_5d", "ic_10d", "ir_10d", "pos_pct_5d"]
        ].to_string(index=False)
    )

    # ── Save ───────────────────────────────────────────────────────
    output = result_df.to_dict(orient="records")
    summary = {
        "best_baseline": best_baseline_name,
        "best_baseline_ic5d": best_baseline_ic5,
        "best_composite": best_comp_name,
        "best_composite_ic5d": best_comp_ic5,
        "improvement": improvement,
        "improvement_pct": pct,
    }
    print(f"\n  Saved results. Best composite: {best_comp_name}")
    print(
        f"  Did composite beat single-factor? {'YES' if improvement > 0 else 'NO'} by {abs(improvement):.5f} IC"
    )

    return result_df, stability_df, summary


if __name__ == "__main__":
    main()
