"""15D weekly market view (lightweight; consumes pre-computed artifacts).

Reuses two precomputed outputs rather than rebuilding panels:

* factor_15d_evaluation.csv  -- multi-month IC summary, 202 factors, 15 dims
* last_5d_factor_ic.csv      -- daily IC for the 11D base factors (last 5 TD)

For the 11D base factors, prints the mean IC across the last 5 trading days.
For the 15D-only factors (Theme, Sector, Macro, Flow, Liquidity, Dividend),
falls back on the multi-month IR position vs zero.

Run from project root:

    uv run python scripts/debug/market_view_15d.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CACHE = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache")
EVAL_CSV = CACHE / "temp/evaluation/defense_alpha_theme/factor_15d_evaluation.csv"
DAILY_IC_CSV = CACHE / "temp/evaluation/defense_alpha_theme/last_5d_factor_ic.csv"


def _regime_label(full_ir: float, short_ir: float | float) -> str:
    if np.isnan(short_ir):
        return "stable_neutral"
    full_dir = "+" if full_ir > 0 else "-"
    short_dir = "+" if short_ir > 0 else "-"
    if full_dir == short_dir:
        return "in_regime" if full_ir > 0 else "out_regime"
    return "diverging"


def main() -> None:
    eval_df = pd.read_csv(EVAL_CSV)
    eval_df = eval_df.set_index("factor")

    # ----- Per-category long-window summary -----
    by_cat = eval_df.groupby("category").agg(
        n=("ic_mean", "count"),
        full_ir=("ic_ir", "mean"),
        full_ic=("ic_mean", "mean"),
        full_pos=("ic_pos_ratio", "mean"),
    )
    by_cat = by_cat.sort_values("full_ir", ascending=False)

    # ----- Per-factor recent-day IC (for 11D base factors that exist) -----
    daily = pd.read_csv(DAILY_IC_CSV)
    daily["date"] = pd.to_datetime(daily["date"])
    daily_mean = daily.iloc[:, 1:].mean()

    # Long-name to category mapping for the 11D factors that exist in daily
    base_cat = eval_df["category"]

    short_rows = []
    for factor, row in eval_df.iterrows():
        if factor in daily_mean.index:
            short_ir = float(daily_mean[factor])
        else:
            # 15D-only factors don't have a per-day IC in last_5d — use NaN
            short_ir = np.nan
        full_ir = float(row["ic_ir"])
        short_rows.append({
            "factor": factor,
            "category": row["category"],
            "full_ir": full_ir,
            "short_ir": short_ir,
            "regime": _regime_label(full_ir, short_ir),
        })
    short_df = pd.DataFrame(short_rows)

    # ----- Output -----
    print("=" * 92)
    print("  15D SYSTEM MULTI-MONTH VIEW")
    print("  (long-window IR from factor_15d_evaluation.csv: 2025-09-01 ~ 2026-06-26,")
    print("   daily IC for 11D base factors from last_5d_factor_ic.csv: 2026-06-17 ~ 2026-06-26)")
    print("=" * 92)

    print()
    print(
        f"  {'Category':<14} {'n':>3} {'full_IR':>9} {'full_IC':>9} "
        f"{'pos%':>6} {'regime (11D only)':<18}"
    )
    print(f"  {'-' * 14} {'-' * 3} {'-' * 9} {'-' * 9} {'-' * 6} {'-' * 18}")
    for cat, r in by_cat.iterrows():
        sub = short_df[short_df["category"] == cat]
        # regime applies only to 11D factors (those with daily IC)
        in_d = sub[sub["regime"] == "in_regime"]
        out_d = sub[sub["regime"] == "out_regime"]
        n_w = len(sub[~sub["short_ir"].isna()])
        if n_w == 0:
            regime = "(no daily IC)"
        elif len(in_d) > len(out_d) and r["full_ir"] > 0:
            regime = f"in ({len(in_d)}↑)"
        elif len(out_d) > len(in_d) and r["full_ir"] < 0:
            regime = f"out ({len(out_d)}↓)"
        else:
            regime = f"mixed {len(in_d)}↑{len(out_d)}↓"
        print(
            f"  {cat:<14} {int(r['n']):>3} {r['full_ir']:>9.3f} {r['full_ic']:>9.4f} "
            f"{r['full_pos']*100:>5.1f}% {regime:<18}"
        )

    # ----- Top 3 per category -----
    print("\n" + "=" * 92)
    print("  TOP 3 FACTORS PER CATEGORY (sorted by |full_IR|)")
    print("=" * 92)
    for cat in sorted(eval_df["category"].unique()):
        sub = eval_df[eval_df["category"] == cat].copy()
        if sub.empty:
            continue
        sub["abs_ir"] = sub["ic_ir"].abs()
        sub = sub.sort_values("abs_ir", ascending=False).head(3)
        print(f"\n  [{cat}] (n={len(eval_df[eval_df['category'] == cat])})")
        print(
            f"    {'Factor':<32} {'full_IR':>9} {'full_IC':>9} {'pos%':>6} "
            f"{'5d mean_IC':>10}"
        )
        for f, r in sub.iterrows():
            daily_ic = f"{daily_mean[f]:+.4f}" if f in daily_mean.index else "    -"
            print(
                f"    {f:<32} {r['ic_ir']:>9.3f} {r['ic_mean']:>9.4f} "
                f"{r['ic_pos_ratio']*100:>5.1f}% {daily_ic:>10}"
            )

    # ----- Recent-window driver table (top 8 11D factors by |5d IC|) -----
    print("\n" + "=" * 92)
    print("  RECENT-WEEK DRIVERS (11D base factors; mean IC across 5 trading days)")
    print("=" * 92)
    dm = daily_mean.sort_values(ascending=False)
    print(f"\n  TOP 8 (positive IC last 5d):")
    for f, v in dm.head(8).items():
        cat = base_cat.get(f, "Unknown")
        print(f"    {f:<28}  mean_IC={v:+.4f}  category={cat}")
    print(f"\n  BOTTOM 8 (negative IC last 5d):")
    for f, v in dm.tail(8).items():
        cat = base_cat.get(f, "Unknown")
        print(f"    {f:<28}  mean_IC={v:+.4f}  category={cat}")

    # ----- Regime headline -----
    print("\n" + "=" * 92)
    print("  MARKET REGIME HEADLINE")
    print("=" * 92)
    in_dims = by_cat[by_cat["full_ir"] > 0.05].index.tolist()
    out_dims = by_cat[by_cat["full_ir"] < -0.05].index.tolist()
    weak_dims = by_cat[by_cat["full_ir"].abs() <= 0.05].index.tolist()
    print(f"\n  Positive IR (>0.05)  : {in_dims}")
    print(f"  Negative IR (<-0.05) : {out_dims}")
    print(f"  ~ Neutral            : {weak_dims}")
    print()

    # save per-factor recent view (11D factors only)
    out = CACHE / "temp/evaluation/defense_alpha_theme/market_view_15d.csv"
    short_df.to_csv(out, index=False)
    print(f"  Per-factor regime labels -> {out}")


if __name__ == "__main__":
    main()
