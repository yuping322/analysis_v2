"""
B1-8: Volatility Target Position Sizer Validation

Question: Does volatility target sizing (15% target vol, 60d window) reduce
max drawdown by 10% while keeping Sharpe?

Pipeline:
  1. Load P6 composite returns (4 prod_* factors, 2018-2025)
  2. Compute rolling realized vol (60d window, annualized)
  3. VolTargetSizer: multiplier = target_vol / realized_vol * sqrt(252/window)
     Clamp: min=0.20, max=1.50
  4. Apply multiplier to P6 daily returns → vol-targeted returns
  5. Compare Sharpe / MDD before vs after
  6. Extended: sweep target_vol ∈ [0.10, 0.15, 0.20, 0.25]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.factors.cross_section_ops import build_composite

START = "2018-01-02"
END = "2025-12-31"
TOP_K = 30
REBALANCE = 20
MIN_STOCKS = 10

P6_WEIGHTS = {
    "prod_low_close_var": 0.30,
    "prod_low_volume_var": 0.25,
    "prod_low_turnover_20d": 0.25,
    "prod_close_rank_std": 0.20,
}

OUT = Path("data_cache/temp/backtest/validate_b18_voltarget")
OUT.mkdir(parents=True, exist_ok=True)


def topk_backtest(
    composite: pd.DataFrame, close: pd.DataFrame, top_k: int, rebalance: int
) -> pd.Series:
    dates = sorted(composite.index.intersection(close.index))
    daily_rets = pd.Series(index=dates, dtype=float)
    position: set | None = None
    for i, dt in enumerate(dates):
        if i % rebalance == 0 or position is None:
            fv = composite.loc[dt].dropna()
            rv = (
                close.pct_change().loc[dt] if dt != dates[0] else pd.Series(dtype=float)
            )
            common = fv.index.intersection(rv.index) if not rv.empty else fv.index
            if len(common) < top_k:
                daily_rets[dt] = np.nan
                continue
            position = set(fv[common].sort_values(ascending=False).index[:top_k])
        if position is None:
            daily_rets[dt] = np.nan
            continue
        rv = close.pct_change().loc[dt]
        holders = [s for s in position if s in rv.index and not np.isnan(rv[s])]
        daily_rets[dt] = float(rv[holders].mean()) if holders else 0.0
    return daily_rets.dropna()


def vol_target_multiplier(
    rets: pd.Series, target_vol: float, window: int = 60
) -> pd.Series:
    realized = rets.rolling(window).std() * np.sqrt(252)
    mult = target_vol / realized.replace(0, np.nan)
    mult *= np.sqrt(252 / window)
    return mult.clip(0.20, 1.50)


def metrics(rets: pd.Series) -> dict:
    rets = rets.dropna()
    if len(rets) < 20:
        return {"ann_ret": np.nan, "sharpe": np.nan, "mdd": np.nan, "n": 0}
    ann = float(np.exp(np.log(1 + rets).sum() * 252 / len(rets)) - 1)
    sharpe = (
        float(rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 1e-12 else 0.0
    )
    cum = np.cumprod(1 + rets.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    return {"ann_ret": ann, "sharpe": sharpe, "mdd": mdd, "n": len(rets)}


def main():
    print("=" * 68)
    print("  B1-8: Volatility Target Sizer Validation")
    print(f"  Period: {START} → {END}")
    print("=" * 68)

    # ── 1. Load P6 composite ──────────────────────────────────────────────
    cache = FactorCache()
    factors = {}
    for f in P6_WEIGHTS:
        p = cache.get(f, START, END)
        if p is not None and not p.empty:
            factors[f] = p.ffill(limit=90)
        else:
            print(f"  ⚠ {f} not available")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    composite = build_composite(factors, P6_WEIGHTS, close)

    # ── 2. Baseline P6 returns (no vol targeting) ─────────────────────────
    raw = topk_backtest(composite, close, TOP_K, REBALANCE)
    base = metrics(raw)
    print("\n  Baseline P6 (no vol target):")
    print(
        f"    AnnRet={base['ann_ret']:+.2%}  Sharpe={base['sharpe']:.3f}  MDD={base['mdd']:.2%}  n={base['n']}"
    )

    # ── 3-4. Apply vol targeting ──────────────────────────────────────────
    target_vols = [0.10, 0.15, 0.20, 0.25]
    rows = []
    for tv in target_vols:
        mult = vol_target_multiplier(raw, tv)
        adj = raw * mult
        m = metrics(adj)
        mdd_delta = (
            (m["mdd"] - base["mdd"]) / abs(base["mdd"]) if base["mdd"] != 0 else 0.0
        )
        sharpe_delta = m["sharpe"] - base["sharpe"]
        rows.append(
            {
                "target_vol": tv,
                "ann_ret": m["ann_ret"],
                "sharpe": m["sharpe"],
                "mdd": m["mdd"],
                "mdd_delta%": mdd_delta,
                "sharpe_delta": sharpe_delta,
                "n": m["n"],
                "mult_mean": float(mult.mean()),
                "mult_std": float(mult.std()),
            }
        )

    df = pd.DataFrame(rows)
    print(f"\n  {'=' * 68}")
    print(
        f"  {'target_vol':>11s} {'AnnRet':>8s} {'Sharpe':>8s} {'MDD':>8s} {'MDDΔ%':>8s} {'SPΔ':>7s} {'mult_mean':>9s}"
    )
    print(f"  {'-' * 68}")
    for _, r in df.iterrows():
        print(
            f"  {r['target_vol']:>9.0%}  "
            f"{r['ann_ret']:>+7.2%}  "
            f"{r['sharpe']:>+7.3f}  "
            f"{r['mdd']:>7.2%}  "
            f"{r['mdd_delta%']:>+7.2%}  "
            f"{r['sharpe_delta']:>+6.3f}  "
            f"{r['mult_mean']:>8.3f}±{r['mult_std']:.2f}"
        )

    # ── 5. Answer the question ────────────────────────────────────────────
    r15 = df[df["target_vol"] == 0.15].iloc[0]
    mdd_reduced = r15["mdd_delta%"] <= -0.10
    sharpe_kept = abs(r15["sharpe_delta"]) <= 0.10

    print(f"\n  {'=' * 68}")
    print("  ANSWER: target_vol=0.15")
    print(f"    MDD change: {r15['mdd_delta%']:+.2%}")
    print(f"    Sharpe change: {r15['sharpe_delta']:+.3f}")
    if mdd_reduced and sharpe_kept:
        print(
            f"    ✅ YES — MDD reduced ≥10% ({r15['mdd_delta%']:+.2%}) while Sharpe kept ({r15['sharpe_delta']:+.3f})"
        )
    elif mdd_reduced:
        print(
            f"    ⚠ MDD reduced ≥10% ({r15['mdd_delta%']:+.2%}) but Sharpe changed {r15['sharpe_delta']:+.3f}"
        )
    elif sharpe_kept:
        print(
            f"    ⚠ Sharpe kept ({r15['sharpe_delta']:+.3f}) but MDD only reduced {r15['mdd_delta%']:+.2%}"
        )
    else:
        print(
            f"    ❌ NO — MDD {r15['mdd_delta%']:+.2%}, Sharpe Δ {r15['sharpe_delta']:+.3f}"
        )

    # ── Save ──────────────────────────────────────────────────────────────
    df.to_csv(OUT / "result.csv", index=False)
    result = {
        "baseline": {
            "ann_ret": base["ann_ret"],
            "sharpe": base["sharpe"],
            "mdd": base["mdd"],
            "n": base["n"],
        },
        "sweep": rows,
        "answer": {
            "mdd_reduced_by_10pct": bool(mdd_reduced),
            "sharpe_kept_within_0_10": bool(sharpe_kept),
            "verified": bool(mdd_reduced and sharpe_kept),
        },
    }
    import json

    (OUT / "result.json").write_text(json.dumps(result, indent=2, default=str))

    report = f"""# B1-8: Volatility Target Sizer Validation

**Period**: {START} → {END}
**Strategy**: P6 SecondSalaryV1 (4 prod_* factors, top-{TOP_K}, {REBALANCE}d rebalance)
**Sizer**: target_vol / rolling_60d_vol × sqrt(252/60), clipped [0.20, 1.50]

## Baseline (no vol target)

| AnnRet | Sharpe | MDD | n |
|:---:|:---:|:---:|:---:|
| {base["ann_ret"]:+.2%} | {base["sharpe"]:.3f} | {base["mdd"]:.2%} | {base["n"]} |

## Vol Target Sweep

| target_vol | AnnRet | Sharpe | MDD | MDDΔ | SharpeΔ | mult_mean |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
"""
    for r in rows:
        report += f"| {r['target_vol']:.0%} | {r['ann_ret']:+.2%} | {r['sharpe']:+.3f} | {r['mdd']:.2%} | {r['mdd_delta%']:+.2%} | {r['sharpe_delta']:+.3f} | {r['mult_mean']:.3f}±{r['mult_std']:.2f} |\n"

    report += f"""
## Answer

**target_vol=0.15**: MDD {r15["mdd_delta%"]:+.2%}, Sharpe Δ {r15["sharpe_delta"]:+.3f}
"""
    if mdd_reduced and sharpe_kept:
        report += "\n✅ YES — Vol target sizing (15%, 60d) reduces MDD ≥10% while preserving Sharpe."
    elif mdd_reduced:
        report += f"\n⚠ MDD reduced ≥10% but Sharpe changed {r15['sharpe_delta']:+.3f}"
    elif sharpe_kept:
        report += f"\n⚠ Sharpe kept within ±0.10 but MDD reduction {r15['mdd_delta%']:+.2%} < 10%"
    else:
        report += "\n❌ NO — Neither condition met."

    (OUT / "report.md").write_text(report)
    print(f"\n  Report: {OUT / 'report.md'}")
    print(f"  CSV:    {OUT / 'result.csv'}")


if __name__ == "__main__":
    main()
