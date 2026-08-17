"""Unified backtest: all ML strategies vs production report.
Uses FactorCache availability check to skip missing factors fast.
"""

import time
from pathlib import Path

import pandas as pd

OUTPUT_DIR = Path("data_cache/temp/research")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Check availability first (fast) ──
print("Checking factor availability...")
from analysis_v2.core import FactorCache

cache = FactorCache()
avail = set(cache.list_available("2018-01-01", "2025-12-31"))
print(f"  Available: {len(avail)} factors")

# ── 2. Parse strategy registry ──
print("Parsing strategy registry...")
from analysis_v2.ml.platform.components.strategy.strategy_registry import ALL_STRATEGIES

all_fnames = set()
strategy_factor_counts = {}
for name, meta in ALL_STRATEGIES.items():
    fnames = list(meta.weights.keys())
    strategy_factor_counts[name] = len(fnames)
    all_fnames.update(fnames)

print(f"  Total strategies: {len(ALL_STRATEGIES)}")
print(f"  Unique factors registered: {len(all_fnames)}")


# ── 3. Filter to truly runnable ──
def is_runnable(meta):
    fnames = list(meta.weights.keys())
    if not fnames:
        return False
    if any(f.startswith("__") for f in fnames):
        return False
    return all(f in avail for f in fnames)


runnable_strategies = {n: m for n, m in ALL_STRATEGIES.items() if is_runnable(m)}
loaded_factors = {f for m in runnable_strategies.values() for f in m.weights}

print(f"\nRunnable: {len(runnable_strategies)} / {len(ALL_STRATEGIES)}")
print(f"Factors to load: {len(loaded_factors)}")
for g in sorted(set(m.group for m in runnable_strategies.values())):
    cnt = sum(1 for m in runnable_strategies.values() if m.group == g)
    print(f"  {g:15s}: {cnt}")

# ── 4. Batch load ──
print("\nLoading factors...")
factor_panels = {}
t0 = time.time()
for f in sorted(loaded_factors):
    fp = cache.get(f, "2018-01-01", "2025-12-31")
    if fp is not None and not fp.empty:
        factor_panels[f] = fp
print(f"  Loaded {len(factor_panels)} factors in {time.time() - t0:.1f}s")

# ── 5. Market data ──
print("Loading market data...")
close = cache.load_market_panel("2018-01-01", "2025-12-31")["close"]
print(f"  Close: {close.shape}")

# ── 6. Run comparison ──
from analysis_v2.ml.platform.components.strategy.comparison import (
    compare_all,
    results_to_dataframe,
)

print("\n=== compare_all ===")
t0 = time.time()
results = compare_all(
    close=close,
    factor_panels=factor_panels,
    strategies=runnable_strategies,
    periods=[("2018-2025", "2018-01-02", "2025-12-31")],
    rebalances=["20d"],
    top_k=30,
    cost_bp=0.8,
    include_ic=True,
)
print(f"Done in {time.time() - t0:.1f}s")

# ── 7. Flatten & save ──
df = results_to_dataframe(results)
df["group"] = df["strategy"].map(
    lambda n: ALL_STRATEGIES[n].group if n in ALL_STRATEGIES else "unknown"
)
df["display"] = df["strategy"].map(
    lambda n: ALL_STRATEGIES[n].display if n in ALL_STRATEGIES else n
)
csv_path = OUTPUT_DIR / "unified_backtest_20260706.csv"
df.to_csv(csv_path, index=False)
print(f"\nSaved: {csv_path}")

# ── 8. TOP-30 ──
top = df.nlargest(30, "sharpe_ratio")
print()
print(f"{'=' * 100}")
print("  TOP-30 STRATEGIES  |  2018-2025 | 20d reb | 0.8bp cost | Top-30 等权")
print(f"{'=' * 100}")
print(
    f"  {'Rank':>4s} {'Display':35s} {'Group':14s} {'AnnRet':>7s} {'Sharpe':>7s} {'MDD':>8s} {'Win%':>5s}"
)
for i, (_, r) in enumerate(top.iterrows()):
    print(
        f"  {i + 1:>4d} {r['display']:35s} {r['group']:14s} {r['annual_return']:>+6.2%} {r['sharpe_ratio']:>+6.2f} {r['max_drawdown']:>+7.2%} {r['win_rate']:>4.1%}"
    )

# ── 9. Report comparison ──
report = {
    "P1_ConcentratedV1": (0.1944, 0.847),
    "P2_ConcentratedV2": (0.1944, 0.847),
    "P3_ConcentratedV3": (0.1222, 0.542),
    "P4_BestV5": (0.1708, 0.811),
    "P5_CleanV1": (0.0990, 0.454),
    "P6_SecondSalaryV1": (0.2821, 1.302),
}
print()
print(f"{'=' * 80}")
print("  PRODUCTION STRATEGIES — Report vs Unified (with 0.8bp cost)")
print(f"{'=' * 80}")
print(
    f"  {'Strategy':25s} {'Report AR':>10s} {'Unified AR':>11s} {'Report SP':>10s} {'Unified SP':>10s}"
)
for pname, (rep_ar, rep_sh) in report.items():
    n = df[df["strategy"] == pname]
    if n.empty:
        print(f"  {ALL_STRATEGIES[pname].display:25s} {'MISSING':>21s}")
        continue
    r = n.iloc[0]
    print(
        f"  {ALL_STRATEGIES[pname].display:25s} {rep_ar:>+9.2%} {r['annual_return']:>+10.2%} {rep_sh:>9.2f} {r['sharpe_ratio']:>9.2f}"
    )

# ── 10. IC ──
if "_ic_meta" in results:
    ic = results["_ic_meta"]
    ic_csv = OUTPUT_DIR / "unified_ic_20260706.csv"
    ic_df = pd.DataFrame(
        [
            {
                "factor": f,
                "ic_mean": v["ic_mean"],
                "ic_ir": v["ic_ir"],
                "ic_pos": v["ic_positive_pct"],
                "n_days": v["n_days"],
            }
            for f, v in ic.items()
        ]
    )
    ic_df.to_csv(ic_csv, index=False)
    top_ic = ic_df.reindex(
        ic_df["ic_mean"].abs().sort_values(ascending=False).index
    ).head(15)
    print()
    print("  TOP-15 FACTORS BY |IC|")
    print(f"  {'Factor':35s} {'IC_mean':>8s} {'IR':>7s} {'Pos%':>6s}")
    for _, r in top_ic.iterrows():
        print(
            f"  {r['factor']:35s} {r['ic_mean']:>+7.4f} {r['ic_ir']:>+6.2f} {r['ic_pos']:>5.1%}"
        )

print(f"\nFull CSV: {csv_path}")
