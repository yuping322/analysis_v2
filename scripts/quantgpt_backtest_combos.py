"""QuantGPT backtest on best combos — long-format zscore, no pivot alignment issues"""

import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/QuantGPT")
from quantgpt.infra.task_executor import _run_backtest_precomputed_in_process
from quantgpt.strategy._grading import grade_aplus

DATA = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/ml_data/factors_all")
OUT = Path("/Users/fengzhi/Downloads/git2/analysis_v2/output/composite_factor")

META = ["instrument", "trade_date", "close", "open", "high", "low", "volume", "amount"]
scan = pd.read_csv("output/factor_eval/factor_scan_2026.csv")
scan["_abs_ic"] = scan["ic_mean"].abs()
top15 = scan.nlargest(15, "_abs_ic")
pool = top15["factor"].tolist()
print(f"Pool: {pool}")
print(f"IC values:\n{top15[['factor', 'ic_mean', 'ic_ir']].to_string()}")

# ── Load data (only needed columns) ──
t0 = time.time()
keep = set(META + pool)
dfs = []
for f in sorted((DATA / "2026").glob("factors_*.csv")):
    use = [c for c in keep if c in pd.read_csv(f, nrows=1).columns]
    dfs.append(pd.read_csv(f, usecols=use))
full = pd.concat(dfs, ignore_index=True)
full["trade_date"] = pd.to_datetime(full["trade_date"])
full = full.rename(columns={"instrument": "stock_code"})
full = full.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
print(f"Loaded {len(full)} rows in {time.time() - t0:.1f}s")

# ── Compute zscores per factor (long format, no pivot) ──
print("Computing zscores...")
t0 = time.time()
zs = {}
for col in pool:
    mean = full.groupby("trade_date")[col].transform("mean")
    std = full.groupby("trade_date")[col].transform("std")
    z = (full[col] - mean) / std.replace(0, np.nan)
    z = z.fillna(0)
    # Invert negative IC factors
    ic = top15[top15["factor"] == col]["ic_mean"].values[0]
    if ic < 0:
        z = -z
    zs[col] = z.values
print(f"Zscores in {time.time() - t0:.1f}s")

# ── Backtest combos ──
market_df = full[
    ["trade_date", "stock_code", "close", "open", "high", "low", "volume", "amount"]
].copy()
# Need daily_ret for backtest (computed from close)
# Pass as pandas Series aligned by index so backtest can reindex after amount filtering
full_index = full.index

print(f"\nBacktesting combos k=2..5 from {len(pool)} factors...")
results = []

for k in [2, 3, 4, 5]:
    for combo in combinations(pool, k):
        comp = np.zeros(len(full))
        for n in combo:
            comp += zs[n]
        comp /= k
        comp_series = pd.Series(comp, index=full_index)

        try:
            bt = _run_backtest_precomputed_in_process(
                market_df, 5, 5, 0.003, comp_series
            )
        except Exception as e:
            continue

        if bt.get("_insufficient_data"):
            continue

        sh = bt.get("top_group_sharpe", 0)
        ic = bt.get("ic_mean", 0)
        ir = bt.get("ic_ir", 0)
        turn = bt.get("turnover", 1)
        ann = bt.get("annual_return", 0)
        mdd = bt.get("max_drawdown", 0)
        g = grade_aplus(
            {"rank_ic": abs(ic), "sharpe": sh, "turnover": turn, "metric_path": "full"}
        )
        score = abs(ic) * 500 + sh * 20
        results.append((score, ic, ir, sh, turn, ann, mdd, g, k, combo))

results.sort(key=lambda x: -x[0])

print(f"\nEvaluated {len(results)} combos")
print(
    f"{'score':>6s} {'IC':>8s} {'IR':>6s} {'Sharpe':>7s} {'Turn':>6s} {'Ann':>7s} {'MDD':>7s} {'Grade':>5s} k  Factors"
)
print("-" * 90)
for s, ic, ir, sh, turn, ann, mdd, g, k, combo in results[:20]:
    cs = ",".join(combo)
    print(
        f"{s:6.1f} {ic:+8.4f} {ir:6.3f} {sh:7.2f} {turn:6.3f} {ann:7.4f} {mdd:7.4f} {g:>5s} {k:2d}  {cs[:60]}"
    )

aplus = [r for r in results if r[7] == "A+"]
print(f"\n=== A+: {len(aplus)} ===")
for r in aplus[:10]:
    print(f"  IC={r[1]:+.4f} Sharpe={r[3]:.2f} Turn={r[4]:.3f} | {','.join(r[9])}")
if not aplus:
    for r in results[:5]:
        print(f"  Grade={r[7]} IC={r[1]:+.4f} Sharpe={r[3]:.2f} | {','.join(r[9])}")

pd.DataFrame(
    [
        {
            "score": r[0],
            "ic_mean": r[1],
            "ic_ir": r[2],
            "sharpe": r[3],
            "turnover": r[4],
            "ann_return": r[5],
            "max_dd": r[6],
            "grade": r[7],
            "k": r[8],
            "factors": ",".join(r[9]),
        }
        for r in results
    ]
).to_csv(OUT / "bt_results.csv", index=False)
print(f"\nSaved {len(results)} results to {OUT}/bt_results.csv")
