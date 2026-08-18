"""快速验证：用 2024 年数据 + 长格式操作枚举组合"""

import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/QuantGPT")
from quantgpt.strategy._grading import grade_aplus

from analysis_v2.core.ic_core import cross_sectional_ic

DATA = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/ml_data/factors_all")
META = ["instrument", "trade_date", "close", "open", "high", "low", "volume", "amount"]

# ── Load 2024 data with all factor columns ──
t0 = time.time()
dfs = []
for f in sorted((DATA / "2024").glob("factors_*.csv"))[:60]:  # first 60 days
    dfs.append(pd.read_csv(f))
full = pd.concat(dfs, ignore_index=True)
full["trade_date"] = pd.to_datetime(full["trade_date"])
full = full.sort_values(["instrument", "trade_date"]).reset_index(drop=True)
factor_cols = [c for c in full.columns if c not in META]
print(
    f"Loaded {len(full)} rows, {len(factor_cols)} factors, {full['trade_date'].nunique()} days in {time.time() - t0:.1f}s"
)

# ── Top 30 factors by IC (sample-based fast scan) ──
stocks = full["instrument"].unique()[:300]
sub = full[full["instrument"].isin(stocks)]

t0 = time.time()
results = {}
for col in factor_cols:
    ic_vals = []
    for d in sub["trade_date"].unique():
        m = sub["trade_date"] == d
        fv = sub.loc[m, col].values.astype(float)
        cv = sub.loc[m, "close"].values.astype(float)
        valid = np.isfinite(fv) & (fv != 0) & np.isfinite(cv)
        if valid.sum() < 30:
            continue
        fv_c, cv_c = fv[valid], cv[valid]
        fwd = np.roll(cv_c, -1) / cv_c - 1
        fwd = fwd[:-1]
        fv_c = fv_c[:-1]
        if len(fv_c) < 30:
            continue
        from scipy.stats import spearmanr

        corr, _ = spearmanr(fv_c, fwd)
        if not np.isnan(corr):
            ic_vals.append(corr)
    ic = np.mean(ic_vals) if ic_vals else 0
    ir = ic / np.std(ic_vals) if len(ic_vals) > 5 and np.std(ic_vals) > 0 else 0
    results[col] = (ic, ir)
print(f"Scanned {len(results)} factors in {time.time() - t0:.1f}s")

good = sorted(
    [(k, v[0], v[1]) for k, v in results.items() if abs(v[0]) >= 0.005],
    key=lambda x: -abs(x[1]),
)
print(f"|IC|>=0.005: {len(good)}")
for n, ic, ir in good[:15]:
    print(f"  {n:35s} IC={ic:+.4f} IR={ir:+.3f}")

# ── Pick diverse pool ──
momentum = [
    n
    for n, ic, ir in good
    if any(
        k in n
        for k in [
            "ROC",
            "RSI",
            "CCI",
            "BIAS",
            "MACD",
            "EMA",
            "Price",
            "Sharpe",
            "momentum",
            "relative",
        ]
    )
]
volume = [
    n
    for n, ic, ir in good
    if any(
        k in n
        for k in [
            "VOL",
            "VSTD",
            "VROC",
            "DAVOL",
            "VMACD",
            "VEMA",
            "VDEA",
            "ATR",
            "VR",
            "AR",
            "BR",
            "WVAD",
            "MAWVAD",
            "MFI",
        ]
    )
]
quality = [
    n
    for n, ic, ir in good
    if any(
        k in n
        for k in [
            "ROE",
            "ROA",
            "profit",
            "operating",
            "net_profit",
            "earnings",
            "margin",
            "quality",
        ]
    )
]
value = [
    n
    for n, ic, ir in good
    if any(
        k in n
        for k in [
            "book_to_price",
            "pe",
            "pb",
            "eps",
            "market_cap",
            "size",
            "sales_to_price",
            "earnings_yield",
        ]
    )
]
growth = [n for n, ic, ir in good if any(k in n for k in ["growth", "GROWTH"])]

pool = []
for group in [volume[:8], momentum[:6], quality[:4], value[:3], growth[:3]]:
    pool.extend(group[:6])
pool = list(dict.fromkeys(pool))
print(f"\nPool ({len(pool)}): {pool}")

# ── Build composite in long format ──
invert = {k for k, v in results.items() if v[0] < 0}
print(f"Inverting {len(invert)} factors")

# Compute zscore for each factor in long format
print("Computing zscores (long format)...")
t0 = time.time()
comp_panels = {}
for col in pool:
    mean = full.groupby("trade_date")[col].transform("mean")
    std = full.groupby("trade_date")[col].transform("std")
    z = (full[col] - mean) / std.replace(0, np.nan)
    z = z.fillna(0)
    if col in invert:
        z = -z
    # Convert to panel for fast IC eval
    comp_panels[col] = full.pivot_table(
        index="trade_date", columns="instrument", values=z.values.ravel()
    )
print(f"Zscores done in {time.time() - t0:.1f}s")

# ── Enumerate combos ──
cp = full.pivot_table(index="trade_date", columns="instrument", values="close")
fwd = cp.shift(-1) / cp - 1
fwd = fwd.iloc[:-1]

print(f"\nEnumerating k=2..4 from {len(pool)} factors...")
best = []
n_total = sum(len(list(combinations(pool, k))) for k in [2, 3, 4])
n_done = 0

for k in [2, 3, 4]:
    for combo in combinations(pool, k):
        n_done += 1
        comp = comp_panels[combo[0]].copy()
        for n in combo[1:]:
            comp = comp + comp_panels[n]
        comp = comp / k
        # IC
        cd = comp.index.intersection(fwd.index)
        cs = comp.columns.intersection(fwd.columns)
        f = comp.loc[cd, cs]
        r = fwd.loc[cd, cs]
        ic_s = cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna()
        if len(ic_s) < 10:
            continue
        ic_m = float(ic_s.mean())
        ic_ir = ic_m / float(ic_s.std()) if ic_s.std() > 0 else 0
        # Spread + Sharpe
        q = f.rank(1, pct=True)
        hi = (q >= 0.8).astype(float).replace(0, np.nan)
        lo = (q <= 0.2).astype(float).replace(0, np.nan)
        spr = ((r * hi).sum(1) / hi.sum(1)) - ((r * lo).sum(1) / lo.sum(1))
        spr = spr.dropna()
        sh = float(spr.mean() / spr.std() * np.sqrt(252)) if spr.std() > 0 else 0
        turn = float(q.diff().abs().mean().mean()) if len(q) > 1 else 1
        g = grade_aplus(
            {
                "rank_ic": abs(ic_m),
                "sharpe": sh,
                "turnover": turn,
                "metric_path": "full",
            }
        )
        best.append((abs(ic_m) * 500 + sh * 20, ic_m, ic_ir, sh, turn, g, k, combo))

best.sort(key=lambda x: -x[0])
print(f"\nEvaluated {len(best)} combos")
print(
    f"{'score':>6s} {'IC':>8s} {'IR':>6s} {'Sharpe':>7s} {'Turn':>6s} {'Grade':>5s} k  Factors"
)
print("-" * 85)
for s, ic_m, ic_ir, sh, turn, g, k, combo in best[:20]:
    cs = ",".join(combo)
    print(
        f"{s:6.1f} {ic_m:+8.4f} {ic_ir:6.3f} {sh:7.2f} {turn:6.3f} {g:>5s} {k:2d}  {cs[:60]}"
    )

aplus = [r for r in best if r[5] == "A+"]
print(f"\nA+: {len(aplus)}")
for r in aplus[:10]:
    print(f"  IC={r[1]:+.4f} Sharpe={r[3]:.2f} | {','.join(r[7])}")
if not aplus:
    for r in best[:5]:
        print(f"  Grade={r[5]} IC={r[1]:+.4f} Sharpe={r[3]:.2f} | {','.join(r[7])}")
