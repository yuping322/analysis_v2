"""快速扩池枚举 — 用 3 年数据 + 跨类别因子找 A+
用 enhanced_metrics 的 Sharpe 近似 + QuantGPT 的 A+ 标准"""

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
OUT = Path("/Users/fengzhi/Downloads/git2/analysis_v2/output/composite_factor")
META = ["instrument", "trade_date", "close", "open", "high", "low", "volume", "amount"]

# ── Load 3 years ──
t0 = time.time()
dfs = []
# Use only selected factor columns for speed
scan_prev = pd.read_csv("output/factor_eval/factor_scan_2026.csv")
scan_prev["_abs_ic"] = scan_prev["ic_mean"].abs()
candidates = scan_prev.nlargest(60, "_abs_ic")["factor"].tolist()
META2 = META + candidates
for y in ["2024", "2025", "2026"]:
    for f in sorted((DATA / y).glob("factors_*.csv")):
        cols_in = [c for c in META2 if c in pd.read_csv(f, nrows=1).columns]
        dfs.append(pd.read_csv(f, usecols=cols_in))
full = pd.concat(dfs, ignore_index=True)
full["trade_date"] = pd.to_datetime(full["trade_date"])
full = full.sort_values(["instrument", "trade_date"]).reset_index(drop=True)
factor_cols = [c for c in full.columns if c not in META]
print(f"Loaded {len(full)} rows, {len(factor_cols)} factors in {time.time() - t0:.1f}s")

# ── Fast IC scan (sample first 200 stocks for speed) ──
print("Scanning factors...")
t0 = time.time()
stocks = full["instrument"].unique()[:200]
sub = full[full["instrument"].isin(stocks)]
cp = sub.pivot_table(index="trade_date", columns="instrument", values="close")


def fast_ic(panel, cp):
    cd = panel.index.intersection(cp.index)
    cs = panel.columns.intersection(cp.columns)
    if len(cd) < 10 or len(cs) < 30:
        return 0, 0
    f = panel.loc[cd, cs]
    c = cp.loc[cd, cs]
    r = c.shift(-1) / c - 1
    r = r.iloc[:-1]
    ic = cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna()
    if len(ic) < 5:
        return 0, 0
    m = float(ic.mean())
    s = float(ic.std())
    return m, m / s if s > 0 else 0


scan = {}
for col in factor_cols:
    p = sub.pivot_table(index="trade_date", columns="instrument", values=col)
    if p.empty:
        continue
    try:
        ic, ir = fast_ic(p, cp)
        if not isinstance(ic, str):
            scan[col] = (ic, ir)
    except:
        pass
print(f"Scanned {len(scan)} in {time.time() - t0:.1f}s")

# ── Select diverse top factors ──
good = [(k, v[0], v[1]) for k, v in scan.items() if abs(v[0]) >= 0.003]
good.sort(key=lambda x: -abs(x[1]))
print(f"|IC|>=0.003: {len(good)}")

# Take top 5 from each of 3 categories: momentum, quality, valuation
# Identify categories by factor name patterns
momentum_kw = [
    "MOMENTUM",
    "MOM",
    "ROC",
    "RSI",
    "CCI",
    "BIAS",
    "MACD",
    "EMA",
    "Price",
    "Sharpe",
    "momentum",
    "relative_strength",
]
quality_kw = [
    "ROE",
    "ROA",
    "profit_margin",
    "gross_profit",
    "operating_profit",
    "net_profit",
    "earnings",
    "quality",
]
value_kw = [
    "book_to_price",
    "pe_ratio",
    "pb_ratio",
    "eps",
    "market_cap",
    "size",
    "valuation",
    "sales_to_price",
    "earnings_to_price",
    "yield",
]
volatility_kw = [
    "VOL",
    "VSTD",
    "VROC",
    "VAR",
    "volatility",
    "beta",
    "TVSTD",
    "DAVOL",
    "VEMA",
    "VDEA",
    "VMACD",
    "ATR",
    "VR",
    "AR",
    "BR",
]
growth_kw = ["growth", "GROWTH", "increase", "improve"]


def categorize(name):
    n = name.upper()
    for k in volatility_kw:
        if k.upper() in n or k in n:
            return "volatility"
    for k in momentum_kw:
        if k.upper() in n or k in n:
            return "momentum"
    for k in quality_kw:
        if k.upper() in n or k in n:
            return "quality"
    for k in value_kw:
        if k.upper() in n or k in n:
            return "value"
    for k in growth_kw:
        if k.upper() in n or k in n:
            return "growth"
    return "other"


cats = {}
for name, ic, ir in good:
    cat = categorize(name)
    if cat not in cats:
        cats[cat] = []
    cats[cat].append((name, ic, ir))

# Pick top 5 per category
selected = []
for cat in ["volatility", "momentum", "quality", "value", "growth"]:
    if cat in cats:
        top5 = sorted(cats[cat], key=lambda x: -abs(x[1]))
        if cat == "volatility":
            top5 = top5[:10]
        else:
            top5 = top5[:5]
        selected.extend([n for n, ic, ir in top5])
        print(f"{cat}: {len(top5)} factors (top: {top5[0][0]} IC={top5[0][1]:+.4f})")

print(f"Selected {len(selected)} factors")

# ── Build zscore panels ──
invert = {k for k, v in scan.items() if v[0] < 0}
print(f"Inverting {len(invert)} factors")

print("Building zscore panels...")
t0 = time.time()
zs = {}
for col in selected:
    p = full.pivot_table(index="trade_date", columns="instrument", values=col)
    if col in invert:
        p = -p
    m = p.mean(axis=1)
    s = p.std(axis=1).replace(0, np.nan)
    zs[col] = p.subtract(m, axis=0).div(s, axis=0).fillna(0)
print(f"Zscores done in {time.time() - t0:.1f}s")

# ── Enumerate combos (k=2..5) and evaluate ──
# Use a limited pool to keep runtime manageable
pool = selected[:20]  # top from each category
print(f"\nEnumerating k=2..5 from {len(pool)} factors...")

cp = full.pivot_table(index="trade_date", columns="instrument", values="close")

best = []
for k in [2, 3, 4, 5]:
    for combo in combinations(pool, k):
        comp = zs[combo[0]].copy()
        for n in combo[1:]:
            comp = comp + zs[n]
        comp = comp / k
        # Fast IC + spread evaluation
        cd = comp.index.intersection(cp.index)
        cs = comp.columns.intersection(cp.columns)
        f = comp.loc[cd, cs]
        c = cp.loc[cd, cs]
        r = c.shift(-1) / c - 1
        r = r.iloc[:-1]
        ic = cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna()
        if len(ic) < 10:
            continue
        ic_m = float(ic.mean())
        ic_s = float(ic.std())
        ic_ir = ic_m / ic_s if ic_s > 0 else 0
        # Long-short spread
        q = f.rank(axis=1, pct=True)
        top = (q >= 0.8).astype(float).replace(0, np.nan)
        bot = (q <= 0.2).astype(float).replace(0, np.nan)
        spr = ((r * top).sum(1) / top.sum(1)) - ((r * bot).sum(1) / bot.sum(1))
        spr = spr.dropna()
        sh = (spr.mean() / spr.std() * np.sqrt(252)) if spr.std() > 0 else 0
        turn = q.diff().abs().mean().mean() if len(q) > 1 else 1
        g = grade_aplus(
            {
                "rank_ic": abs(ic_m),
                "sharpe": sh,
                "turnover": float(turn),
                "metric_path": "full",
            }
        )
        score = abs(ic_m) * 500 + sh * 20
        best.append((score, ic_m, ic_ir, sh, float(turn), g, k, combo))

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
print(f"\n=== A+ combos: {len(aplus)} ===")
for r in aplus[:10]:
    cs = ",".join(r[7])
    print(f"  IC={r[1]:+.4f} Sharpe={r[3]:.2f} Turn={r[4]:.4f} | {cs}")
if not aplus:
    print("No A+ found. Best 5:")
    for r in best[:5]:
        cs = ",".join(r[7])
        g = r[5]
        print(f"  Grade={g} IC={r[1]:+.4f} Sharpe={r[3]:.2f} | {cs}")
