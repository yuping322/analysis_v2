"""快速因子组合枚举 — 用 QuantGPT A+ 标准挖强因子"""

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
META = [
    "instrument",
    "trade_date",
    "close",
    "open",
    "high",
    "low",
    "volume",
    "amount",
    "price_no_fq",
    "is_suspended",
    "is_st",
    "risk_flag",
    "is_limit",
    "future_return_1d",
]

# ── Load pre-computed scan ──
scan = pd.read_csv("output/factor_eval/factor_scan_2026.csv")
scan["abs_ic"] = scan["ic_mean"].abs()
top15 = scan.nlargest(15, "abs_ic")
pool = top15["factor"].tolist()
print(f"Pool ({len(pool)}): {pool}")

# ── Load data ──
t0 = time.time()
dfs = []
for f in sorted((DATA / "2026").glob("factors_*.csv")):
    dfs.append(pd.read_csv(f))
full = pd.concat(dfs, ignore_index=True)
full["trade_date"] = pd.to_datetime(full["trade_date"])
print(f"Loaded {len(full)} rows in {time.time() - t0:.1f}s")

# ── Forward returns ──
t0 = time.time()
close_panel = full.pivot_table(index="trade_date", columns="instrument", values="close")
fwd_ret = close_panel.shift(-1) / close_panel - 1
fwd_ret = fwd_ret.iloc[:-1]
print(f"Fwd returns: {fwd_ret.shape} in {time.time() - t0:.1f}s")

# ── Factor panels ──
t0 = time.time()
panels = {}
for col in pool:
    p = full.pivot_table(index="trade_date", columns="instrument", values=col)
    panels[col] = p
print(f"Panels built in {time.time() - t0:.1f}s")

# ── Invert + zscore ──
invert = set(top15[top15["ic_ir"] < 0]["factor"].tolist())
print(f"Inverting: {invert}")


def zscore_norm(p):
    m = p.mean(axis=1)
    s = p.std(axis=1).replace(0, np.nan)
    return p.subtract(m, axis=0).div(s, axis=0).fillna(0)


zs = {}
for name, p in panels.items():
    if name in invert:
        p = -p
    zs[name] = zscore_norm(p)


# ── Fast IC ──
def fast_ic(panel, fwd):
    cd = panel.index.intersection(fwd.index)
    cs = panel.columns.intersection(fwd.columns)
    f = panel.loc[cd, cs]
    r = fwd.loc[cd, cs]
    ic_s = cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna()
    if len(ic_s) < 5:
        return 0.0, 0.0
    m = float(ic_s.mean())
    s = float(ic_s.std())
    return m, m / s if s > 0 else 0.0


# ── Enumerate ──
print("\n=== Enumerating ===")
best = []
for k in [2, 3, 4, 5, 6]:
    combos = list(combinations(pool, k))
    print(f"k={k}: {len(combos)} combos...")
    for combo in combos:
        comp = zs[combo[0]].copy()
        for n in combo[1:]:
            comp = comp + zs[n]
        comp = comp / k
        ic, ir = fast_ic(comp, fwd_ret)
        score = abs(ic) * 500 + abs(ir) * 25
        best.append((score, ic, ir, k, combo))

best.sort(key=lambda x: -x[0])

print("\nTop 20:")
for score, ic, ir, k, combo in best[:20]:
    gi = {
        "rank_ic": abs(ic),
        "sharpe": abs(ir) * 3,
        "turnover": 0.3,
        "metric_path": "full",
    }
    g = grade_aplus(gi)
    cs = ",".join(combo)
    print(f"  score={score:.1f} IC={ic:+.4f} IR={ir:+.3f} k={k} grade={g:4s} | {cs}")

aplus = [(s, ic, ir, k, c) for s, ic, ir, k, c in best if abs(ic) >= 0.04]
print(f"\n=== |IC|>=0.04: {len(aplus)} ===")
for score, ic, ir, k, combo in aplus[:15]:
    cs = ",".join(combo)
    print(f"  IC={ic:+.4f} IR={ir:+.3f} k={k} | {cs}")
