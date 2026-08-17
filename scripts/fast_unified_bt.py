"""Fast unified backtest — corrected engine, all runnable strategies."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data_cache/temp/research")
OUT.mkdir(parents=True, exist_ok=True)

# 1. Factors
from analysis_v2.core import FactorCache

cache = FactorCache()
avail = set(cache.list_available("2018-01-01", "2025-12-31"))

from analysis_v2.ml.platform.components.strategy.strategy_registry import ALL_STRATEGIES

runnable = {}
for name, meta in ALL_STRATEGIES.items():
    fnames = list(meta.weights.keys())
    if (
        fnames
        and not any(f.startswith("__") for f in fnames)
        and all(f in avail for f in fnames)
    ):
        runnable[name] = meta

print(f"Runnable: {len(runnable)}")

loaded = {}
for f in sorted({f for m in runnable.values() for f in m.weights}):
    loaded[f] = cache.get(f, "2018-01-01", "2025-12-31")
print(f"Loaded: {len(loaded)} factors")

close = cache.load_market_panel("2018-01-01", "2025-12-31")["close"]
print(f"Close: {close.shape}")

from analysis_v2.factors.cross_section_ops import build_composite


def corrected_bt(close, factor, top_k=30, rebalance="20d", cost_bp=0.8, min_stocks=10):
    idx = factor.index.intersection(close.index).sort_values()
    cols = factor.columns.intersection(close.columns)
    f = factor.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return {}
    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna()
        if len(valid) < min_stocks:
            continue
        winners = valid.nlargest(top_k)
        w.loc[date, winners.index] = 1.0 / len(winners)
    w = w.shift(1).fillna(0.0)
    n = int(rebalance.replace("d", ""))
    mask = pd.Series(np.arange(len(w)) % n == 0, index=w.index)
    w = w.where(mask, np.nan).ffill().fillna(0.0)
    rets = c.pct_change(fill_method=None).fillna(0.0)
    gross = (w * rets).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    net = gross - turnover * cost_bp * 0.0001
    eq = (1.0 + net).cumprod()
    if len(net) < 2:
        return {}
    days, yr = len(net), len(net) / 252.0
    tr = float(eq.iloc[-1]) - 1.0
    ar = float((1.0 + tr) ** (1.0 / yr) - 1.0) if tr > -1 else -1.0
    return {
        "total_return": tr,
        "annual_return": ar,
        "sharpe_ratio": float(net.mean() / net.std() * np.sqrt(252))
        if net.std() > 1e-12
        else 0.0,
        "max_drawdown": float((eq / eq.cummax() - 1.0).min()),
        "win_rate": float((net > 0).mean()),
        "avg_turnover": float(turnover.mean()),
    }


ps, pe = "2018-01-02", "2025-12-31"
c_slice = close.loc[ps:pe]
results = []

for sname, meta in sorted(runnable.items()):
    try:
        composite = build_composite(loaded, dict(meta.weights), close)
    except Exception:
        continue
    f_slice = composite.loc[ps:pe]
    tk = int(getattr(meta, "top_k", 30) or 30)
    d = corrected_bt(c_slice, f_slice, top_k=tk, rebalance="20d", cost_bp=0.8)
    if d:
        d["strategy"] = sname
        d["display"] = meta.display
        d["group"] = meta.group
        d["top_k"] = tk
        results.append(d)

print(f"Done: {len(results)} strategies")
df = pd.DataFrame(results)
df.to_csv(OUT / "unified_v2_20260707.csv", index=False)

# Print top-10
print(f"\n{'=' * 100}")
print("TOP-10")
for i, (_, r) in enumerate(df.nlargest(10, "sharpe_ratio").iterrows()):
    print(
        f"  {i + 1}. {r['display']:35s} {r['group']:14s} K={r['top_k']:.0f} AR={r['annual_return']:>+6.2%} SP={r['sharpe_ratio']:>+5.2f} MDD={r['max_drawdown']:>+6.2%}"
    )

# Report comparison
report = {
    "P1_ConcentratedV1": (0.1944, 0.847),
    "P2_ConcentratedV2": (0.1944, 0.847),
    "P3_ConcentratedV3": (0.1222, 0.542),
    "P4_BestV5": (0.1708, 0.811),
    "P5_CleanV1": (0.0990, 0.454),
    "P6_SecondSalaryV1": (0.2821, 1.302),
}
print(f"\n{'=' * 70}")
for pn, (ar, sp) in report.items():
    r = df[df["strategy"] == pn]
    if r.empty:
        continue
    r = r.iloc[0]
    print(
        f"  {ALL_STRATEGIES[pn].display:28s} | 报告AR={ar:>+6.2%} 新AR={r['annual_return']:>+6.2%} | 报告SP={sp:>5.2f} 新SP={r['sharpe_ratio']:>5.2f} | K={r['top_k']:.0f}"
    )
