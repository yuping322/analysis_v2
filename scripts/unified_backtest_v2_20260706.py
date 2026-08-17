"""Unified backtest v2: all ML strategies vs production report.
- Uses each strategy's own top_k from StrategyMeta
- Corrected run_bt shift bug (only shift once)
- 2018-2025, 20d rebalance, 0.8bp cost
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_DIR = Path("data_cache/temp/research")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

from analysis_v2.core import FactorCache

cache = FactorCache()
avail = set(cache.list_available("2018-01-01", "2025-12-31"))
print(f"Available factors: {len(avail)}")

from analysis_v2.ml.platform.components.strategy.strategy_registry import ALL_STRATEGIES

runnable = {}
for name, meta in ALL_STRATEGIES.items():
    fnames = list(meta.weights.keys())
    if not fnames:
        continue
    if any(f.startswith("__") for f in fnames):
        continue
    if all(f in avail for f in fnames):
        runnable[name] = meta

print(f"Runnable: {len(runnable)}/{len(ALL_STRATEGIES)}")

loaded = {}
for f in sorted({f for m in runnable.values() for f in m.weights}):
    fp = cache.get(f, "2018-01-01", "2025-12-31")
    if fp is not None and not fp.empty:
        loaded[f] = fp
print(f"Loaded {len(loaded)} factors")

close = cache.load_market_panel("2018-01-01", "2025-12-31")["close"]
print(f"Close: {close.shape}")

# ── Corrected backtest engine ──
# Fix: only shift target weights ONCE (signal delay).
# Original run_bt() had w.shift(1) line 141 then (w.shift(1) * rets) line 145 = double shift.
CORRECTED_PERIOD = ("2018-2025", "2018-01-02", "2025-12-31")


def corrected_run_bt(
    close, factor, top_k=30, rebalance="20d", cost_bp=0.8, min_stocks=10
):
    idx = factor.index.intersection(close.index).sort_values()
    cols = factor.columns.intersection(close.columns)
    f = factor.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return {}

    w_target = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna()
        if len(valid) < min_stocks:
            continue
        winners = valid.nlargest(top_k)
        w_target.loc[date, winners.index] = 1.0 / len(winners)

    # T+1 signal delay: shift 1
    w_target = w_target.shift(1).fillna(0.0)
    # Rebalance: only change weights on rebalance days
    n = int(str(rebalance).replace("d", ""))
    mask = pd.Series(np.arange(len(w_target)) % n == 0, index=w_target.index)
    w = w_target.where(mask, np.nan).ffill().fillna(0.0)

    # Returns
    rets = c.pct_change(fill_method=None).fillna(0.0)
    # Portfolio return: use today's weight * today's return
    gross = (w * rets).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    net = gross - turnover * cost_bp * 0.0001
    eq = (1.0 + net).cumprod()

    if len(net) < 2:
        return {}

    days = len(net)
    yr = days / 252.0
    total_ret = float(eq.iloc[-1]) - 1.0
    ann_ret = float((1.0 + total_ret) ** (1.0 / yr) - 1.0) if total_ret > -1 else -1.0
    sharpe = float(net.mean() / net.std() * np.sqrt(252)) if net.std() > 1e-12 else 0.0
    mdd = float((eq / eq.cummax() - 1.0).min())
    wr = float((net > 0).mean())
    avg_turn = float(turnover.mean())

    return {
        "total_return": total_ret,
        "annual_return": ann_ret,
        "sharpe_ratio": sharpe,
        "max_drawdown": mdd,
        "win_rate": wr,
        "avg_turnover": avg_turn,
    }


# ── Build composite scores & backtest ──
from analysis_v2.factors.cross_section_ops import build_composite

PS = CORRECTED_PERIOD
ps, pe = "2018-01-02", "2025-12-31"
c_slice = close.loc[ps:pe] if ps and pe else close

results_list = []
skipped = 0
for sname, meta in sorted(runnable.items()):
    try:
        composite = build_composite(loaded, dict(meta.weights), close)
    except Exception:
        skipped += 1
        continue

    f_slice = composite.loc[ps:pe] if ps and pe else composite
    # Use strategy's own top_k if available, else 30
    tk = getattr(meta, "top_k", 30) or 30
    bt = corrected_run_bt(c_slice, f_slice, top_k=tk, rebalance="20d", cost_bp=0.8)
    if bt:
        bt["strategy"] = sname
        bt["display"] = meta.display
        bt["group"] = meta.group
        bt["top_k"] = tk
        results_list.append(bt)

print(f"Backtested: {len(results_list)}, skipped: {skipped}")
df = pd.DataFrame(results_list)
csv_path = OUTPUT_DIR / "unified_backtest_v2_20260706.csv"
df.to_csv(csv_path, index=False)
print(f"Saved: {csv_path}")

# ── TOP-40 ──
top = df.nlargest(40, "sharpe_ratio")
print()
print(f"{'=' * 110}")
print("  TOP-40 STRATEGIES  |  2018-2025 | 20d reb | 0.8bp cost")
print(f"{'=' * 110}")
print(
    f"  {'Rank':>4s} {'Display':38s} {'Group':14s} {'TopK':>4s} {'AnnRet':>7s} {'Sharpe':>7s} {'MDD':>8s} {'Win%':>5s} {'Turn':>6s}"
)
for i, (_, r) in enumerate(top.iterrows()):
    print(
        f"  {i + 1:>4d} {r['display']:38s} {r['group']:14s} {r['top_k']:>4d} {r['annual_return']:>+6.2%} {r['sharpe_ratio']:>+6.2f} {r['max_drawdown']:>+7.2%} {r['win_rate']:>4.1%} {r['avg_turnover']:>5.3f}"
    )

# ── Production comparison ──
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
print("  PRODUCTION — Report vs Unified v2 (corrected engine, strategy top_k)")
print(f"{'=' * 80}")
print(
    f"  {'Strategy':28s} {'Report AR':>10s} {'V2 AR':>9s} {'Report SP':>10s} {'V2 SP':>8s} {'TopK':>5s}"
)
for pname, (rep_ar, rep_sh) in report.items():
    n = df[df["strategy"] == pname]
    if n.empty:
        print(f"  {ALL_STRATEGIES[pname].display:28s}  {'MISSING':>28s}")
        continue
    r = n.iloc[0]
    print(
        f"  {ALL_STRATEGIES[pname].display:28s} {rep_ar:>+9.2%} {r['annual_return']:>+8.2%} {rep_sh:>9.2f} {r['sharpe_ratio']:>7.2f} {r['top_k']:>4.0f}"
    )

# ── Market base ──
eq_ret = c_slice.pct_change(fill_method=None).fillna(0.0)
eq_cum = (1.0 + eq_ret.mean(axis=1)).cumprod()
eq_ann = float((1.0 + (eq_cum.iloc[-1] - 1)) ** (1.0 / (len(eq_ret) / 252)) - 1.0)
eq_sh = (
    float(eq_ret.mean(axis=1).mean() / eq_ret.mean(axis=1).std() * np.sqrt(252))
    if eq_ret.mean(axis=1).std() > 1e-12
    else 0.0
)
print(f"  等权市场基准 (全A 5698只): AnnRet={eq_ann:>+6.2%} Sharpe={eq_sh:>5.2f}")
