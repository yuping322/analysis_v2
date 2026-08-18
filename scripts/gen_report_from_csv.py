"""Generate final report from existing CSV results."""

import pandas as pd

df = pd.read_csv("data_cache/temp/research/unified_backtest_v2_20260706.csv")
print(f"Total strategies: {len(df)}")

# ── TOP-40 ──
top = df.nlargest(40, "sharpe_ratio")
print()
print(f"{'=' * 110}")
print("  TOP-40 STRATEGIES  |  2018-2025 | 20d reb | 0.8bp cost | Corrected engine")
print(f"{'=' * 110}")
print(
    f"  {'Rank':>4s} {'Display':38s} {'Group':14s} {'K':>3s} {'AnnRet':>7s} {'Sharpe':>7s} {'MDD':>8s} {'Win%':>5s} {'Turn':>6s}"
)
for i, (_, r) in enumerate(top.iterrows()):
    print(
        f"  {i + 1:>4d} {r['display']:38s} {r['group']:14s} {r['top_k']:>3.0f} {r['annual_return']:>+6.2%} {r['sharpe_ratio']:>+6.2f} {r['max_drawdown']:>+7.2%} {r['win_rate']:>4.1%} {r['avg_turnover']:>5.3f}"
    )

# ── Report comparison ──
report = {
    "P1_ConcentratedV1": (0.1944, 0.847),
    "P2_ConcentratedV2": (0.1944, 0.847),
    "P3_ConcentratedV3": (0.1222, 0.542),
    "P4_BestV5": (0.1708, 0.811),
    "P5_CleanV1": (0.0990, 0.454),
    "P6_SecondSalaryV1": (0.2821, 1.302),
}
print()
print(f"{'=' * 90}")
print("  PRODUCTION STRATEGIES — Report vs Corrected Engine")
print(f"{'=' * 90}")
print(
    f"  {'Strategy':28s} {'Report AR':>9s} {'Corrected':>9s} {'Report SP':>8s} {'Corrected':>9s} {'TopK':>5s}"
)
for pname, (rep_ar, rep_sh) in report.items():
    r = df[df["strategy"] == pname]
    if r.empty:
        continue
    r = r.iloc[0]
    print(
        f"  {r['display']:28s} {rep_ar:>+8.2%} {r['annual_return']:>+8.2%} {rep_sh:>7.2f} {r['sharpe_ratio']:>8.2f} {r['top_k']:>4.0f}"
    )

# ── Group averages ──
print()
print(f"{'=' * 70}")
print("  GROUP AVERAGES")
print(f"{'=' * 70}")
for g, grp in df.groupby("group"):
    print(
        f"  {g:15s}: n={len(grp):2d} AR={grp['annual_return'].mean():>+6.2%} SP={grp['sharpe_ratio'].mean():>+5.2f} MDD={grp['max_drawdown'].mean():>+6.2%}"
    )

# ── Market baseline ──
# Use close panel from FactorCache
from analysis_v2.core import FactorCache

cache = FactorCache()
close = cache.load_market_panel("2018-01-01", "2025-12-31")["close"]
cs = close.loc["2018-01-02":"2025-12-31"]
er = cs.pct_change(fill_method=None).fillna(0.0)
ec = (1.0 + er.mean(axis=1)).cumprod()
ea = float((1.0 + (ec.iloc[-1] - 1)) ** (1.0 / (len(er) / 252)) - 1.0)
es = float(er.mean(axis=1).mean() / er.mean(axis=1).std() * np.sqrt(252))
print(f"  {'等权基准(全A)':15s}: AR={ea:>+6.2%} SP={es:>+5.2f}")
