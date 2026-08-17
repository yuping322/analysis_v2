import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

cache = FactorCache()
start, end = "2024-01-01", "2025-12-31"

ohlcv = cache.load_market_panel(start, end)
close = ohlcv["close"]

factors, returns = cache.with_returns(
    [
        "yoy_eps_q",
        "prod_amt_std",
        "prod_pv_anomaly_std",
        "prod_indneut_ret_amt_std",
        "prod_vwap_vol_combo",
        "prod_intraday_ret_std",
        "prod_low_close_var",
        "prod_low_volume_var",
        "prod_close_rank_std",
        "dim_quality",
        "mom60",
    ],
    start,
    end,
)

# 自己算 5d forward returns，丢弃尾部空行
returns_5d = returns.rolling(5).sum().shift(-5).dropna(how="all")

# 1) 因子间截面相关性
names = list(factors.keys())
daily_corrs = {}
for i, n1 in enumerate(names):
    for j, n2 in enumerate(names):
        if i >= j:
            continue
        f1, f2 = factors[n1], factors[n2]
        common_dates = f1.index.intersection(f2.index)
        corrs = []
        for d in common_dates:
            s1 = f1.loc[d].dropna()
            s2 = f2.loc[d].dropna()
            common = s1.index.intersection(s2.index)
            if len(common) < 50:
                continue
            corrs.append(s1[common].corr(s2[common]))
        if corrs:
            daily_corrs[(n1, n2)] = (np.mean(corrs), np.std(corrs), len(corrs))

print("=" * 80)
print("因子间截面相关性（按 |均值| 降序）")
print("=" * 80)
print(f"{'因子A':35s} {'因子B':35s} {'均值':>7s} {'std':>7s} {'天数':>5s}")
print("-" * 80)
for (n1, n2), (m, s, d) in sorted(
    daily_corrs.items(), key=lambda x: abs(x[1][0]), reverse=True
):
    print(f"{n1:35s} {n2:35s} {m:>7.4f} {s:>7.4f} {d:>5d}")

# 2) IC(5d)
print("\n" + "=" * 80)
print("因子 IC(5d)")
print("=" * 80)
for name, panel in factors.items():
    common = panel.index.intersection(returns_5d.index)
    ics = []
    for d in common:
        f = panel.loc[d].dropna()
        r = returns_5d.loc[d]
        c = f.index.intersection(r.index)
        if len(c) < 30:
            continue
        ics.append(f[c].corr(r[c], method="spearman"))
    if ics:
        arr = np.array(ics)
        print(
            f"{name:35s} IC={np.mean(arr):>7.4f}  IR={np.mean(arr) / np.std(arr):>7.4f}  std={np.std(arr):>7.4f}  n={len(ics):>4d}"
        )

# 3) IC时间序列相关性
print("\n" + "=" * 80)
print("IC-IC 相关性 vs yoy_eps_q")
print("低 = 不同时有效 = 好组合")
print("=" * 80)
names_ics = {}
for name, panel in factors.items():
    ics = []
    dates = []
    for d in panel.index.intersection(returns_5d.index):
        f = panel.loc[d].dropna()
        r = returns_5d.loc[d]
        c = f.index.intersection(r.index)
        if len(c) < 30:
            continue
        ics.append(f[c].corr(r[c], method="spearman"))
        dates.append(d)
    if ics:
        names_ics[name] = pd.Series(ics, index=pd.DatetimeIndex(dates))

if "yoy_eps_q" in names_ics:
    yoy_ic = names_ics["yoy_eps_q"]
    for name, ic_s in names_ics.items():
        if name == "yoy_eps_q":
            continue
        common_dates = yoy_ic.index.intersection(ic_s.index)
        if len(common_dates) < 20:
            continue
        r = yoy_ic[common_dates].corr(ic_s[common_dates])
        print(f"yoy_eps_q vs {name:30s} IC-Corr={r:>7.4f}  (n={len(common_dates)})")
