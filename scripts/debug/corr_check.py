from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache

cache = FactorCache()

# 需要 yoy_eps_q 有足够的覆盖时间：2024-01-01 ~ 2025-12-31（财务数据更新慢）
start, end = "2024-01-01", "2025-12-31"
returns_lookahead = 5

ohlcv = cache.load_market_panel(start, end)
close = ohlcv["close"]
returns = close.pct_change(returns_lookahead).shift(-returns_lookahead)

# 加载 yoy_eps_q
yoy = cache.get("yoy_eps_q", start, end)
if yoy is None or yoy.empty:
    print("yoy_eps_q not available")
    exit(1)

# 加载 prod* 因子
prod_names = [
    "prod_amt_std",
    "prod_pv_anomaly_std",
    "prod_indneut_ret_amt_std",
    "prod_vwap_vol_combo",
    "prod_intraday_ret_std",
    "prod_low_close_var",
    "prod_low_volume_var",
    "prod_close_rank_std",
]
prods = cache.get_many(prod_names, start, end)

# 也加载 dim_quality 和 mom60 看看
extra_names = ["dim_quality", "mom60"]
extras = cache.get_many(extra_names, start, end)

# 合并所有因子面板
all_factors = {"yoy_eps_q": yoy, **prods, **extras}

# 1) 因子间截面相关性（取时间均值）
import numpy as np
import pandas as pd

eval = FactorEval()

daily_corrs = {}
for name1 in all_factors:
    for name2 in all_factors:
        if name1 >= name2:
            continue
        f1, f2 = all_factors[name1], all_factors[name2]
        common_dates = f1.index.intersection(f2.index)
        corrs = []
        for d in common_dates:
            s1 = f1.loc[d].dropna()
            s2 = f2.loc[d].dropna()
            common = s1.index.intersection(s2.index)
            if len(common) < 50:
                continue
            r = s1[common].corr(s2[common])
            corrs.append(r)
        if corrs:
            daily_corrs[(name1, name2)] = {
                "mean_corr": np.mean(corrs),
                "std_corr": np.std(corrs),
                "n_dates": len(corrs),
            }

print("=" * 70)
print("因子间截面相关性（日频均值）")
print("=" * 70)
print(f"{'因子A':35s} {'因子B':35s} {'均值相关':>8s} {'标准差':>8s} {'天数':>6s}")
print("-" * 70)
for (n1, n2), v in sorted(
    daily_corrs.items(), key=lambda x: abs(x[1]["mean_corr"]), reverse=True
):
    print(
        f"{n1:35s} {n2:35s} {v['mean_corr']:>8.4f} {v['std_corr']:>8.4f} {v['n_dates']:>6d}"
    )

# 2) yoy_eps_q 与各因子的 IC 相关性（时间序列）
print("\n" + "=" * 70)
print("各因子与未来 5d 收益的 IC 对比")
print("=" * 70)

ic_series = {}
for name, panel in all_factors.items():
    common_dates = panel.index.intersection(returns.index)
    ic_vals = []
    for d in common_dates:
        f = panel.loc[d].dropna()
        r = returns.loc[d]
        common = f.index.intersection(r.index)
        if len(common) < 30:
            continue
        ic_vals.append(f[common].corr(r[common], method="spearman"))
    if ic_vals:
        ic_series[name] = ic_vals
        print(
            f"{name:35s} IC均值={np.mean(ic_vals):>7.4f}  IR={np.mean(ic_vals) / np.std(ic_vals):>7.4f}  IC标准差={np.std(ic_vals):>7.4f}  天数={len(ic_vals):>4d}"
        )

# 3) IC 时间序列相关性：yoy_eps_q 的 IC 与各因子 IC 的相关系数
print("\n" + "=" * 70)
print("IC 时间序列相关性（yoy_eps_q vs 各因子）")
print("低 = 不同时有效/失效 = 好组合")
print("=" * 70)
if "yoy_eps_q" in ic_series:
    yoy_ic = pd.Series(ic_series["yoy_eps_q"])
    for name, vals in ic_series.items():
        if name == "yoy_eps_q":
            continue
        other_ic = pd.Series(vals)
        # 对齐长度
        min_len = min(len(yoy_ic), len(other_ic))
        if min_len < 20:
            continue
        r = yoy_ic[:min_len].corr(other_ic[:min_len])
        print(f"yoy_eps_q vs {name:30s} IC-Corr={r:>7.4f}")
