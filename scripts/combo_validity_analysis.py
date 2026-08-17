"""
Q2 组合有效性验证：单个弱指标组合起来是否仍有 alpha？

逻辑:
  - 单一维度 t 值弱、滚动窗口 Nom 显著低
  - 但组合 (等权 / PCA加权 / 簇加权) 可能有:
    A) 更高 t 值 (平均抵消噪声)
    B) 更稳的滚动显著率
    C) 更低的方差 (分散化)
  - 如果组合仍无效 → 整体就是随机 → 推翻"组合有用"假设
  - 如果组合有效 → "弱组合"框架成立 → 因子系统有价值
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

ROOT = Path("data_cache/temp/evaluation/market_analysis")
MONTHLY = ROOT / "merged_monthly_alpha.csv"
DAILY = ROOT / "merged_daily_alpha.csv"
OUT_SUMMARY = ROOT / "combo_validity_summary.csv"
OUT_DETAIL = ROOT / "combo_validity_detail.csv"

# Load monthly data
m = pd.read_csv(MONTHLY)
m["date"] = pd.to_datetime(m["month"])
m = m.set_index("date").sort_index()

ALL_DIMS = [
    "Defense",
    "Alpha",
    "SMB",
    "Theme",
    "Activity",
    "Oscillator",
    "Growth",
    "Leverage",
    "Accounting",
    "Liquidity",
    "Efficiency",
    "CashFlow",
]
TECH = ["Defense", "Alpha", "SMB", "Theme", "Activity", "Oscillator"]
FUND = ["Growth", "Leverage", "Accounting", "Liquidity", "Efficiency", "CashFlow"]

print("=" * 75)
print("Q2 组合有效性 — 弱指标组合后是否仍有效？")
print("=" * 75)

# Build several combinations
combos = {}

# 1. 等权所有 12
combos["equal_all"] = m[ALL_DIMS].mean(axis=1)

# 2. 等权 tech
combos["equal_tech"] = m[TECH].mean(axis=1)

# 3. 等权 fund
combos["equal_fund"] = m[FUND].mean(axis=1)

# 4. 等权 6 簇代表 (各簇取 1)
clusters = {
    "tech_emotion": ["Theme", "Activity", "Oscillator"],
    "tech_momentum": ["Alpha"],
    "size": ["SMB"],
    "defense": ["Defense"],
    "quality": ["Accounting", "Efficiency"],
    "leverage_liq": ["Leverage", "Liquidity"],
    "growth": ["Growth"],
    "cashflow": ["CashFlow"],
}
for name, members in clusters.items():
    combos[f"cluster_{name}"] = m[members].mean(axis=1)

# 5. 反向 (做空所有负 alpha 维度)
neg_dims = [d for d in ALL_DIMS if m[d].mean() < 0]
combos["reverse_neg"] = m[neg_dims].mean(axis=1)
print(f"\n反向组合维度 ({len(neg_dims)} 个): {neg_dims}")

# 6. PCA (top 3 PCs)
X = m[ALL_DIMS].dropna().values
pca = PCA(n_components=3)
pc = pca.fit_transform(X)
pc_idx = m[ALL_DIMS].dropna().index
combos["pca_pc1"] = pd.Series(pc[:, 0], index=pc_idx)
combos["pca_pc2"] = pd.Series(pc[:, 1], index=pc_idx)
combos["pca_pc3"] = pd.Series(pc[:, 2], index=pc_idx)
combos["pca_pc123"] = pd.Series(pc.mean(axis=1), index=pc_idx)
print(
    f"\nPCA 解释方差: PC1={pca.explained_variance_ratio_[0] * 100:.1f}% "
    f"PC2={pca.explained_variance_ratio_[1] * 100:.1f}% "
    f"PC3={pca.explained_variance_ratio_[2] * 100:.1f}%"
)

# 7. 反向 SMB (做多小盘) — 已知最稳的
combos["smb_only"] = m["SMB"]

# 8. 8 因子精简框架 (用户既有)
combos["eight_factor"] = m[
    [
        "Defense",
        "Growth",
        "CashFlow",
        "Accounting",
        "Efficiency",
        "Alpha",
        "Theme",
        "SMB",
    ]
].mean(axis=1)

# Test each combination
print(
    f"\n{'组合':<22} {'月数':<5} {'均值':<11} {'t':<8} {'p':<10} {'正比':<5} {'滚动Nom%':<10} {'稳定性':<6}"
)
print("-" * 95)

results = []
for name, s in combos.items():
    s = s.dropna()
    n = len(s)
    if n < 24:
        print(f"{name:<22} {n:<5} (数据不足)")
        continue
    t_full, p_full = stats.ttest_1samp(s.values, 0)
    pos_ratio = (s > 0).mean()
    # 滚动 24 月 Nom 显著窗口
    nom_count = 0
    for i in range(24, n + 1):
        _, p = stats.ttest_1samp(s.iloc[i - 24 : i].values, 0)
        if p < 0.05:
            nom_count += 1
    n_windows = n - 23
    nom_pct = nom_count / n_windows * 100 if n_windows > 0 else 0
    if p_full < 0.05 and nom_pct >= 30:
        stability = "稳"
    elif p_full < 0.05:
        stability = "一般"
    elif nom_pct >= 30:
        stability = "时好时坏"
    else:
        stability = "差"
    results.append(
        {
            "combo": name,
            "n_months": n,
            "mean": float(s.mean()),
            "t_full": t_full,
            "p_full": p_full,
            "pos_ratio": pos_ratio,
            "nom_windows": nom_count,
            "n_windows": n_windows,
            "nom_pct": nom_pct,
            "stability": stability,
        }
    )
    sig_marker = "FDR" if p_full < 0.01 / 12 else ("*" if p_full < 0.05 else "ns")
    print(
        f"{name:<22} {n:<5} {float(s.mean()):>+.3e} {t_full:>+7.3f} {p_full:>8.2e} {pos_ratio * 100:>4.1f}% {nom_count:>3}/{n_windows:<3} {nom_pct:>4.1f}% {stability:<6} {sig_marker}"
    )

# Save
res_df = pd.DataFrame(results)
res_df.to_csv(OUT_SUMMARY, index=False)

# 对比: 单维度平均表现
print()
print("=" * 75)
print("对照：单维度平均表现")
print("=" * 75)
single_nom_pcts = []
single_p_vals = []
for d in ALL_DIMS:
    s = m[d].dropna()
    if len(s) < 24:
        continue
    _, p = stats.ttest_1samp(s.values, 0)
    nom = sum(
        1
        for i in range(24, len(s) + 1)
        if stats.ttest_1samp(s.iloc[i - 24 : i].values, 0)[1] < 0.05
    )
    nom_pct = nom / (len(s) - 23) * 100
    single_nom_pcts.append(nom_pct)
    single_p_vals.append(p)

print(
    f"单维度平均 |t|>0: {np.mean([abs(stats.ttest_1samp(m[d].dropna().values, 0)[0]) for d in ALL_DIMS if len(m[d].dropna()) >= 24]):.2f}"
)
print(
    f"单维度 FDR 显著数: {sum(1 for p in single_p_vals if p < 0.05)}/{len(single_p_vals)}"
)
print(f"单维度滚动 Nom% 中位数: {np.median(single_nom_pcts):.1f}%")

# 组合平均表现
combo_nom_pcts = res_df["nom_pct"].values
combo_p_vals = res_df["p_full"].values
print()
print(
    f"组合 FDR 显著数: {sum(1 for p in combo_p_vals if p < 0.05)}/{len(combo_p_vals)}"
)
print(f"组合滚动 Nom% 中位数: {np.median(combo_nom_pcts):.1f}%")

# 结论
print()
print("=" * 75)
print("Q2 结论")
print("=" * 75)
sig_combos = res_df[res_df.p_full < 0.05]
print(f"显著组合数: {len(sig_combos)}/{len(res_df)}")
if len(sig_combos) >= 3:
    print("✅ 组合有效: 即使单维度弱, 多个弱维度组合后达到显著")
    best = sig_combos.sort_values("nom_pct", ascending=False).iloc[0]
    print(
        f"   最稳组合: {best['combo']} (Nom%={best['nom_pct']:.1f}%, t={best['t_full']:.2f})"
    )
else:
    print("❌ 组合基本无效: 即使组合也达不到显著 → 系统接近随机")

# 随机基准对比
print()
print("随机基准: 如果所有维度都是噪声, 组合 12 个独立噪声后:")
print("  理论 t 值约 = 12 * t_single / sqrt(12) = sqrt(12) 倍 t_single")
print(
    f"  实测: 等权12的 t = {res_df[res_df.combo == 'equal_all'].iloc[0]['t_full']:.2f}"
)
