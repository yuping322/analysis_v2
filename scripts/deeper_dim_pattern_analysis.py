#!/usr/bin/env python3
"""
深层模式分析：10年维度 Alpha 的规律性发现
=========================================
在 final_10yr_analysis.py 基础上做更深层分析：
  Phase 1 — 年度分拆：按年/半年统计每个维度的 alpha 符号和显著性
  Phase 2 — PCA 因子降维：13 维度背后到底有几个独立信号？
  Phase 3 — 层次聚类：哪些维度天然抱团？
  Phase 4 — 周期持续性：每个维度有效期的长度分布
  Phase 5 — Analyst 调查：稀疏 vs 无用
  Phase 6 — 季度/半年周期效应
  Phase 7 — 因子轮动节奏：维度间先后关系

输出: data_cache/temp/evaluation/market_analysis/deeper_pattern_*.csv + report.md
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("data_cache/temp/evaluation/market_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TECH_DIMS = ["Defense", "Alpha", "SMB", "Theme", "Activity", "Oscillator"]
FIN_DIMS = [
    "Growth",
    "Leverage",
    "Accounting",
    "Liquidity",
    "Efficiency",
    "CashFlow",
    "Analyst",
]
ALL_DIMS = TECH_DIMS + FIN_DIMS

CN_MAP = {
    "Defense": "防御底仓",
    "Alpha": "进攻Alpha",
    "SMB": "小盘SMB",
    "Theme": "短线题材",
    "Activity": "交易活跃",
    "Oscillator": "技术摆动",
    "Growth": "成长性",
    "Leverage": "杠杆风险",
    "Accounting": "会计质量",
    "Liquidity": "流动性偿债",
    "Efficiency": "运营效率",
    "CashFlow": "现金流质量",
    "Analyst": "分析师预期",
}
EN_MAP = {v: k for k, v in CN_MAP.items()}

DIM_CATEGORY = {
    "Defense": "技术",
    "Alpha": "技术",
    "SMB": "技术",
    "Theme": "技术",
    "Activity": "技术",
    "Oscillator": "技术",
    "Growth": "基本面",
    "Leverage": "基本面",
    "Accounting": "基本面",
    "Liquidity": "基本面",
    "Efficiency": "基本面",
    "CashFlow": "基本面",
    "Analyst": "基本面",
}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load merged daily + monthly alpha."""
    daily = pd.read_csv(OUTPUT_DIR / "merged_daily_alpha.csv")
    daily["date"] = pd.to_datetime(daily["date"])
    daily["year"] = daily["date"].dt.year
    daily["month_num"] = daily["date"].dt.month
    daily["quarter"] = daily["date"].dt.quarter
    daily["half"] = daily["date"].dt.month.map(lambda m: "H1" if m <= 6 else "H2")

    monthly = pd.read_csv(OUTPUT_DIR / "merged_monthly_alpha.csv")
    monthly["month"] = pd.to_datetime(monthly["month"] + "-01").dt.to_period("M")
    for d in ALL_DIMS:
        if d not in monthly.columns:
            monthly[d] = np.nan

    return daily, monthly


# ═══════════════════════════════════════════════════════════════
# Phase 1 — 年度分拆（Year-by-Year Alpha）
# ═══════════════════════════════════════════════════════════════


def phase1_yearly_breakdown(daily: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    print("\n═══ Phase 1: 年度分拆 ═══")

    yearly = daily.groupby("year")[ALL_DIMS].mean()
    yearly_pos = daily.groupby("year").apply(lambda g: (g[ALL_DIMS] > 0).mean())
    yearly_counts = daily.groupby("year").apply(lambda g: g[ALL_DIMS].notna().sum())

    print("\n  1a — 年度平均 Alpha (bp):")
    header = f"  {'年份':>6s} " + "".join(f"{d:>8s}" for d in ALL_DIMS)
    print(header)
    print("  " + "-" * (6 + 9 * len(ALL_DIMS)))
    for yr in sorted(yearly.index):
        if yr not in yearly_counts.index:
            continue
        counts = yearly_counts.loc[yr]
        line = f"  {yr:>6d} "
        for d in ALL_DIMS:
            v = yearly.loc[yr, d]
            if not pd.isna(v) and counts[d] > 50:
                line += f"{v * 10000:>+8.1f}"
            else:
                line += "    N/A  "
        print(line)

    print("\n  1b — 正 Alpha 比例 (by year):")
    header = f"  {'年份':>6s} " + "".join(f"{d:>7s}" for d in ALL_DIMS)
    print(header)
    print("  " + "-" * (6 + 8 * len(ALL_DIMS)))
    for yr in sorted(yearly_pos.index):
        if yr not in yearly_counts.index:
            continue
        counts = yearly_counts.loc[yr]
        line = f"  {yr:>6d} "
        for d in ALL_DIMS:
            v = yearly_pos.loc[yr, d]
            if not pd.isna(v) and counts[d] > 50:
                line += f"{v:>7.0%}"
            else:
                line += "   N/A "
        print(line)

    print("\n  1c — 每年正alpha维度列表:")
    for yr in sorted(yearly.index):
        pos_dims = [
            d
            for d in ALL_DIMS
            if not pd.isna(yearly.loc[yr, d])
            and yearly.loc[yr, d] > 0
            and yearly_counts.loc[yr, d] > 50
        ]
        neg_dims = [
            d
            for d in ALL_DIMS
            if not pd.isna(yearly.loc[yr, d])
            and yearly.loc[yr, d] < 0
            and yearly_counts.loc[yr, d] > 50
        ]
        pos_str = ", ".join(
            f"{d}(+{yearly.loc[yr, d] * 10000:.0f}bp)" for d in pos_dims[:6]
        )
        neg_str = ", ".join(
            f"{d}({yearly.loc[yr, d] * 10000:.0f}bp)" for d in neg_dims[:3]
        )
        print(f"    {yr}: 正={pos_str}" + (f" | 负={neg_str}" if neg_dims else ""))

    return {"yearly_mean": yearly, "yearly_pos_ratio": yearly_pos}


# ═══════════════════════════════════════════════════════════════
# Phase 2 — PCA 因子降维
# ═══════════════════════════════════════════════════════════════


def phase2_pca_analysis(daily: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    print("\n═══ Phase 2: PCA 降维 ═══")
    try:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("  W sklearn not available, skipping PCA")
        return {}

    avail_dims = [d for d in ALL_DIMS if monthly[d].notna().sum() >= 60]
    if len(avail_dims) < 4:
        print(f"  W Only {len(avail_dims)} dims with data, skipping PCA")
        return {}
    m = monthly[avail_dims].dropna()
    if len(m) < 30:
        print(f"  W Only {len(m)} complete months, skipping PCA")
        return {}

    scaler = StandardScaler()
    m_scaled = scaler.fit_transform(m.values)
    col_names = list(m.columns)
    print(f"  Using {len(col_names)} dims, {len(m)} months")

    pca = PCA()
    pca.fit(m_scaled)

    cum_var = np.cumsum(pca.explained_variance_ratio_)
    print("\n  2a — 方差解释率:")
    for i, (ev, cv) in enumerate(zip(pca.explained_variance_ratio_, cum_var, strict=False)):
        n_c = i + 1
        label = f" ({n_c}PCs=50%)" if abs(cv - 0.5) < 0.06 else ""
        label += f" ({n_c}PCs=70%)" if abs(cv - 0.7) < 0.06 else ""
        label += f" ({n_c}PCs=90%)" if abs(cv - 0.9) < 0.06 else ""
        print(f"    PC{i + 1}: {ev * 100:.1f}% 累积: {cv * 100:.1f}%{label}")

    n_50 = int(np.searchsorted(cum_var, 0.50) + 1)
    n_70 = int(np.searchsorted(cum_var, 0.70) + 1)
    n_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    print(
        f"    -> {n_50} PCs explain 50%, {n_70} PCs explain 70%, {n_90} PCs explain 90%"
    )

    loadings = pd.DataFrame(
        pca.components_.T[:, : min(5, len(pca.components_.T))],
        index=col_names,
        columns=[f"PC{i + 1}" for i in range(min(5, len(pca.components_.T)))],
    )
    print("\n  2b — Top loadings per PC:")
    for pc in loadings.columns:
        top = loadings[pc].abs().sort_values(ascending=False).head(5)
        signs = [f"{idx}({loadings.loc[idx, pc]:+.3f})" for idx in top.index]
        print(f"    {pc}: {', '.join(signs)}")

    n_components_recommend = min(n_70, 8)
    print(
        f"\n  2c — 推荐降维: {n_components_recommend} 个主成分覆盖 {cum_var[n_components_recommend - 1] * 100:.1f}% 方差"
    )

    return {
        "explained_var": list(pca.explained_variance_ratio_),
        "cum_var": [float(x) for x in cum_var],
        "n_50": int(n_50),
        "n_70": int(n_70),
        "n_90": int(n_90),
        "loadings": loadings,
        "n_components_recommend": n_components_recommend,
        "n_samples": len(m),
    }


# ═══════════════════════════════════════════════════════════════
# Phase 3 — 层次聚类
# ═══════════════════════════════════════════════════════════════


def phase3_dimension_clustering(daily: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    print("\n═══ Phase 3: 维度聚类 ═══")
    try:
        from scipy.cluster.hierarchy import fcluster, linkage
    except ImportError:
        print("  W scipy.cluster not available, skipping")
        return {}

    avail_dims = [d for d in ALL_DIMS if monthly[d].notna().sum() >= 60]
    if len(avail_dims) < 4:
        print(f"  W Only {len(avail_dims)} dims with data")
        return {}
    m = monthly[avail_dims].dropna()
    if len(m) < 20:
        print(f"  W Only {len(m)} complete months")
        return {}
    print(f"  Using {len(avail_dims)} dims, {len(m)} months")

    corr = m.corr()
    corr_dist = 1 - corr.abs()
    Z = linkage(corr_dist.values, method="average")

    max_clusters = min(6, len(avail_dims) - 1)
    clusters = fcluster(Z, t=max_clusters, criterion="maxclust")

    cluster_map = {}
    for i, dim in enumerate(avail_dims):
        cl = int(clusters[i])
        cluster_map.setdefault(cl, []).append(dim)

    print(f"\n  3a — 维度聚类 ({max_clusters} cluster):")
    for cl in sorted(cluster_map.keys()):
        members = cluster_map[cl]
        print(f"    Cluster {cl} ({len(members)}): {', '.join(members)}")

    high_pairs = []
    for i, d1 in enumerate(avail_dims):
        for d2 in avail_dims[i + 1 :]:
            if d1 in corr.columns and d2 in corr.columns:
                r = corr.loc[d1, d2]
                if not pd.isna(r) and abs(r) > 0.5:
                    high_pairs.append((d1, d2, r))

    print("\n  3b — 高相关对 (|r|>0.5):")
    if high_pairs:
        for d1, d2, r in sorted(high_pairs, key=lambda x: -abs(x[2])):
            print(f"    {d1} x {d2}: r={r:+.3f}")
    else:
        print("    无高度相关对")

    cluster_names = {}
    for i, d in enumerate(avail_dims):
        for cl, members in cluster_map.items():
            if d in members:
                cluster_names[d] = cl
                break

    intra_corrs = []
    inter_corrs = []
    for i, d1 in enumerate(avail_dims):
        for d2 in avail_dims[i + 1 :]:
            if d1 in corr.columns and d2 in corr.columns:
                r = corr.loc[d1, d2]
                if pd.isna(r):
                    continue
                c1 = cluster_names.get(d1, -1)
                c2 = cluster_names.get(d2, -1)
                if c1 == c2:
                    intra_corrs.append(r)
                else:
                    inter_corrs.append(r)

    if intra_corrs:
        print(
            f"\n    组内平均相关: {np.mean(intra_corrs):.3f} (范围 {min(intra_corrs):.3f}~{max(intra_corrs):.3f})"
        )
    if inter_corrs:
        print(
            f"    组间平均相关: {np.mean(inter_corrs):.3f} (范围 {min(inter_corrs):.3f}~{max(inter_corrs):.3f})"
        )

    return {
        "clusters": {k: v for k, v in cluster_map.items()},
        "high_corr_pairs": [(d1, d2, float(r)) for d1, d2, r in high_pairs],
    }


# ═══════════════════════════════════════════════════════════════
# Phase 4 — 周期持续性
# ═══════════════════════════════════════════════════════════════


def phase4_cycle_analysis(daily: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    print("\n═══ Phase 4: 周期持续性 ═══")

    cycle_stats = {}
    for dim in ALL_DIMS:
        s = daily[dim].dropna()
        if len(s) < 100:
            cycle_stats[dim] = {
                "pos_runs": 0,
                "neg_runs": 0,
                "avg_pos_run_days": 0,
                "avg_neg_run_days": 0,
                "max_pos_run_days": 0,
                "max_neg_run_days": 0,
            }
            continue

        pos = (s > 0).astype(int)
        change = pos.diff().ne(0).cumsum()

        pos_runs = pos.groupby(change).sum()
        neg_runs = (1 - pos).groupby(change).sum()

        pos_run_lengths = pos_runs[pos_runs > 0].tolist()
        neg_run_lengths = neg_runs[neg_runs > 0].tolist()

        avg_pos = float(np.mean(pos_run_lengths)) if pos_run_lengths else 0
        avg_neg = float(np.mean(neg_run_lengths)) if neg_run_lengths else 0
        max_pos = int(max(pos_run_lengths)) if pos_run_lengths else 0
        max_neg = int(max(neg_run_lengths)) if neg_run_lengths else 0

        cycle_stats[dim] = {
            "pos_runs": len(pos_run_lengths),
            "neg_runs": len(neg_run_lengths),
            "avg_pos_run_days": avg_pos,
            "avg_neg_run_days": avg_neg,
            "max_pos_run_days": max_pos,
            "max_neg_run_days": max_neg,
            "pos_neg_ratio": avg_pos / max(avg_neg, 1),
        }

    print("  4a — 持续周期统计 (日均):")
    print(
        f"  {'dim':<12s} {'pos':>6s} {'neg':>6s} {'avg+':>8s} {'avg-':>8s} {'max+':>8s} {'max-':>8s} {'+/':>8s}"
    )
    print("  " + "-" * 66)
    for dim in ALL_DIMS:
        cs = cycle_stats[dim]
        print(
            f"  {dim:<12s} {cs['pos_runs']:>6d} {cs['neg_runs']:>6d} "
            f"{cs['avg_pos_run_days']:>7.1f} {cs['avg_neg_run_days']:>7.1f} "
            f"{cs['max_pos_run_days']:>7d} {cs['max_neg_run_days']:>7d} "
            f"{cs['pos_neg_ratio']:>7.2f}"
        )

    return {"cycle_stats": cycle_stats}


# ═══════════════════════════════════════════════════════════════
# Phase 5 — Analyst 深度调查
# ═══════════════════════════════════════════════════════════════


def phase5_analyst_investigation(daily: pd.DataFrame) -> dict:
    print("\n═══ Phase 5: Analyst 深度调查 ═══")
    from scipy.stats import ttest_1samp as ttest

    s = daily["Analyst"].dropna()
    print(f"  总样本: {len(s)} 天 ({len(s) / len(daily) * 100:.1f}%)")
    print(f"  均值: {s.mean() * 10000:+.2f} bp")
    print(f"  标准差: {s.std() * 10000:.2f} bp")

    analyst_dates = daily.loc[daily["Analyst"].notna(), "date"]
    print(f"  数据跨度: {analyst_dates.min().date()} -> {analyst_dates.max().date()}")

    if len(analyst_dates) > 10:
        gaps = analyst_dates.sort_values().diff().dt.days
        print(f"  最大间隔: {gaps.max()} 天")
        print(f"  连续段数: {(gaps > 1).sum() + 1}")

    with_analyst = daily.loc[daily["Analyst"].notna(), "Analyst"]
    print("\n  5b — Analyst 有数据时的性能:")
    t_stat, p_val = ttest(with_analyst, 0)
    print(f"    t-test: t={t_stat:.3f}, p={p_val:.4f}")
    print(f"    正比例: {(with_analyst > 0).mean():.0%}")
    print(f"    日夏普: {with_analyst.mean() / with_analyst.std():.3f}")

    try:
        win30 = with_analyst.rolling(30).mean().dropna()
        win_pos = (win30 > 0).mean()
        print(f"    30日滚动均正值率: {win_pos:.0%}")
        win30_pos_mask = (win30 > 0).astype(int)
        win30_pos_runs = (
            win30_pos_mask.groupby((win30_pos_mask != win30_pos_mask.shift()).cumsum())
            .sum()
            .tolist()
        )
        max_pos_run = max(win30_pos_runs) if win30_pos_runs else 0
        print(f"    最长连续正30d窗口: {max_pos_run} 个 ({max_pos_run * 30} 天)")
    except Exception:
        pass

    rng = np.random.default_rng(42)
    simulated_samples = rng.choice(
        with_analyst.values, size=min(len(with_analyst) * 3, 3000), replace=True
    )
    t_sim, p_sim = ttest(simulated_samples, 0)
    print(
        f"\n  5c — 模拟 (3x data): n={len(simulated_samples)}, t={t_sim:.3f}, p={p_sim:.4f}"
    )
    sig3 = "显著" if p_sim < 0.05 else ("弱显著" if p_sim < 0.10 else "不显著")
    print(f"    -> {sig3}")

    simulated_10x = rng.choice(
        with_analyst.values, size=min(len(with_analyst) * 10, 10000), replace=True
    )
    t_10x, p_10x = ttest(simulated_10x, 0)
    print(f"    模拟 (10x data): n={len(simulated_10x)}, t={t_10x:.3f}, p={p_10x:.4f}")
    sig10 = "显著" if p_10x < 0.05 else ("弱显著" if p_10x < 0.10 else "不显著")
    print(f"    -> {sig10}")

    available_dims = [d for d in ALL_DIMS if d != "Analyst" and d in daily.columns]
    analyst_corr = {}
    for d in available_dims:
        overlap = daily[["Analyst", d]].dropna()
        if len(overlap) > 30:
            r = overlap["Analyst"].corr(overlap[d])
            analyst_corr[d] = r

    print("\n  5d — Analyst 与其他维度相关:")
    for d, r in sorted(analyst_corr.items(), key=lambda x: -abs(x[1])):
        print(f"    Analyst x {d}: r={r:+.3f}")

    verdict = (
        "数据过稀疏 (286d/6yr), 即使3x/10x也难达显著性"
        if p_sim >= 0.05
        else "数据稀疏但扩大可能有效"
    )
    print(f"\n  -> {verdict}")

    return {
        "n_samples": len(s),
        "mean_bp": float(s.mean() * 10000),
        "p_value": float(p_val),
        "sim_3x_p": float(p_sim),
        "sim_10x_p": float(p_10x),
        "corr_with_other": {k: float(v) for k, v in analyst_corr.items()},
        "verdict": verdict,
    }


# ═══════════════════════════════════════════════════════════════
# Phase 6 — 季度/半年周期
# ═══════════════════════════════════════════════════════════════


def phase6_seasonal(daily: pd.DataFrame) -> dict:
    print("\n═══ Phase 6: 季度/半年周期 ═══")

    q_names = ["Q1", "Q2", "Q3", "Q4"]
    q_mean = daily.groupby("quarter")[ALL_DIMS].mean()
    print("\n  6a — 季度 Alpha (bp):")
    header = f"  {'dim':<12s} " + "".join(f"{q:>8s}" for q in q_names)
    print(header)
    print("  " + "-" * (12 + 9 * 4))
    for dim in ALL_DIMS:
        vals = []
        for q in range(1, 5):
            v = q_mean.loc[q, dim] if q in q_mean.index else np.nan
            vals.append(f"{v * 10000:>+8.1f}" if not pd.isna(v) else "    N/A ")
        print(f"  {dim:<12s} " + " ".join(vals))

    h_mean = daily.groupby("half")[ALL_DIMS].mean()
    print("\n  6b — 半年 Alpha (bp):")
    print(f"  {'dim':<12s} {'H1':>10s} {'H2':>10s} {'H2-H1':>10s}")
    print("  " + "-" * 44)
    for dim in ALL_DIMS:
        h1 = h_mean.loc["H1", dim] if "H1" in h_mean.index else np.nan
        h2 = h_mean.loc["H2", dim] if "H2" in h_mean.index else np.nan
        if not pd.isna(h1):
            diff = (h2 - h1) if not pd.isna(h2) else np.nan
            diff_s = f"{diff * 10000:>+9.1f}" if not pd.isna(diff) else "    N/A  "
            print(f"  {dim:<12s} {h1 * 10000:>+9.1f} {h2 * 10000:>+9.1f} {diff_s}")
        else:
            print(f"  {dim:<12s}     N/A      N/A      N/A")

    jan_feb = daily[daily["month_num"].isin([1, 2])]
    rest = daily[~daily["month_num"].isin([1, 2])]
    print("\n  6c — 春节效应 (1-2月 vs 3-12月, bp):")
    print(f"  {'dim':<12s} {'1-2月':>10s} {'3-12月':>10s} {'diff':>10s}")
    print("  " + "-" * 44)
    for dim in ALL_DIMS:
        jf = jan_feb[dim].mean()
        rt = rest[dim].mean()
        diff = (jf - rt) * 10000
        print(f"  {dim:<12s} {jf * 10000:>+9.1f} {rt * 10000:>+9.1f} {diff:>+9.1f}")

    return {
        "quarterly": q_mean,
        "spring_festival": {
            "jan_feb": jan_feb[ALL_DIMS].mean().to_dict(),
            "rest": rest[ALL_DIMS].mean().to_dict(),
        },
    }


# ═══════════════════════════════════════════════════════════════
# Phase 7 — 因子轮动节奏
# ═══════════════════════════════════════════════════════════════


def phase7_factor_rotation(daily: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    print("\n═══ Phase 7: 因子轮动节奏 ═══")

    print("\n  7a — 月度符号翻转率:")
    print(f"  {'dim':<12s} {'翻转':>8s} {'总月':>8s} {'率':>8s}")
    print("  " + "-" * 40)
    rotation_rates = {}
    for dim in ALL_DIMS:
        s = monthly[dim].dropna()
        if len(s) < 12:
            continue
        pos = (s > 0).astype(int)
        flips = pos.diff().abs().sum()
        rate = flips / max(len(s) - 1, 1)
        rotation_rates[dim] = {"flips": int(flips), "months": len(s), "flip_rate": rate}
        char = "稳定" if rate < 0.3 else ("中性" if rate < 0.5 else "高频轮动")
        print(f"  {dim:<12s} {int(flips):>8d} {len(s):>8d} {rate:>7.1%}  {char}")

    daily_pct = daily[ALL_DIMS].pct_change()
    print("\n  7b — 跨维度领先滞后 (日频):")
    lead_lag = {}
    for d1 in TECH_DIMS[:3]:  # only check tech dims as leaders
        for d2 in ALL_DIMS:
            if d1 == d2:
                continue
            combined = pd.concat(
                [daily[d1].shift(1), daily[d2]], axis=1, keys=["x", "y"]
            ).dropna()
            if len(combined) > 100:
                r = combined["x"].corr(combined["y"])
                if not pd.isna(r) and abs(r) > 0.05:
                    lead_lag.setdefault(d1, {})[d2] = r

    strong_leads = []
    for ld, targets in lead_lag.items():
        for tg, r in targets.items():
            if abs(r) > 0.1:
                strong_leads.append((ld, tg, r))
    strong_leads.sort(key=lambda x: -abs(x[2]))

    if strong_leads:
        print("  强领先关系 (|r|>0.1):")
        for ld, tg, r in strong_leads[:10]:
            print(f"    {ld}(t-1) -> {tg}(t): r={r:+.3f}")
        if len(strong_leads) > 10:
            print(f"    ... 还有 {len(strong_leads) - 10} 个")
    else:
        print("  无明显领先滞后关系")

    return {"rotation_rates": rotation_rates, "lead_lag": lead_lag}


# ═══════════════════════════════════════════════════════════════
# 报告生成
# ═══════════════════════════════════════════════════════════════


def generate_supplement_report(results: dict) -> str:
    lines = []

    def h1(t, lv=1):
        prefix = "#" * lv
        if results.get("phase1"):
            lines.append(f"\n{prefix} {t}\n")

    def h2(t):
        lines.append(f"\n## {t}\n")

    def h3(t):
        lines.append(f"\n### {t}\n")

    def p(t):
        lines.append(t)

    def hr():
        lines.append("\n---\n")

    lines.append("# 10年维度 Alpha 深层规律性分析补遗（2014-2026）")
    lines.append("")
    lines.append(f"**生成时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(
        "**数据**: merged_daily_alpha.csv (2975天, 12.3年技术维度, 6.3年基本面维度)"
    )
    lines.append(
        "**方法**: 年度分拆 -> PCA降维 -> 层次聚类 -> 周期持续性 -> Analyst专项 -> 季度周期 -> 因子轮动"
    )
    hr()

    p1 = results.get("phase1", {})
    if p1 and "yearly_mean" in p1:
        h2("1 — 年度 Alpha 分布")
        yearly = p1["yearly_mean"]
        yp = p1["yearly_pos_ratio"]
        h3("每年正Alpha维度")
        for yr in sorted(yearly.index):
            pos_dims = [
                d
                for d in ALL_DIMS
                if d in yearly.columns
                and not pd.isna(yearly.loc[yr, d])
                and yearly.loc[yr, d] > 0
            ]
            if pos_dims:
                top3 = sorted(pos_dims, key=lambda d: -yearly.loc[yr, d])[:3]
                bot3 = sorted(
                    [
                        d
                        for d in ALL_DIMS
                        if d in yearly.columns
                        and not pd.isna(yearly.loc[yr, d])
                        and yearly.loc[yr, d] < 0
                        and not pd.isna(yearly.loc[yr, d])
                    ],
                    key=lambda d: yearly.loc[yr, d],
                )[:3]
                lines.append(
                    f"- **{yr}**: 最佳={', '.join(f'{d}(+{yearly.loc[yr, d] * 10000:.0f}bp)' for d in top3)}"
                )
                if bot3:
                    lines.append(
                        f"  - 最差: {', '.join(f'{d}({yearly.loc[yr, d] * 10000:.0f}bp)' for d in bot3)}"
                    )

        h3("正Alpha点数 > 3/年 的维度")
        for dim in ALL_DIMS:
            pos_years = [
                yr
                for yr in yearly.index
                if yr in yp.index
                and not pd.isna(yp.loc[yr, dim])
                and yp.loc[yr, dim] > 0.5
                and dim in yearly.columns
                and not pd.isna(yearly.loc[yr, dim])
            ]
            if len(pos_years) >= 1:
                lines.append(
                    f"- **{dim}**: {len(pos_years)}/{len(yearly)}年正alpha过半 -> {', '.join(str(y) for y in pos_years)}"
                )
    hr()

    pca = results.get("phase2", {})
    if pca:
        h2("2 — PCA 因子降维")
        cum = pca.get("cum_var", [])
        n_50 = pca.get("n_50", 0)
        n_70 = pca.get("n_70", 0)
        n_90 = pca.get("n_90", 0)
        p("13 个维度背后，实际独立信号数（PCA 结果）：")
        p(f"- {n_50} 个主成分解释 50% 方差, {n_70} 个解释 70%, {n_90} 个解释 90%")
        p(f"- 建议降维数: {pca.get('n_components_recommend', '?')} (覆盖 70% 方差)")

        h3("主成分特征")
        loadings = pca.get("loadings")
        if loadings is not None:
            for pc in loadings.columns:
                pc_idx = int(pc[2]) - 1
                ev_pct = (
                    pca.get("explained_var", [0])[pc_idx] * 100
                    if pc_idx < len(pca.get("explained_var", []))
                    else 0
                )
                top = loadings[pc].abs().sort_values(ascending=False).head(5)
                top_items = [
                    f"{idx}({loadings.loc[idx, pc]:+.2f})" for idx in top.index
                ]
                lines.append(f"- **{pc}** ({ev_pct:.0f}%): {', '.join(top_items)}")
    hr()

    p3 = results.get("phase3", {})
    if p3:
        h2("3 — 维度聚类")
        clusters = p3.get("clusters", {})
        for cl in sorted(clusters.keys()):
            members = clusters[cl]
            lines.append(f"- **Cluster {cl}** ({len(members)}): {', '.join(members)}")

        high_corr = p3.get("high_corr_pairs", [])
        if high_corr:
            h3("高相关对 (|r|>0.5)")
            lines.append("| A | B | 相关系数 |")
            lines.append("|---|--:|:------:|")
            for d1, d2, r in sorted(high_corr, key=lambda x: -abs(x[2])):
                lines.append(f"| {d1} | {d2} | r={r:+.3f} |")
        hr()

    p4 = results.get("phase4", {})
    if p4:
        h2("4 — 周期持续性")
        cycles = p4.get("cycle_stats", {})
        if cycles:
            h3("正Alpha持续能力")
            sorted_by_streak = sorted(
                [
                    (
                        d,
                        c["avg_pos_run_days"],
                        c["avg_neg_run_days"],
                        c["max_pos_run_days"],
                    )
                    for d, c in cycles.items()
                    if c.get("avg_pos_run_days", 0) > 0
                ],
                key=lambda x: -x[1],
            )
            lines.append("| 维度 | 平均正持续(天) | 平均负持续(天) | 最长正持续(天) |")
            lines.append("|------|:---------:|:---------:|:---------:|")
            for dim, avg_pos, avg_neg, max_pos in sorted_by_streak:
                lines.append(
                    f"| {dim} | {avg_pos:.1f} | {avg_neg:.1f} | {max_pos:.0f} |"
                )
        hr()

    p5 = results.get("phase5", {})
    if p5:
        h2("5 — Analyst 维度专项调查")
        p(f"数据量: {p5.get('n_samples', 0)} 天 (占总时间的19%)")
        p(f"均值: {p5.get('mean_bp', 0):+.2f} bp")
        p(f"真实 t-test p值: {p5.get('p_value', 1):.4f}")
        p(
            f"3倍数据模拟 p值: {p5.get('sim_3x_p', 1):.4f} -> "
            f"{'可能有效' if p5.get('sim_3x_p', 1) < 0.05 else '仍不显著'}"
        )
        p(
            f"10倍数据模拟 p值: {p5.get('sim_10x_p', 1):.4f} -> "
            f"{'显著有效' if p5.get('sim_10x_p', 1) < 0.05 else '不显著'}"
        )
        p(f"结论: {p5.get('verdict', 'N/A')}")
        corr = p5.get("corr_with_other", {})
        if corr:
            top_corr = sorted(corr.items(), key=lambda x: -abs(x[1]))[:3]
            p(f"与最强的维度相关: {', '.join(f'{d}(r={r:.2f})' for d, r in top_corr)}")
        hr()

    p6 = results.get("phase6", {})
    if p6:
        h2("6 — 季节效应 (季度/半年/春节)")
        quarter_effect = p6.get("quarterly")
        if quarter_effect is not None:
            h3("季度偏好")
            for dim in ALL_DIMS:
                vals = [
                    quarter_effect.loc[q, dim]
                    for q in range(1, 5)
                    if q in quarter_effect.index
                    and not pd.isna(quarter_effect.loc[q, dim])
                ]
                if vals:
                    best_q = int(np.argmax(vals) + 1)
                    worst_q = int(np.argmin(vals) + 1)
                    span = max(vals) - min(vals)
                    if span > 0.0005:
                        lines.append(
                            f"- **{dim}**: 最佳Q{best_q}, 最差Q{worst_q}, 极差{span * 10000:.1f}bp"
                        )

        spring = p6.get("spring_festival", {})
        if spring:
            h3("春节效应")
            jf = spring.get("jan_feb", {})
            rt = spring.get("rest", {})
            if isinstance(jf, dict) and isinstance(rt, dict):
                for dim in ALL_DIMS:
                    if dim in jf and dim in rt:
                        diff = float(jf[dim]) - float(rt[dim])
                        if abs(diff) * 10000 > 2:
                            direction = "春节>平时" if diff > 0 else "春节<平时"
                            lines.append(
                                f"- **{dim}**: 春节{diff * 10000:+.1f}bp vs 全年({direction})"
                            )
        hr()

    p7 = results.get("phase7", {})
    if p7:
        h2("7 — 因子轮动节奏")
        rot = p7.get("rotation_rates", {})
        if rot:
            h3("月度符号稳定性")
            lines.append("| 维度 | 翻转率 | 特征 |")
            lines.append("|------|:-----:|------|")
            for dim in ALL_DIMS:
                if dim in rot:
                    r = rot[dim]
                    rate = r["flip_rate"]
                    char = (
                        "高频轮动" if rate > 0.5 else ("中性" if rate > 0.3 else "稳定")
                    )
                    lines.append(f"| {dim} | {rate:.0%} | {char} |")

    hr()
    lines.append("")
    lines.append("_由 scripts/deeper_dim_pattern_analysis.py 补遗生成_")
    lines.append("")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
#   Main
# ═══════════════════════════════════════════════════════════════


def main():
    t0 = time.time()
    print("=" * 95)
    print("  10年维度 Alpha 深层规律性分析")
    print("=" * 95)

    print("\nStep 0: 加载数据...")
    daily, monthly = load_data()
    print(
        f"  日频: {len(daily)} 天 ({daily['date'].min().date()} -> {daily['date'].max().date()})"
    )
    print(f"  月频: {len(monthly)} 月")

    results = {}

    print(f"\n{'=' * 95}")
    results["phase1"] = phase1_yearly_breakdown(daily, monthly)

    print(f"\n{'=' * 95}")
    results["phase2"] = phase2_pca_analysis(daily, monthly)

    print(f"\n{'=' * 95}")
    results["phase3"] = phase3_dimension_clustering(daily, monthly)

    print(f"\n{'=' * 95}")
    results["phase4"] = phase4_cycle_analysis(daily, monthly)

    print(f"\n{'=' * 95}")
    results["phase5"] = phase5_analyst_investigation(daily)

    print(f"\n{'=' * 95}")
    results["phase6"] = phase6_seasonal(daily)

    print(f"\n{'=' * 95}")
    results["phase7"] = phase7_factor_rotation(daily, monthly)

    report = generate_supplement_report(results)
    report_path = OUTPUT_DIR / "deeper_pattern_report.md"
    report_path.write_text(report, encoding="utf-8")
    print("\n  OK deeper_pattern_report.md")

    serializable = {}
    for k, v in results.items():
        if isinstance(v, dict):
            serializable[k] = {}
            for k2, v2 in v.items():
                if isinstance(v2, (np.ndarray, pd.Series, pd.DataFrame)):
                    continue
                serializable[k][k2] = v2

    with open(OUTPUT_DIR / "deeper_pattern_results.json", "w") as f:
        json.dump(serializable, f, default=str, ensure_ascii=False, indent=2)
    print("  OK deeper_pattern_results.json")

    t_elapsed = time.time() - t0
    print(f"\n{'=' * 95}")
    print(f"  DONE ({t_elapsed:.0f}s)")
    print(f"  Output: {OUTPUT_DIR}/deeper_pattern_report.md + results.json")
    print(f"{'=' * 95}")


if __name__ == "__main__":
    main()
