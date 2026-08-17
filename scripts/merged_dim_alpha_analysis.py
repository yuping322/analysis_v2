#!/usr/bin/env python3
"""
合并 10 年维度 alpha 分析（2014-2023 stock_daily + 2024-2026 factor CSV）
+ 显著性检验 + 规律性发现
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("data_cache/temp/evaluation/market_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 列名映射 ──
SHORT_NAMES = {
    "防御底仓(Defense)": "Defense",
    "进攻Alpha(Alpha)": "Alpha",
    "小盘SMB(SMB)": "SMB",
    "短线题材(Theme)": "Theme",
    "成长性(Growth)": "Growth",
    "杠杆风险(Leverage)": "Leverage",
    "会计质量(Accounting)": "Accounting",
    "交易活跃(Activity)": "Activity",
    "技术摆动(Oscillator)": "Oscillator",
    "流动性偿债(Liquidity)": "Liquidity",
    "运营效率(Efficiency)": "Efficiency",
    "现金流质量(CashFlow)": "CashFlow",
    "分析师预期(Analyst)": "Analyst",
}
SHORT_TO_FULL = {v: k for k, v in SHORT_NAMES.items()}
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


def load_merged_daily_alpha() -> pd.DataFrame:
    """Load and merge stock_daily (2014-2023) + historical (2020-2026) daily alpha."""
    # 1. Stock daily (6 tech dims, 2014-2023)
    sd_file = OUTPUT_DIR / "stock_daily_daily_alpha.csv"
    sd = pd.read_csv(sd_file)
    sd["date"] = pd.to_datetime(sd["date"])
    sd.rename(columns=SHORT_NAMES, inplace=True)
    sd = sd[["date", *TECH_DIMS]].copy()  # only tech dims + date
    sd = sd.sort_values("date").reset_index(drop=True)

    # 2. Historical factor CSV (13 dims, 2020-2026)
    hist_file = OUTPUT_DIR / "dim_daily_alpha.csv"
    if hist_file.exists():
        hist = pd.read_csv(hist_file)
        hist["date"] = pd.to_datetime(hist["date"])
        hist_cols = [c for c in hist.columns if "_alpha" in c]
        hist_rename = {
            c: c.replace("_alpha", "")
            for c in hist_cols
            if c.replace("_alpha", "") in SHORT_TO_FULL
        }
        hist.rename(columns=hist_rename, inplace=True)
        # P0 #4: dim_daily_alpha.csv uses 中文 full-name columns; rename via SHORT_NAMES
        cn_rename = {c: SHORT_NAMES[c] for c in hist.columns if c in SHORT_NAMES}
        hist.rename(columns=cn_rename, inplace=True)
        hist_avail = [c for c in hist.columns if c in ALL_DIMS]
        hist = hist[["date", *hist_avail]].copy()
        hist = hist.sort_values("date").reset_index(drop=True)
    else:
        hist = pd.DataFrame()

    # 3. Merge: use historical for overlapping period (2020-2026) since it has 13 dims
    # For pre-2020, use stock_daily (6 tech dims)
    if not hist.empty:
        overlap_start = max(sd["date"].min(), hist["date"].min())
        overlap_end = min(sd["date"].max(), hist["date"].max())

        sd_pre = sd[sd["date"] < overlap_start].copy()
        sd_overlap = sd[(sd["date"] >= overlap_start) & (sd["date"] <= overlap_end)]
        hist_overlap = hist[
            (hist["date"] >= overlap_start) & (hist["date"] <= overlap_end)
        ]
        hist_post = hist[hist["date"] > overlap_end].copy()

        # Use stock_daily tech dims for pre-2020
        merged = sd_pre.copy()

        # For overlap, use historical (13 dims) but fill tech dims with stock_daily mean if historical is NaN
        for dim in TECH_DIMS:
            if dim in hist_overlap.columns and dim in sd_overlap.columns:
                # Where hist is NaN, use stock_daily
                hist_col = hist_overlap[dim].copy()
                sd_col = sd_overlap[dim].copy()
                # Use historical when available, stock_daily as fallback
                hist_col = hist_col.fillna(sd_col) if sd_col.notna().any() else hist_col
                hist_overlap[dim] = hist_col
        merged = pd.concat([merged, hist_overlap], ignore_index=True)

        # Post overlap
        merged = pd.concat([merged, hist_post], ignore_index=True)
    else:
        merged = sd.copy()

    # Add missing dim columns (financial dims are NaN pre-2020)
    for d in ALL_DIMS:
        if d not in merged.columns:
            merged[d] = np.nan

    merged = merged.sort_values("date").reset_index(drop=True)
    return merged[["date", *ALL_DIMS]]


def load_merged_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily to monthly."""
    monthly = daily.copy()
    monthly["month"] = monthly["date"].dt.to_period("M")
    return monthly.groupby("month")[ALL_DIMS].mean()


def significance_test(monthly: pd.DataFrame) -> pd.DataFrame:
    """For each dim, compute t-test for alpha > 0 over full period + rolling windows."""
    results = []
    for dim in ALL_DIMS:
        s = monthly[dim].dropna()
        if len(s) < 6:
            continue

        # Full period t-test
        t_stat, p_val = stats.ttest_1samp(s, 0)
        mean_alpha = s.mean()
        pos_ratio = (s > 0).mean()
        sharpe = mean_alpha / s.std() * np.sqrt(12) if s.std() > 0 else 0

        results.append(
            {
                "维度": dim,
                "中文名": SHORT_TO_FULL.get(dim, dim),
                "月数": len(s),
                "均值": mean_alpha,
                "标准差": s.std(),
                "累计": s.sum(),
                "正比例": pos_ratio,
                "t统计量": t_stat,
                "p值": p_val,
                "显著(5%)": p_val < 0.05,
                "夏普(年化)": sharpe,
            }
        )
    return pd.DataFrame(results).sort_values("p值")


def rolling_significance(monthly: pd.DataFrame, window: int = 24) -> pd.DataFrame:
    """Rolling window significance: for each dim, compute rolling mean + t-stat."""
    recs = []
    for dim in ALL_DIMS:
        s = monthly[dim].dropna().sort_index()
        if len(s) < window * 2:
            continue

        for start in range(0, len(s) - window + 1, 6):  # step 6 months
            chunk = s.iloc[start : start + window]
            if len(chunk) < 12:
                continue
            t_stat, p_val = stats.ttest_1samp(chunk, 0)
            recs.append(
                {
                    "维度": dim,
                    "起始": str(chunk.index[0]),
                    "结束": str(chunk.index[-1]),
                    "月数": len(chunk),
                    "均值": chunk.mean(),
                    "累计": chunk.sum(),
                    "t统计量": t_stat,
                    "p值": p_val,
                    "显著(5%)": p_val < 0.05,
                }
            )
    return pd.DataFrame(recs).sort_values("p值")


def find_regime_patterns(monthly: pd.DataFrame) -> pd.DataFrame:
    """Find regime patterns: which dims work in bull/bear markets."""
    # Compute market return proxy: average across all dims with data
    market_proxy = monthly[TECH_DIMS].mean(axis=1, skipna=True)

    bull_months = market_proxy > market_proxy.median()
    bear_months = market_proxy <= market_proxy.median()

    recs = []
    for dim in ALL_DIMS:
        s = monthly[dim].dropna()
        if len(s) < 12:
            continue

        bull_alpha = s[bull_months].mean()
        bear_alpha = s[bear_months].mean()

        recs.append(
            {
                "维度": dim,
                "中文名": SHORT_TO_FULL.get(dim, dim),
                "牛市均值": bull_alpha,
                "熊市均值": bear_alpha,
                "牛熊差": bull_alpha - bear_alpha,
                "偏好": "偏熊" if abs(bear_alpha) > abs(bull_alpha) else "偏牛",
            }
        )
    return pd.DataFrame(recs).sort_values("牛熊差", ascending=False)


def print_report(
    sig: pd.DataFrame,
    rolling: pd.DataFrame,
    regimes: pd.DataFrame,
    monthly: pd.DataFrame,
    daily: pd.DataFrame,
):
    """Print comprehensive report."""
    print(f"\n{'=' * 100}")
    print("  10年维度 Alpha 综合分析报告")
    print(f"  日期: {daily['date'].min().date()} → {daily['date'].max().date()}")
    print(f"  总交易日: {len(daily)}")
    print(f"  总月数: {len(monthly)}")
    print(f"{'=' * 100}")

    # Part 1: Full-period significance
    print(f"\n{'=' * 100}")
    print("  Part 1 — 显著性检验（t-test: alpha != 0）")
    print("=" * 100)
    print(
        f"  {'维度':<12s} {'月数':>5s} {'均值(bp)':>10s} {'累计(bp)':>10s} {'正比例':>8s} {'t统计量':>10s} {'p值':>10s} {'显著?':>6s} {'夏普':>8s}"
    )
    print("  " + "-" * 75)
    for _, r in sig.iterrows():
        sig_flag = "✅" if r["显著(5%)"] else "❌"
        print(
            f"  {r['维度']:<12s} {r['月数']:>5d} {r['均值'] * 10000:>+9.1f} {r['累计'] * 10000:>+9.1f} {r['正比例']:>7.1%} {r['t统计量']:>+9.3f} {r['p值']:>8.4f} {sig_flag:>6s} {r['夏普(年化)']:>+7.2f}"
        )

    sig_pos = sig[sig["显著(5%)"]]
    print(
        f"\n  显著正alpha维度: {', '.join(sig_pos[sig_pos['均值'] > 0]['维度'].tolist()) or '无'}"
    )
    print(
        f"  显著负alpha维度: {', '.join(sig_pos[sig_pos['均值'] < 0]['维度'].tolist()) or '无'}"
    )

    # Part 2: Best rolling windows
    print(f"\n{'=' * 100}")
    print("  Part 2 — 最佳窗口（2年滚动，p<5% 的时期）")
    print("=" * 100)
    sig_rolling = rolling[rolling["显著(5%)"]].sort_values("p值")
    if len(sig_rolling) > 0:
        print(
            f"  {'维度':<12s} {'起始':>8s} {'结束':>8s} {'月数':>5s} {'均值(bp)':>10s} {'累计(bp)':>10s} {'t统计量':>10s} {'p值':>10s}"
        )
        print("  " + "-" * 75)
        for _, r in sig_rolling.iterrows():
            print(
                f"  {r['维度']:<12s} {r['起始']:>8s} {r['结束']:>8s} {r['月数']:>5d} {r['均值'] * 10000:>+9.1f} {r['累计'] * 10000:>+9.1f} {r['t统计量']:>+9.3f} {r['p值']:>8.4f}"
            )
    else:
        print("  无显著窗口（2年滚动）")

    # Part 3: Regime patterns (top dims per regime)
    print(f"\n{'=' * 100}")
    print("  Part 3 — 市场状态偏好")
    print("=" * 100)
    if len(regimes) > 0:
        print(
            f"  {'维度':<12s} {'牛市均值(bp)':>14s} {'熊市均值(bp)':>14s} {'牛熊差(bp)':>14s} {'偏好':>10s}"
        )
        print("  " + "-" * 65)
        regimes_sorted = regimes.sort_values("牛熊差", ascending=False)
        for _, r in regimes_sorted.iterrows():
            pref = "🐮" if r["牛熊差"] > 0 else "🐻"
            print(
                f"  {r['维度']:<12s} {r['牛市均值'] * 10000:>+13.1f} {r['熊市均值'] * 10000:>+13.1f} {r['牛熊差'] * 10000:>+13.1f} {pref:>10s}"
            )

    # Part 4: Heatmap with regime overlay
    print(f"\n{'=' * 100}")
    print("  Part 4 — 维度 × 年度 alpha 矩阵")
    print("=" * 100)
    monthly["year"] = monthly.index.year
    annual = monthly.groupby("year")[ALL_DIMS].mean()
    header = f"  {'维度':<12s}"
    years_avail = [str(y)[2:] for y in sorted(annual.index)]
    for y in years_avail:
        header += f"{y:>8s}"
    header += f"{'累计':>8s}"
    print(header)
    print("  " + "-" * len(header))
    for dim in ALL_DIMS:
        if dim not in annual.columns or annual[dim].isna().all():
            continue
        row = f"  {dim:<12s}"
        for y in sorted(annual.index):
            v = annual.loc[y, dim]
            row += f"{v * 100:>+7.2f}%" if not pd.isna(v) else f"{'NaN':>8s}"
        row += f"{monthly[dim].sum() * 100:>+7.2f}%"
        print(row)

    # Part 5: Key conclusions
    print(f"\n{'=' * 100}")
    print("  Part 5 — 核心发现")
    print("=" * 100)

    # Tech dims conclusion
    print("\n  🔬 技术维度（2014-2023，10年数据）：")
    for dim in TECH_DIMS:
        r = sig[sig["维度"] == dim]
        if len(r) == 0:
            continue
        r = r.iloc[0]
        print(
            f"    {dim:<10s}: "
            f"{'✅ 显著' if r['显著(5%)'] else '❌ 不显著'} "
            f"均值{r['均值'] * 10000:+.1f}bp "
            f"正比例{r['正比例']:.0%} "
            f"累计{r['累计'] * 10000:+.1f}bp "
            f"夏普{r['夏普(年化)']:+.2f}"
        )

    # Financial dims conclusion
    fin_df = sig[sig["维度"].isin(FIN_DIMS)]
    if len(fin_df) > 0:
        print("\n  📊 财务/基本面维度（2020-2026，~5年数据）：")
        for _, r in fin_df.iterrows():
            print(
                f"    {r['维度']:<10s}: "
                f"{'✅ 显著' if r['显著(5%)'] else '❌ 不显著'} "
                f"均值{r['均值'] * 10000:+.1f}bp "
                f"正比例{r['正比例']:.0%} "
                f"累计{r['累计'] * 10000:+.1f}bp "
                f"夏普{r['夏普(年化)']:+.2f}"
            )

    # Overall
    print("\n  💡 综合结论：")
    best_dims = sig[sig["显著(5%)"]].sort_values("夏普(年化)", ascending=False)
    # Build best-dims string separately to avoid f-string quoting issues
    parts = []
    for _, row in best_dims.iterrows():
        dim_name = row["维度"]
        sharpe = row["夏普(年化)"]
        parts.append(f"{dim_name}({sharpe:+.1f})")
    print(f"    高夏普维度: {' → '.join(parts)}")
    print(
        f"    数据显示期: {daily['date'].min().date()} → {daily['date'].max().date()}"
    )


def main():
    t0 = time.time()
    print("加载合并数据...")
    daily = load_merged_daily_alpha()
    monthly = load_merged_monthly(daily)
    print(f"  交易天数: {len(daily)}")
    print(f"  月份数: {len(monthly)}")
    print(f"  日期范围: {daily['date'].min().date()} → {daily['date'].max().date()}")

    # Save merged data
    daily.to_csv(OUTPUT_DIR / "merged_daily_alpha.csv", index=False)
    monthly.to_csv(OUTPUT_DIR / "merged_monthly_alpha.csv")

    # Significance
    print("运行显著性检验...")
    sig = significance_test(monthly)
    sig.to_csv(OUTPUT_DIR / "merged_significance.csv", index=False)

    # Rolling significance
    print("滚动窗口检验（2年窗口）...")
    rolling = rolling_significance(monthly, window=24)
    rolling.to_csv(OUTPUT_DIR / "merged_rolling_significance.csv", index=False)

    # Regime patterns
    print("寻找状态模式...")
    regimes = find_regime_patterns(monthly)
    regimes.to_csv(OUTPUT_DIR / "merged_regime_patterns.csv", index=False)

    # Print report
    print_report(sig, rolling, regimes, monthly, daily)

    elapsed = time.time() - t0
    print(f"\n  ⏱ 耗时: {elapsed:.0f}s")
    print(f"  输出: {OUTPUT_DIR}/merged_*.csv")


if __name__ == "__main__":
    main()
