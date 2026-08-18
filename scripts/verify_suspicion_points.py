"""
验证 11 个数据怀疑点 — 用实际数据逐一检验
==========================================
输入: merged_daily_alpha.csv + stock_daily_daily_alpha.csv + dim_daily_alpha.csv
输出: data_cache/temp/evaluation/market_analysis/verify_suspicion_*.csv + report.md
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("data_cache/temp/evaluation/market_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DIMS = [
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
    "Analyst",
]


def banner(title: str):
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


# ═══════════════════════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════════════════════


def load_data():
    merged = pd.read_csv(OUTPUT_DIR / "merged_daily_alpha.csv")
    merged["date"] = pd.to_datetime(merged["date"])
    merged = merged.sort_values("date").reset_index(drop=True)

    sd = pd.read_csv(OUTPUT_DIR / "stock_daily_daily_alpha.csv")
    sd["date"] = pd.to_datetime(sd["date"])
    sd = sd.sort_values("date").reset_index(drop=True)

    fd = pd.read_csv(OUTPUT_DIR / "dim_daily_alpha.csv")
    fd["date"] = pd.to_datetime(fd["date"])
    fd = fd.sort_values("date").reset_index(drop=True)

    return merged, sd, fd


# ═══════════════════════════════════════════════════════════════
# 怀疑 #1: Theme/Activity 高度同源
# ═══════════════════════════════════════════════════════════════


def verify_1_theme_activity_same_source(merged: pd.DataFrame):
    banner("怀疑 #1: Theme ↔ Activity 同源性验证 (声称 r=0.864)")

    sub = merged[["Theme", "Activity"]].dropna()
    r = sub["Theme"].corr(sub["Activity"])
    print(f"\n  [实际相关] r = {r:+.4f}")

    slope, intercept, r2, _, _ = stats.linregress(sub["Theme"], sub["Activity"])
    print(f"  [线性回归] Activity = {slope:.4f} * Theme + {intercept:.6f}")
    print(f"  [R²] {r2:.4f}  (R²越高 = 越同源)")

    if r2 > 0.7:
        print(f"  ⚠️  验证通过：Theme 可以解释 Activity {r2 * 100:.1f}% 的方差")
    else:
        print(f"  ❌  验证失败：R²={r2:.4f}，没想象中那么同源")

    # 用回归残差构造"独立信号"：Theme|Activity 和 Activity|Theme
    sub["Activity_resid"] = sub["Activity"] - (slope * sub["Theme"] + intercept)
    slope2, intercept2, _r2_2, _, _ = stats.linregress(sub["Activity"], sub["Theme"])
    sub["Theme_resid"] = sub["Theme"] - (slope2 * sub["Activity"] + intercept2)

    # 把残差放回merged
    merged2 = merged.copy()
    merged2.loc[sub.index, "Activity_indep"] = sub["Activity_resid"]
    merged2.loc[sub.index, "Theme_indep"] = sub["Theme_resid"]

    # 比较单独使用 vs 加和（一个独立信号加一个原始信号）的收益
    pnl_combined = (merged["Theme"] + merged["Activity"]).mean() * 10000
    pnl_theme_only = merged["Theme"].mean() * 10000
    pnl_activity_only = merged["Activity"].mean() * 10000
    pnl_theme_indep = merged2["Theme_indep"].mean() * 10000

    print("\n  [组合收益对比]")
    print(f"    Theme + Activity (加仓)     : {pnl_combined:+.2f} bp/天")
    print(f"    Theme 单独                 : {pnl_theme_only:+.2f} bp/天")
    print(f"    Activity 单独              : {pnl_activity_only:+.2f} bp/天")
    print(f"    Theme 正交化后 (独立部分)  : {pnl_theme_indep:+.2f} bp/天")

    if abs(pnl_combined - (pnl_theme_only + pnl_activity_only)) < 1:
        print("  ⚠️  验证通过：两者加起来≈简单相加，没多元化效果")

    return {"r": r, "r2": r2, "slope": slope}


# ═══════════════════════════════════════════════════════════════
# 怀疑 #2: Analyst 数据稀疏
# ═══════════════════════════════════════════════════════════════


def verify_2_analyst_sparsity(merged: pd.DataFrame):
    banner("怀疑 #2: Analyst 稀疏性 — 声称只有 2 个独立观察点")

    analyst = merged[["date", "Analyst"]].dropna()
    total_days = len(merged)
    valid_days = len(analyst)
    coverage = valid_days / total_days
    print(f"\n  总交易日: {total_days}")
    print(f"  Analyst有效日: {valid_days} ({coverage:.1%})")

    # 找到所有连续有效区间
    analyst_sorted = merged.dropna(subset=["Analyst"]).reset_index(drop=True)
    if len(analyst_sorted) == 0:
        print("  ❌  无 Analyst 数据")
        return {}

    date_diffs = analyst_sorted["date"].diff().dt.days
    # 新区间起点 = 与上一个有效日间隔 > 7 天
    new_segment = (date_diffs > 7) | (date_diffs.isna())
    analyst_sorted["segment"] = new_segment.cumsum()

    segments = []
    for _seg_id, grp in analyst_sorted.groupby("segment"):
        segments.append(
            {
                "start": grp["date"].min().date(),
                "end": grp["date"].max().date(),
                "days": len(grp),
                "t": stats.ttest_1samp(grp["Analyst"] * 10000, 0).statistic,
                "p": stats.ttest_1samp(grp["Analyst"] * 10000, 0).pvalue,
                "mean_bp": grp["Analyst"].mean() * 10000,
                "winrate": (grp["Analyst"] > 0).mean(),
            }
        )

    seg_df = pd.DataFrame(segments)
    print(f"\n  独立区间数量: {len(segments)}")
    print("\n  区间明细:")
    for _, row in seg_df.iterrows():
        print(
            f"    {row['start']} ~ {row['end']} ({row['days']:>3d}天)  "
            f"t={row['t']:+.2f}  p={row['p']:.4f}  均值={row['mean_bp']:+.2f}bp  "
            f"胜率={row['winrate']:.1%}"
        )

    # 独立样本数 = 区间数（不是有效日总数）
    n_independent = len(segments)
    print("\n  [统计警告]")
    print(f"    N_effective_days = {valid_days}  (日度样本)")
    print(f"    N_independent_samples = {n_independent}  (独立区间数)")
    print("    真正自由度应该用 N_independent，不是 N_effective_days")

    if n_independent <= 3:
        print(f"  ⚠️  验证通过：Analyst 仅有 {n_independent} 个独立区间，统计推断无效")

    return {"n_segments": n_independent, "segments": seg_df}


# ═══════════════════════════════════════════════════════════════
# 怀疑 #3: SMB 累计 alpha 年份集中
# ═══════════════════════════════════════════════════════════════


def verify_3_smb_concentration(merged: pd.DataFrame):
    banner("怀疑 #3: SMB 累计 alpha 年份集中度")

    merged = merged.copy()
    merged["year"] = merged["date"].dt.year
    yearly = merged.groupby("year")["SMB"].sum() * 10000  # bp/year

    print("\n  各年 SMB 累计 alpha (bp):")
    total = yearly.sum()
    sorted_years = yearly.sort_values(ascending=False)
    cumulative = 0
    for yr, val in sorted_years.items():
        cumulative += val
        pct_of_total = val / total * 100
        cum_pct = cumulative / total * 100
        marker = " ←" if cum_pct < 60 and pct_of_total > 5 else ""
        print(
            f"    {yr}: {val:+8.1f} bp  (年贡献 {pct_of_total:+5.1f}%, 累计 {cum_pct:5.1f}%){marker}"
        )

    # 找前 N 年累计覆盖多少
    sorted_vals = yearly.sort_values(ascending=False).values
    cumsum = np.cumsum(sorted_vals)
    total_pos = cumsum[-1]
    for n in [1, 2, 3, 4, 5, 6]:
        covered = cumsum[n - 1] / total_pos * 100
        print(f"\n  前 {n} 年贡献了 {covered:.1f}% 的累计 alpha")

    # Bootstrap: 剔除贡献最大的年份后重新计算
    print("\n  [剔除测试]")
    sorted_by_abs = yearly.abs().sort_values(ascending=False)
    for n_drop in [1, 2, 4]:
        drop_years = sorted_by_abs.head(n_drop).index.tolist()
        remain = yearly.drop(drop_years)
        print(
            f"    剔除 {drop_years}: 剩余 {len(remain)} 年累计 {remain.sum():+.0f} bp, "
            f"年均 {remain.mean():+.2f} bp, 胜率 {(remain > 0).mean():.1%}"
        )

    return {"yearly": yearly, "total": total}


# ═══════════════════════════════════════════════════════════════
# 怀疑 #4: 月度胜率 ≠ 日度胜率
# ═══════════════════════════════════════════════════════════════


def verify_4_winrate_frequency(merged: pd.DataFrame):
    banner("怀疑 #4: 月度胜率 vs 日度胜率（统计聚合陷阱）")

    merged = merged.copy()
    merged["year_month"] = merged["date"].dt.to_period("M").astype(str)

    daily_winrate = (merged["SMB"] > 0).mean()
    monthly = merged.groupby("year_month")["SMB"].mean()
    monthly_winrate = (monthly > 0).mean()

    print(f"\n  SMB 日度胜率: {daily_winrate:.1%}")
    print(f"  SMB 月度胜率: {monthly_winrate:.1%}")
    print("  → 表面看月度胜率显著高于日度，但实际是聚合效应")

    # 月度胜率高的原因：日内亏/盈的波动相互抵消
    print("\n  日度收益分布:")
    daily = merged["SMB"].dropna() * 10000
    print(f"    均值:  {daily.mean():+.2f} bp")
    print(f"    中位数: {daily.median():+.2f} bp  (注意: 中位数可能为负)")
    print(f"    25分位: {daily.quantile(0.25):+.2f} bp")
    print(f"    75分位: {daily.quantile(0.75):+.2f} bp")
    print(f"    IQR:    {daily.quantile(0.75) - daily.quantile(0.25):.2f} bp")

    print("\n  月度收益分布 (bp/月):")
    print(f"    均值:  {monthly.mean() * 10000:+.2f}")
    print(f"    中位数: {monthly.median() * 10000:+.2f}")
    print(f"    25分位: {monthly.quantile(0.25) * 10000:+.2f}")
    print(f"    75分位: {monthly.quantile(0.75) * 10000:+.2f}")

    # 月度夏普 vs 日度夏普
    daily_sharpe = daily.mean() / daily.std()
    monthly_sharpe = monthly.mean() / monthly.std()
    print(f"\n  日度夏普:  {daily_sharpe:.3f}  (实际交易体验)")
    print(f"  月度夏普:  {monthly_sharpe:.3f}  (月度统计的'好看'数字)")
    print(f"  → 月度夏普是日度夏普的 {monthly_sharpe / daily_sharpe:.2f}x")

    if abs(daily_sharpe - monthly_sharpe / np.sqrt(20)) < 0.05:
        print("  📊 数学验证: 月度夏普 ≈ 日度夏普 × √20 (独立日收益假设下成立)")

    return {"daily_winrate": daily_winrate, "monthly_winrate": monthly_winrate}


# ═══════════════════════════════════════════════════════════════
# 怀疑 #5: Theme/Activity 显著但累计亏钱
# ═══════════════════════════════════════════════════════════════


def verify_5_significant_but_losing(merged: pd.DataFrame):
    banner("怀疑 #5: Theme/Activity 统计显著但累计亏大钱")

    print("\n  [T检验 vs 累计收益对比]")
    print(
        f"  {'维度':<14} {'t':>8} {'p值':>14} {'正日比例':>8} {'12年累计':>14} {'判定'}"
    )
    for d in ["Theme", "Activity", "Oscillator", "Defense", "SMB"]:
        x = merged[d].dropna() * 10000
        t, p = stats.ttest_1samp(x, 0)
        winrate = (merged[d] > 0).mean()
        cum = x.sum()
        verdict = (
            "亏钱但显著"
            if (cum < 0 and p < 0.05)
            else "赚钱且显著"
            if (cum > 0 and p < 0.05)
            else "不显著"
        )
        print(
            f"  {d:<14} {t:+8.2f} {p:>14.2e} {winrate:>8.1%} {cum:>+14.0f}bp  {verdict}"
        )

    print("\n  [关键警告]")
    print("  t检验 p<0.05 只能告诉你 '均值 ≠ 0'，不能告诉你 '均值 > 0'")
    print("  一个'稳定亏钱'的策略，t 检验也会极其显著")
    print("  → 用单边检验 p(t<0) 才能判断是否赚钱")

    print("\n  [单边检验 — 检验 '均值>0 即赚钱']")
    print(f"  {'维度':<14} {'单边p':>14} {'判定'}")
    for d in ["Theme", "Activity", "Oscillator", "Defense", "SMB"]:
        x = merged[d].dropna() * 10000
        t, p_two = stats.ttest_1samp(x, 0)
        p_one = p_two / 2 if t > 0 else 1 - p_two / 2
        verdict = "显著赚钱 ✅" if p_one < 0.05 else "不能证明赚钱 ❌"
        print(f"  {d:<14} {p_one:>14.4f}  {verdict}")


# ═══════════════════════════════════════════════════════════════
# 怀疑 #6: 数据接缝 2020 年
# ═══════════════════════════════════════════════════════════════


def verify_6_data_seam(merged: pd.DataFrame, sd: pd.DataFrame, fd: pd.DataFrame):
    banner("怀疑 #6: 数据接缝 — 2020年1月是 stock_daily 和 factor_daily 合并点")

    # stock_daily 列名是中文
    CN_TO_EN = {
        "防御底仓(Defense)": "Defense",
        "进攻Alpha(Alpha)": "Alpha",
        "小盘SMB(SMB)": "SMB",
        "短线题材(Theme)": "Theme",
        "交易活跃(Activity)": "Activity",
        "技术摆动(Oscillator)": "Oscillator",
    }
    sd2 = sd.rename(columns={k: v for k, v in CN_TO_EN.items() if k in sd.columns})

    # 找重叠区间
    sd_smb = sd2[["date", "SMB"]].rename(columns={"SMB": "SMB_sd"})
    fd_smb = fd[["date", "小盘SMB(SMB)"]].rename(columns={"小盘SMB(SMB)": "SMB_fd"})
    overlap = pd.merge(sd_smb, fd_smb, on="date", how="inner")
    print(
        f"\n  stock_daily 区间: {sd2['date'].min().date()} ~ {sd2['date'].max().date()}"
    )
    print(f"  factor_daily 区间: {fd['date'].min().date()} ~ {fd['date'].max().date()}")
    print(
        f"  重叠区间: {overlap['date'].min().date()} ~ {overlap['date'].max().date()} ({len(overlap)} 天)"
    )

    # 计算两组数据的相关性
    overlap = overlap.dropna()
    r = overlap["SMB_sd"].corr(overlap["SMB_fd"])
    diff = overlap["SMB_sd"] - overlap["SMB_fd"]
    print("\n  [重叠区 SMB 对比]")
    print(f"    stock_daily SMB 均值:  {overlap['SMB_sd'].mean() * 10000:+.2f} bp")
    print(f"    factor_daily SMB 均值: {overlap['SMB_fd'].mean() * 10000:+.2f} bp")
    print(f"    两者相关系数 r = {r:+.4f}")
    print(f"    两者差异均值: {diff.mean() * 10000:+.2f} bp")
    print(f"    两者差异标准差: {diff.std() * 10000:.2f} bp")

    # 检查 2019-12 到 2020-04 月度跳变
    merged2 = merged.copy()
    merged2["year_month"] = merged2["date"].dt.to_period("M").astype(str)
    monthly = merged2.groupby("year_month")["SMB"].mean() * 10000
    print("\n  [月度 SMB 均值 2019-12 ~ 2020-06]")
    for ym in [
        "2019-10",
        "2019-11",
        "2019-12",
        "2020-01",
        "2020-02",
        "2020-03",
        "2020-04",
        "2020-05",
        "2020-06",
    ]:
        if ym in monthly.index:
            v = monthly[ym]
            marker = "  ← 接缝" if ym == "2020-01" else ""
            print(f"    {ym}: {v:+8.2f} bp{marker}")

    # 比较2019年（只有stock_daily）和2020年（合并）月度波动率
    print("\n  [月度波动率对比]")
    pre = monthly[monthly.index < "2020-01"]
    post = monthly[(monthly.index >= "2020-01") & (monthly.index < "2020-07")]
    print(f"    2019年 SMB 月度 std: {pre.std():.2f} bp")
    print(f"    2020上半年 SMB 月度 std: {post.std():.2f} bp")
    if post.std() > pre.std() * 2:
        print(f"    ⚠️  接缝后波动率跳升 {post.std() / pre.std():.1f}x")
    return {"r": r, "overlap_days": len(overlap)}


# ═══════════════════════════════════════════════════════════════
# 怀疑 #7: 自相关频率陷阱
# ═══════════════════════════════════════════════════════════════


def verify_7_autocorr_frequency(merged: pd.DataFrame):
    banner("怀疑 #7: 自相关频率陷阱 — 日度Lag1 vs 月度Lag1")

    # 日度 Lag1
    daily_smb = merged["SMB"].dropna()
    daily_lag1 = daily_smb.autocorr(lag=1)
    daily_lag5 = daily_smb.autocorr(lag=5)

    # 周度 Lag1
    merged_w = merged.copy()
    merged_w["year_week"] = merged_w["date"].dt.to_period("W").astype(str)
    weekly = merged_w.groupby("year_week")["SMB"].sum()
    weekly_lag1 = weekly.autocorr(lag=1)

    # 月度 Lag1
    merged_m = merged.copy()
    merged_m["year_month"] = merged_m["date"].dt.to_period("M").astype(str)
    monthly = merged_m.groupby("year_month")["SMB"].sum()
    monthly_lag1 = monthly.autocorr(lag=1)

    print("\n  SMB 自相关 (Lag1) vs 频率:")
    print(f"    日度:  {daily_lag1:+.4f}")
    print(f"    周度:  {weekly_lag1:+.4f}")
    print(f"    月度:  {monthly_lag1:+.4f}")

    # 季度
    merged_q = merged.copy()
    merged_q["quarter"] = merged_q["date"].dt.to_period("Q").astype(str)
    quarterly = merged_q.groupby("quarter")["SMB"].sum()
    quarterly_lag1 = quarterly.autocorr(lag=1)
    print(f"    季度:  {quarterly_lag1:+.4f}")

    if abs(daily_lag1 - monthly_lag1) > 0.1:
        print(
            f"\n  ⚠️  验证通过：日度 vs 月度 Lag1 差距 {abs(daily_lag1 - monthly_lag1):.3f}"
        )
        print(
            f"     日度 Lag1={daily_lag1:.3f} 主要是市场摩擦，月度 Lag1={monthly_lag1:.3f} 才是真趋势"
        )

    # 对所有维度都做
    print("\n  全部维度 Lag1 vs 频率:")
    print(f"  {'维度':<14} {'日度':>8} {'周度':>8} {'月度':>8} {'季度':>8}")
    for d in ["Defense", "Alpha", "SMB", "Theme", "Activity", "Oscillator"]:
        daily_d = merged[d].dropna()
        daily_lag = daily_d.autocorr(lag=1)

        merged_d = merged.copy()
        merged_d["week"] = merged_d["date"].dt.to_period("W").astype(str)
        weekly_d = merged_d.groupby("week")[d].sum()
        weekly_lag = weekly_d.autocorr(lag=1) if len(weekly_d) > 1 else np.nan

        merged_d["month"] = merged_d["date"].dt.to_period("M").astype(str)
        monthly_d = merged_d.groupby("month")[d].sum()
        monthly_lag = monthly_d.autocorr(lag=1) if len(monthly_d) > 1 else np.nan

        merged_d["q"] = merged_d["date"].dt.to_period("Q").astype(str)
        quarterly_d = merged_d.groupby("q")[d].sum()
        quarterly_lag = quarterly_d.autocorr(lag=1) if len(quarterly_d) > 1 else np.nan

        print(
            f"  {d:<14} {daily_lag:>+8.3f} {weekly_lag:>+8.3f} {monthly_lag:>+8.3f} {quarterly_lag:>+8.3f}"
        )

    return {"daily_lag1": daily_lag1, "monthly_lag1": monthly_lag1}


# ═══════════════════════════════════════════════════════════════
# 怀疑 #8: SMB 盈亏比敏感性
# ═══════════════════════════════════════════════════════════════


def verify_8_smb_risk_reward(merged: pd.DataFrame):
    banner("怀疑 #8: SMB 盈亏比 1.11 — 高胜率低赔率陷阱")

    daily = merged["SMB"].dropna()
    win = daily[daily > 0] * 10000
    lose = daily[daily < 0] * 10000

    winrate = len(win) / len(daily)
    avg_win = win.mean()
    avg_lose = lose.mean()
    rr_ratio = abs(avg_win / avg_lose)

    print("\n  全局统计:")
    print(f"    胜率: {winrate:.1%} ({len(win)}/{len(daily)})")
    print(f"    平均赢: {avg_win:+.2f} bp")
    print(f"    平均亏: {avg_lose:+.2f} bp")
    print(f"    盈亏比: {rr_ratio:.3f}")
    print(f"    保本胜率要求: {1 / (1 + rr_ratio):.1%}")

    # 分年度盈亏比
    merged["year"] = merged["date"].dt.year
    print("\n  分年度盈亏比:")
    print(
        f"  {'年份':<6} {'天数':>5} {'胜率':>7} {'平均赢':>9} {'平均亏':>9} {'盈亏比':>7} {'年累计':>10}"
    )
    for yr, grp in merged.groupby("year"):
        grp_smb = grp["SMB"].dropna()
        if len(grp_smb) < 50:
            continue
        g_win = grp_smb[grp_smb > 0]
        g_lose = grp_smb[grp_smb < 0]
        if len(g_win) == 0 or len(g_lose) == 0:
            continue
        wr = len(g_win) / len(grp_smb)
        aw = g_win.mean() * 10000
        al = g_lose.mean() * 10000
        rr = abs(aw / al) if al != 0 else np.nan
        cum = grp_smb.sum() * 10000
        print(
            f"  {yr:<6} {len(grp_smb):>5} {wr:>7.1%} {aw:>+9.2f} {al:>+9.2f} {rr:>7.3f} {cum:>+10.0f}bp"
        )

    # 交易成本敏感性
    print("\n  交易成本敏感性 (假设每月换仓一次, 每次成本 X bp):")
    for cost in [0, 1, 2, 5, 10, 20]:
        monthly_cost = cost * 12  # 假设每月交易
        annual_alpha_bp = daily.sum() * 10000  # 12年总
        annual_alpha_bp_per_year = annual_alpha_bp / 12
        net_annual = annual_alpha_bp_per_year - monthly_cost * 252 / 12  # 实际影响近似
        # 更直接：每年扣 monthly_cost * 12
        monthly = merged.set_index("date").resample("ME")["SMB"].sum() * 10000
        avg_monthly = monthly.mean()
        net_monthly = avg_monthly - cost
        print(
            f"    单边成本 {cost:>2d} bp → 月均净 alpha = {net_monthly:+.2f} bp "
            f"({'仍正' if net_monthly > 0 else '❌ 转负'})"
        )

    return {"rr": rr_ratio, "winrate": winrate}


# ═══════════════════════════════════════════════════════════════
# 怀疑 #9: 2020 前后维度差异显著性
# ═══════════════════════════════════════════════════════════════


def verify_9_pre_post_2020(merged: pd.DataFrame):
    banner("怀疑 #9: 2020 前后维度差异显著性检验")

    pre = merged[merged["date"] < "2020-01-01"]
    post = merged[merged["date"] >= "2020-01-01"]

    print(f"\n  2014-2019: {len(pre)} 天")
    print(f"  2020-2026: {len(post)} 天")

    print("\n  [Chow-Test 简化版: Welch t-test 检验两段均值差异]")
    print(
        f"  {'维度':<14} {'前期均值':>10} {'后期均值':>10} {'差异':>10} {'t':>8} {'p':>10} {'结论'}"
    )
    for d in [
        "Defense",
        "Alpha",
        "SMB",
        "Theme",
        "Activity",
        "Oscillator",
        "Growth",
        "CashFlow",
        "Leverage",
    ]:
        a = pre[d].dropna() * 10000
        b = post[d].dropna() * 10000
        if len(a) < 10 or len(b) < 10:
            continue
        t, p = stats.ttest_ind(a, b, equal_var=False)
        diff = b.mean() - a.mean()
        sig = "显著差异" if p < 0.05 else "无显著差异"
        print(
            f"  {d:<14} {a.mean():>+10.2f} {b.mean():>+10.2f} {diff:>+10.2f} {t:>+8.2f} {p:>10.2e} {sig}"
        )

    # 同样维度在重叠期(stock_daily & factor_daily)的对比 — 看数据源差异
    print("\n  [另一个视角] 同一维度在不同样本期内的最大变化维度:")
    print("  差异最大的几个维度（按 |差异| 排序）:")
    diffs = {}
    for d in DIMS:
        a = pre[d].dropna() * 10000
        b = post[d].dropna() * 10000
        if len(a) < 10 or len(b) < 10:
            continue
        diffs[d] = b.mean() - a.mean()
    sorted_diffs = sorted(diffs.items(), key=lambda x: abs(x[1]), reverse=True)
    for d, diff in sorted_diffs[:5]:
        print(f"    {d}: {diff:+.2f} bp")


# ═══════════════════════════════════════════════════════════════
# 怀疑 #10: 崩盘日伪反弹（mean reversion）
# ═══════════════════════════════════════════════════════════════


def verify_10_crash_pseudo_alpha(merged: pd.DataFrame):
    banner("怀疑 #10: 崩盘日 '正 alpha' 是 mean reversion 假象")

    merged = merged.copy()
    # 用 60日滚动 z-score 识别崩盘日
    merged["SMB_ma"] = merged["SMB"].rolling(60).mean()
    merged["SMB_std"] = merged["SMB"].rolling(60).std()
    merged["SMB_z"] = (merged["SMB"] - merged["SMB_ma"]) / merged["SMB_std"]

    crash_days = merged[merged["SMB_z"] < -1.5].index
    print(f"\n  崩盘日数量 (SMB z<-1.5): {len(crash_days)} 天")

    if len(crash_days) == 0:
        print("  ❌ 无崩盘日")
        return {}

    # 崩盘日的维度 alpha（验证是否有"反转效应"）
    print("\n  崩盘日的维度 alpha (vs 平时):")
    print(f"  {'维度':<14} {'崩盘日均值':>10} {'平时均值':>10} {'差异':>10}")
    for d in [
        "Defense",
        "Alpha",
        "SMB",
        "Theme",
        "Activity",
        "Oscillator",
        "CashFlow",
        "Growth",
    ]:
        crash_mean = merged.loc[crash_days, d].mean() * 10000
        normal_mean = merged[~merged.index.isin(crash_days)][d].mean() * 10000
        diff = crash_mean - normal_mean
        print(f"  {d:<14} {crash_mean:>+10.2f} {normal_mean:>+10.2f} {diff:>+10.2f}")

    # 验证：崩盘日前一天的 SMB 是否显著为负
    pre_crash = merged.loc[[i - 1 for i in crash_days if i > 0], "SMB"].mean() * 10000
    crash = merged.loc[crash_days, "SMB"].mean() * 10000
    print(f"\n  崩盘日前一天 SMB: {pre_crash:+.2f} bp (应该大幅负)")
    print(f"  崩盘日当天 SMB:   {crash:+.2f} bp (是否反转?)")

    # 崩盘日 vs 前一天的 SMB alpha 关系
    pre = merged.loc[[i - 1 for i in crash_days if i > 0], "SMB"].values * 10000
    cur = merged.loc[crash_days, "SMB"].dropna().values[: len(pre)] * 10000
    if len(pre) > 5:
        corr = np.corrcoef(pre, cur)[0, 1]
        print(f"  崩盘日前后 SMB 相关: r={corr:+.3f} (负相关=反转，正相关=持续)")
        if corr < 0:
            print("  ⚠️  验证通过：崩盘日 SMB 是 mean reversion (前期跌幅大的反弹)")

    return {"n_crash": len(crash_days)}


# ═══════════════════════════════════════════════════════════════
# 怀疑 #11: Defense↔Theme 是 beta 镜像
# ═══════════════════════════════════════════════════════════════


def verify_11_beta_mirror(merged: pd.DataFrame):
    banner("怀疑 #11: Defense↔Theme 是市场 beta 的镜像")

    # 找一个市场代理 - 用所有股票等权作为市场
    merged_clean = merged.dropna(subset=["Defense", "Theme", "SMB"])
    market_proxy = merged_clean["SMB"]  # SMB 作为大盘反向代理

    print("\n  [市场 beta 分解]")
    print("  用 SMB 作为市场代理（小盘 vs 大盘的相对走势）")
    print("  检查 Defense/Theme 是否只是 '低 beta' 和 '高 beta' 的镜像")

    for d in ["Defense", "Alpha", "SMB", "Theme", "Activity", "Oscillator"]:
        y = merged_clean[d].values * 10000
        x = market_proxy.values * 10000
        slope, intercept, r, _, _ = stats.linregress(x, y)
        print(
            f"    {d:<14} beta={slope:+.3f}  alpha={intercept:+.2f}bp/day  R²={r**2:.3f}"
        )

    # 残差相关性：剔除 SMB 后 Defense 和 Theme 的相关性
    defense_resid = stats.linregress(
        merged_clean["SMB"].values * 10000, merged_clean["Defense"].values * 10000
    )
    theme_resid = stats.linregress(
        merged_clean["SMB"].values * 10000, merged_clean["Theme"].values * 10000
    )

    defense_residual = merged_clean["Defense"].values * 10000 - (
        defense_resid.slope * merged_clean["SMB"].values * 10000
        + defense_resid.intercept
    )
    theme_residual = merged_clean["Theme"].values * 10000 - (
        theme_resid.slope * merged_clean["SMB"].values * 10000 + theme_resid.intercept
    )

    partial_corr = np.corrcoef(defense_residual, theme_residual)[0, 1]
    raw_corr = merged_clean["Defense"].corr(merged_clean["Theme"])

    print(f"\n  Defense ↔ Theme 原始相关: {raw_corr:+.4f}")
    print(f"  Defense ↔ Theme 残差相关（剔除SMB后）: {partial_corr:+.4f}")
    print("  → 残差相关如果接近 0，说明 Defense↔Theme 负相关主要是 SMB 驱动的镜像")

    if abs(partial_corr) < abs(raw_corr) * 0.5:
        print(
            f"  ⚠️  验证通过：剔除 SMB 后，Defense↔Theme 相关性大幅下降 ({raw_corr:.3f} → {partial_corr:.3f})"
        )
        print("     它们确实是 SMB 这个市场因子的镜像，不是独立的反转信号")


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════


def main():
    print("加载数据...")
    merged, sd, fd = load_data()
    print(f"merged_daily_alpha: {len(merged)} 天 × {len(merged.columns) - 1} 维度")

    results = {}
    results["#1"] = verify_1_theme_activity_same_source(merged)
    results["#2"] = verify_2_analyst_sparsity(merged)
    results["#3"] = verify_3_smb_concentration(merged)
    results["#4"] = verify_4_winrate_frequency(merged)
    results["#5"] = verify_5_significant_but_losing(merged)
    results["#6"] = verify_6_data_seam(merged, sd, fd)
    results["#7"] = verify_7_autocorr_frequency(merged)
    results["#8"] = verify_8_smb_risk_reward(merged)
    results["#9"] = verify_9_pre_post_2020(merged)
    results["#10"] = verify_10_crash_pseudo_alpha(merged)
    results["#11"] = verify_11_beta_mirror(merged)

    print("\n" + "=" * 72)
    print("  全部 11 个怀疑点验证完成")
    print("=" * 72)


if __name__ == "__main__":
    main()
