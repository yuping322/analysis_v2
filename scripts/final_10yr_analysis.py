#!/usr/bin/env python3
"""
10年维度 Alpha 全面分析（2014-2026）
====================================
合并 stock_daily (2014-2023, 6 tech dims) + factor daily alpha (2020-2026, 13 dims)
→ 显著性检验 (t-test, Bootstrap CI, FDR, rolling windows)
→ 规律性发现 (市场状态, 星期效应, 自相关, 月度效应)
→ 核心判定 (每个维度是否至少在某区间有显著 alpha)

输出: data_cache/temp/evaluation/market_analysis/10yr_*.csv + report.md
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("data_cache/temp/evaluation/market_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 列名映射 ──
CN_TO_EN = {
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
EN_TO_CN = {v: k for k, v in CN_TO_EN.items()}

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


# ═══════════════════════════════════════════════════════════════
#   数据加载与合并
# ═══════════════════════════════════════════════════════════════


def load_merged_data() -> pd.DataFrame:
    """Load stock_daily (2014-2023, 6 tech dims) + factor (2020-2026, 13 dims) → merged."""
    merged_file = OUTPUT_DIR / "merged_daily_alpha.csv"
    merged = pd.read_csv(merged_file)
    merged["date"] = pd.to_datetime(merged["date"])
    merged = merged.sort_values("date").reset_index(drop=True)
    return merged[["date", *ALL_DIMS]]
    sd_file = "IGNORED -- use merged_daily_alpha.csv instead"


# ═══════════════════════════════════════════════════════════════
#   显著性检验
# ═══════════════════════════════════════════════════════════════


def bootstrap_ci(series: pd.Series, n_iter: int = 2000) -> tuple:
    vals = series.dropna().values
    n = len(vals)
    if n < 10:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(42)
    samples = rng.choice(vals, size=(n_iter, n), replace=True)
    means = samples.mean(axis=1)
    return (
        float(means.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def bh_fdr_correction(p_values: np.ndarray) -> np.ndarray:
    n = len(p_values)
    if n == 0:
        return p_values
    sorted_idx = np.argsort(p_values)
    sorted_p = p_values[sorted_idx]
    adjusted = sorted_p * n / (np.arange(1, n + 1))
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.minimum(adjusted, 1.0)
    result = np.empty(n)
    result[sorted_idx] = adjusted
    return result


def rolling_ttest(series: pd.Series, window: int) -> pd.DataFrame:
    results = []
    vals = series.dropna().values
    for i in range(window, len(vals) + 1):
        chunk = vals[i - window : i]
        n = len(chunk)
        if n < 10:
            continue
        mu, sigma = chunk.mean(), chunk.std(ddof=1)
        se = sigma / np.sqrt(n)
        if se == 0:
            continue
        t_stat = mu / se
        p_val = 2 * float(t_dist.sf(abs(t_stat), n - 1))
        results.append(
            {"end_idx": i, "n": n, "mean": mu, "t_stat": t_stat, "p_value": p_val}
        )
    return pd.DataFrame(results) if results else pd.DataFrame()


def run_significance(daily: pd.DataFrame) -> tuple:
    """Full significance analysis. Returns overall_df, rolling_results, any_sig."""
    print("\n═══ Part 1: 显著性检验 ═══")

    overall_rows = []
    for dim in ALL_DIMS:
        s = daily[dim].dropna()
        n = len(s)
        if n < 20:
            continue
        mu, sigma = float(s.mean()), float(s.std(ddof=1))
        se = sigma / np.sqrt(n)
        t_stat = mu / se if se > 0 else 0.0
        p_val = 2 * float(t_dist.sf(abs(t_stat), n - 1))
        boot_mean, ci_low, ci_high = bootstrap_ci(s)
        sharpe_annual = mu / sigma * np.sqrt(252) if sigma > 0 else 0.0
        overall_rows.append(
            {
                "维度": dim,
                "中文名": EN_TO_CN.get(dim, dim),
                "天数": n,
                "月数": round(n / 21),
                "均值": mu,
                "标准差": sigma,
                "累计": mu * n,
                "正比例": float((s > 0).mean()),
                "t统计量": t_stat,
                "p值": p_val,
                "Bootstrap均值": boot_mean,
                "CI_2.5%": ci_low,
                "CI_97.5%": ci_high,
                "夏普(年化)": sharpe_annual,
            }
        )
    overall = pd.DataFrame(overall_rows)
    q = bh_fdr_correction(overall["p值"].values)
    overall["FDR_q"] = q
    overall["FDR_显著"] = q < 0.05
    overall["Nominal_显著"] = overall["p值"] < 0.05

    print(
        f"  {'维度':<12s} {'天数':>6s} {'月数':>4s} {'均值(bp)':>10s} {'正比例':>8s} "
        f"{'t统计量':>10s} {'p值':>10s} {'FDR_q':>8s} {'夏普':>8s}"
    )
    print("  " + "-" * 85)
    for _, r in overall.iterrows():
        sig = "  **" if r["FDR_显著"] else ("   *" if r["Nominal_显著"] else "    ")
        print(
            f"  {r['维度']:<12s} {r['天数']:>6d} {r['月数']:>4d} {r['均值'] * 10000:>+9.1f} "
            f"{r['正比例']:>7.1%} {r['t统计量']:>+9.3f} {r['p值']:>8.4f} "
            f"{r['FDR_q']:>8.4f} {r['夏普(年化)']:>+7.2f}{sig}"
        )

    print("\n  滚动窗口 t-test (W=60, stride=5):")
    rolling_results = {}
    for dim in ALL_DIMS:
        s = daily[dim].dropna().reset_index(drop=True)
        wins = rolling_ttest(s, 60)
        rolling_results[dim] = wins
        n_sig = wins["p_value"].lt(0.05).sum() if not wins.empty else 0
        n_total = len(wins)
        print(
            f"    {dim:<12s}: {n_sig:>4d}/{n_total:<4d} 显著 ({n_sig / max(n_total, 1) * 100:.0f}%)"
        )

    any_sig = {}
    for dim in ALL_DIMS:
        wins = rolling_results.get(dim, pd.DataFrame())
        if wins.empty:
            any_sig[dim] = {"nominal": False, "fdr": False}
            continue
        p_adj = bh_fdr_correction(wins["p_value"].values)
        any_sig[dim] = {
            "nominal": bool(wins["p_value"].lt(0.05).any()),
            "fdr": bool((p_adj < 0.05).any()),
            "strong": bool(wins["p_value"].lt(0.01).any()),
            "窗口数": int(wins["p_value"].lt(0.05).sum()),
            "总窗口数": len(wins),
        }

    print("\n  每个维度至少一个区间显著:")
    for dim in ALL_DIMS:
        info = any_sig.get(dim, {})
        verdict = "✅" if info.get("nominal") else "❌"
        f_verdict = "✅" if info.get("fdr") else "❌"
        print(
            f"    {dim:<12s}: Nominal={verdict} FDR={f_verdict}  "
            f"({info.get('窗口数', 0)}/{info.get('总窗口数', 0)})"
        )

    return overall, rolling_results, any_sig


# ═══════════════════════════════════════════════════════════════
#   规律性发现
# ═══════════════════════════════════════════════════════════════


def run_patterns(daily: pd.DataFrame) -> dict:
    """Regime, weekday, autocorr, monthly effects."""
    print("\n═══ Part 2: 规律性发现 ═══")
    df = daily.copy()

    corr = df[ALL_DIMS].corr()
    high_pairs = []
    for i, ci in enumerate(ALL_DIMS):
        for cj in ALL_DIMS[i + 1 :]:
            r = corr.loc[ci, cj]
            if not pd.isna(r) and abs(r) > 0.3:
                high_pairs.append((ci, cj, r))
    print(f"  高相关对 (|r|>0.3): {len(high_pairs)}")
    for a, b, r in high_pairs[:5]:
        print(f"    {a} × {b}: r={r:+.3f}")
    if len(high_pairs) > 5:
        print(f"    ... 还有 {len(high_pairs) - 5} 对")

    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    df["market_return"] = df[TECH_DIMS].mean(axis=1, skipna=True)
    ret = df[["market_return"]].dropna().values
    if len(ret) > 30:
        ret_s = StandardScaler().fit_transform(ret)
        km = KMeans(n_clusters=3, random_state=42, n_init=10).fit(ret_s)
        order = np.argsort(km.cluster_centers_.flatten())
        regime_map = {order[0]: "熊市", order[1]: "震荡", order[2]: "牛市"}
        df["regime"] = [regime_map[c] for c in km.labels_]
    else:
        df["regime"] = "震荡"

    regime_perf = {}
    print("\n  维度 × 市场状态:")
    print(
        f"  {'维度':<12s} {'熊市(bp)':>10s} {'震荡(bp)':>10s} {'牛市(bp)':>10s} {'最佳':>8s}"
    )
    print("  " + "-" * 50)
    for dim in ALL_DIMS:
        gp = df.groupby("regime")[dim].mean()
        regime_perf[dim] = {
            "熊市": float(gp.get("熊市", np.nan)),
            "震荡": float(gp.get("震荡", np.nan)),
            "牛市": float(gp.get("牛市", np.nan)),
        }
        best = gp.idxmax() if not gp.empty else "?"
        print(
            f"  {dim:<12s} {gp.get('熊市', np.nan) * 10000:>+9.1f} "
            f"{gp.get('震荡', np.nan) * 10000:>+9.1f} {gp.get('牛市', np.nan) * 10000:>+9.1f} {best:>8s}"
        )

    df["weekday"] = df["date"].dt.dayofweek
    wd_names = ["周一", "周二", "周三", "周四", "周五"]
    wd_effect = {}
    print("\n  星期效应 (bp):")
    print(f"  {'维度':<12s} ", end="")
    for w in wd_names:
        print(f"{w:>8s}", end="")
    print()
    print("  " + "-" * 66)
    for dim in ALL_DIMS:
        wd = df.groupby("weekday")[dim].mean()
        wd_effect[dim] = {wd_names[i]: float(wd.get(i, np.nan)) for i in range(5)}
        print(f"  {dim:<12s} ", end="")
        for i in range(5):
            v = wd.get(i, np.nan)
            print(f"{v * 10000:>+8.1f}", end="")
        print()

    autocorr = {}
    print("\n  自相关 (Lag1/5/20):")
    print(f"  {'维度':<12s} {'Lag1':>8s} {'Lag5':>8s} {'Lag20':>8s} {'特征':>10s}")
    print("  " + "-" * 48)
    for dim in ALL_DIMS:
        s = df[dim].dropna()
        ac1 = s.autocorr(1) if len(s) > 5 else np.nan
        ac5 = s.autocorr(5) if len(s) > 10 else np.nan
        ac20 = s.autocorr(20) if len(s) > 30 else np.nan
        autocorr[dim] = {"lag1": ac1, "lag5": ac5, "lag20": ac20}
        char = (
            "趋势性"
            if not pd.isna(ac1) and ac1 > 0.1
            else ("均值回复" if not pd.isna(ac1) and ac1 < -0.1 else "随机")
        )
        print(f"  {dim:<12s} {ac1:>+8.4f} {ac5:>+8.4f} {ac20:>+8.4f} {char:>10s}")

    df["month"] = df["date"].dt.month
    mn_names = ["1月", "2月", "3月", "4月", "5月", "6月"]
    month_eff = {}
    print("\n  月度效应 (1-6月, bp):")
    print(f"  {'维度':<12s} ", end="")
    for m in mn_names:
        print(f"{m:>9s}", end="")
    print()
    print("  " + "-" * 66)
    for dim in ALL_DIMS:
        mo = df.groupby("month")[dim].mean()
        month_eff[dim] = {mn_names[i]: float(mo.get(i + 1, np.nan)) for i in range(6)}
        print(f"  {dim:<12s} ", end="")
        for i in range(6):
            v = mo.get(i + 1, np.nan)
            print(f"{v * 10000:>+9.1f}", end="")
        print()

    return {
        "corr_pairs": high_pairs,
        "regime": regime_perf,
        "weekday": wd_effect,
        "autocorr": autocorr,
        "month": month_eff,
        "regime_df": df[["date", "regime", "market_return"]].dropna(),
    }


# ═══════════════════════════════════════════════════════════════
#   报告生成
# ═══════════════════════════════════════════════════════════════


def generate_report(
    daily: pd.DataFrame,
    monthly: pd.DataFrame,
    sig: pd.DataFrame,
    any_sig: dict,
    patterns: dict,
) -> str:
    lines = []
    lines.append("# 10年维度 Alpha 综合分析报告（2014-2026）\n")
    lines.append(f"**生成时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n")
    lines.append(
        f"**数据区间**: {daily['date'].min().date()} → {daily['date'].max().date()}\n"
    )
    lines.append(f"**总交易日**: {len(daily)} 天 / {len(monthly)} 个月\n")
    lines.append(
        "**技术维度**: 2014-2026 (12年, 6个), 基本面维度: 2020-2026 (6年, 7个)\n\n---\n"
    )

    lines.append("## 1 — 全期显著性 (t-test + FDR + Bootstrap 95% CI)\n")
    lines.append(
        "| 维度 | 天数 | 月数 | 均值(bp) | 正比例 | t统计量 | p值 | FDR q | 夏普 | 备注 |"
    )
    lines.append(
        "|------|------|------|----------|--------|---------|------|-------|------|------|"
    )
    for _, r in sig.iterrows():
        sig_tag = (
            "◆FDR显著"
            if r["FDR_显著"]
            else ("◇Nominal显著" if r["Nominal_显著"] else "")
        )
        lines.append(
            f"| {r['维度']} | {r['天数']} | {r['月数']} | {r['均值'] * 10000:+.1f} | "
            f"{r['正比例']:.0%} | {r['t统计量']:+.3f} | {r['p值']:.2e} | "
            f"{r['FDR_q']:.2e} | {r['夏普(年化)']:+.2f} | {sig_tag} |"
        )

    lines.append("\n## 2 — 滚动窗口显著性 (60天窗口)\n")
    lines.append(
        "| 维度 | Nominal显著 | Strong(p<.01) | FDR显著 | 显著窗口数 | 窗口总数 |"
    )
    lines.append("|------|------------|-------------|---------|-----------|---------|")
    for dim in ALL_DIMS:
        info = any_sig.get(dim, {})
        lines.append(
            f"| {dim} | {'✅' if info.get('nominal') else '❌'} | "
            f"{'✅' if info.get('strong') else '❌'} | "
            f"{'✅' if info.get('fdr') else '❌'} | "
            f"{info.get('窗口数', 0)} | {info.get('总窗口数', 0)} |"
        )

    lines.append("\n## 3 — 维度 × 市场状态\n")
    lines.append("| 维度 | 熊市(bp) | 震荡(bp) | 牛市(bp) | 偏好 | 牛熊分化(bp) |")
    lines.append("|------|---------|---------|---------|------|-------------|")
    for dim in ALL_DIMS:
        perf = patterns["regime"].get(dim, {})
        diff = abs(perf.get("牛市", np.nan) - perf.get("熊市", np.nan))
        best = max(
            perf,
            key=lambda k: abs(perf.get(k, 0)) if not pd.isna(perf.get(k, 0)) else 0,
        )
        pref = "偏牛" if best == "牛市" else ("偏熊" if best == "熊市" else "中性")
        lines.append(
            f"| {dim} | {perf.get('熊市', np.nan) * 10000:+.1f} | "
            f"{perf.get('震荡', np.nan) * 10000:+.1f} | {perf.get('牛市', np.nan) * 10000:+.1f} | "
            f"{pref} | {diff * 10000:.1f} |"
        )

    wd_names = ["周一", "周二", "周三", "周四", "周五"]
    lines.append("\n## 4 — 星期效应 (bp)\n")
    lines.append("| 维度 | " + " | ".join(wd_names) + " |")
    lines.append("|------|" + "|".join(["------"] * 5) + "|")
    for dim in ALL_DIMS:
        wd = patterns["weekday"].get(dim, {})
        vals = [f"{wd.get(w, np.nan) * 10000:+.1f}" for w in wd_names]
        lines.append("| " + " | ".join([dim, *vals]) + " |")

    lines.append("\n## 5 — 自相关结构\n")
    lines.append("| 维度 | Lag1 | Lag5 | Lag20 | 特征 |")
    lines.append("|------|------|------|-------|------|")
    for dim in ALL_DIMS:
        ac = patterns["autocorr"].get(dim, {})
        l1 = ac.get("lag1", np.nan)
        char = (
            "趋势性"
            if not pd.isna(l1) and l1 > 0.1
            else ("均值回复" if not pd.isna(l1) and l1 < -0.1 else "随机")
        )
        lines.append(
            f"| {dim} | {ac.get('lag1', np.nan):+.4f} | {ac.get('lag5', np.nan):+.4f} | "
            f"{ac.get('lag20', np.nan):+.4f} | {char} |"
        )

    mn_names = ["1月", "2月", "3月", "4月", "5月", "6月"]
    lines.append("\n## 6 — 月度效应 (1-6月, bp)\n")
    lines.append("| 维度 | " + " | ".join(mn_names) + " |")
    lines.append("|------|" + "|".join(["------"] * 6) + "|")
    for dim in ALL_DIMS:
        me = patterns["month"].get(dim, {})
        vals = [f"{me.get(m, np.nan) * 10000:+.1f}" for m in mn_names]
        lines.append("| " + " | ".join([dim, *vals]) + " |")

    lines.append("\n## 7 — 判定: 每个维度至少一个区间显著\n")
    lines.append(
        "| 维度 | 全期FDR | 全期Nominal | 滚动FDR | 滚动Nominal | 数据年代 | 判定 |"
    )
    lines.append(
        "|------|--------|------------|---------|-------------|---------|------|"
    )
    for dim in ALL_DIMS:
        r = sig[sig["维度"] == dim]
        ol_fdr = bool(r["FDR_显著"].iloc[0]) if len(r) > 0 else False
        ol_nom = bool(r["Nominal_显著"].iloc[0]) if len(r) > 0 else False
        ri = any_sig.get(dim, {})
        rl_fdr = ri.get("fdr", False)
        rl_nom = ri.get("nominal", False)
        n = int(r["天数"].iloc[0]) if len(r) > 0 else 0
        years = f"{n // 252:.0f}年" if n > 0 else "N/A"
        verdict = (
            "✅ 有显著阶段" if (ol_fdr or ol_nom or rl_fdr or rl_nom) else "❌ 均不显著"
        )
        lines.append(
            f"| {dim} | {'✅' if ol_fdr else '❌'} | {'✅' if ol_nom else '❌'} | "
            f"{'✅' if rl_fdr else '❌'} | {'✅' if rl_nom else '❌'} | "
            f"{years} | {verdict} |"
        )

    lines.append("\n## 8 — 关键模式总结\n")

    lines.append("### 市场状态敏感维度 (牛熊分化 >3bp):\n")
    for dim in ALL_DIMS:
        perf = patterns["regime"].get(dim, {})
        bd = abs(perf.get("牛市", 0) - perf.get("熊市", 0))
        if not pd.isna(bd) and bd > 0.0003:
            best = max(perf, key=lambda k: abs(perf.get(k, 0)))
            lines.append(f"- **{dim}**: 牛熊差 {bd * 10000:.1f}bp, 最佳={best}")

    lines.append("\n### 星期效应 (极差 >2bp):\n")
    for dim in ALL_DIMS:
        wd = patterns["weekday"].get(dim, {})
        vals = [v for v in wd.values() if not pd.isna(v)]
        if vals:
            rng = max(vals) - min(vals)
            if rng > 0.0002:
                best = max(wd, key=wd.get)
                worst = min(wd, key=wd.get)
                lines.append(
                    f"- **{dim}**: 极差 {rng * 10000:.1f}bp, 最佳={best}, 最差={worst}"
                )

    lines.append("\n### 自相关特征 (|Lag1| > 0.1):\n")
    for dim in ALL_DIMS:
        ac = patterns["autocorr"].get(dim, {})
        l1 = ac.get("lag1", np.nan)
        if not pd.isna(l1) and abs(l1) > 0.1:
            direction = "正(趋势)" if l1 > 0 else "负(均值回复)"
            lines.append(f"- **{dim}**: Lag1={l1:+.3f} → {direction}")

    lines.append("\n---\n_由 scripts/final_10yr_analysis.py 生成_\n")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
#   Main
# ═══════════════════════════════════════════════════════════════


def main():
    t0 = time.time()
    print("=" * 95)
    print("  10年维度 Alpha 全面分析")
    print("=" * 95)

    print("\nStep 1: 加载并合并数据...")
    daily = load_merged_data()
    daily.to_csv(OUTPUT_DIR / "merged_daily_alpha.csv", index=False)
    print(f"  合并完成: {len(daily)} 天, {len(ALL_DIMS)} 维度")
    print(f"  区间: {daily['date'].min().date()} → {daily['date'].max().date()}")

    daily["month"] = daily["date"].dt.to_period("M")
    monthly = daily.groupby("month")[ALL_DIMS].mean()
    monthly.to_csv(OUTPUT_DIR / "merged_monthly_alpha.csv")

    sig, _rolling, any_sig = run_significance(daily)
    patterns = run_patterns(daily)

    print("\n═══ Part 3: 报告生成 ═══")
    report = generate_report(daily, monthly, sig, any_sig, patterns)

    sig.to_csv(OUTPUT_DIR / "10yr_significance.csv", index=False)
    print("  ✓ 10yr_significance.csv")

    report_path = OUTPUT_DIR / "10yr_report.md"
    report_path.write_text(report, encoding="utf-8")
    print("  ✓ 10yr_report.md")

    t_elapsed = time.time() - t0
    print(f"\n{'=' * 95}")
    print(f"  ✅ 完成 ({t_elapsed:.0f}s)")
    print(f"  输出: {OUTPUT_DIR}/10yr_*.csv + 10yr_report.md")
    print(f"{'=' * 95}")


if __name__ == "__main__":
    main()
