#!/usr/bin/env python3
"""
历史 alpha 显著性检验 + 模式发现
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("data_cache/temp/evaluation/market_analysis")
DAILY_ALPHA_FILE = OUTPUT_DIR / "dim_daily_alpha.csv"

DIM_NAMES_SHORT = [
    "防御底仓",
    "进攻Alpha",
    "小盘SMB",
    "短线题材",
    "成长性",
    "杠杆风险",
    "会计质量",
    "交易活跃",
    "技术摆动",
    "流动性偿债",
    "运营效率",
    "现金流质量",
    "分析师预期",
]
DIM_NAMES_ORIG = [
    "Defense_alpha",
    "Alpha_alpha",
    "SMB_alpha",
    "Theme_alpha",
    "Growth_alpha",
    "Leverage_alpha",
    "Accounting_alpha",
    "Activity_alpha",
    "Oscillator_alpha",
    "Liquidity_alpha",
    "Efficiency_alpha",
    "CashFlow_alpha",
    "Analyst_alpha",
]


def load_daily_alpha() -> pd.DataFrame:
    df = pd.read_csv(DAILY_ALPHA_FILE)
    # Map Chinese dimension names to English short names
    DIM_MAP = {
        "防御底仓(Defense)": "Defense_alpha",
        "进攻Alpha(Alpha)": "Alpha_alpha",
        "小盘SMB(SMB)": "SMB_alpha",
        "短线题材(Theme)": "Theme_alpha",
        "成长性(Growth)": "Growth_alpha",
        "杠杆风险(Leverage)": "Leverage_alpha",
        "会计质量(Accounting)": "Accounting_alpha",
        "交易活跃(Activity)": "Activity_alpha",
        "技术摆动(Oscillator)": "Oscillator_alpha",
        "流动性偿债(Liquidity)": "Liquidity_alpha",
        "运营效率(Efficiency)": "Efficiency_alpha",
        "现金流质量(CashFlow)": "CashFlow_alpha",
        "分析师预期(Analyst)": "Analyst_alpha",
    }
    df.rename(columns=DIM_MAP, inplace=True)
    # Drop extra columns that may exist
    for c in ["month"]:
        if c in df.columns:
            del df[c]
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════
# Phase 1 — 显著性检验
# ═══════════════════════════════════════════════════════════════


def rolling_ttest(series: pd.Series, window: int) -> pd.DataFrame:
    from scipy.stats import t as t_dist

    results = []
    vals = series.dropna().values
    for i in range(window, len(vals) + 1):
        chunk = vals[i - window : i]
        n = len(chunk)
        if n < 10:
            continue
        mu = chunk.mean()
        sigma = chunk.std(ddof=1)
        se = sigma / np.sqrt(n)
        if se == 0:
            continue
        t_stat = mu / se
        p_val = 2 * float(t_dist.sf(abs(t_stat), n - 1))
        results.append(
            {
                "end_idx": i,
                "n": n,
                "mean": mu,
                "std": sigma,
                "t_stat": t_stat,
                "p_value": p_val,
                "significant_05": p_val < 0.05,
                "significant_01": p_val < 0.01,
            }
        )
    return pd.DataFrame(results) if results else pd.DataFrame()


def bh_fdr_correction(p_values: np.ndarray) -> np.ndarray:
    n = len(p_values)
    sorted_idx = np.argsort(p_values)
    sorted_p = p_values[sorted_idx]
    adjusted = sorted_p * n / (np.arange(1, n + 1))
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.minimum(adjusted, 1.0)
    result = np.empty(n)
    result[sorted_idx] = adjusted
    return result


def bootstrap_ci(series: pd.Series, n_iter: int = 1000) -> tuple:
    vals = series.dropna().values
    n = len(vals)
    samples = np.random.choice(vals, size=(n_iter, n), replace=True)
    means = samples.mean(axis=1)
    return (
        float(means.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def run_significance_analysis(daily_df: pd.DataFrame) -> tuple:
    print("\n╔════════════════════════════════════════════════════╗")
    print("║  Phase 1 — 全面显著性检验                          ║")
    print("╚════════════════════════════════════════════════════╝")
    from scipy.stats import t as t_dist

    dim_cols = [c for c in DIM_NAMES_ORIG if c in daily_df.columns]

    # 1a: 全期显著性
    print("\n  1a — 全期显著性 + Bootstrap 95% CI + FDR")
    overall_rows = []
    for col in dim_cols:
        s = daily_df[col].dropna()
        n, mu, sigma = len(s), s.mean(), s.std(ddof=1)
        se = sigma / np.sqrt(n)
        t_stat = mu / se if se > 0 else 0.0
        p_val = 2 * float(t_dist.sf(abs(t_stat), n - 1))
        boot_mean, ci_low, ci_high = bootstrap_ci(s)
        overall_rows.append(
            {
                "维度": col.replace("_alpha", ""),
                "天数": n,
                "全期均值": mu,
                "全期std": sigma,
                "t统计量": t_stat,
                "p值": p_val,
                "显著_05": p_val < 0.05,
                "显著_01": p_val < 0.01,
                "bootstrap均值": boot_mean,
                "CI_2.5%": ci_low,
                "CI_97.5%": ci_high,
            }
        )
    overall_df = pd.DataFrame(overall_rows)
    q_vals = bh_fdr_correction(overall_df["p值"].values)
    overall_df["FDR_q值"] = q_vals
    overall_df["FDR_显著"] = q_vals < 0.05

    print(
        f"  {'维度':<18s} {'均值':>8s} {'t':>8s} {'p值':>8s} {'FDR_q':>8s} {'Boot均':>10s} {'CI2.5%':>10s} {'CI97.5%':>10s}"
    )
    print("  " + "-" * 90)
    for _, r in overall_df.iterrows():
        sig = " **" if r["FDR_显著"] else (" *" if r["显著_05"] else "  ")
        print(
            f"  {r['维度']:<18s} {r['全期均值']:>+8.6f} {r['t统计量']:>+8.3f} "
            f"{r['p值']:>8.4f} {r['FDR_q值']:>8.4f} {r['bootstrap均值']:>+10.6f} "
            f"{r['CI_2.5%']:>+10.6f} {r['CI_97.5%']:>+10.6f}{sig}"
        )

    # 1b: 滚动窗口
    WINDOW, STRIDE = 60, 5
    print(f"\n  1b — 滚动窗口 t-test (W={WINDOW})")
    rolling_results = {}
    for col in dim_cols:
        s = daily_df[col].dropna().reset_index(drop=True)
        wins = rolling_ttest(s, WINDOW)
        rolling_results[col] = wins
        n_sig = wins["significant_05"].sum() if not wins.empty else 0
        n_total = len(wins)
        print(
            f"    {col:<20s}: {n_sig:>3d}/{n_total:>3d} 显著 ({n_sig / max(n_total, 1) * 100:.0f}%)"
        )

    any_sig = {}
    for col, wins in rolling_results.items():
        if wins.empty:
            continue
        p_adj = bh_fdr_correction(wins["p_value"].values)
        any_sig[col.replace("_alpha", "")] = {
            "nominal_显著": wins["significant_05"].any(),
            "strong_显著": wins["significant_01"].any(),
            "FDR_显著": (p_adj < 0.05).any(),
            "显著窗口数": int(wins["significant_05"].sum()),
            "总窗口数": len(wins),
        }

    print("\n  1c — 至少在一个窗口显著:")
    for dim, info in any_sig.items():
        print(
            f"    {dim:<18s} Nom={info['nominal_显著']} "
            f"Strong={info['strong_显著']} FDR={info['FDR_显著']} "
            f"({info['显著窗口数']}/{info['总窗口数']})"
        )

    # 多窗口
    print("\n  1d — 多窗口比较 (30/60/120):")
    mw = {}
    for col in dim_cols:
        s = daily_df[col].dropna().reset_index(drop=True)
        d = {}
        for w in [30, 60, 120]:
            wins = rolling_ttest(s, w)
            ratio = (
                wins["significant_05"].sum() / max(len(wins), 1)
                if not wins.empty
                else 0
            )
            d[f"W{w}"] = ratio
        mw[col.replace("_alpha", "")] = d
    mw_df = pd.DataFrame(mw).T
    print(f"  {'维度':<18s} {'W30':>8s} {'W60':>8s} {'W120':>8s}")
    print("  " + "-" * 50)
    for dim in mw_df.index:
        print(
            f"  {dim:<18s} {mw_df.loc[dim, 'W30']:>7.1%} "
            f"{mw_df.loc[dim, 'W60']:>7.1%} {mw_df.loc[dim, 'W120']:>7.1%}"
        )

    return overall_df, rolling_results, any_sig


# ═══════════════════════════════════════════════════════════════
# Phase 2 — 模式发现
# ═══════════════════════════════════════════════════════════════


def run_pattern_analysis(daily_df: pd.DataFrame) -> dict:
    print("\n\n╔════════════════════════════════════════════════════╗")
    print("║  Phase 2 — 规律性发现                              ║")
    print("╚════════════════════════════════════════════════════╝")

    dim_cols = [c for c in DIM_NAMES_ORIG if c in daily_df.columns]
    df = daily_df.copy()
    cn = {o: s for o, s in zip(DIM_NAMES_ORIG, DIM_NAMES_SHORT, strict=False)}

    corr = df[dim_cols].corr()
    corr_df = corr.rename(index=cn, columns=cn)
    print("\n  2a — 维度相关矩阵:")
    print(corr_df.to_string(float_format=lambda x: f"{x:>+7.3f}"))

    pairs = []
    for i, ci in enumerate(dim_cols):
        for cj in dim_cols[i + 1 :]:
            r = corr.loc[ci, cj]
            if abs(r) > 0.3:
                pairs.append((cn[ci], cn[cj], r))
    if pairs:
        print("\n  高相关对 (|r|>0.3):")
        for a, b, r in pairs:
            print(f"    {a:<14s} × {b:<14s}: r={r:>+7.3f}")

    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    df["market_return"] = df[dim_cols].mean(axis=1)
    ret = df[["market_return"]].dropna().values
    ret_s = StandardScaler().fit_transform(ret)
    km = KMeans(n_clusters=3, random_state=42, n_init=10).fit(ret_s)

    order = np.argsort(km.cluster_centers_.flatten())
    regime_map = {order[0]: "熊市", order[1]: "震荡", order[2]: "牛市"}
    df_regime = df[["date", "market_return"]].dropna().copy()
    df_regime["regime"] = [regime_map[c] for c in km.labels_]
    df = df.merge(df_regime[["date", "regime"]], on="date", how="left")

    print("\n  2b — 市场状态 (KMeans k=3):")
    for reg in ["熊市", "震荡", "牛市"]:
        n = (df["regime"] == reg).sum()
        mr = df.loc[df["regime"] == reg, "market_return"].mean()
        print(f"    {reg:<6s}: {n:4d}天, 日收益 {mr:+.6f}")

    regime_perf = {}
    print("\n  维度 × 状态 alpha:")
    print(f"  {'维度':<16s} {'熊市':>10s} {'震荡':>10s} {'牛市':>10s} {'最佳':>10s}")
    print("  " + "-" * 56)
    for col in dim_cols:
        nm = cn[col]
        gp = df.groupby("regime")[col].mean()
        regime_perf[nm] = {
            "熊市": float(gp.get("熊市", 0)),
            "震荡": float(gp.get("震荡", 0)),
            "牛市": float(gp.get("牛市", 0)),
        }
        best = gp.idxmax() if not gp.empty else "?"
        print(
            f"  {nm:<16s} {gp.get('熊市', 0):>+10.6f} {gp.get('震荡', 0):>+10.6f} {gp.get('牛市', 0):>+10.6f} {best:>10s}"
        )

    df["weekday"] = df["date"].dt.dayofweek
    wd_names = ["周一", "周二", "周三", "周四", "周五"]
    seasonality = {}
    print("\n  2c — 星期效应:")
    print(f"  {'维度':<16s} ", end="")
    for w in wd_names:
        print(f"{w:>10s}", end="")
    print()
    print("  " + "-" * 66)
    for col in dim_cols:
        nm = cn[col]
        wd = df.groupby("weekday")[col].mean()
        seasonality[nm] = {wd_names[i]: float(wd.get(i, 0)) for i in range(5)}
        print(f"  {nm:<16s} ", end="")
        for i in range(5):
            print(f"{wd.get(i, 0):>+10.6f}", end="")
        print()

    autocorr = {}
    print("\n  2d — 自相关 (lag1/5/20):")
    print(f"  {'维度':<16s} {'Lag1':>8s} {'Lag5':>8s} {'Lag20':>8s}")
    print("  " + "-" * 50)
    for col in dim_cols:
        nm = cn[col]
        s = df[col].dropna()
        autocorr[nm] = {
            "lag1": float(s.autocorr(1)),
            "lag5": float(s.autocorr(5)),
            "lag20": float(s.autocorr(20)),
        }
        print(
            f"  {nm:<16s} {s.autocorr(1):>+8.4f} {s.autocorr(5):>+8.4f} {s.autocorr(20):>+8.4f}"
        )

    df["month"] = df["date"].dt.month
    mn_names = ["1月", "2月", "3月", "4月", "5月", "6月"]
    month_effects = {}
    print("\n  2e — 月度效应 (1-6月):")
    print(f"  {'维度':<16s} ", end="")
    for m in mn_names:
        print(f"{m:>10s}", end="")
    print()
    print("  " + "-" * 66)
    for col in dim_cols:
        nm = cn[col]
        mo = df.groupby("month")[col].mean()
        month_effects[nm] = {mn_names[i]: float(mo.get(i + 1, 0)) for i in range(6)}
        print(f"  {nm:<16s} ", end="")
        for i in range(6):
            print(f"{mo.get(i + 1, 0):>+10.6f}", end="")
        print()

    return {
        "correlation": pairs,
        "regime": regime_perf,
        "seasonality": seasonality,
        "autocorr": autocorr,
        "month_effects": month_effects,
        "regime_df": df[["date", "regime", "market_return"]],
        "corr_matrix": corr_df,
    }


# ═══════════════════════════════════════════════════════════════
# 保存 & 报告
# ═══════════════════════════════════════════════════════════════


def save_results(overall_df, rolling_results, any_sig, pattern_results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    overall_df.to_csv(OUTPUT_DIR / "significance_summary.csv", index=False)
    print("\n  ✓ significance_summary.csv")

    rolling_long = []
    for col, wins in rolling_results.items():
        sh = col.replace("_alpha", "")
        if wins.empty:
            continue
        for _, r in wins.iterrows():
            rolling_long.append(
                {
                    "维度": sh,
                    "end_idx": int(r["end_idx"]),
                    "n": int(r["n"]),
                    "mean": float(r["mean"]),
                    "t_stat": float(r["t_stat"]),
                    "p_value": float(r["p_value"]),
                    "significant_05": bool(r["significant_05"]),
                }
            )
    pd.DataFrame(rolling_long).to_csv(
        OUTPUT_DIR / "significance_rolling.csv", index=False
    )
    print("  ✓ significance_rolling.csv")

    pattern_results["corr_matrix"].to_csv(OUTPUT_DIR / "pattern_correlation.csv")
    pattern_results["regime_df"].to_csv(OUTPUT_DIR / "pattern_regime.csv", index=False)
    pd.DataFrame(pattern_results["seasonality"]).T.to_csv(
        OUTPUT_DIR / "pattern_seasonality.csv"
    )
    print("  ✓ pattern_correlation.csv + regime + seasonality")

    _write_report(overall_df, any_sig, pattern_results)


def _write_report(overall_df, any_sig, pattern_results):
    lines = []
    lines.append("# 维度 Alpha 显著性检验与模式分析报告\n")
    lines.append(f"**生成时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n")

    # 动态读取数据区间，避免硬编码
    try:
        _date_range_df = pd.read_csv(DAILY_ALPHA_FILE)
        _start = pd.to_datetime(_date_range_df["date"]).min().strftime("%Y-%m-%d")
        _end = pd.to_datetime(_date_range_df["date"]).max().strftime("%Y-%m-%d")
        lines.append(
            f"**数据区间**: {_start} → {_end} ({len(_date_range_df)} 交易日)\n\n---\n"
        )
    except Exception:
        lines.append("**数据区间**: 未知\n\n---\n")

    lines.append("## 1 — 全期显著性 (t-test + FDR + Bootstrap 95% CI)\n")
    lines.append(
        "| 维度 | 均值 | t | 名义p | FDR q | Boot均值 | CI2.5% | CI97.5% | 备注 |"
    )
    lines.append("|------|------|---|---|--------|---------|--------|--------|------|")
    for _, r in overall_df.iterrows():
        sig = "◆FDR显著" if r["FDR_显著"] else ("◇Nominal显著" if r["显著_05"] else "")
        lines.append(
            f"| {r['维度']} | {r['全期均值']:+.2e} | {r['t统计量']:+.2f} | "
            f"{r['p值']:.2e} | {r['FDR_q值']:.2e} | {r['bootstrap均值']:+.2e} | "
            f"{r['CI_2.5%']:+.2e} | {r['CI_97.5%']:+.2e} | {sig} |"
        )

    lines.append("\n## 2 — 滚动窗口显著性 (60天)\n")
    lines.append("| 维度 | Nominal显著 | Strong(p<.01) | FDR显著 | 窗口数 |")
    lines.append("|------|------------|-------------|---------|--------|")
    for dim, info in any_sig.items():
        lines.append(
            f"| {dim} | {'✅' if info['nominal_显著'] else '❌'} | "
            f"{'✅' if info['strong_显著'] else '❌'} | "
            f"{'✅' if info['FDR_显著'] else '❌'} | "
            f"{info['显著窗口数']}/{info['总窗口数']} |"
        )

    lines.append("\n## 3 — 维度 × 市场状态\n")
    lines.append("| 维度 | 熊市 | 震荡 | 牛市 | 最佳 |")
    lines.append("|------|------|------|------|------|")
    for dim, perf in pattern_results["regime"].items():
        best = max(perf, key=perf.get)
        lines.append(
            f"| {dim} | {perf['熊市']:+.2e} | {perf['震荡']:+.2e} | "
            f"{perf['牛市']:+.2e} | {best} |"
        )

    lines.append("\n## 4 — 星期效应\n")
    lines.append("| 维度 | 周一 | 周二 | 周三 | 周四 | 周五 |")
    lines.append("|------|------|------|------|------|------|")
    for dim, perf in pattern_results["seasonality"].items():
        lines.append(
            f"| {dim} | {perf['周一']:+.2e} | {perf['周二']:+.2e} | "
            f"{perf['周三']:+.2e} | {perf['周四']:+.2e} | {perf['周五']:+.2e} |"
        )

    lines.append("\n## 5 — 自相关结构\n")
    lines.append("| 维度 | Lag1 | Lag5 | Lag20 | 特征 |")
    lines.append("|------|------|------|-------|------|")
    for dim, ac in pattern_results["autocorr"].items():
        char = (
            "趋势性"
            if ac["lag1"] > 0.1
            else ("均值回复" if ac["lag1"] < -0.1 else "随机")
        )
        lines.append(
            f"| {dim} | {ac['lag1']:+.3f} | {ac['lag5']:+.3f} | {ac['lag20']:+.3f} | {char} |"
        )

    lines.append("\n## 6 — 月度效应 (1-6月)\n")
    lines.append("| 维度 | 1月 | 2月 | 3月 | 4月 | 5月 | 6月 |")
    lines.append("|------|------|------|------|------|------|------|")
    for dim, perf in pattern_results["month_effects"].items():
        lines.append(
            f"| {dim} | {perf['1月']:+.2e} | {perf['2月']:+.2e} | "
            f"{perf['3月']:+.2e} | {perf['4月']:+.2e} | "
            f"{perf['5月']:+.2e} | {perf['6月']:+.2e} |"
        )

    lines.append("\n## 7 — 判定: 每个维度至少一个区间显著\n")
    lines.append("| 维度 | 全期FDR | 滚动FDR | 滚动Nominal | 判定 |")
    lines.append("|------|--------|---------|-------------|------|")
    all_dims = set(overall_df["维度"].tolist() + list(any_sig.keys()))
    for dim in sorted(all_dims):
        ol_sig = overall_df.loc[overall_df["维度"] == dim, "FDR_显著"].values
        overall_ok = bool(ol_sig[0]) if len(ol_sig) > 0 else False
        ri = any_sig.get(dim, {})
        fdr_roll = ri.get("FDR_显著", False)
        nom_roll = ri.get("nominal_显著", False)
        verdict = (
            "✅ 有显著阶段" if (overall_ok or fdr_roll or nom_roll) else "❌ 均不显著"
        )
        lines.append(
            f"| {dim} | {'✅' if overall_ok else '❌'} | {'✅' if fdr_roll else '❌'} | "
            f"{'✅' if nom_roll else '❌'} | {verdict} |"
        )

    lines.append("\n## 8 — 关键模式\n")
    lines.append("### 市场状态敏感维度 (牛熊分化 >0.002):\n")
    for dim, perf in pattern_results["regime"].items():
        bd = abs(perf["牛市"] - perf["熊市"])
        if bd > 0.002:
            best = max(perf, key=perf.get)
            lines.append(f"- **{dim}**: 分化 {bd:.4f}, 最佳={best}")

    lines.append("\n### 星期效应明显:\n")
    for dim, perf in pattern_results["seasonality"].items():
        md = max(perf.values()) - min(perf.values())
        if md > 0.002:
            bd = max(perf, key=perf.get)
            wd = min(perf, key=perf.get)
            lines.append(f"- **{dim}**: {md:.4f}, 最佳={bd}, 最差={wd}")

    lines.append("\n### 自相关特征:\n")
    for dim, ac in pattern_results["autocorr"].items():
        if abs(ac["lag1"]) > 0.1:
            direction = "正(趋势)" if ac["lag1"] > 0 else "负(均值回复)"
            lines.append(f"- **{dim}**: Lag1={ac['lag1']:+.3f} → {direction}")

    lines.append("\n---\n_由 scripts/historical_alpha_significance.py 生成_\n")
    report_path = OUTPUT_DIR / "report_significance.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("  ✓ report_significance.md")


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════


def main():
    t0 = time.time()
    print("=" * 95)
    print("  维度 Alpha 显著性检验与模式分析")
    print("=" * 95)

    daily_df = load_daily_alpha()
    print(f"  数据: {len(daily_df)} 天 / {len(DIM_NAMES_ORIG)} 维度")
    print(f"  区间: {daily_df['date'].min().date()} → {daily_df['date'].max().date()}")

    overall_df, rolling_results, any_sig = run_significance_analysis(daily_df)
    pattern_results = run_pattern_analysis(daily_df)
    save_results(overall_df, rolling_results, any_sig, pattern_results)

    t_elapsed = time.time() - t0
    print(f"\n{'=' * 95}")
    print(f"  ✓ 完成 ({t_elapsed:.0f}s)")
    print(f"  输出: {OUTPUT_DIR}")
    print(f"{'=' * 95}")


if __name__ == "__main__":
    main()
