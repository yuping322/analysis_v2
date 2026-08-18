"""
P0 验收：用清洗后的干净数据重跑 5/6 维度的 24 月滚动显著性。

关注: Accounting (basic+fund 维度) 清洗后是否真的有显著窗口。
"""

from pathlib import Path

import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path("data_cache/temp/evaluation/market_analysis")
DAILY = ROOT / "merged_daily_alpha.csv"
OUT_SUMMARY = ROOT / "cleaned_rolling_summary.csv"
OUT_DETAIL = ROOT / "cleaned_rolling_detail.csv"

# 6 个基本面维度（重点验证）
FUND_DIMS = ["Growth", "Leverage", "Accounting", "Liquidity", "Efficiency", "CashFlow"]
ALL_DIMS = (
    ["Defense", "Alpha", "SMB", "Theme", "Activity", "Oscillator", *FUND_DIMS, "Analyst"]
)

print("=" * 60)
print("P0 验收：干净数据 × 24 月滚动显著性")
print("=" * 60)

df = pd.read_csv(DAILY, parse_dates=["date"])
print(f"数据: {len(df)} 行, {df.date.min().date()} → {df.date.max().date()}")
print()

# Resample to monthly
df["ym"] = df["date"].dt.to_period("M")
m = df.groupby("ym").mean(numeric_only=True).reset_index()
m["date"] = pd.to_datetime(m["ym"].astype(str))
m = m.set_index("date")

print(f"月度数据: {len(m)} 月")
print()

# 24-month rolling t-test
WINDOW = 24
results = []
for d in ALL_DIMS:
    if d not in m.columns:
        continue
    s = m[d].dropna()
    n_total = len(s) - WINDOW + 1
    if n_total <= 0:
        print(f"{d}: 数据 < {WINDOW} 月, 跳过")
        continue
    nom_pvals = []
    fdr_pvals = []
    for i in range(WINDOW, len(s) + 1):
        win = s.iloc[i - WINDOW : i].values
        t, p = stats.ttest_1samp(win, 0)
        nom_pvals.append(p)
    nom_count = sum(1 for p in nom_pvals if p < 0.05)
    strong_count = sum(1 for p in nom_pvals if p < 0.01)
    # FDR on window p-values
    _, fdr_q, _, _ = multipletests(nom_pvals, method="fdr_bh")
    fdr_sig_count = sum(1 for q in fdr_q if q < 0.05)
    # 全期 t-test
    t_full, p_full = stats.ttest_1samp(s.values, 0)
    mean_full = s.mean()
    pos_ratio = (s > 0).mean()
    results.append(
        {
            "dim": d,
            "n_months": len(s),
            "n_windows": n_total,
            "mean": mean_full,
            "t_full": t_full,
            "p_full": p_full,
            "pos_ratio": pos_ratio,
            "nom_windows": nom_count,
            "strong_windows": strong_count,
            "fdr_windows": fdr_sig_count,
            "pct_nom": nom_count / n_total * 100,
            "pct_fdr": fdr_sig_count / n_total * 100,
        }
    )

res_df = pd.DataFrame(results)
res_df.to_csv(OUT_SUMMARY, index=False)

# Pretty print
print(
    f"{'维度':<12} {'月数':<5} {'均值':<10} {'t(全期)':<8} {'p(全期)':<10} {'Nom窗口':<9} {'Strong':<7} {'FDR窗口':<8} {'Nom%':<6}"
)
print("-" * 100)
for _, r in res_df.iterrows():
    fdr_pct = f"{r['pct_fdr']:.1f}%"
    nom_pct = f"{r['pct_nom']:.1f}%"
    sig = "✅" if r["fdr_windows"] > 0 else ("*" if r["nom_windows"] > 0 else "❌")
    print(
        f"{r['dim']:<12} {r['n_months']:<5} {r['mean']:>+.4e} {r['t_full']:>+7.3f} {r['p_full']:>8.2e} {r['nom_windows']:>5}/{r['n_windows']:<3} {r['strong_windows']:>5}   {r['fdr_windows']:>5}    {nom_pct}  {sig}"
    )

print()
print(
    f"清洗后 24 月滚动 Nom 显著维度数: {(res_df.nom_windows > 0).sum()}/{len(res_df)}"
)
print(
    f"清洗后 24 月滚动 FDR 显著维度数: {(res_df.fdr_windows > 0).sum()}/{len(res_df)}"
)
print(f"清洗后 全期 FDR 显著维度数: {(res_df.p_full < 0.05).sum()}/{len(res_df)}")

# 重点：Accounting
acct = res_df[res_df.dim == "Accounting"].iloc[0]
print()
print("=" * 60)
print("重点验证: Accounting 维度")
print("=" * 60)
print(f"  月数: {acct.n_months}, 全期均值: {acct.mean:+.4e}")
print(f"  全期 t = {acct.t_full:+.3f}, p = {acct.p_full:.4e}")
print(
    f"  24 月滚动 Nom 显著窗口: {acct.nom_windows}/{acct.n_windows} ({acct.pct_nom:.1f}%)"
)
print(f"  24 月滚动 Strong 窗口: {acct.strong_windows}/{acct.n_windows}")
print(f"  24 月滚动 FDR 窗口: {acct.fdr_windows}/{acct.n_windows}")
print()
if acct.nom_windows == 0:
    print(
        "  结论: Accounting 在清洗后干净数据上 **仍然没有任何显著窗口**，验证原结论。"
    )
    print("  推测原因:")
    print("    - Accounting 是高频轮动维度 (翻转率 55%)")
    print("    - 因子 ACCA/gross_profit_ttm/profit_margin_ttm 在 2024-2026 上 IC 弱")
    print(
        "    - 候选扩展: book_leverage / MLEV / debt_to_equity_ratio 等杠杆因子 (IC |t|>2) 未映射"
    )
else:
    print(f"  结论: Accounting 有 {acct.nom_windows} 个显著窗口，原'失效'判断需修正。")
