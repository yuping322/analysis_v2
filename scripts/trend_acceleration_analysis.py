"""
Q1 趋势性分析：用二阶导数（加速度）看哪些指标有明显的趋势性。

逻辑:
  - 原始日度 alpha 是"位置"
  - 一阶导 d = alpha.diff() 是"速度" (动量)
  - 二阶导 a = d.diff() = alpha.diff(2) 是"加速度" (趋势性)
  - 趋势性 = alpha 二阶导与未来收益的相关性 (autocorrelation of diff)
  - 强趋势 = 二阶导自相关高 (加速度持续)

方法:
  1. 对每个维度每日 alpha,计算 lag-1, lag-5, lag-20 自相关
  2. 对每个维度每月 alpha,计算 diff(diff()) 与下月 alpha 的相关性
  3. 计算每个维度的加速度方差比 (variance ratio test)
  4. 综合"趋势强度分数"
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data_cache/temp/evaluation/market_analysis")
DAILY = ROOT / "merged_daily_alpha.csv"
MONTHLY = ROOT / "merged_monthly_alpha.csv"
OUT = ROOT / "trend_acceleration_report.csv"

TECH = ["Defense", "Alpha", "SMB", "Theme", "Activity", "Oscillator"]
FUND = ["Growth", "Leverage", "Accounting", "Liquidity", "Efficiency", "CashFlow"]
ANALYST = ["Analyst"]
ALL = TECH + FUND + ANALYST

print("=" * 70)
print("Q1 趋势性分析 — 二阶导数视角")
print("=" * 70)

# Daily alpha
daily = pd.read_csv(DAILY, parse_dates=["date"])
# Monthly alpha
m = pd.read_csv(MONTHLY)
m["date"] = pd.to_datetime(m["month"])
m = m.set_index("date").sort_index()

results = []
print(
    f"\n{'维度':<12} {'日-lag1':<8} {'日-lag5':<8} {'日-lag20':<8} {'月diff1':<9} {'月diff2':<9} {'VR(5/1)':<8} {'VR(20/1)':<9} {'趋势分':<6} {'判定'}"
)
print("-" * 110)

for d in ALL:
    if d not in daily.columns:
        continue
    s_d = daily[d].dropna()
    s_m = m[d].dropna() if d in m.columns else pd.Series()

    # 1. 日度 lag 自相关
    if len(s_d) > 30:
        ac1 = s_d.autocorr(lag=1)
        ac5 = s_d.autocorr(lag=5)
        ac20 = s_d.autocorr(lag=20)
    else:
        ac1 = ac5 = ac20 = np.nan

    # 2. 月度一阶差分 (速度)
    if len(s_m) > 5:
        d1 = s_m.diff().dropna()
        d2 = s_m.diff().diff().dropna()  # 二阶导 (加速度)
        d1_ac = d1.autocorr(lag=1)
        d2_ac = d2.autocorr(lag=1)
    else:
        d1_ac = d2_ac = np.nan

    # 3. Variance Ratio (Lo-MacKinlay)
    # VR(k) = Var(returns_k) / (k * Var(returns_1))
    # 趋势性: VR > 1; 随机: VR = 1; 反转: VR < 1
    if len(s_d) > 100:
        var1 = s_d.diff().dropna().var()
        var5 = s_d.diff(5).dropna().var() if len(s_d) > 10 else np.nan
        var20 = s_d.diff(20).dropna().var() if len(s_d) > 25 else np.nan
        vr5 = var5 / (5 * var1) if var1 > 0 and not np.isnan(var5) else np.nan
        vr20 = var20 / (20 * var1) if var1 > 0 and not np.isnan(var20) else np.nan
    else:
        vr5 = vr20 = np.nan

    # 综合趋势分数 = lag1 * 0.4 + |d2_ac| * 0.3 + (VR20-1) * 0.3
    if not np.isnan(ac1) and not np.isnan(d2_ac) and not np.isnan(vr20):
        trend_score = 0.4 * max(ac1, 0) + 0.3 * max(d2_ac, 0) + 0.3 * max(vr20 - 1, 0)
    else:
        trend_score = np.nan

    if not np.isnan(trend_score):
        if trend_score > 0.15:
            verdict = "🔥 强趋势"
        elif trend_score > 0.08:
            verdict = "✅ 有趋势"
        elif trend_score > 0.03:
            verdict = "* 弱趋势"
        else:
            verdict = "❌ 无趋势"
    else:
        verdict = "数据不足"

    results.append(
        {
            "dim": d,
            "daily_lag1": ac1,
            "daily_lag5": ac5,
            "daily_lag20": ac20,
            "monthly_diff1_ac": d1_ac,
            "monthly_diff2_ac": d2_ac,
            "VR_5_1": vr5,
            "VR_20_1": vr20,
            "trend_score": trend_score,
            "verdict": verdict,
        }
    )

    def fmt(x, w):
        if pd.isna(x) or np.isnan(x):
            return f"{'NaN':>{w}}"
        return f"{x:>{w}.3f}"

    print(
        f"{d:<12} {fmt(ac1, 8)} {fmt(ac5, 8)} {fmt(ac20, 8)} {fmt(d1_ac, 9)} {fmt(d2_ac, 9)} {fmt(vr5, 8)} {fmt(vr20, 9)} {fmt(trend_score, 6)} {verdict}"
    )

# Save
res_df = pd.DataFrame(results)
res_df.to_csv(OUT, index=False)

print()
print("=" * 70)
print("解读")
print("=" * 70)
print("• daily_lag1  >0.1  : 日 alpha 有持续性 (动量)")
print("• monthly_diff2_ac >0 : 月度加速度持续 → 真正的趋势")
print("• VR(k/1) > 1        : 收益方差随 k 线性增长 → 随机游走")
print("• VR(k/1) > 1.2      : 强趋势 (Lo-MacKinlay 拒绝随机)")
print()
print(f"输出: {OUT}")
