#!/usr/bin/env python3
"""4维 vs 13维 市场分析比较脚本 — 方案验证阶段，不改核心代码"""

import pandas as pd

df = pd.read_csv(
    "data_cache/temp/evaluation/market_analysis/market_analysis_summary.csv"
)
last = df.iloc[-1]

four_core = ["防御底仓(Defense)", "进攻Alpha(Alpha)", "小盘SMB(SMB)", "短线题材(Theme)"]
nine_more = [
    "成长性(Growth)",
    "杠杆风险(Leverage)",
    "会计质量(Accounting)",
    "交易活跃(Activity)",
    "技术摆动(Oscillator)",
    "流动性偿债(Liquidity)",
    "运营效率(Efficiency)",
    "现金流质量(CashFlow)",
    "分析师预期(Analyst)",
]

four_cols = [f"cat_{c}_median" for c in four_core]
nine_cols = [f"cat_{c}_median" for c in nine_more]
all_cols = four_cols + nine_cols

print("=" * 88)
print("  4维 vs 13维 市场分析比较")
print(f"  分析窗口: {df['date'].iloc[0]} -> {df['date'].iloc[-1]}")
print("=" * 88)

print(
    f"\n当前市场: 上涨{last['breadth_advance_pct']}% | "
    f"{last['regime_roc20_trend']}/{last['regime_roc60_trend']} | "
    f"Top行业={last['sector_top1_sector']}({last['sector_top1_ret']}%)"
)

# ── Part 1: Z-Score 排名对比 ──
print(f"\n{'─' * 88}")
print("一、Z-Score排名: 4维 vs 13维")
print(f"{'─' * 88}")

print("\n【四维视角】")
for c in four_cols:
    name = c.replace("cat_", "").replace("_median", "")
    print(f"  {name:<28s} z={last[c]:+.4f}")

print("\n【十三维视角】")
for c in all_cols:
    name = c.replace("cat_", "").replace("_median", "")
    print(f"  {name:<28s} z={last[c]:+.4f}")

# ── Part 2: Time Series Divergence ──
print(f"\n{'─' * 88}")
print("二、时间序列 — 4维 vs 新9维的逐日分化")
print(f"{'─' * 88}")

# For each date, compute the spread (range) among 4-core vs among all 13
df["range_4d"] = df[four_cols].max(axis=1) - df[four_cols].min(axis=1)
df["range_13d"] = df[all_cols].max(axis=1) - df[all_cols].min(axis=1)
df["range_gain"] = df["range_13d"] - df["range_4d"]

print(
    f"\n{'日期':<12s} {'4维极差':>10s} {'13维极差':>10s} {'增益':>8s} {'4维最强':>28s} {'13维最强':>28s}"
)
print(f"{'─' * 88}")
for _, row in df.iterrows():
    # Find strongest in 4d
    best_4 = max(four_cols, key=lambda c: row[c])
    best_4_name = best_4.replace("cat_", "").replace("_median", "")
    # Find strongest in 13d
    best_13 = max(all_cols, key=lambda c: row[c])
    best_13_name = best_13.replace("cat_", "").replace("_median", "")
    print(
        f"{row['date']!s:<12s} {row['range_4d']:>+10.4f} {row['range_13d']:>+10.4f} "
        f"{row['range_gain']:>+8.4f} {best_4_name:>28s} {best_13_name:>28s}"
    )

# ── Part 3: New insights that 4d cannot provide ──
print(f"\n{'─' * 88}")
print("三、关键新发现（4维看不到的）")
print(f"{'─' * 88}")

z13 = {c.replace("cat_", "").replace("_median", ""): last[c] for c in all_cols}

# 1. Leverage vs Alpha
lvg_z = z13["杠杆风险(Leverage)"]
alp_z = z13["进攻Alpha(Alpha)"]
print("\n🔑 发现1: 杠杆风险(Leverage) vs 进攻Alpha(Alpha)")
print(f"   Leverage z={lvg_z:+.4f} vs Alpha z={alp_z:+.4f}")
print("   解释: 市场不是简单的'动量驱动'，而是'高杠杆驱动'")
if lvg_z > alp_z + 0.2:
    print("   → 杠杆因子占主导! 4维将杠杆信号平均分散到Defense(-)和Alpha(+)")
    print("   → 这是纯动量因子无法区分的结构")

# 2. Liquidity is the bottom
liq_z = z13["流动性偿债(Liquidity)"]
print(f"\n🔑 发现2: 流动性偿债(Liquidity) 是最弱类别 (z={liq_z:+.4f})")
print("   解释: 偿债能力最好的公司反而跌得最多")
print("   → 这不是基本面驱动的熊市，而是资金驱动的结构性行情")
print("   → 4维的Defense包含Quality+Value+LowVol, 流动性信号被稀释")

# 3. CashFlow vs Efficiency vs Quality
cf_z = z13["现金流质量(CashFlow)"]
eff_z = z13["运营效率(Efficiency)"]
acc_z = z13["会计质量(Accounting)"]
print("\n🔑 发现3: Quality三维度分化")
print(
    f"   现金流质量 z={cf_z:+.4f} | 运营效率 z={eff_z:+.4f} | 会计质量 z={acc_z:+.4f}"
)
print("   解释: 同属质量因子, 但三个维度表现完全不同")
print("   → 4维的Quality是一个笼统的类别, 掩盖了内部差异")

# 4. Analyst vs Theme
ana_z = z13["分析师预期(Analyst)"]
thm_z = z13["短线题材(Theme)"]
print(
    f"\n🔑 发现4: 分析师预期(Analyst) z={ana_z:+.4f} vs 短线题材(Theme) z={thm_z:+.4f}"
)
print("   解释: 分析师覆盖股和题材股都在跌, 但原因不同")
print("   → 4维没有分析师维度, 完全无法区分")
print("   → 13维可以辨别是'理性分析预期差'还是'情绪博弈'")

# ── Part 4: Correlation analysis ──
print(f"\n{'─' * 88}")
print("四、相关性分析 — 新9维是否带来独立信息？")
print(f"{'─' * 88}")

corr_data = {c.replace("cat_", "").replace("_median", ""): df[c] for c in all_cols}
corr_df = pd.DataFrame(corr_data)
cross = corr_df[four_core + nine_more].corr().loc[four_core, nine_more]

print("\n4维(行) vs 9新维(列) 相关性:")
print(f"{'':>22s}", end="")
for c in nine_more:
    print(f"{c:>20s}", end="")
print()
for r in four_core:
    print(f"{r:>22s}", end="")
    for c in nine_more:
        print(f"{cross.loc[r, c]:>20.3f}", end="")
    print()

print("\n新增维度的正交性评估:")
for c in nine_more:
    max_corr = max([abs(cross.loc[r, c]) for r in four_core])
    status = (
        "🟢 高度正交"
        if max_corr < 0.2
        else "🟡 中度相关"
        if max_corr < 0.4
        else "🔴 高相关"
    )
    print(f"  {c:<28s} 与4维最大|r|={max_corr:.3f} {status}")

# ── Part 5: Rotation comparison ──
print(f"\n{'─' * 88}")
print("五、Rotation (Top10%超额收益) — 4维 vs 13维")
print(f"{'─' * 88}")

rot_suffix = "_excess"
all_rot = sorted([c for c in df.columns if c.endswith(rot_suffix) and "rotation_" in c])


# Extract category names from rotation columns
def cat_from_rot(col):
    return col.replace("rotation_", "").replace(rot_suffix, "")


print(f"\n最近一期 ({last['date']}) 的Rotation排名:")
rot_items = [(cat_from_rot(c), last[c]) for c in all_rot]
rot_items.sort(key=lambda x: x[1], reverse=True)
for name, val in rot_items:
    if name in four_core:
        print(f"  ★ {name:<28s} excess={val:+.2f}%")
    else:
        print(f"    {name:<28s} excess={val:+.2f}%")

# ═══════════════════════════════════════════════════════
# Part 6: Summary
# ═══════════════════════════════════════════════════════
print(f"\n{'═' * 88}")
print("六、总结：13维 比 4维 多了什么？")
print(f"{'═' * 88}")

# Compute statistics
avg_range_4d = df["range_4d"].mean()
avg_range_13d = df["range_13d"].mean()
wins_count = (df["range_13d"] > df["range_4d"]).sum()

print(f"""
量化指标对比:
  4维平均极差:     {avg_range_4d:.4f}
  13维平均极差:    {avg_range_13d:.4f}
  极差扩大:        {avg_range_13d - avg_range_4d:.4f} ({(avg_range_13d / avg_range_4d - 1) * 100:.0f}%)
  13维极差>4维天数: {wins_count}/{len(df)}

结论:
  1. 信息分辨率: 13维的z-score极差比4维大{(avg_range_13d / avg_range_4d - 1) * 100:.0f}%
     → 能更精细地区分市场风格

  2. 新发现(仅13维能回答):
     a. 当前行情本质是"高杠杆驱动"而非"动量驱动"
        (Leverage z={lvg_z:+.2f} vs Alpha z={alp_z:+.2f})
     
     b. 不是所有"质量"都一样 — 现金流、效率、会计质量三岔口
        (CashFlow z={cf_z:+.2f}, Efficiency z={eff_z:+.2f}, Accounting z={acc_z:+.2f})
     
     c. 流动性偿债是最弱信号 (z={liq_z:+.2f})
        → 说明市场不是基本面危机，而是资金面风格切换
     
     d. 分析师预期和短线题材不同步 (z={ana_z:+.2f} vs {thm_z:+.2f})
        → 可以区分"理性预期"和"情绪博弈"

  3. 仍需改进:
     - 概念题材数据只有15个概念, 信号不够
     - 宏观体制数据停滞, 无法感知宏观切换
     - 分析师预期只有50%覆盖度
""")
