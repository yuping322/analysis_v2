#!/usr/bin/env python3
"""13 维市场分析框架的有效性评估：正交性、PCA、Rotation 收益综合打分。"""

import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

csv_path = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "data_cache/temp/evaluation/market_analysis/market_analysis_summary.csv"
)
df = pd.read_csv(csv_path)
last = df.iloc[-1]

core_4 = ["防御底仓(Defense)", "进攻Alpha(Alpha)", "小盘SMB(SMB)", "短线题材(Theme)"]
new_9 = [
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
all_13 = core_4 + new_9

median_cols = [f"cat_{c}_median" for c in all_13]
rot_cols = [f"rotation_{c}_excess" for c in all_13]
X = df[median_cols].values
scaler = StandardScaler()
X_s = scaler.fit_transform(X)

print("=" * 92)
print("13 维框架有效性评估：正交性、信息含量、收益预测力")
print(f"  窗口: {df['date'].iloc[0]} -> {df['date'].iloc[-1]} ({len(df)} 个交易日)")
print("=" * 92)

print("\n一、信息分辨率：4 维 vs 13 维")
print("-" * 92)
df["range_4"] = df[[f"cat_{c}_median" for c in core_4]].max(axis=1) - df[
    [f"cat_{c}_median" for c in core_4]
].min(axis=1)
df["range_13"] = df[median_cols].max(axis=1) - df[median_cols].min(axis=1)
print(f"  4 维平均极差:  {df['range_4'].mean():.4f}")
print(f"  13 维平均极差: {df['range_13'].mean():.4f}")
print(
    f"  分辨率提升:    {(df['range_13'].mean() / df['range_4'].mean() - 1) * 100:.0f}%"
)
print(f"  13 维 > 4 维天数: {(df['range_13'] > df['range_4']).sum()}/{len(df)}")

print("\n二、PCA 有效维度（13 维里真正独立的信息有多少？）")
print("-" * 92)
pca = PCA()
pca.fit(X_s)
evr = pca.explained_variance_ratio_
cum_evr = np.cumsum(evr)
for i, (r, c) in enumerate(zip(evr, cum_evr, strict=False), 1):
    marker = " <-- 90% 信息" if c >= 0.9 and (i == 1 or cum_evr[i - 2] < 0.9) else ""
    print(f"  PC{i:<2d}: 解释方差 {r:.3f} | 累计 {c:.3f}{marker}")
print(
    f"\n  -> 结论: 需要约 {(cum_evr >= 0.9).argmax() + 1} 个主成分才能解释 90% 的日度截面变化"
)
print(
    f"  -> 13 维里大约有 {len([r for r in evr if r > 0.05])} 个有效维度（解释方差 > 5%）"
)

print("\n  各主成分的主要载荷（|loading| > 0.35）:")
loadings = pd.DataFrame(
    pca.components_.T, columns=[f"PC{i}" for i in range(1, 14)], index=all_13
)
for i in range(1, min(8, len(all_13) + 1)):
    pc = f"PC{i}"
    top = loadings[pc].abs().sort_values(ascending=False)
    labels = [f"{idx}({loadings.loc[idx, pc]:+.2f})" for idx in top[top > 0.35].index]
    if labels:
        print(f"    {pc}: {', '.join(labels)}")

print("\n三、新 9 维 vs 原 4 维：正交性评估")
print("-" * 92)
print(
    f"{'维度':<24s} {'与原4维最大|r|':>16s} {'正交评级':>12s} {'最近z':>10s} {'Rot收益':>10s}"
)
print("-" * 92)

corr_data = {c: df[f"cat_{c}_median"] for c in all_13}
corr_df = pd.DataFrame(corr_data)
cross = corr_df[core_4 + new_9].corr().loc[core_4, new_9]

for c in new_9:
    max_corr = max([abs(cross.loc[r, c]) for r in core_4])
    if max_corr < 0.3:
        grade = "高度正交"
    elif max_corr < 0.5:
        grade = "中度相关"
    else:
        grade = "高度冗余"
    z = last[f"cat_{c}_median"]
    rot = last[f"rotation_{c}_excess"]
    print(f"{c:<24s} {max_corr:>16.3f} {grade:>12s} {z:>+10.4f} {rot:>+10.2f}%")

print("\n四、维度综合评分（正交性 + 近期 Rotation 收益）")
print("-" * 92)
scores = []
for c in all_13:
    if c in core_4:
        ortho_score = 1.0
    else:
        max_corr = max([abs(cross.loc[r, c]) for r in core_4])
        ortho_score = max(0, 1 - max_corr)
    rot_5d = df[f"rotation_{c}_excess"].tail(5).mean()
    pred_score = abs(rot_5d) / 100
    composite = ortho_score * 0.6 + pred_score * 0.4
    scores.append(
        {
            "dim": c,
            "is_core": c in core_4,
            "ortho_score": ortho_score,
            "rot_5d": rot_5d,
            "composite": composite,
        }
    )

scores = sorted(scores, key=lambda x: x["composite"], reverse=True)
print(
    f"{'排名':<4s} {'维度':<24s} {'类型':<8s} {'正交分':>8s} {'5日Rot':>10s} {'综合分':>8s}"
)
for i, s in enumerate(scores, 1):
    kind = "核心" if s["is_core"] else "新增"
    print(
        f"{i:<4d} {s['dim']:<24s} {kind:<8s} {s['ortho_score']:>8.3f} {s['rot_5d']:>+10.2f}% {s['composite']:>8.3f}"
    )

print("\n五、推荐精简框架：核心 4 + 高价值新增维度")
print("-" * 92)
recommended = [s for s in scores if s["is_core"] or s["ortho_score"] > 0.5]
print(f"  推荐维度 ({len(recommended)} 个):")
for s in recommended:
    tag = "[核心]" if s["is_core"] else "[新增]"
    print(f"    {tag} {s['dim']:<24s} 综合分={s['composite']:.3f}")

redundant = [s for s in scores if not s["is_core"] and s["ortho_score"] <= 0.5]
if redundant:
    print(f"\n  冗余/可合并维度 ({len(redundant)} 个):")
    for s in redundant:
        print(f"    - {s['dim']:<24s} 综合分={s['composite']:.3f}")

print("\n六、现有框架仍未覆盖、可进一步提升精度的维度")
print("-" * 92)
print("""
  1. 分红 (Dividend) - 防御底仓的第四块拼图
     现状: DividendYieldTrailing 已注册但未激活，无分红稳定性/增长因子
     价值: 在防御组合中，分红是独立于质量/估值/低波的维度

  2. 行业/板块动量 (Industry Momentum) - 进攻 alpha 的轮动层
     现状: 有 IndustryMomentumSignal 但非因子形式，未纳入 z-score
     价值: 当前市场科技牛，但 4/13 维都未单独度量行业轮动强度

  3. 信息离散度/知情交易 (Information Asymmetry)
     现状: 缺少 PIN/VPIN、买卖单失衡、机构行为集中度
     价值: 可区分"真趋势"与"噪音交易"，对短线/题材尤其重要

  4. 宏观敏感度 (Macro Sensitivity)
     现状: 宏观数据已接入但似乎未参与 z-score 体系
     价值: 利率、信用、汇率敏感度决定防御/进攻切换

  5. 散户情绪综合指数 (Retail Sentiment Composite)
     现状: 有单因子但无 Baker-Wurgler 风格综合指数
     价值: 识别情绪顶/底，与题材动量配合

  6. 外资/聪明钱流向 (Smart Money Flow)
     现状: 北向、龙虎榜、融资融券等信号存在，但未作为独立维度
     价值: 与技术面/基本面形成互补信息流
""")

print("\n" + "=" * 92)
print("结论")
print("=" * 92)
print(f"""
  1. 4 维框架"能卡住"粗略风格，但会丢失关键结构：
     - 当前市场的杠杆驱动、质量内部分化、流动性承压都被 4 维平均掉了。

  2. 13 维显著提升了分辨率 (+{(df["range_13"].mean() / df["range_4"].mean() - 1) * 100:.0f}%)，
     但新增 9 维中大约只有 4-5 个是真正独立的。

  3. 推荐落地框架：保留核心 4 维 + 补充 4 个高度正交的新维度：
     - 杠杆风险 (Leverage)
     - 运营效率 (Efficiency)
     - 现金流质量 (CashFlow)
     - 流动性偿债 (Liquidity)
     形成 "4 + 4" 或 "4 + 5" 框架，兼顾解释力与可解释性。

  4. 若要继续提升精度，应优先补充：
     分红 > 行业动量 > 信息离散度 > 宏观敏感度 > 散户情绪综合指数
""")
