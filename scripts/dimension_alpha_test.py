#!/usr/bin/env python3
"""
维度 alpha 能力测试 — 评估每个维度是否真的能拿到超额收益
分析三个核心问题:
  1. 每个维度的 alpha 能力 (hit rate, mean excess, sharpe, win/loss ratio)
  2. 每个维度在不同时间周期下的稳定性
  3. 综合判断维度是否够用
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CORE_4 = ["防御底仓(Defense)", "进攻Alpha(Alpha)", "小盘SMB(SMB)", "短线题材(Theme)"]
NEW_9 = [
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
ALL_13 = CORE_4 + NEW_9
RECOMMENDED_8 = [*CORE_4, "杠杆风险(Leverage)", "运营效率(Efficiency)", "现金流质量(CashFlow)", "流动性偿债(Liquidity)"]


def load_merged() -> pd.DataFrame:
    df4 = pd.read_csv(
        "data_cache/temp/evaluation/market_analysis/market_analysis_summary.csv"
    )
    df8 = pd.read_csv(
        "data_cache/temp/evaluation/market_analysis_8w/market_analysis_summary.csv"
    )
    return (
        pd.concat([df4, df8])
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )


def part1_per_dim_alpha(df: pd.DataFrame) -> pd.DataFrame:
    """Part 1: 每个维度的 alpha 能力"""
    print("=" * 95)
    print("PART 1 — 每个维度的 alpha 能力")
    print("=" * 95)
    print("\n  方法: rotation_excess 是该维度 Top10% 股票相对全市场的超额收益")
    print(
        "  评估指标: hit_rate(胜率), mean_excess(均值), sharpe(夏普), profit_factor(盈亏比)"
    )

    rows = []
    for dim in ALL_13:
        rot_col = f"rotation_{dim}_excess"
        if rot_col not in df.columns:
            continue
        r = df[rot_col].dropna()
        if len(r) < 5:
            continue
        hit_rate = (r > 0).mean()
        mean_excess = r.mean()
        std_excess = r.std()
        sharpe = mean_excess / std_excess if std_excess > 0 else 0
        profit_factor = (
            r[r > 0].sum() / abs(r[r < 0].sum()) if (r < 0).any() else np.inf
        )
        max_excess = r.max()
        max_loss = r.min()
        rows.append(
            {
                "维度": dim,
                "类型": "核心" if dim in CORE_4 else "新增",
                "保留": "✅" if dim in RECOMMENDED_8 else "—",
                "天数": len(r),
                "胜率": hit_rate,
                "均值超额%": mean_excess,
                "波动%": std_excess,
                "夏普": sharpe,
                "盈亏比": profit_factor,
                "最大赚%": max_excess,
                "最大亏%": max_loss,
            }
        )
    res = pd.DataFrame(rows).sort_values("夏普", ascending=False)
    print(
        f"\n  {'维度':<24s} {'类型':<4s} {'保留':<4s} {'胜率':>6s} {'均值%':>8s} {'夏普':>7s} {'盈亏比':>7s} {'最大赚%':>9s} {'最大亏%':>9s}"
    )
    print("  " + "-" * 92)
    for _, r in res.iterrows():
        pf = f"{r['盈亏比']:.2f}" if r["盈亏比"] != np.inf else "∞"
        print(
            f"  {r['维度']:<24s} {r['类型']:<4s} {r['保留']:<4s} {r['胜率']:>5.1%} "
            f"{r['均值超额%']:>+7.3f} {r['夏普']:>+6.2f} {pf:>7s} {r['最大赚%']:>+8.2f} {r['最大亏%']:>+8.2f}"
        )
    print("\n  解读:")
    print("  - 胜率 > 60%: 该维度多数时间有 alpha")
    print("  - 夏普 > 0.5: 风险调整后收益稳定")
    print("  - 盈亏比 > 1.5: 赚的比亏的多, 风报比合理")
    return res


def part2_cross_timeframe(df: pd.DataFrame) -> pd.DataFrame:
    """Part 2: 每个维度在不同时间周期下的稳定性"""
    print("\n" + "=" * 95)
    print("PART 2 — 每个维度在不同时间周期下的稳定性")
    print("=" * 95)
    print(
        "\n  方法: 在 40 日窗口内, 用不同长度的滚动窗口 (5d/10d/20d) 计算超额收益均值"
    )
    print("  如果短周期和长周期结果方向一致, 表明该维度在多周期都有效")

    windows = [5, 10, 20]
    rows = []
    for dim in ALL_13:
        rot_col = f"rotation_{dim}_excess"
        if rot_col not in df.columns:
            continue
        r = df[rot_col].dropna().reset_index(drop=True)
        if len(r) < 20:
            continue
        result = {"维度": dim, "类型": "核心" if dim in CORE_4 else "新增"}
        for w in windows:
            roll_mean = r.rolling(w).mean().dropna()
            result[f"{w}d_均值%"] = roll_mean.mean()
            result[f"{w}d_胜率"] = (roll_mean > 0).mean()
            result[f"{w}d_波动"] = roll_mean.std()
        # 跨周期一致性: 三个窗口的均值符号是否一致
        signs = [np.sign(result[f"{w}d_均值%"]) for w in windows]
        result["周期一致"] = (
            "✅"
            if len(set(signs)) == 1
            else ("⚠️" if signs.count(1) == 2 or signs.count(-1) == 2 else "❌")
        )
        result["保留"] = "✅" if dim in RECOMMENDED_8 else "—"
        rows.append(result)

    res = pd.DataFrame(rows)
    print(
        f"\n  {'维度':<24s} {'5d均值':>8s} {'5d胜率':>7s} {'10d均值':>9s} {'10d胜率':>8s} {'20d均值':>9s} {'20d胜率':>8s} {'一致':>5s}"
    )
    print("  " + "-" * 95)
    for _, r in res.iterrows():
        print(
            f"  {r['维度']:<24s} "
            f"{r['5d_均值%']:>+7.3f} {r['5d_胜率']:>6.1%} "
            f"{r['10d_均值%']:>+8.3f} {r['10d_胜率']:>7.1%} "
            f"{r['20d_均值%']:>+8.3f} {r['20d_胜率']:>7.1%} "
            f"{r['周期一致']:>5s}"
        )
    print("\n  解读:")
    print("  - 周期一致 ✅: 三个周期方向一致, 维度稳健")
    print("  - 周期一致 ⚠️: 两个周期一致, 中等稳健")
    print("  - 周期一致 ❌: 三个周期互相打架, 维度不稳定, 不建议使用")
    return res


def part3_dimension_coverage(
    df: pd.DataFrame, alpha_res: pd.DataFrame, tf_res: pd.DataFrame
) -> None:
    """Part 3: 是否还需要更多维度"""
    print("\n" + "=" * 95)
    print("PART 3 — 是否还需要更多维度")
    print("=" * 95)

    # 已实现: 13 维
    # 待补: 6 个潜在维度 (来自之前的分析)
    missing_dims = [
        (
            "分红(Dividend)",
            "P1",
            "防御底仓的第四块拼图",
            "DividendYieldTrailing 已注册未激活",
        ),
        (
            "行业轮动动量(IndustryMomentum)",
            "P2",
            "当前科技牛的核心解释维度",
            "IndustryMomentumSignal 有但非 z-score 因子",
        ),
        ("信息离散度(知情交易)", "P3", "区分真趋势与噪音", "缺 PIN/VPIN/委托不平衡"),
        ("宏观敏感度(Macro)", "P4", "防御/进攻切换", "宏观数据已接入但未参与 z-score"),
        (
            "散户情绪综合指数(Sentiment)",
            "P5",
            "识别情绪顶底",
            "缺 Baker-Wurgler 风格综合指数",
        ),
        (
            "外资/聪明钱流向(SmartMoney)",
            "P6",
            "互补信息流",
            "北向/龙虎榜信号未独立成维度",
        ),
    ]

    # 分析已实现维度的"盲点"
    # 1. 看哪些维度在不同市况下表现差异大
    print("\n  已实现 13 维的覆盖盲点:")
    regime_groups = {
        "BULL": df[df["regime_roc20_trend"].isin(["STRONG_BULL", "BULL"])],
        "BEAR": df[df["regime_roc20_trend"].isin(["STRONG_BEAR", "BEAR"])],
        "SIDEWAYS": df[df["regime_roc20_trend"] == "SIDEWAYS"],
    }
    print("\n  各市况下维度表现 (近 20 日 mean excess %):")
    print(
        f"  {'维度':<24s} {'BULL':>10s} {'BEAR':>10s} {'SIDEWAYS':>10s} {'差异':>10s}"
    )
    print("  " + "-" * 70)
    for dim in ALL_13:
        rot_col = f"rotation_{dim}_excess"
        if rot_col not in df.columns:
            continue
        bull_v = (
            regime_groups["BULL"][rot_col].tail(20).mean()
            if len(regime_groups["BULL"]) > 0
            else 0
        )
        bear_v = (
            regime_groups["BEAR"][rot_col].tail(20).mean()
            if len(regime_groups["BEAR"]) > 0
            else 0
        )
        side_v = (
            regime_groups["SIDEWAYS"][rot_col].tail(20).mean()
            if len(regime_groups["SIDEWAYS"]) > 0
            else 0
        )
        diff = max(bull_v, bear_v, side_v) - min(bull_v, bear_v, side_v)
        flag = "🔴" if diff > 0.5 else ("🟡" if diff > 0.2 else "🟢")
        print(
            f"  {dim:<24s} {bull_v:>+9.3f} {bear_v:>+9.3f} {side_v:>+9.3f} {diff:>9.3f} {flag}"
        )
    print("\n  解读: 🔴 差异 > 0.5 = 维度在市况切换时反应剧烈, 需配合宏观/情绪维度")
    print("         🟡 差异 0.2-0.5 = 中度差异, 单独使用风险可控")
    print("         🟢 差异 < 0.2 = 跨市况稳定, 维度本身已具备防御性")

    print("\n\n  缺失的 6 个潜在维度及优先级:")
    print(f"  {'优先级':<6s} {'维度':<28s} {'价值':<30s} {'现状':<25s}")
    print("  " + "-" * 95)
    for name, prio, value, status in missing_dims:
        print(f"  {prio:<6s} {name:<28s} {value:<30s} {status:<25s}")


def main():
    df = load_merged()
    print(
        f"\n  数据窗口: {df['date'].iloc[0]} → {df['date'].iloc[-1]} ({len(df)} 交易日)"
    )
    print(f"  市况分布: {df['regime_roc20_trend'].value_counts().to_dict()}")

    alpha_res = part1_per_dim_alpha(df)
    tf_res = part2_cross_timeframe(df)
    part3_dimension_coverage(df, alpha_res, tf_res)

    # 输出 CSV 给后续分析
    alpha_res.to_csv(
        "data_cache/temp/evaluation/market_analysis/per_dim_alpha.csv", index=False
    )
    tf_res.to_csv(
        "data_cache/temp/evaluation/market_analysis/per_dim_timeframe.csv", index=False
    )
    print("\n  数据已导出:")
    print("  - data_cache/temp/evaluation/market_analysis/per_dim_alpha.csv")
    print("  - data_cache/temp/evaluation/market_analysis/per_dim_timeframe.csv")


if __name__ == "__main__":
    main()
