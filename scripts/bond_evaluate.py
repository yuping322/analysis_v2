#!/usr/bin/env python3
"""债券/固收 ETF 专项评估 — Z-score 标准化 + 品类内真实质量排名.

方法:
  1. 从 V6 输出 CSV 读取已计算的 Sharpe/Calmar/fee/vol_ann 等指标
  2. 将同质化的小品类合并成 5 个大类（利率债、信用债、科创债、30年国债、主动纯债）
  3. 每个大类内用 Z-score 标准化各维度，避免排名聚合的小样本噪声
  4. 用债券专属权重计算总分
  5. 输出详细 CSV + Markdown 报告

用法:
  uv run python3 scripts/bond_evaluate.py [--input V6_CSV]

输出:
  output/bond_eval_{ts}.csv
  output/bond_eval_report_{ts}.md
"""

from __future__ import annotations

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ── 路径 ──
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OUTPUT_DIR = os.path.join(ROOT, "output")
DEFAULT_INPUT = os.path.join(OUTPUT_DIR, "framework_eval_v6_20260702_1539.csv")


# =============================================================================
# 1. 债券品类合并规则
# =============================================================================

BOND_GROUP_MAP: dict[str, str] = {
    "国债ETF": "利率债ETF",
    "国开债ETF": "利率债ETF",
    "政金债ETF": "利率债ETF",
    "信用债ETF": "信用债ETF",
    "公司债ETF": "信用债ETF",
    "科创债ETF": "科创债ETF",
    "30年国债ETF": "30年国债ETF",
    "主动纯债基金": "主动纯债",
}

GROUP_ORDER = ["利率债ETF", "信用债ETF", "科创债ETF", "30年国债ETF", "主动纯债"]
GROUP_DESC = {
    "利率债ETF": "国债/国开债/政金债 — 低风险, 费率先行",
    "信用债ETF": "信用债/公司债 — 适度信用风险, Sharpe 优先",
    "科创债ETF": "科创债 — 新品类, 波动略高, Sharpe 区分度高",
    "30年国债ETF": "30年期国债 — 长久期工具, 波动最大, Calmar 主导",
    "主动纯债": "主动管理纯债 — 看 Alpha, 但仅 2 只样本",
}

# ── 每组权重: [Sharpe, Calmar, Fee(inv), Vol(inv), Excess_ret, Liq] ──
GROUP_WEIGHTS: dict[str, list[float]] = {
    "利率债ETF": [0.40, 0.10, 0.25, 0.10, 0.05, 0.10],
    "信用债ETF": [0.35, 0.25, 0.20, 0.05, 0.10, 0.05],
    "科创债ETF": [0.45, 0.25, 0.15, 0.05, 0.05, 0.05],
    "30年国债ETF": [0.30, 0.40, 0.15, 0.05, 0.05, 0.05],
    "主动纯债": [0.25, 0.15, 0.10, 0.05, 0.35, 0.10],
}

DIM_NAMES = ["sharpe", "calmar", "fee", "vol", "excess", "liq"]
DIM_LABELS = {
    "sharpe": "Sharpe Ratio",
    "calmar": "Calmar Ratio",
    "fee": "费率(逆)",
    "vol": "年化波动(逆)",
    "excess": "超额收益",
    "liq": "流动性",
}


def _zscore(s: pd.Series) -> pd.Series:
    """Z-score 标准化, 缩放到 [0, 100]."""
    mu, std = s.mean(), s.std()
    if std < 1e-8:
        return pd.Series(np.where(s.notna(), 50.0, 0.0), index=s.index)
    z = (s - mu) / std
    # 缩放到 0-100
    z = z * 10 + 50
    return z.clip(0, 100)


def _invert(s: pd.Series) -> pd.Series:
    """取反 (费率/波动越低越好 → Z-score 反转)."""
    return -s


# =============================================================================
# 2. 主评估函数
# =============================================================================


def evaluate_bonds(df: pd.DataFrame) -> pd.DataFrame:
    """债券专项评估, 返回带 total_score 的 DataFrame."""
    bond = df[df["broad_category"] == "债券"].copy()
    bond["bond_group"] = bond["category"].map(BOND_GROUP_MAP)
    # 丢弃未映射的
    bond = bond.dropna(subset=["bond_group"])
    bond["code"] = bond["code"].astype(str).str.zfill(6)

    # 补齐缺失列
    for col in ["sharpe_ratio", "calmar_ratio", "excess_return", "adv_wan"]:
        if col not in bond.columns:
            bond[col] = np.nan

    rows = []
    for group in GROUP_ORDER:
        sub = bond[bond["bond_group"] == group].copy()
        if len(sub) == 0:
            continue

        # ── 原始值填充 ──
        sub["_sharpe"] = sub["sharpe_ratio"].fillna(0)
        sub["_calmar"] = sub["calmar_ratio"].fillna(0)
        sub["_fee"] = _invert(sub["total_fee"].fillna(0.50))
        sub["_vol"] = _invert(sub["vol_ann"].fillna(1.0))
        sub["_excess"] = sub["excess_return"].fillna(0)
        sub["_liq"] = sub["adv_wan"].fillna(
            sub["adv_wan"].median() if len(sub) > 1 else 0
        )

        # ── Z-score 标准化 ──
        for dim in DIM_NAMES:
            sub[f"z_{dim}"] = _zscore(sub[f"_{dim}"])

        # ── 总分 ──
        w = GROUP_WEIGHTS.get(group, [0.25] * 6)
        sub["total_score_bond"] = sum(
            sub[f"z_{dim}"] * wgt for dim, wgt in zip(DIM_NAMES, w, strict=False)
        )

        # ── 关键指标输出 ──
        for _, r in sub.iterrows():
            rows.append(
                {
                    "code": r["code"],
                    "name": r["name"],
                    "category": r["category"],
                    "bond_group": group,
                    "group_rank": 0,  # 后面再排
                    "total_score_bond": r["total_score_bond"],
                    "sharpe_ratio": r["_sharpe"],
                    "calmar_ratio": r["_calmar"],
                    "total_fee": r["total_fee"],
                    "vol_ann": r["vol_ann"] if pd.notna(r.get("vol_ann")) else 0,
                    "max_dd": r["max_dd"] if pd.notna(r.get("max_dd")) else 0,
                    "excess_return": r["_excess"],
                    "adv_wan": r["adv_wan"] if pd.notna(r.get("adv_wan")) else 0,
                    "z_sharpe": r["z_sharpe"],
                    "z_calmar": r["z_calmar"],
                    "z_fee": r["z_fee"],
                    "z_vol": r["z_vol"],
                    "z_excess": r["z_excess"],
                    "z_liq": r["z_liq"],
                    "v6_score": r["total_score"],
                    "v6_rank": int(r["category_rank"]),
                }
            )

    result = pd.DataFrame(rows)
    # 组内排名
    result["group_rank"] = (
        result.groupby("bond_group")["total_score_bond"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    return result.sort_values(["bond_group", "group_rank"]).reset_index(drop=True)



# =============================================================================
# 3. 报告生成
# =============================================================================


def generate_bond_report(df: pd.DataFrame) -> str:
    """生成 Markdown 报告."""
    lines = [
        "# 债券/固收 ETF 专项评估报告",
        "",
        "> 方法: Z-score 标准化 + 债券专属权重分配",
        "> 数据来源: V6 框架输出 + 雪球多周期业绩 + 日频收盘",
        f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "---",
        "",
        "## 分组说明",
        "",
    ]
    for g in GROUP_ORDER:
        sub = df[df["bond_group"] == g]
        if len(sub) > 0:
            lines.append(f"- **{g}** ({len(sub)}只): {GROUP_DESC.get(g, '')}")
    lines.append("")

    # 每组详细表
    lines.append("---")
    lines.append("")
    lines.append("## 各组排名详情")
    lines.append("")

    for g in GROUP_ORDER:
        sub = df[df["bond_group"] == g].sort_values("group_rank")
        if len(sub) == 0:
            continue

        lines.append(f"### {g} ({len(sub)}只)")
        lines.append("")
        lines.append(f"> {GROUP_DESC.get(g, '')}")
        lines.append("")
        lines.append(
            "| 排名 | 代码 | 名称 | 总分 | Sharpe | Calmar | 费率% | 年化波% | 最大回撤% | 超额收益 | V6参考分 |"
        )
        lines.append(
            "|------|------|------|------|--------|--------|-------|---------|----------|----------|----------|"
        )
        for _, r in sub.iterrows():
            c = str(r["code"]).zfill(6)
            lines.append(
                f"| {r['group_rank']} | {c} | {r['name']} | "
                f"{r['total_score_bond']:.1f} | "
                f"{r['sharpe_ratio']:.2f} | "
                f"{r['calmar_ratio']:.2f} | "
                f"{r['total_fee']} | "
                f"{r['vol_ann'] * 100:.2f} | "
                f"{r['max_dd'] * 100:.2f} | "
                f"{r['excess_return']:.2f} | "
                f"{r['v6_score']:.0f} |"
            )
        lines.append("")

    # 各维度权重说明
    lines.append("---")
    lines.append("")
    lines.append("## 权重体系")
    lines.append("")
    lines.append("| 组别 | Sharpe | Calmar | 费率(逆) | 波动(逆) | 超额收益 | 流动性 |")
    lines.append("|------|--------|--------|----------|----------|----------|--------|")
    for g in GROUP_ORDER:
        w = GROUP_WEIGHTS.get(g, [0] * 6)
        lines.append(
            f"| {g} | {w[0]:.0%} | {w[1]:.0%} | {w[2]:.0%} | "
            f"{w[3]:.0%} | {w[4]:.0%} | {w[5]:.0%} |"
        )
    lines.append("")
    lines.append(
        "所有维度使用 Z-score 标准化 (缩放到 0-100), 避免小样本排名的噪声问题。"
    )
    lines.append("")

    return "\n".join(lines)


# =============================================================================
# 4. 主入口
# =============================================================================


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="债券/固收 ETF 专项评估")
    parser.add_argument(
        "--input", type=str, default=DEFAULT_INPUT, help="V6 输出 CSV 路径"
    )
    args = parser.parse_args()

    input_path = args.input
    if not os.path.exists(input_path):
        # 自动找最新的
        import glob

        v6_files = sorted(
            glob.glob(os.path.join(OUTPUT_DIR, "framework_eval_v6_*.csv"))
        )
        if not v6_files:
            print("错误: 找不到 V6 输出 CSV。请先运行 V6。")
            return 1
        input_path = v6_files[-1]
        print(f"自动使用最新 V6 输出: {input_path}")

    print(f">> 加载 V6 数据: {input_path}")
    df = pd.read_csv(input_path)
    print(f"   共 {len(df)} 只基金, 债券 {len(df[df['broad_category'] == '债券'])} 只")

    print(">> 债券专项评估 (Z-score)...")
    result = evaluate_bonds(df)
    print(f"   评估完成: {len(result)} 只, {result['bond_group'].nunique()} 组")

    # CSV 输出
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    csv_path = os.path.join(OUTPUT_DIR, f"bond_eval_{ts}.csv")
    result.to_csv(csv_path, index=False)
    print(f"   CSV -> {csv_path}")

    # 报告
    report = generate_bond_report(result)
    report_path = os.path.join(OUTPUT_DIR, f"bond_eval_report_{ts}.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"   报告 -> {report_path}")

    # 各组 Top3
    print()
    print(">> 各组 Top3")
    print()
    for g in GROUP_ORDER:
        sub = result[result["bond_group"] == g].sort_values("group_rank")
        if len(sub) == 0:
            continue
        print(f"  {g} ({len(sub)}只) - Top3:")
        for _, r in sub.head(3).iterrows():
            c = str(r["code"]).zfill(6)
            print(
                f"    {int(r['group_rank'])}. {c} {r['name']}  "
                f"总分={r['total_score_bond']:.1f}  "
                f"Sharpe={r['sharpe_ratio']:.2f}  "
                f"Calmar={r['calmar_ratio']:.2f}  "
                f"费={r['total_fee']}%"
            )
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
