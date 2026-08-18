#!/usr/bin/env python3
"""全品类综合评估 — 对所有 17+ 大类生成 Z-score + 排名分析.

数据来源: V6 框架输出 CSV
方法:
  1. 每组内使用 Z-score 标准化各维度
  2. 品类专属权重汇总总分
  3. 生成单个品类报告和全局总览

用法:
  uv run python3 scripts/all_category_evaluate.py --input output/framework_eval_v6_20260702_1539.csv

输出:
  output/all_cat_eval_{ts}.csv
  output/all_cat_eval_report_{ts}.md
"""

from __future__ import annotations

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUTPUT_DIR = os.path.join(ROOT, "output")


BROAD_CATEGORY_LABELS: dict[str, str] = {
    "宽基A股": "Beta工具-宽基A股",
    "宽基-科创板": "Beta工具-宽基科创板",
    "宽基-创业板": "Beta工具-宽基科创板",
    "策略-红利": "策略增强-红利",
    "策略-SmartBeta": "策略增强-SmartBeta",
    "跨境": "跨境-综合",
    "商品": "另类-商品",
    "债券": "另类-债券",
    "REITs": "另类-REITs",
    "主题-科技": "主题-科技",
    "主题-宏观": "主题-宏观",
    "主动-股混": "主动管理-股混",
    "主动-混合": "主动管理-灵活配置",
    "主动-增强": "主动管理-指数增强",
    "主动-QDII": "主动管理-QDII",
    "主动-FOF": "主动管理-FOF",
    "其他": "其他",
}

CAT_ORDER = [
    ("Beta工具-宽基A股", "宽基A股"),
    ("Beta工具-宽基科创板", "宽基-科创板"),
    ("Beta工具-宽基科创板", "宽基-创业板"),
    ("策略增强-红利", "策略-红利"),
    ("策略增强-SmartBeta", "策略-SmartBeta"),
    ("跨境-综合", "跨境"),
    ("主题-科技", "主题-科技"),
    ("主题-宏观", "主题-宏观"),
    ("主动管理-股混", "主动-股混"),
    ("主动管理-灵活配置", "主动-混合"),
    ("主动管理-指数增强", "主动-增强"),
    ("主动管理-QDII", "主动-QDII"),
    ("主动管理-FOF", "主动-FOF"),
    ("另类-债券", "债券"),
    ("另类-商品", "商品"),
    ("另类-REITs", "REITs"),
    ("其他", "其他"),
]

CAT_WEIGHTS: dict[str, list[float]] = {
    "宽基A股": [0.25, 0.20, 0.25, 0.10, 0.10, 0.10],
    "宽基-科创板": [0.30, 0.20, 0.20, 0.10, 0.10, 0.10],
    "宽基-创业板": [0.30, 0.20, 0.20, 0.10, 0.10, 0.10],
    "策略-红利": [0.25, 0.25, 0.20, 0.10, 0.10, 0.10],
    "策略-SmartBeta": [0.25, 0.20, 0.20, 0.10, 0.15, 0.10],
    "跨境": [0.25, 0.15, 0.20, 0.05, 0.25, 0.10],
    "商品": [0.30, 0.10, 0.30, 0.05, 0.10, 0.15],
    "债券": [0.35, 0.15, 0.25, 0.05, 0.10, 0.10],
    "REITs": [0.30, 0.20, 0.20, 0.05, 0.15, 0.10],
    "主题-科技": [0.30, 0.20, 0.20, 0.10, 0.10, 0.10],
    "主题-宏观": [0.25, 0.20, 0.20, 0.10, 0.15, 0.10],
    "主动-股混": [0.30, 0.25, 0.10, 0.05, 0.20, 0.10],
    "主动-混合": [0.30, 0.25, 0.10, 0.05, 0.20, 0.10],
    "主动-增强": [0.30, 0.20, 0.15, 0.10, 0.15, 0.10],
    "主动-QDII": [0.25, 0.15, 0.15, 0.05, 0.30, 0.10],
    "主动-FOF": [0.25, 0.20, 0.15, 0.05, 0.25, 0.10],
    "其他": [0.25, 0.20, 0.20, 0.10, 0.15, 0.10],
}

DIM_NAMES = ["sharpe", "calmar", "fee", "vol", "excess", "liq"]
DEFAULT_WEIGHT = [0.25, 0.20, 0.20, 0.10, 0.15, 0.10]


def _zscore(s: pd.Series) -> pd.Series:
    mu, std = s.mean(), s.std()
    if std < 1e-8:
        return pd.Series(np.where(s.notna(), 50.0, 0.0), index=s.index)
    return ((s - mu) / std * 10 + 50).clip(0, 100)


def _invert(s: pd.Series) -> pd.Series:
    return -s


def evaluate_one_broad_category(df: pd.DataFrame, broad_cat: str) -> pd.DataFrame:
    sub = df[df["broad_category"] == broad_cat].copy()
    if len(sub) == 0:
        return pd.DataFrame()
    w = CAT_WEIGHTS.get(broad_cat, DEFAULT_WEIGHT)
    sub["label"] = BROAD_CATEGORY_LABELS.get(broad_cat, broad_cat)
    for col in ["sharpe_ratio", "calmar_ratio", "excess_return"]:
        if col not in sub.columns:
            sub[col] = np.nan
    sub["_sharpe"] = sub["sharpe_ratio"].fillna(0)
    sub["_calmar"] = sub["calmar_ratio"].fillna(0)
    sub["_fee"] = _invert(sub["total_fee"].fillna(0.5))
    sub["_vol"] = _invert(sub["vol_ann"].fillna(1.0) * 100)
    sub["_excess"] = sub["excess_return"].fillna(0)
    med_liq = sub["adv_wan"].median() if len(sub) > 1 else 0
    sub["_liq"] = sub["adv_wan"].fillna(med_liq)
    for dim in DIM_NAMES:
        sub[f"z_{dim}"] = _zscore(sub[f"_{dim}"])
    sub["z_total"] = sum(sub[f"z_{dim}"] * wgt for dim, wgt in zip(DIM_NAMES, w, strict=False))
    sub["z_rank"] = sub["z_total"].rank(ascending=False, method="min").astype(int)
    return sub.sort_values("z_rank").reset_index(drop=True)


def fmt_code(code) -> str:
    return str(code).zfill(6)


def generate_all_report(results: dict[str, pd.DataFrame], v6_df: pd.DataFrame) -> str:
    lines = [
        "# 全品类 ETF/基金 综合评估报告",
        "",
        "> 方法: 品类内 Z-score 标准化 + 专属权重汇总",
        f"> 数据源: V6 框架输出 ({len(v6_df)} 只基金)",
        f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "---",
        "",
        "## 总览",
        "",
    ]
    total = 0
    lines.append("| 品类标签 | 大类 | 基金数 | 子类数 |")
    lines.append("|----------|------|--------|--------|")
    for label, bc in CAT_ORDER:
        sub = v6_df[v6_df["broad_category"] == bc]
        if len(sub) == 0:
            continue
        n_sub = sub["category"].nunique()
        lines.append(f"| {label} | {bc} | {len(sub)}只 | {n_sub} |")
        total += len(sub)
    lines.append(f"| **合计** | | **{total}只** | |")
    lines.append("")

    lines.append("---\n")
    lines.append("## 各品类深度分析\n")

    for label, bc in CAT_ORDER:
        if bc not in results or len(results[bc]) == 0:
            continue
        cat_df = results[bc]
        subcats = cat_df["category"].unique()
        lines.append(f"### {label} ({len(cat_df)}只, {len(subcats)}个子类)\n")

        lines.append("**子类分布**:")
        for sc in sorted(subcats):
            sc_df = cat_df[cat_df["category"] == sc]
            sc_top = sc_df.sort_values("z_rank").iloc[0]
            lines.append(
                f"- {sc}: {len(sc_df)}只 → Top: {sc_top['name']}({sc_top['z_total']:.1f}分)"
            )
        lines.append("")

        top5 = cat_df.head(5)
        lines.append(f"**Top {min(5, len(cat_df))} 排名**:\n")
        hdr = "| 排名 | 代码 | 名称 | 总分 | Sharpe | Calmar | 费率% | 波动% | 超额% | 日均万 | V6参考 |"
        lines.append(hdr)
        lines.append(
            "|------|------|------|------|--------|--------|-------|-------|-------|-------|--------|"
        )
        for _, r in top5.iterrows():
            c = fmt_code(r["code"])
            sr = (
                f"{r['sharpe_ratio']:.2f}"
                if pd.notna(r.get("sharpe_ratio")) and r.get("sharpe_ratio") != 0
                else "—"
            )
            cr = (
                f"{r['calmar_ratio']:.2f}"
                if pd.notna(r.get("calmar_ratio")) and r.get("calmar_ratio") != 0
                else "—"
            )
            vp = f"{r['vol_ann'] * 100:.1f}" if pd.notna(r.get("vol_ann")) else "—"
            ad = int(r["adv_wan"]) if pd.notna(r["adv_wan"]) else 0
            lines.append(
                f"| {r['z_rank']} | {c} | {r['name']} | {r['z_total']:.1f} | {sr} | {cr} | "
                f"{r['total_fee']:.2f} | {vp} | {r['excess_return']:.2f} | {ad:,} | {r['total_score']:.0f} |"
            )
        lines.append("")

        lines.append("**子类 Top3**:")
        for sc in sorted(subcats):
            sc_df = cat_df[cat_df["category"] == sc].sort_values("z_rank")
            if len(sc_df) < 3:
                continue
            lines.append(f"- {sc} ({len(sc_df)}只):")
            for _, r in sc_df.head(3).iterrows():
                c = fmt_code(r["code"])
                lines.append(
                    f"  - **{r['z_rank']}. {c} {r['name']}** "
                    f"({r['z_total']:.1f}分, Sharpe={r['sharpe_ratio']:.2f}, 费={r['total_fee']:.2f}%)"
                )
        lines.append("")

    lines.append("---\n")
    lines.append("## 方法说明\n")
    lines.append("### Z-score 标准化\n")
    lines.append("每个品类使用独立的权重体系，维度包括：\n")
    lines.append("| 维度 | 说明 |")
    lines.append("|------|------|")
    lines.append("| Sharpe Ratio | 收益质量 (年化收益/年化波动) |")
    lines.append("| Calmar Ratio | 风险安全 (累计收益/最大回撤) |")
    lines.append("| 费率(逆) | 越低越好 (Z-score 取反) |")
    lines.append("| 波动率(逆) | 越低越好 (Z-score 取反) |")
    lines.append("| 超额收益 | 相对基准超额 |")
    lines.append("| 流动性 | 日均成交额 (万元) |")
    lines.append("")
    lines.append("Z-score 缩放到 0-100 (均值为50)。")
    lines.append("总分是维度加权和，非 V6 评分的替代品，而是同一数据的另一视角。\n")
    lines.append(
        f"- V6 框架: {len(v6_df)}只, {v6_df['broad_category'].nunique()}个大类, {v6_df['category'].nunique()}个子类"
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    import argparse
    import glob

    parser = argparse.ArgumentParser(description="全品类基金/ETF 综合评估")
    parser.add_argument("--input", type=str, default=None)
    args = parser.parse_args()

    v6_files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "framework_eval_v6_*.csv")))
    if args.input and os.path.exists(args.input):
        input_path = args.input
    elif v6_files:
        input_path = v6_files[-1]
    else:
        print("错误: 找不到 V6 CSV。请先运行 V6。")
        return 1
    print(f">> 加载 V6 数据: {input_path}")
    df = pd.read_csv(input_path)
    print(f"   共 {len(df)} 只基金, {df['broad_category'].nunique()} 大类")

    print(">> 逐品类 Z-score 评估...")
    results: dict[str, pd.DataFrame] = {}
    for bc in sorted(df["broad_category"].unique()):
        r = evaluate_one_broad_category(df, bc)
        if len(r) > 0:
            results[bc] = r
            print(f"   {BROAD_CATEGORY_LABELS.get(bc, bc):20s}: {len(r)}只")

    all_rows = []
    for bc, r in results.items():
        all_rows.append(r)
    all_flat = pd.concat(all_rows, ignore_index=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    csv_path = os.path.join(OUTPUT_DIR, f"all_cat_eval_{ts}.csv")
    out_cols = [
        "code",
        "name",
        "broad_category",
        "category",
        "label",
        "z_rank",
        "z_total",
        "z_sharpe",
        "z_calmar",
        "z_fee",
        "z_vol",
        "z_excess",
        "z_liq",
        "sharpe_ratio",
        "calmar_ratio",
        "total_fee",
        "vol_ann",
        "max_dd",
        "excess_return",
        "adv_wan",
        "weighted_return",
        "total_score",
        "category_rank",
    ]
    available = [c for c in out_cols if c in all_flat.columns]
    all_flat[available].to_csv(csv_path, index=False)
    print(f"   CSV -> {csv_path}")

    report = generate_all_report(results, df)
    report_path = os.path.join(OUTPUT_DIR, f"all_cat_eval_report_{ts}.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"   报告 -> {report_path}")

    print("\n>> 各品类 Top3 摘要\n")
    for label, bc in CAT_ORDER:
        if bc not in results or len(results[bc]) == 0:
            continue
        cat_df = results[bc]
        print(f"  **{label}** ({len(cat_df)}只)")
        for _, r in cat_df.head(3).iterrows():
            c = fmt_code(r["code"])
            print(
                f"    {r['z_rank']}. {c} {r['name']}  {r['z_total']:.1f}分  Sharpe={r['sharpe_ratio']:.2f}  费={r['total_fee']:.2f}%"
            )
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
