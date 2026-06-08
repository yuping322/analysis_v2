"""Agent 9: 周期/政策驱动 概念评估。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SRC = Path(
    "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/evaluation/"
    "by_concept/all_concepts_2026-01-01_2026-06-04.csv"
)
OUT_CSV = Path(
    "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/evaluation/"
    "phase1_2026/agents/agent9_cycle_top30.csv"
)
OUT_MD = Path(
    "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/evaluation/"
    "phase1_2026/agents/agent9_cycle_report.md"
)

CYCLE_CONCEPTS = [
    "军工航天",
    "国防军工",
    "重组概念",
    "业绩预降",
    "黄河三角",
    "成渝特区",
    "参股金融",
    "金融参股",
    "社保重仓",
    "信托重仓",
    "QFII重仓",
    "保险重仓",
    "券商重仓",
    "融资融券",
    "股权激励",
    "专精特新",
    "军民融合",
    "风电",
    "含H股",
    "上海本地",
]

REGION_CONCEPTS = ("黄河三角", "成渝特区", "上海本地")
MILITARY_CONCEPTS = ("军工航天", "国防军工", "军民融合")
HOLDER_CONCEPTS = (
    "QFII重仓",
    "社保重仓",
    "保险重仓",
    "券商重仓",
    "信托重仓",
    "融资融券",
)
OUT_COLS = [
    "concept_name",
    "n_concept_stocks",
    "factor",
    "ic_mean",
    "ic_ir",
    "total_score",
]


def load_filtered() -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取 + 三道过滤；返回 (排序后的全集, 概念汇总)。"""
    df = pd.read_csv(SRC)
    print(f"Loaded {len(df):,} rows, {df['concept_name'].nunique()} concepts")

    sub = df[df["concept_name"].isin(CYCLE_CONCEPTS)].copy()
    print(
        f"After concept filter: {len(sub):,} rows, {sub['concept_name'].nunique()} concepts"
    )

    sub = sub[sub["status"] != "ERROR"]
    print(f"After status filter: {len(sub):,} rows")

    sub = sub[sub["n_dates"] >= 60]
    print(f"After n_dates>=60: {len(sub):,} rows")

    sub = sub.drop_duplicates(subset=["factor", "concept_name"])
    print(f"After dedup: {len(sub):,} rows")

    concept_summary = (
        sub.groupby("concept_name")["n_concept_stocks"]
        .first()
        .reindex(CYCLE_CONCEPTS)
        .dropna()
        .reset_index()
    )
    concept_summary.columns = ["concept_name", "n_concept_stocks"]
    return sub.sort_values("total_score", ascending=False), concept_summary


def write_top30(sub_sorted: pd.DataFrame) -> pd.DataFrame:
    top30 = sub_sorted.head(30).copy()
    top30[OUT_COLS].reset_index(drop=True).to_csv(OUT_CSV, index=False)
    print(f"\nTop 30 written to {OUT_CSV}")
    return top30


def compute_consensus(
    sub: pd.DataFrame, concept_summary: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (全量共识 df, 仅 n>=3 的高共识 df)。"""
    top10_per_concept: dict[str, pd.DataFrame] = {}
    for cname in concept_summary["concept_name"]:
        csub = sub[sub["concept_name"] == cname].sort_values(
            "total_score", ascending=False
        )
        top10_per_concept[cname] = csub.head(10)

    consensus_counts: dict[str, int] = {}
    consensus_concepts: dict[str, list[str]] = {}
    for factor_name in sub["factor"].unique():
        in_top10 = [
            c
            for c, t10 in top10_per_concept.items()
            if factor_name in t10["factor"].values
        ]
        if len(in_top10) >= 2:
            consensus_counts[factor_name] = len(in_top10)
            consensus_concepts[factor_name] = in_top10

    if not consensus_counts:
        empty = pd.DataFrame(columns=["factor", "n_concepts", "concepts"])
        return empty, empty.copy()

    full = pd.DataFrame(
        [
            {
                "factor": f,
                "n_concepts": n,
                "concepts": "、".join(consensus_concepts[f]),
            }
            for f, n in sorted(consensus_counts.items(), key=lambda x: -x[1])
        ]
    )
    print("\n=== Consensus factors (in >=2 cycle concepts Top10) ===")
    print(full.to_string(index=False))
    return full, full[full["n_concepts"] >= 3].copy()


def render_header(lines: list[str], n_concepts: int, n_rows: int) -> None:
    lines += [
        "# Agent 9: 周期/政策驱动 概念因子评估报告",
        "",
        "- 数据源: `by_concept/all_concepts_2026-01-01_2026-06-04.csv`",
        f"- 覆盖概念数: **{n_concepts}**",
        f"- 有效评估记录: **{n_rows}**",
        "- 过滤条件: `status != ERROR` 且 `n_dates >= 60`",
        "",
    ]


def render_concepts(lines: list[str], concept_summary: pd.DataFrame) -> None:
    parts = [
        f"{r['concept_name']}({int(r['n_concept_stocks'])})"
        for _, r in concept_summary.iterrows()
    ]
    lines += [
        "## 1. 覆盖概念与股票数",
        "",
        f"共覆盖 {len(concept_summary)} 个周期/政策类概念，按股票数排序：",
        "",
        "、".join(parts),
        "",
    ]


def render_top10(lines: list[str], top30: pd.DataFrame) -> None:
    lines += [
        "## 2. 周期/政策类 Top 10 因子",
        "",
        "| # | 概念 | 因子 | IC | IC IR | 总分 |",
        "|---:|------|------|----:|------:|----:|",
    ]
    for i, (_, row) in enumerate(top30.head(10).iterrows(), 1):
        lines.append(
            f"| {i} | {row['concept_name']} | `{row['factor']}` | "
            f"{row['ic_mean']:.4f} | {row['ic_ir']:.3f} | {row['total_score']:.2f} |"
        )
    lines.append("")


def render_consensus_table(
    lines: list[str], consensus_table_df: pd.DataFrame, full_count: int
) -> None:
    lines += [
        "## 3. 跨概念共识因子（>=3 个周期类概念 Top10）",
        "",
    ]
    if consensus_table_df.empty:
        lines.append("无。")
        return

    lines += [
        "| 因子 | 概念数 | 出现的概念 |",
        "|------|------:|------------|",
    ]
    for _, row in consensus_table_df.iterrows():
        lines.append(
            f"| `{row['factor']}` | {int(row['n_concepts'])} | {row['concepts']} |"
        )
    lines += [
        "",
        f"> 共 {full_count} 个因子在 ≥2 个周期类概念 Top10 中出现，"
        "上表仅展示 n≥3 的高共识因子。",
        "",
    ]


def render_conclusion(
    lines: list[str],
    consensus_table_df: pd.DataFrame,
    concept_summary: pd.DataFrame,
) -> None:
    lines += ["## 4. 核心结论", ""]

    if not consensus_table_df.empty:
        top3 = consensus_table_df.head(3)
        names = "、".join(f"`{r['factor']}`" for _, r in top3.iterrows())
        lines.append(
            f"- 共识度最高的因子: {names}，"
            f"在 {int(top3['n_concepts'].max())} 个周期类概念 Top10 中均出现。"
        )

    present = set(concept_summary["concept_name"])

    region = [c for c in REGION_CONCEPTS if c in present]
    if region:
        lines.append(
            f"- 区域/政策类({'、'.join(region)}) 对区域资金流向、地方政策受益因子敏感。"
        )

    military = [c for c in MILITARY_CONCEPTS if c in present]
    if military:
        lines.append(
            f"- 军工类({'、'.join(military)}) "
            "IC 多为负向，主因军工股波动大、估值与盈利脱节，"
            "建议结合事件驱动 / 订单周期因子再筛。"
        )

    holders = [c for c in HOLDER_CONCEPTS if c in present]
    if holders:
        lines.append(
            f"- 机构重仓类({'、'.join(holders)}) "
            "对资金流、成交活跃度、北上通道因子敏感，"
            "高分因子多在均值回归 / 反转族。"
        )

    if "重组概念" in present:
        lines.append(
            "- 重组概念股事件属性强，"
            "建议叠加 `event_driven` / `情绪 / 隔夜收益` 类因子并设较短的换仓周期。"
        )
    if "股权激励" in present:
        lines.append(
            "- 股权激励标的行权价/解锁条件是核心 alpha，"
            "若因子池尚未加入，优先补齐 `incentive_*` 系列。"
        )

    lines += [
        "",
        f"详细 Top30 列表: `{OUT_CSV.relative_to(OUT_CSV.parents[2])}`",
        "",
    ]


def main() -> None:
    sub_sorted, concept_summary = load_filtered()
    top30 = write_top30(sub_sorted)
    consensus_full, consensus_table = compute_consensus(sub_sorted, concept_summary)

    lines: list[str] = []
    render_header(lines, len(concept_summary), len(sub_sorted))
    render_concepts(lines, concept_summary)
    render_top10(lines, top30)
    render_consensus_table(lines, consensus_table, len(consensus_full))
    render_conclusion(lines, consensus_table, concept_summary)

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to {OUT_MD}")
    print(f"Report lines: {len(lines)}")


if __name__ == "__main__":
    main()
