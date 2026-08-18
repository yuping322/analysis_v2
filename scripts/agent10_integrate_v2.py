"""Agent 10 v2: 跨维度整合与选股 (使用全部 9 个 agent 输出)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(PROJECT_ROOT))

AGENTS_DIR = PROJECT_ROOT / "data_cache/temp/evaluation/phase1_2026/agents"
OUT_DIR = PROJECT_ROOT / "data_cache/temp/evaluation/phase1_2026/integration_v2"
FACTORS_FILE = PROJECT_ROOT / "data_cache/ml_data/factors_all/2026/factors_20260604.csv"
LATEST_DATE = "2026-06-04"

OUT_DIR.mkdir(parents=True, exist_ok=True)

from analysis_v2.cli_commands.factor.stock_cluster import FAMILY_REGEX

AGENT_FILES: list[tuple[str, str, str]] = [
    ("agent1_hs300", "agent1_hs300_top30.csv", "HS300"),
    ("agent2_zz500", "agent2_zz500_top30.csv", "ZZ500"),
    ("agent3_zz1000", "agent3_zz1000_top30.csv", "ZZ1000"),
    ("agent4_K4", "agent4_K4_all_top10.csv", "K4"),
    ("agent5_K8", "agent5_K8_all_top10.csv", "K8"),
    ("agent6_K12", "agent6_K12_all_top10.csv", "K12"),
    ("agent7_value", "agent7_value_top30.csv", "Value"),
    ("agent8_growth", "agent8_growth_top30.csv", "Growth"),
    ("agent9_cycle", "agent9_cycle_top30.csv", "Cycle"),
]

FAMILY_WEIGHTS: dict[str, float] = {
    "momentum": 1.0,
    "value": 1.0,
    "growth": 1.0,
    "quality": 1.0,
    "volatility": 1.0,
    "volume": 1.0,
    "leverage": 1.0,
    "size": 0.5,
    "liquidity": 1.0,
    "per_share": 0.5,
    "cash_flow": 1.0,
}


def classify_factor(f: str) -> str:
    for fam, pats in FAMILY_REGEX.items():
        for p in pats:
            if re.search(p, f):
                return fam
    return "other"


def step1_core() -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("Step 1: 跨 9 维度核心因子")
    print("=" * 60)
    wide = pd.DataFrame()
    for agent_name, csv_name, dim_label in AGENT_FILES:
        path = AGENTS_DIR / csv_name
        if not path.exists():
            print(f"  [skip] {agent_name}")
            continue
        df = pd.read_csv(path)
        score_col = "total_score" if "total_score" in df.columns else "ic_ir"
        s = df.groupby("factor")[score_col].max()
        s.name = dim_label
        wide = wide.join(s, how="outer") if not wide.empty else s.to_frame()
        print(f"  {agent_name} ({dim_label}): {len(s)} factors, max={s.max():.1f}")

    wide = wide.fillna(0.0)
    wide["n_dimensions"] = (wide > 0).sum(axis=1)
    score_cols = [c for c in wide.columns if c != "n_dimensions"]
    wide["avg_total_score"] = wide[score_cols].replace(0, np.nan).mean(axis=1)
    wide = wide.sort_values(
        ["n_dimensions", "avg_total_score"], ascending=[False, False]
    )
    wide.to_csv(OUT_DIR / "factor_scores_by_agent.csv")

    print(f"\n  total unique factors: {len(wide)}")
    for thr in range(9, 0, -1):
        n = (wide["n_dimensions"] >= thr).sum()
        print(f"  factors in >= {thr} dimensions: {n}")
    return wide


def step2_family(core: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("Step 2: 因子家族分类")
    print("=" * 60)
    core = core.copy()
    core["family"] = [classify_factor(f) for f in core.index]
    print(core["family"].value_counts().to_string())
    return core


def step3_pick(core: pd.DataFrame, min_dims: int) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print(f"Step 3: 选股 (consensus >= {min_dims} dimensions, 9 维)")
    print("=" * 60)
    consensus = core[core["n_dimensions"] >= min_dims].copy()
    print(f"  core factors: {len(consensus)}")

    df = pd.read_csv(FACTORS_FILE)
    print(f"  raw rows: {len(df)}, cols: {len(df.columns)}")

    filt = (
        (df["is_st"] == 0)
        & (df["is_suspended"] == 1)
        & (df["risk_flag"] == 1)
        & (df["market_cap"] > 0)
    )
    if "price_no_fq" in df.columns:
        filt = filt & (df["price_no_fq"] > 0)
    elif "close" in df.columns:
        filt = filt & (df["close"] > 0)
    df = df[filt].copy()
    print(f"  after basic filter: {len(df)}")

    mc_q30, mc_q70 = df["market_cap"].quantile([0.3, 0.7])
    df = df[(df["market_cap"] >= mc_q30) & (df["market_cap"] <= mc_q70)].copy()
    print(f"  after mid-cap [{mc_q30:.0f}, {mc_q70:.0f}]: {len(df)}")

    factor_cols = [f for f in consensus.index if f in df.columns]
    print(f"  core factors in latest data: {len(factor_cols)} / {len(consensus)}")
    if not factor_cols:
        msg = "no core factors"
        raise RuntimeError(msg)

    ranks = df[factor_cols].rank(pct=True)
    family_map = consensus.loc[factor_cols, "family"]
    weights = pd.Series(
        {f: FAMILY_WEIGHTS.get(family_map[f], 0.5) for f in factor_cols}
    )

    weighted = ranks.mul(weights.values, axis=1)
    total_score = weighted.sum(axis=1) / weights.sum()
    df["total_score"] = total_score

    top3_list = []
    for _, row in ranks.iterrows():
        s = row.sort_values(ascending=False).head(3)
        top3_list.append(",".join(f"{f}({v:.2f})" for f, v in s.items()))
    df["top3_factors"] = top3_list

    median_per_col = ranks.median()
    n_above = (ranks > median_per_col).sum(axis=1)
    df["n_core_factors_above_median"] = n_above.astype(int)

    out = df[
        [
            "instrument",
            "total_score",
            "top3_factors",
            "market_cap",
            "n_core_factors_above_median",
        ]
    ].copy()
    out = (
        out.sort_values("total_score", ascending=False).head(30).reset_index(drop=True)
    )
    out.to_csv(OUT_DIR / "final_stock_picks.csv", index=False)
    print(f"  selected top {len(out)} stocks -> final_stock_picks.csv")
    return out


def step4_report(core: pd.DataFrame, picks: pd.DataFrame, min_dims: int) -> None:
    print("\n" + "=" * 60)
    print("Step 4: 报告")
    print("=" * 60)
    consensus = core[core["n_dimensions"] >= min_dims].copy()
    agent_cols = [
        c
        for c in core.columns
        if c not in {"n_dimensions", "avg_total_score", "family"}
    ]

    base_cols = ["n_dimensions", "avg_total_score"]
    consensus[agent_cols + base_cols].to_csv(OUT_DIR / "core_factors.csv")
    fam_table = consensus[agent_cols + base_cols].copy()
    fam_table["family"] = consensus["family"]
    fam_table.to_csv(OUT_DIR / "core_factors_with_family.csv")

    L: list[str] = []
    L.append(f"# Agent 10 v2: 跨 9 维度整合与选股 ({LATEST_DATE})")
    L.append("")
    L.append("## 0. 背景")
    L.append("")
    L.append(
        f"- 整合 {len(AGENT_FILES)} 个 Agent 输出: "
        + ", ".join(a[2] for a in AGENT_FILES)
    )
    L.append(f"- 共识阈值: 同一因子出现在 >= {min_dims} 个 Agent top 列表中")
    L.append(f"- 因子数据日期: {LATEST_DATE}")
    L.append("")
    L.append("## 1. 跨维度核心因子")
    L.append("")
    L.append(f"- 全部去重因子: **{len(core)}**")
    L.append(f"- 共识核心因子 (≥{min_dims} 维): **{len(consensus)}**")
    L.append("")
    L.append("### Top 20 共识因子")
    L.append("")
    L.append("| Rank | Factor | n_dims | avg_score | family |")
    L.append("|---:|---|---:|---:|---|")
    for i, (f, row) in enumerate(consensus.head(20).iterrows(), 1):
        L.append(
            f"| {i} | `{f}` | {int(row['n_dimensions'])} | "
            f"{row['avg_total_score']:.2f} | {row['family']} |"
        )
    L.append("")

    L.append("## 2. 共识因子家族分布")
    L.append("")
    fam_dist = consensus["family"].value_counts()
    L.append("| Family | Count | Share |")
    L.append("|---|---:|---:|")
    for fam, n in fam_dist.items():
        L.append(f"| {fam} | {n} | {n / len(consensus) * 100:.1f}% |")
    L.append("")

    L.append("## 3. 各维度贡献矩阵 (Top 共识因子)")
    L.append("")
    L.append("| Factor | " + " | ".join(c for c in agent_cols) + " |")
    L.append("|---|" + "---:|" * len(agent_cols))
    for f, row in consensus.head(15).iterrows():
        cells = []
        for c in agent_cols:
            v = row[c]
            if v == 0:
                cells.append("—")
            else:
                cells.append(f"{v:.1f}")
        L.append(f"| `{f}` | " + " | ".join(cells) + " |")
    L.append("")

    L.append("## 4. Top 30 选股清单")
    L.append("")
    L.append(
        "过滤: is_st=0, is_suspended=1, risk_flag=1, price_no_fq>0, "
        "market_cap ∈ [Q30, Q70]"
    )
    L.append("")
    L.append(
        "| Rank | Instrument | Total Score | Market Cap | n_above_median | Top 3 贡献因子 |"
    )
    L.append("|---:|---|---:|---:|---:|---|")
    for i, row in picks.iterrows():
        L.append(
            f"| {i + 1} | `{row['instrument']}` | {row['total_score']:.4f} | "
            f"{row['market_cap']:,.0f} | {int(row['n_core_factors_above_median'])} | "
            f"{row['top3_factors']} |"
        )
    L.append("")

    L.append("## 5. 选股逻辑")
    L.append("")
    L.append(
        "1. **共识因子筛选**: 跨多个 Agent top 列表出现，表明跨市场环境/股票池均有预测力"
    )
    L.append("2. **截面 rank (pct)**: 因子值转 0-1 排名，消除量纲")
    L.append("3. **家族加权**: size/per_share 适度降权 (0.5)，其余等权")
    L.append("4. **中盘过滤**: market_cap [Q30, Q70] 兼顾流动性与弹性")
    L.append("5. **风险剔除**: ST/停牌/异常/无效价 全部排除")
    L.append("")

    L.append("## 6. 风险提示")
    L.append("")
    L.append("- **过拟合风险**: 历史共识因子未来可能衰减，建议 out-of-sample 验证")
    L.append("- **截面快照**: 仅用最新一天因子打分，未考虑时序稳定性")
    L.append("- **流动性与冲击成本**: 中盘股票实际建仓需考虑冲击成本")
    L.append("- **行业暴露**: 选股可能集中某些行业，建议结合行业暴露做平衡")
    L.append("- **数据约定**: 2026-05-22 之后 is_suspended/risk_flag 由 0/1 反转为 1/0")
    L.append("")

    (OUT_DIR / "final_report.md").write_text("\n".join(L))
    print(f"  written: {OUT_DIR / 'final_report.md'}")


def main() -> None:
    core = step1_core()
    core = step2_family(core)
    min_dims = 5
    print(f"\n  consensus threshold: >= {min_dims} (out of 9)")
    picks = step3_pick(core, min_dims=min_dims)
    step4_report(core, picks, min_dims=min_dims)
    print("\n[done]")


if __name__ == "__main__":
    main()
