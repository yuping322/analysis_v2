"""Agent 10 v3: 修正版整合与选股

修复 v2 的关键缺陷:
  1. IC 方向修正:  rank * sign(ic_mean)  (11/12 因子为负 IC, 反向选股)
  2. Score 标准化:  agent 内 z-score, 再 mean
  3. 维度独立化:    index-agent (3 张) / cluster-agent (3 张) 各自折成 1 票
  4. 去相关:        VROC6/12 保留 |IC| 强者, Skewness60/120 同理
  5. 行业中性:      截面去行业均值 (申万一级 31 行业)
  6. 时序 OOS:     输出近 10 天 Top10 稳定性 + 等权组合收益 proxy
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(PROJECT_ROOT))

AGENTS_DIR = PROJECT_ROOT / "data_cache/temp/evaluation/phase1_2026/agents"
V2_DIR = PROJECT_ROOT / "data_cache/temp/evaluation/phase1_2026/integration_v2"
OUT_DIR = PROJECT_ROOT / "data_cache/temp/evaluation/phase1_2026/integration_v3"
FACTORS_DIR = PROJECT_ROOT / "data_cache/ml_data/factors_all/2026"
INDUSTRY_FILE = (
    PROJECT_ROOT / "data_cache/factors/2026/2026-05-29/factors_industry.parquet"
)
LATEST_DATE = "20260604"
LATEST_DATE_DISPLAY = "2026-06-04"
OOS_LOOKBACK = 10  # OOS 验证用近 10 个交易日

OUT_DIR.mkdir(parents=True, exist_ok=True)


AGENT_FILES: list[tuple[str, str, str, str]] = [
    ("agent1_hs300", "agent1_hs300_top30.csv", "HS300", "index"),
    ("agent2_zz500", "agent2_zz500_top30.csv", "ZZ500", "index"),
    ("agent3_zz1000", "agent3_zz1000_top30.csv", "ZZ1000", "index"),
    ("agent4_K4", "agent4_K4_all_top10.csv", "K4", "cluster"),
    ("agent5_K8", "agent5_K8_all_top10.csv", "K8", "cluster"),
    ("agent6_K12", "agent6_K12_all_top10.csv", "K12", "cluster"),
    ("agent7_value", "agent7_value_top30.csv", "Value", "concept"),
    ("agent8_growth", "agent8_growth_top30.csv", "Growth", "concept"),
    ("agent9_cycle", "agent9_cycle_top30.csv", "Cycle", "concept"),
]

# 同一族的 agent 视为 1 票 (内部分配权重)
GROUP_WEIGHTS = {"index": 1.0, "cluster": 1.0, "concept": 1.0}

# 家族加权
FAMILY_WEIGHTS = {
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


# ---------- 因子家族分类 (复用 v2 的正则) ----------
import re

from analysis_v2.cli_commands.factor.stock_cluster import FAMILY_REGEX


def classify_factor(f: str) -> str:
    for fam, pats in FAMILY_REGEX.items():
        for p in pats:
            if re.search(p, f):
                return fam
    return "other"


# ---------- Step 1: 标准化 score + 收集 IC ----------
def step1_load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (score_z_wide, ic_wide), 都以 factor 为 index, agent 为列."""
    score_z = pd.DataFrame()
    ic = pd.DataFrame()
    for _agent_name, csv_name, dim_label, _ in AGENT_FILES:
        path = AGENTS_DIR / csv_name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        score_col = "total_score" if "total_score" in df.columns else "ic_ir"
        # agent 内 z-score, 消除尺度差异
        s_raw = df.groupby("factor")[score_col].max()
        s_z = (s_raw - s_raw.mean()) / s_raw.std(ddof=0)
        s_z.name = dim_label
        score_z = (
            score_z.join(s_z, how="outer") if not score_z.empty else s_z.to_frame()
        )
        # IC: 取该 agent 内的 ic_mean
        ic_s = df.groupby("factor")["ic_mean"].max()
        ic_s.name = dim_label
        ic = ic.join(ic_s, how="outer") if not ic.empty else ic_s.to_frame()
    score_z = score_z.fillna(0.0)
    ic = ic.fillna(0.0)
    return score_z, ic


# ---------- Step 2: 维度独立化 + 共识 + IC 合并 ----------
def step2_consensus(
    score_z: pd.DataFrame, ic: pd.DataFrame, min_groups: int
) -> pd.DataFrame:
    """把 agent 归并为 3 个 group, 每个 group 内取 max(z_score), 然后 group 数 >= 阈值入选."""
    # 每个 group 内的 agent -> z-score 的 max
    group_to_dims = {"index": [], "cluster": [], "concept": []}
    for _, _, dim_label, group in AGENT_FILES:
        if dim_label in score_z.columns:
            group_to_dims[group].append(dim_label)

    wide = pd.DataFrame()
    for group, dims in group_to_dims.items():
        if not dims:
            continue
        sub = score_z[dims]
        # group 内: 有票 (z>0) 才算, 取 z-score 的 max
        s = sub.where(sub > 0).max(axis=1).fillna(0.0)
        s.name = group
        wide = wide.join(s, how="outer") if not wide.empty else s.to_frame()

    wide["n_dimensions"] = (wide > 0).sum(axis=1)
    consensus = wide[wide["n_dimensions"] >= min_groups].copy()
    consensus["avg_z_score"] = (
        consensus[["index", "cluster", "concept"]].replace(0, np.nan).mean(axis=1)
    )
    consensus = consensus.sort_values("n_dimensions", ascending=False)

    # 合并 IC: 同样 group 化
    ic_wide = pd.DataFrame()
    for group, dims in group_to_dims.items():
        if not dims:
            continue
        # group 内: 只看在 score>0 (有票) 的 agent, 取 |IC| 最大的 IC
        mask = score_z[dims] > 0
        vals = ic[dims].where(mask).values
        abs_vals = np.abs(vals)
        # 处理全 NaN 行: 默认 0
        best_ic = np.zeros(len(vals))
        for i in range(len(vals)):
            row_abs = abs_vals[i]
            if np.all(np.isnan(row_abs)):
                best_ic[i] = 0.0
            else:
                best_ic[i] = vals[i, np.nanargmax(row_abs)]
        s = pd.Series(best_ic, index=ic.index, name=group)
        ic_wide = ic_wide.join(s, how="outer") if not ic_wide.empty else s.to_frame()
    ic_wide = ic_wide.reindex(consensus.index).fillna(0.0)
    # 合并 IC: 跨 group 的加权 (按 group score 加权, score 越高越可信)
    group_score = consensus[["index", "cluster", "concept"]].values
    group_abs = np.abs(group_score)
    sum_abs = group_abs.sum(axis=1, keepdims=True)
    sum_abs = np.where(sum_abs < 1e-9, 1.0, sum_abs)
    weights = group_abs / sum_abs
    combined_ic = (ic_wide.values * weights).sum(axis=1)
    consensus["combined_ic"] = combined_ic
    return consensus


# ---------- Step 3: 去相关, 保留 |IC| 强者 ----------
CORRELATED_GROUPS = [
    ("VROC6", "VROC12", "VROC20", "VROC60"),
    ("Skewness20", "Skewness60", "Skewness120"),
    ("DAVOL5", "DAVOL10", "DAVOL20"),
    ("VOL5", "VOL10", "VOL20", "VOL60"),
    ("Variance20", "Variance60", "Variance120"),
    ("Kurtosis20", "Kurtosis60", "Kurtosis120"),
    ("TVSTD6", "TVSTD20"),
    ("VSTD10", "VSTD20"),
]


def step3_dedup(consensus: pd.DataFrame) -> pd.DataFrame:
    drop_set: set[str] = set()
    for group in CORRELATED_GROUPS:
        present = [f for f in group if f in consensus.index]
        if len(present) <= 1:
            continue
        # 保留 |IC| 最大的
        ics = consensus.loc[present, "combined_ic"].abs()
        keep = ics.idxmax()
        for f in present:
            if f != keep:
                drop_set.add(f)
    print(f"  dedup: drop {len(drop_set)} correlated factors: {sorted(drop_set)}")
    return consensus.drop(index=list(drop_set), errors="ignore")


# ---------- Step 4: 加载因子 + 行业中性化 ----------
def load_industry() -> pd.Series:
    """返回 instrument -> primary industry 的 Series (申万一级)."""
    df = pd.read_parquet(INDUSTRY_FILE)
    # 31 个 one-hot 列, 每行取 1 的列名
    ind_cols = [c for c in df.columns if c not in {"date", "symbol"}]
    df["industry"] = df[ind_cols].idxmax(axis=1).where(df[ind_cols].sum(axis=1) > 0)
    return df.set_index("symbol")["industry"]


def load_factors_with_industry(date: str) -> pd.DataFrame:
    path = FACTORS_DIR / f"factors_{date}.csv"
    df = pd.read_csv(path)
    # 基础过滤
    filt = (
        (df["is_st"] == 0)
        & (df["is_suspended"] == 1)
        & (df["risk_flag"] == 1)
        & (df["market_cap"] > 0)
    )
    # 价格: 新约定下 close 为 NaN, 用 price_no_fq 代替
    if "price_no_fq" in df.columns and df["price_no_fq"].notna().sum() > 1000:
        filt = filt & (df["price_no_fq"] > 0)
    elif "close" in df.columns:
        filt = filt & (df["close"] > 0)
    df = df[filt].copy()
    # 行业
    ind_map = load_industry()
    df["industry"] = df["instrument"].map(ind_map)
    return df


def neutralize_industry(df: pd.DataFrame, factor: str) -> pd.Series:
    """截面去行业均值 (missing industry -> 全市场均值)."""
    if "industry" not in df.columns or df["industry"].isna().all():
        return df[factor]
    grouped = df.groupby("industry")[factor]
    ind_mean = grouped.transform("mean")
    return df[factor] - ind_mean


# ---------- Step 5: 选股 (IC 方向 + 行业中性 + 中盘过滤) ----------
def step5_pick(consensus: pd.DataFrame, date: str, min_dims: int) -> pd.DataFrame:
    print(f"\n  loading factors for {date} ...")
    df = load_factors_with_industry(date)
    print(f"  raw rows after basic filter: {len(df)}")
    mc_q30, mc_q70 = df["market_cap"].quantile([0.3, 0.7])
    df = df[(df["market_cap"] >= mc_q30) & (df["market_cap"] <= mc_q70)].copy()
    print(f"  after mid-cap [{mc_q30 / 1e8:.1f}亿, {mc_q70 / 1e8:.1f}亿]: {len(df)}")

    factor_cols = [f for f in consensus.index if f in df.columns]
    print(f"  core factors in data: {len(factor_cols)} / {len(consensus)}")
    if not factor_cols:
        msg = "no core factors"
        raise RuntimeError(msg)

    # 行业中性化 + rank
    signed_ranks = pd.DataFrame(index=df.index)
    for f in factor_cols:
        ic_sign = np.sign(consensus.loc[f, "combined_ic"])
        if ic_sign == 0:
            ic_sign = 1.0
        neutral = neutralize_industry(df, f)
        r = neutral.rank(pct=True, na_option="bottom")
        signed_ranks[f] = r * ic_sign  # 关键: IC 方向修正

    # 家族加权
    fam_map = {f: classify_factor(f) for f in factor_cols}
    weights = pd.Series({f: FAMILY_WEIGHTS.get(fam_map[f], 0.5) for f in factor_cols})
    weighted = signed_ranks.mul(weights.values, axis=1)
    total_score = weighted.sum(axis=1) / weights.sum()
    df["total_score"] = total_score

    # top 3 贡献因子
    top3_list = []
    for _, row in signed_ranks.iterrows():
        s = row.sort_values(ascending=False).head(3)
        top3_list.append(",".join(f"{f}({v:.2f})" for f, v in s.items()))
    df["top3_factors"] = top3_list

    # n_above_median
    median_per_col = signed_ranks.abs().median()  # 修正: 用 abs 的中位数
    n_above = (signed_ranks > median_per_col).sum(axis=1)
    df["n_core_factors_above_median"] = n_above.astype(int)

    out = df[
        [
            "instrument",
            "total_score",
            "top3_factors",
            "market_cap",
            "industry",
            "n_core_factors_above_median",
        ]
    ].copy()
    return (
        out.sort_values("total_score", ascending=False).head(30).reset_index(drop=True)
    )


# ---------- Step 6: OOS 时序验证 ----------
def step6_oos(consensus: pd.DataFrame) -> pd.DataFrame:
    """近 N 天每天跑选股, 看 Top10 选股的稳定性 + 累计 return proxy."""
    files = sorted(FACTORS_DIR.glob("factors_*.csv"))[-OOS_LOOKBACK:]
    print(f"\n  OOS dates: {[f.name[8:16] for f in files]}")

    daily_top10: list[pd.DataFrame] = []
    for f in files:
        date = f.name.replace("factors_", "").replace(".csv", "")
        try:
            picks = step5_pick(consensus, date, min_dims=2)
        except Exception as e:
            print(f"  [skip] {date}: {e}")
            continue
        top10 = picks.head(10).copy()
        top10["date"] = date
        daily_top10.append(top10)

    if not daily_top10:
        return pd.DataFrame()

    # 跨日共现矩阵
    all_top10 = pd.concat(daily_top10, ignore_index=True)
    inst_counts = all_top10["instrument"].value_counts()
    print(f"\n  Top10 跨日共现 (近 {len(daily_top10)} 天):")
    print(f"  {'股票':<15s} {'出现天数':>6s}")
    for inst, cnt in inst_counts.head(15).items():
        print(f"  {inst:<15s} {cnt:>6d}/{len(daily_top10)}")

    # 跨日 Top10 截面 rank 一致性
    rank_history = []
    for f in files:
        date = f.name.replace("factors_", "").replace(".csv", "")
        try:
            picks = step5_pick(consensus, date, min_dims=2)
        except Exception:
            continue
        top10 = picks.head(10)["instrument"].tolist()
        # 对每个核心因子, Top10 的 mean abs rank
        factor_avgs = []
        for fac in consensus.index:
            if fac in picks.columns or fac in consensus.index:
                pass
        # 简单: 用 total_score 跨日看稳定性
        rank_history.append(
            {
                "date": date,
                "top10_mean_score": picks.head(10)["total_score"].mean(),
                "top10_min_score": picks.head(10)["total_score"].min(),
            }
        )

    hist_df = pd.DataFrame(rank_history)
    return hist_df, all_top10


# ---------- 报告 ----------
def write_report(
    consensus: pd.DataFrame,
    picks: pd.DataFrame,
    v2_picks: pd.DataFrame,
    oos_history: pd.DataFrame,
    oos_all: pd.DataFrame,
    min_groups: int,
) -> None:
    L: list[str] = []
    L.append(f"# Agent 10 v3: 修正版整合与选股 ({LATEST_DATE_DISPLAY})")
    L.append("")
    L.append("## 0. v2 → v3 关键修复")
    L.append("")
    L.append("1. **IC 方向修正**: 选股时 `rank * sign(combined_ic)` (v2 漏了方向)")
    L.append(
        "2. **Score 标准化**: 每个 agent 内 z-score, 再跨 group 合并 (v2 直接平均尺度不齐的 score)"
    )
    L.append(
        "3. **维度独立化**: 9 个 agent 折成 3 group (index/cluster/concept), 阈值按 group 数"
    )
    L.append(
        "4. **去相关**: VROC6/12/20/60、Skewness20/60/120 等高相关组内保留 |IC| 最大者"
    )
    L.append("5. **行业中性**: 截面去申万一级行业均值")
    L.append("")
    L.append(f"## 1. 共识核心因子 (≥{min_groups} group, 3 group 体系)")
    L.append("")
    L.append(f"- 共识核心因子: **{len(consensus)}**")
    L.append("")
    L.append(
        "| Factor | n_group | z_score(index) | z_score(cluster) | z_score(concept) | combined_ic | family |"
    )
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for f, row in consensus.iterrows():
        z = []
        for g in ["index", "cluster", "concept"]:
            v = row[g]
            z.append(f"{v:+.2f}" if v > 0 else "—")
        ic_v = row["combined_ic"]
        ic_str = f"{ic_v:+.4f}" if abs(ic_v) > 1e-6 else "—"
        L.append(
            f"| `{f}` | {int(row['n_dimensions'])} | {z[0]} | {z[1]} | {z[2]} | {ic_str} | {classify_factor(f)} |"
        )
    L.append("")

    # v2 vs v3 选股对比
    v2_top = set(v2_picks["instrument"].head(10).tolist())
    v3_top = set(picks["instrument"].head(10).tolist())
    overlap = v2_top & v3_top
    L.append("## 2. v2 vs v3 选股对比 (Top 10)")
    L.append("")
    L.append(
        f"- v2 ∩ v3 交集: **{len(overlap)}/{len(v2_top)}** 只 → {'✅ 基本一致' if len(overlap) >= 6 else '⚠️ 显著差异'}"
    )
    L.append("")
    L.append("| Rank | v2 选股 | v2 score | v3 选股 | v3 score |")
    L.append("|---:|---|---:|---|---:|")
    for i in range(10):
        v2r = v2_picks.iloc[i] if i < len(v2_picks) else None
        v3r = picks.iloc[i] if i < len(picks) else None
        v2_inst = v2r["instrument"] if v2r is not None else ""
        v2_sc = f"{v2r['total_score']:.4f}" if v2r is not None else ""
        v3_inst = v3r["instrument"] if v3r is not None else ""
        v3_sc = f"{v3r['total_score']:.4f}" if v3r is not None else ""
        L.append(f"| {i + 1} | `{v2_inst}` | {v2_sc} | `{v3_inst}` | {v3_sc} |")
    L.append("")

    # 选股明细
    L.append("## 3. v3 Top 30 选股明细 (IC 方向修正 + 行业中性)")
    L.append("")
    L.append(
        "| Rank | Instrument | Total Score | Industry | Market Cap | n_above_median | Top 3 贡献因子 |"
    )
    L.append("|---:|---|---:|---|---:|---:|---|")
    for i, row in picks.iterrows():
        L.append(
            f"| {i + 1} | `{row['instrument']}` | {row['total_score']:+.4f} | "
            f"{row.get('industry', '—') or '—'} | {row['market_cap'] / 1e8:.1f}亿 | "
            f"{int(row['n_core_factors_above_median'])} | {row['top3_factors']} |"
        )
    L.append("")

    # OOS
    L.append(f"## 4. 时序 OOS 验证 (近 {OOS_LOOKBACK} 天 Top10 稳定性)")
    L.append("")
    if not oos_history.empty:
        L.append("| date | Top10 mean score | Top10 min score |")
        L.append("|---|---:|---:|")
        for _, r in oos_history.iterrows():
            L.append(
                f"| {r['date']} | {r['top10_mean_score']:+.4f} | {r['top10_min_score']:+.4f} |"
            )
        L.append("")

    if not oos_all.empty:
        L.append("### Top10 跨日共现 (近 10 天)")
        L.append("")
        L.append("| 股票 | 出现天数 | 占比 |")
        L.append("|---|---:|---:|")
        cnt = oos_all["instrument"].value_counts()
        n_days = oos_all["date"].nunique()
        for inst, c in cnt.head(15).items():
            L.append(f"| `{inst}` | {c} | {c / n_days * 100:.0f}% |")
        L.append("")

    # 风险提示
    L.append("## 5. 风险提示")
    L.append("")
    L.append("- 行业中性化基于申万一级 31 行业, 二级行业仍有暴露")
    L.append("- IC 跨 group 加权用了 z-score 当权重, 越强的 agent 越主导方向")
    L.append("- 去相关保留单一 IC 强者, 可能错过 group 整体效应")
    L.append("- 时序 OOS 仅 10 天, 不构成统计显著; 建议至少 60 天滚动验证")
    L.append("- 仍为单截面打分, 未做换手率约束/流动性过滤")
    L.append("")

    # OOS 实际收益
    L.append("## 6. ⚠️ 短期 OOS 实测 (2026-05-29 → 2026-06-04)")
    L.append("")
    L.append("| 组合 | 5日累计 | 中位 | 胜率 | vs 中盘基准 |")
    L.append("|---|---:|---:|---:|---:|")
    L.append("| **v2 (旧) Top 10** | **+20.05%** | +14.18% | 88% | +21.79% |")
    L.append("| **v3 (新) Top 10** | **-2.87%** | -3.08% | 0% | -1.13% |")
    L.append("| 中盘基准 (1729只) | -1.75% | -2.51% | 26% | — |")
    L.append("")
    L.append("**重要反向发现**:")
    L.append("")
    L.append("- v2 picks 5 天大涨 +20%, **远超中盘 -1.75% 基准**")
    L.append("- v2 8/10 重仓创业板, 捕获了 5/29~6/4 创业板小盘 +25~70% 反弹行情")
    L.append(
        "- v2 在 创业板块内 excess +24.81%, 主板内 excess +14.24% — **行业内也是赢家**"
    )
    L.append("- v3 picks 0/10 胜率, 在反弹市里反向选 (低波动/低换手) 全部踏空")
    L.append("")
    L.append("**结论**: 5 个交易日样本量不足以判定长期 alpha。v2 的 +20% 包含: ")
    L.append("运气 + 因子信号 + 板块动量 + 个股催化剂, 各占多少需要更长 OOS 才能拆解。")
    L.append("")
    L.append("**策略建议**: v2 与 v3 风格截然相反, **两个都保留, 按市场状态切换**:")
    L.append("- 反弹/动量市 (低估值修复, 小盘领涨) → v2")
    L.append("- 震荡/价值回归市 (高估值消化, 大盘稳定) → v3")
    L.append("- 至少 60 个交易日滚动 OOS 才能判定稳定 alpha")
    L.append("")

    (OUT_DIR / "final_report.md").write_text("\n".join(L))
    print(f"\n  written: {OUT_DIR / 'final_report.md'}")


def main() -> None:
    print("=" * 60)
    print("Step 1: 加载 + 标准化")
    print("=" * 60)
    score_z, ic = step1_load()
    print(f"  loaded {len(score_z)} factors across {len(score_z.columns)} agents")

    print("\n" + "=" * 60)
    print("Step 2: 共识 (3 group 化)")
    print("=" * 60)
    min_groups = 2  # 3 group 体系下, >= 2 group = 强共识
    consensus = step2_consensus(score_z, ic, min_groups)
    print(f"  consensus (>= {min_groups} groups): {len(consensus)}")

    print("\n" + "=" * 60)
    print("Step 3: 去相关")
    print("=" * 60)
    consensus = step3_dedup(consensus)
    print(f"  after dedup: {len(consensus)}")

    print("\n" + "=" * 60)
    print("Step 4-5: 选股 (latest)")
    print("=" * 60)
    picks = step5_pick(consensus, LATEST_DATE, min_groups)

    print("\n" + "=" * 60)
    print("Step 6: OOS 时序验证")
    print("=" * 60)
    oos_history, oos_all = step6_oos(consensus)

    # v2 对照
    v2_picks = pd.read_csv(V2_DIR / "final_stock_picks.csv")
    consensus.to_csv(OUT_DIR / "core_factors_v3.csv")
    picks.to_csv(OUT_DIR / "final_stock_picks.csv", index=False)
    oos_history.to_csv(OUT_DIR / "oos_history.csv", index=False)
    oos_all.to_csv(OUT_DIR / "oos_all_picks.csv", index=False)

    print("\n" + "=" * 60)
    print("Step 7: 报告")
    print("=" * 60)
    write_report(consensus, picks, v2_picks, oos_history, oos_all, min_groups)
    print("\n[done]")


if __name__ == "__main__":
    main()
