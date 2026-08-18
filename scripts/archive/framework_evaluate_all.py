#!/usr/bin/env python3
"""
DEPRECATED: 使用 `analysis-v2 eval comprehensive --factor X --mode all` 代替。

此文件为历史脚本，保留用于参考。请勿复制此文件的代码模式
(pd.read_parquet 直接遍历 / scipy.stats.spearmanr 自写 IC /
 groupby(industry).transform 自写中性化)。

替代方案：
- 因子读取: FactorCache().get(name, start, end)
- 因子评估: FactorEval.ic() / FactorEval.group_returns() / FactorEval.ic_decay()
- 综合评估: analysis-v2 eval comprehensive
- API 详见 docs/api_reference.md
"""

"""
全品类 ETF/基金框架评价（百分位归一化版）

对齐: docs/etf_fund_evaluation_framework.md

用法:
  uv run python3 scripts/framework_evaluate_all.py
  uv run python3 scripts/framework_evaluate_all.py --category 利率债ETF

数据源（全部来自本地缓存，不调 API）:
  - data_cache/market_data/meta/achievement_xq/fetch_date=2026-06-30/data.parquet
  - data_cache/market_data/meta/etf_fees/etf_fees.parquet
  - data_cache/market_data/meta/etf_list/fetch_date=2026-05-10/data.parquet

输出:
  output/framework_eval_{timestamp}.parquet  — 全量评分
  output/framework_eval_category_{cat}.csv    — 按品类分表
  output/framework_eval_report_{timestamp}.md — 完整报告
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime

import numpy as np
import pandas as pd

# ── Paths ──
ACH_DATA = (
    "data_cache/market_data/meta/achievement_xq/fetch_date=2026-06-30/data.parquet"
)
FEE_DATA = "data_cache/market_data/meta/etf_fees/etf_fees.parquet"
ETF_LIST = "data_cache/market_data/meta/etf_list/fetch_date=2026-05-10/data.parquet"
OUTPUT_DIR = "output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ════════════════════════════════════════════════════════════════
# 分类规则（与 framework doc 第四章对齐）
# ════════════════════════════════════════════════════════════════
CATEGORY_RULES = [
    ("REITs", ["REIT", "reit"], []),
    ("货币ETF", ["货币", "保证金", "理财"], []),
    ("商品ETF", ["黄金", "豆粕"], []),
    (
        "利率债ETF",
        [
            "国债",
            "政金债",
            "国开债",
            "口行债",
            "农发债",
            "30年国债",
            "10年国债",
            "5年国债",
            "政策性金融债",
        ],
        [],
    ),
    ("信用债ETF", ["信用债"], []),
    ("公司债ETF", ["公司债"], []),
    ("科创债ETF", ["科创债"], []),
    ("可转债ETF", ["可转债", "转债"], []),
    ("短融ETF", ["短融"], []),
    ("沪深300ETF", ["沪深300"], []),
    ("中证500ETF", ["中证500"], []),
    ("中证1000ETF", ["中证1000"], []),
    ("A50ETF", ["A50"], ["A500"]),
    ("A500ETF", ["A500"], []),
    ("上证50ETF", ["上证50"], []),
    (
        "科创板ETF",
        ["科创50", "科创100", "科创200", "科创综指", "科创板", "科创芯片"],
        [],
    ),
    ("创业板ETF", ["创业板"], []),
    ("红利ETF", ["红利"], []),
    (
        "SmartBetaETF",
        ["低波", "质量", "成长", "价值", "现金流", "龙头", "动量", "ESG"],
        [],
    ),
    ("港股ETF", ["恒生", "H股", "港股", "恒指", "恒生科技"], []),
    ("美股ETF", ["纳斯达克", "标普", "纳指", "美股", "道琼斯"], []),
    ("跨境ETF", ["QDII", "全球", "海外", "亚太", "越南", "印度", "互联", "中概"], []),
    (
        "科技ETF",
        [
            "芯片",
            "半导体",
            "AI",
            "人工智能",
            "机器人",
            "云计算",
            "5G",
            "科技",
            "数字经济",
            "信息技术",
            "电子",
        ],
        [],
    ),
    (
        "宏观ETF",
        [
            "光伏",
            "新能源",
            "碳中和",
            "环保",
            "电池",
            "风电",
            "消费",
            "医药",
            "医疗",
            "银行",
            "证券",
            "保险",
            "军工",
            "央企",
        ],
        [],
    ),
    ("增强型ETF", ["增强"], []),
    ("其他ETF", [], []),
]


def classify_etf(name: str) -> str:
    for cat, keywords, excludes in CATEGORY_RULES:
        if not keywords:
            continue
        if any(ex in name for ex in excludes):
            continue
        if any(kw in name for kw in keywords):
            return cat
    return "其他ETF"


# ════════════════════════════════════════════════════════════════
# 品类权重矩阵（框架 4.2 节）
# ════════════════════════════════════════════════════════════════
WEIGHT_MATRIX: dict[str, tuple[float, float, float, float, float, float]] = {
    "利率债ETF": (0.15, 0.20, 0.30, 0.20, 0.05, 0.10),
    "信用债ETF": (0.15, 0.25, 0.25, 0.15, 0.05, 0.15),
    "科创债ETF": (0.15, 0.15, 0.35, 0.20, 0.05, 0.10),
    "公司债ETF": (0.15, 0.20, 0.30, 0.20, 0.05, 0.10),
    "可转债ETF": (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "短融ETF": (0.10, 0.10, 0.40, 0.25, 0.05, 0.10),
    "货币ETF": (0.05, 0.05, 0.50, 0.25, 0.05, 0.10),
    "沪深300ETF": (0.20, 0.25, 0.25, 0.10, 0.10, 0.10),
    "中证500ETF": (0.20, 0.25, 0.25, 0.10, 0.10, 0.10),
    "中证1000ETF": (0.20, 0.25, 0.25, 0.10, 0.10, 0.10),
    "科创板ETF": (0.25, 0.30, 0.20, 0.05, 0.10, 0.10),
    "创业板ETF": (0.25, 0.30, 0.20, 0.05, 0.10, 0.10),
    "A50ETF": (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "A500ETF": (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "上证50ETF": (0.20, 0.25, 0.25, 0.10, 0.10, 0.10),
    "红利ETF": (0.30, 0.25, 0.20, 0.10, 0.10, 0.05),
    "SmartBetaETF": (0.30, 0.25, 0.20, 0.10, 0.10, 0.05),
    "港股ETF": (0.25, 0.20, 0.25, 0.15, 0.05, 0.10),
    "美股ETF": (0.20, 0.20, 0.25, 0.20, 0.05, 0.10),
    "跨境ETF": (0.20, 0.20, 0.20, 0.20, 0.10, 0.10),
    "商品ETF": (0.20, 0.25, 0.30, 0.10, 0.05, 0.10),
    "REITs": (0.20, 0.30, 0.30, 0.10, 0.05, 0.05),
    "科技ETF": (0.35, 0.30, 0.20, 0.05, 0.10, 0.00),
    "宏观ETF": (0.35, 0.30, 0.20, 0.05, 0.10, 0.00),
    "增强型ETF": (0.30, 0.20, 0.25, 0.05, 0.10, 0.10),
    "其他ETF": (0.25, 0.25, 0.25, 0.10, 0.10, 0.05),
}

DIM_NAMES = ["return", "risk", "liquidity", "cost", "stability", "tracking"]


def get_weights(category: str) -> list[float]:
    w = WEIGHT_MATRIX.get(category, (0.20, 0.20, 0.20, 0.15, 0.15, 0.10))
    return list(w)


# ════════════════════════════════════════════════════════════════
# 评分核心 — 百分位归一化（框架 5.1 节 Method A）
# ════════════════════════════════════════════════════════════════
def percentile_rank(values: list[float], higher_is_better: bool = True) -> list[float]:
    """
    品类内百分位归一化（框架 5.1 Method A）
    rank_pct = (排序位置 + 1) / (总数 + 1)
    score = max(0, min(100, 100 * (1 - rank_pct * 1.2)))
    """
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [50.0]

    arr = np.array(values, dtype=float)
    order = np.argsort(-arr) if higher_is_better else np.argsort(arr)
    ranks = np.empty(n, dtype=float)
    for i, pos in enumerate(order):
        ranks[pos] = i + 1

    rank_pct = ranks / (n + 1)
    scores = np.clip(100 * (1 - rank_pct * 1.2), 0, 100)
    return scores.tolist()


def linear_score(value: float, x1: float, y1: float, x2: float, y2: float) -> float:
    if x2 == x1:
        return 50.0
    score = y1 + (value - x1) * (y2 - y1) / (x2 - x1)
    return float(max(0, min(100, score)))


def parse_rank(rank_str: str) -> float | None:
    if rank_str is None or not isinstance(rank_str, str):
        return None
    try:
        parts = rank_str.strip().split("/")
        if len(parts) != 2:
            return None
        return int(parts[0]) / int(parts[1])
    except (ValueError, IndexError):
        return None


# ════════════════════════════════════════════════════════════════
# 维度评分函数
# ════════════════════════════════════════════════════════════════


def score_return_dim(ach_df: pd.DataFrame) -> dict:
    """收益：多周期加权"""
    metrics = {}
    total_w = 0.0
    weighted_ret = 0.0

    for year, w in [("2025", 0.35), ("2024", 0.25), ("2023", 0.15)]:
        rows = ach_df[ach_df["周期"] == year]
        if not rows.empty:
            ret = rows.iloc[0]["本产品区间收益"]
            if pd.notna(ret):
                weighted_ret += float(ret) * w
                total_w += w
                metrics[f"R_{year}"] = float(ret)

    ytd = ach_df[ach_df["周期"] == "今年以来"]
    if not ytd.empty:
        ret = ytd.iloc[0]["本产品区间收益"]
        if pd.notna(ret):
            weighted_ret += float(ret) * 0.25
            total_w += 0.25
            metrics["R_ytd"] = float(ret)

    metrics["weighted_return"] = weighted_ret / total_w if total_w > 0 else None

    all_ranks = []
    for period in ["今年以来", "近1年", "近3年"]:
        rows = ach_df[ach_df["周期"] == period]
        if not rows.empty:
            rp = parse_rank(rows.iloc[0]["周期收益同类排名"])
            if rp is not None:
                all_ranks.append(rp)
    metrics["avg_rank"] = float(np.mean(all_ranks)) if all_ranks else None
    return metrics


def score_risk_dim(ach_df: pd.DataFrame) -> dict:
    """风险：从雪球数据获取最大回撤"""
    all_dds = []
    for _, row in ach_df.iterrows():
        dd = row["本产品最大回撤"]
        if pd.notna(dd):
            all_dds.append(float(dd))

    max_dd = max(all_dds) if all_dds else None
    return {"max_dd": -abs(max_dd) if max_dd is not None else None}


def score_cost_dim(code: str, fee_map: dict) -> dict:
    """成本：管理费 + 托管费"""
    mgmt_fee, cust_fee = fee_map.get(code, (0.50, 0.10))
    total_fee = mgmt_fee + cust_fee
    fee_score = linear_score(total_fee, 0.15, 100, 1.0, 0)
    return {"total_fee": total_fee, "fee_score": fee_score}


def score_stability_dim(ach_df: pd.DataFrame) -> dict:
    """稳定性：排名一致性"""
    annual_ranks = []
    for year in ["2025", "2024", "2023"]:
        rows = ach_df[ach_df["周期"] == year]
        if not rows.empty:
            rp = parse_rank(rows.iloc[0]["周期收益同类排名"])
            if rp is not None:
                annual_ranks.append(rp)

    if len(annual_ranks) < 2:
        return {"mean_rank": None, "std_rank": None, "n_years": len(annual_ranks)}
    return {
        "mean_rank": float(np.mean(annual_ranks)),
        "std_rank": float(np.std(annual_ranks)),
        "n_years": len(annual_ranks),
    }


# ════════════════════════════════════════════════════════════════
# 置信度评估（框架 5.4 节）
# ════════════════════════════════════════════════════════════════
def calc_confidence(ach_df: pd.DataFrame) -> dict:
    annual_periods = [p for p in ach_df["周期"].unique() if p.isdigit()]
    n_annual = len(annual_periods)

    if n_annual >= 3:
        completeness, timespan = 70, 100
    elif n_annual >= 1:
        completeness, timespan = 50, 70
    else:
        completeness, timespan = 20, 20

    return {
        "confidence": round((completeness + timespan) / 2, 1),
        "completeness": completeness,
        "timespan": timespan,
        "n_annual_periods": n_annual,
    }


# ════════════════════════════════════════════════════════════════
# 主评价流程
# ════════════════════════════════════════════════════════════════


def compute_raw_metrics(ach_data: pd.DataFrame, fee_map: dict) -> dict:
    """第一遍：计算所有基金的原始指标"""
    all_metrics = {}
    for code in ach_data["fund_code"].unique():
        sub = ach_data[ach_data["fund_code"] == code]
        all_metrics[code] = {
            "code": code,
            "ret_metrics": score_return_dim(sub),
            "risk_metrics": score_risk_dim(sub),
            "cost_metrics": score_cost_dim(code, fee_map),
            "stab_metrics": score_stability_dim(sub),
            "confidence": calc_confidence(sub),
        }
    return all_metrics


def build_category_groups(ach_data: pd.DataFrame, fee_map: dict) -> tuple[dict, dict]:
    """按品类分组"""
    el = pd.read_parquet(ETF_LIST)
    el["clean_code"] = el["etf_code"].str.replace(r"\.(SZ|SH)$", "", regex=True)
    name_map = dict(zip(el["clean_code"], el["name"], strict=False))

    cat_groups: dict[str, list] = {}

    for code in ach_data["fund_code"].unique():
        name = name_map.get(code, code)
        cat = classify_etf(name)
        if cat not in cat_groups:
            cat_groups[cat] = []
        cat_groups[cat].append({"code": code, "name": name})

    raw = compute_raw_metrics(ach_data, fee_map)
    for cat, items in cat_groups.items():
        for item in items:
            item["raw"] = raw.get(item["code"], {})
        # 排除 其他ETF 里明显非ETF的产品（如没有 fee 数据的）
        if cat == "其他ETF":
            cat_groups[cat] = [
                it
                for it in items
                if it["raw"].get("cost_metrics", {}).get("total_fee", 0) > 0
            ]

    return cat_groups


def evaluate_category(items: list[dict], category: str) -> list[dict]:
    """对一个品类内的所有基金做百分位归一化 + 加权评分"""
    weights = get_weights(category)

    # 1st pass: 收集各维度原始值
    ret_vals, cost_vals, risk_scores, stab_scores = [], [], [], []

    for item in items:
        raw = item.get("raw", {})
        ret_raw = raw.get("ret_metrics", {}).get("weighted_return")
        cost_raw = raw.get("cost_metrics", {}).get("total_fee")

        ret_vals.append(float(ret_raw) if ret_raw is not None else 0.0)
        cost_vals.append(float(cost_raw) if cost_raw is not None else 0.6)

        risk_m = raw.get("risk_metrics", {})
        max_dd = risk_m.get("max_dd")
        if max_dd is not None:
            is_pure_bond = category in (
                "利率债ETF",
                "信用债ETF",
                "公司债ETF",
                "短融ETF",
                "科创债ETF",
            )
            x1, x2 = (0.5, 10) if is_pure_bond else (5, 40)
            risk_s = linear_score(abs(max_dd), x1, 100, x2, 0)
        else:
            risk_s = 50.0
        risk_scores.append(risk_s)

        stab_raw = raw.get("stab_metrics", {}).get("mean_rank")
        stab_scores.append(float(stab_raw) if stab_raw is not None else 0.5)

    # 2nd pass: 百分位归一化
    ret_p = percentile_rank(ret_vals, higher_is_better=True)
    cost_p = percentile_rank(cost_vals, higher_is_better=False)
    risk_p = percentile_rank(risk_scores, higher_is_better=True)
    stab_p = percentile_rank(stab_scores, higher_is_better=False)

    results = []
    for i, item in enumerate(items):
        dims = {
            "return": round(ret_p[i], 1),
            "risk": round(risk_p[i], 1),
            "cost": round(cost_p[i], 1),
            "stability": round(stab_p[i], 1),
            "liquidity": 50.0,
            "tracking": 50.0,
        }
        total = round(sum(dims[dn] * w for dn, w in zip(DIM_NAMES, weights, strict=False)), 1)

        raw = item.get("raw", {})
        conf = raw.get("confidence", {})

        results.append(
            {
                "code": item["code"],
                "name": item["name"],
                "category": category,
                "total_score": total,
                "dim_scores": dims,
                "confidence": conf.get("confidence", 0),
                "n_annual_periods": conf.get("n_annual_periods", 0),
                "weighted_return": raw.get("ret_metrics", {}).get("weighted_return"),
                "max_dd": raw.get("risk_metrics", {}).get("max_dd"),
                "total_fee": raw.get("cost_metrics", {}).get("total_fee", 0),
                "avg_rank": raw.get("ret_metrics", {}).get("avg_rank"),
                "raw": raw,
                "tags": [],
            }
        )

    results.sort(key=lambda r: r["total_score"], reverse=True)
    for rank, r in enumerate(results, 1):
        r["category_rank"] = rank

    return results


# ════════════════════════════════════════════════════════════════
# 标签系统（框架 6 章）
# ════════════════════════════════════════════════════════════════
def assign_tags_framework(result: dict) -> list[str]:
    tags = []
    dims = result.get("dim_scores", {})
    if result.get("category_rank") == 1 and all(
        dims.get(k, 0) > 50 for k in ("return", "risk", "cost")
    ):
        tags.append("品类标杆")
    if result.get("total_fee", 1) < 0.20:
        tags.append("低成本选择")
    if result.get("confidence", 0) < 50:
        tags.append("数据有限")
    if result.get("n_annual_periods", 0) < 2:
        tags.append("新基金")
    if result.get("avg_rank") is not None and result.get("avg_rank", 1) < 0.3:
        tags.append("同类排名前列")
    return tags


# ════════════════════════════════════════════════════════════════
# 报告生成（框架 7 章）
# ════════════════════════════════════════════════════════════════
def star_str(score: float) -> str:
    if score >= 75:
        return "五星"
    if score >= 60:
        return "四星"
    if score >= 45:
        return "三星"
    if score >= 30:
        return "二星"
    return "一星"


def generate_category_report(results: list[dict], category: str) -> str:
    lines = [f"### {category}\n"]
    lines.append(
        "| 排名 | 代码 | 名称 | 总分 | 收益 | 风险 | 成本 | 稳定 | 置信度 | 费率% | 收益% | 星级 | 标签 |"
    )
    lines.append(
        "|------|------|------|------|------|------|------|------|--------|-------|-------|------|------|"
    )
    for r in results[:10]:
        dims = r["dim_scores"]
        tags = ", ".join(r.get("tags", []))[:30]
        ret_v = (
            f"{r['weighted_return']:.1f}" if r["weighted_return"] is not None else "N/A"
        )
        lines.append(
            f"| {r['category_rank']} | {r['code']} | {r['name'][:18]} | **{r['total_score']:.0f}** "
            f"| {dims['return']:.0f} | {dims['risk']:.0f} | {dims['cost']:.0f} | {dims['stability']:.0f} "
            f"| {r['confidence']:.0f} | {r['total_fee']:.2f} | {ret_v} "
            f"| {star_str(r['total_score'])} | {tags} |"
        )
    lines.append("")
    return "\n".join(lines)


def generate_report(all_results: dict, timestamp: str) -> str:
    lines = [
        f"# ETF 综合评分报告 ({timestamp})",
        "",
        "> 方法：品类内百分位归一化（框架文档 v1.0）",
        "> 数据源：雪球多周期业绩 + 费率",
        "> 维度：收益 | 风险 | 成本 | 稳定性（流动性/跟踪质量因缺日频数据暂用默认值）",
        "> 数据日期：2026-06-30",
        "",
        "---",
        "",
    ]
    for cat in sorted(all_results.keys()):
        results = all_results[cat]
        if results:
            lines.append(generate_category_report(results, cat))

    all_scores = [
        r["total_score"] for cat_results in all_results.values() for r in cat_results
    ]
    all_codes = sum(len(v) for v in all_results.values())
    lines += [
        "## 统计摘要\n",
        f"- 覆盖品类: {len(all_results)} 个",
        f"- 覆盖基金: {all_codes} 只",
        f"- 总分范围: {min(all_scores):.0f} ~ {max(all_scores):.0f}"
        if all_scores
        else "",
        f"- 中位数: {np.median(all_scores):.1f}" if all_scores else "",
        "",
        "---",
        f"*生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}*",
    ]
    return "\n".join(lines)


def old_method_single(code: str, raw: dict) -> float:
    """模拟旧系统的绝对阈值评分"""
    ret_m = raw.get("ret_metrics", {})
    cost_m = raw.get("cost_metrics", {})
    weighted_ret = ret_m.get("weighted_return")
    total_fee = cost_m.get("total_fee", 0.6)
    ret_score = (
        np.tanh(max(float(weighted_ret), 0) / 40) * 100
        if weighted_ret is not None
        else 50
    )
    cost_score = linear_score(total_fee, 0.15, 100, 1.0, 0)
    return round(ret_score * 0.5 + cost_score * 0.3 + 50 * 0.2, 1)


def generate_comparison(all_results_framework: dict) -> str:
    lines = [
        "## 新老评分方法对比\n",
        "> 旧方法（DingTalk FC）: 绝对阈值线性分 + tanh 压缩",
        "> 新方法（框架 v1.0）: 品类内百分位归一化（Method A）\n",
    ]
    for cat, results in sorted(all_results_framework.items()):
        for r in results[:5]:
            old = old_method_single(r["code"], r.get("raw", {}))
            new = r["total_score"]
            diff = new - old
            note = ""
            if diff > 15:
                note = "新方法显著提升"
            elif diff < -15:
                note = "新方法显著下降"
            lines.append(
                f"| {r['code']} | {r['name'][:16]} | {cat[:8]} | {old:.0f} | {new:.0f} | {diff:+.0f} | {note} |"
            )
        lines.extend([f"| ... | (品类内共{len(results)}只)", "", ""])
    return "\n".join(lines)


# ════════════════════════════════════════════════════════════════
# 主入口
# ════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="全品类 ETF/基金框架评价")
    parser.add_argument(
        "--category", type=str, default=None, help="指定品类，如 利率债ETF"
    )
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    print(f"== ETF/基金框架评价 ({timestamp}) ==\n")

    print("加载数据...")
    ach_data = pd.read_parquet(ACH_DATA)
    fees = pd.read_parquet(FEE_DATA)

    fee_map = {}
    for _, row in fees.iterrows():
        code = row["fund_code"].replace(".SZ", "").replace(".SH", "")
        fee_map[code] = (float(row["management_fee"]), float(row["custodian_fee"]))

    print(f"  雪球业绩: {ach_data['fund_code'].nunique()} 只")
    print(f"  费率数据: {len(fees)} 条\n")

    print("构建品类分组...")
    cat_groups = build_category_groups(ach_data, fee_map)
    print(f"  共 {len(cat_groups)} 个品类\n")
    for cat, items in sorted(cat_groups.items()):
        print(f"  {cat}: {len(items)} 只")

    target_categories = [args.category] if args.category else sorted(cat_groups.keys())
    all_results = {}
    all_flat = []

    for cat in target_categories:
        items = cat_groups.get(cat, [])
        if not items:
            continue
        print(f"\n评价 {cat} ({len(items)} 只)...")
        results = evaluate_category(items, cat)
        for r in results:
            r["tags"] = assign_tags_framework(r)
        all_results[cat] = results

        for r in results:
            all_flat.append(
                {
                    "code": r["code"],
                    "name": r["name"],
                    "category": r["category"],
                    "total_score": r["total_score"],
                    "d_return": r["dim_scores"]["return"],
                    "d_risk": r["dim_scores"]["risk"],
                    "d_cost": r["dim_scores"]["cost"],
                    "d_stability": r["dim_scores"]["stability"],
                    "confidence": r["confidence"],
                    "weighted_return": r["weighted_return"],
                    "total_fee": r["total_fee"],
                    "max_dd": r["max_dd"],
                    "category_rank": r["category_rank"],
                    "tags": ",".join(r.get("tags", [])),
                }
            )

        if results:
            for r in results[:3]:
                print(
                    f"  #{r['category_rank']} {r['code']} {r['name'][:20]}: {r['total_score']}分"
                )

    # 保存
    flat_df = pd.DataFrame(all_flat)
    flat_df.to_parquet(f"{OUTPUT_DIR}/framework_eval_{timestamp}.parquet", index=False)
    flat_df.to_csv(
        f"{OUTPUT_DIR}/framework_eval_{timestamp}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(f"\n全量数据已保存到 output/framework_eval_{timestamp}.csv")

    for cat, results in all_results.items():
        cat_df = pd.DataFrame(
            [
                {
                    "code": r["code"],
                    "name": r["name"],
                    "total_score": r["total_score"],
                    **r["dim_scores"],
                    "total_fee": r["total_fee"],
                    "weighted_return": r["weighted_return"],
                    "max_dd": r["max_dd"],
                    "confidence": r["confidence"],
                    "category_rank": r["category_rank"],
                    "tags": ",".join(r.get("tags", [])),
                }
                for r in results
            ]
        )
        cat_df.to_csv(
            f"{OUTPUT_DIR}/framework_eval_{cat}_{timestamp}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    report = generate_report(all_results, timestamp)
    report += "\n" + generate_comparison(all_results)

    report_path = f"{OUTPUT_DIR}/framework_eval_report_{timestamp}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"报告已保存到 {report_path}")

    print("\n" + "=" * 60)
    print("新旧方法对比（节选）")
    print("=" * 60)
    for cat, results in sorted(all_results.items()):
        for r in results[:3]:
            old = old_method_single(r["code"], r.get("raw", {}))
            new = r["total_score"]
            print(
                f"  {r['code']} {r['name'][:16]}: 旧{old:.0f} → 新{new:.0f} ({new - old:+.0f}分)"
            )
    print()


if __name__ == "__main__":
    main()
