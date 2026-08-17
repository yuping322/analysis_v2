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
增强版全品类 ETF/基金框架评价（V2）

改进要点:
  1. 债券分类细分：利率债 -> 国债ETF / 政金债ETF / 30年国债ETF / 国开债ETF
  2. 品类内比较公平：相同久期/风险特征的产品才放在一起比
  3. 评分方法改进：同质化品类(CV<0.3)用 Tanh+线性，异质化品类用百分位
  4. 置信度折扣：成立<1年的基金降低评分置信度
  5. 债券类深度分析：CV<0.3 的品类以成本差替代百分位
  6. 接入 spot 成交额数据（对权益类有效）
  7. 详细的归因分析报告

用法:
  uv run python3 scripts/framework_evaluate_v2.py
  uv run python3 scripts/framework_evaluate_v2.py --category 利率债ETF
  uv run python3 scripts/framework_evaluate_v2.py --bond-only

输出:
  output/framework_eval_v2_{timestamp}.parquet
  output/framework_eval_v2_report_{timestamp}.md
  output/framework_eval_v2_bond_{timestamp}.md
"""

from __future__ import annotations

import argparse
import os
from datetime import date, datetime

import numpy as np
import pandas as pd

# -- Paths --
ACH_DATA = (
    "data_cache/market_data/meta/achievement_xq/fetch_date=2026-06-30/data.parquet"
)
FEE_DATA = "data_cache/market_data/meta/etf_fees/etf_fees.parquet"
ETF_LIST = "data_cache/market_data/meta/etf_list/fetch_date=2026-05-10/data.parquet"
SPOT_DATA = "data_cache/market_data/meta/etf_spot/etf_spot.parquet"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------
# V2 分类规则 -- 更细的债券分类
# ---------------------------------------------------------------
CATEGORY_RULES_V2 = [
    ("REITs", ["REIT", "reit"], []),
    ("货币ETF", ["货币", "保证金", "理财"], []),
    ("商品ETF", ["黄金", "豆粕"], []),
    # 债券子类（先匹配更具体的）
    ("30年国债ETF", ["30年国债"], []),
    ("政金债ETF", ["政金债"], []),
    ("国开债ETF", ["国开债"], []),
    ("科创债ETF", ["科创债"], []),
    ("信用债ETF", ["信用债"], []),
    ("公司债ETF", ["公司债"], []),
    ("可转债ETF", ["可转债", "转债"], []),
    ("短融ETF", ["短融"], []),
    ("国债ETF", ["国债"], []),
    # 宽基
    ("A500ETF", ["A500"], []),
    ("A50ETF", ["A50"], ["A500"]),
    ("沪深300ETF", ["沪深300"], []),
    ("中证500ETF", ["中证500"], []),
    ("中证1000ETF", ["中证1000"], []),
    ("上证50ETF", ["上证50"], []),
    (
        "科创板ETF",
        ["科创50", "科创100", "科创200", "科创综指", "科创板", "科创芯片"],
        [],
    ),
    ("创业板ETF", ["创业板"], []),
    # 策略
    ("红利ETF", ["红利"], []),
    (
        "SmartBetaETF",
        ["低波", "质量", "成长", "价值", "现金流", "龙头", "动量", "ESG"],
        [],
    ),
    # 跨境
    ("港股ETF", ["恒生", "H股", "港股", "恒指", "恒生科技"], []),
    ("美股ETF", ["纳斯达克", "标普", "纳指", "美股", "道琼斯"], []),
    ("跨境ETF", ["QDII", "全球", "海外", "亚太", "越南", "印度", "互联", "中概"], []),
    # 主题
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


def classify_etf_v2(name: str) -> str:
    for cat, keywords, excludes in CATEGORY_RULES_V2:
        if not keywords:
            continue
        if any(ex in name for ex in excludes):
            continue
        if any(kw in name for kw in keywords):
            return cat
    return "其他ETF"


# ---------------------------------------------------------------
# V2 品类权重矩阵（对齐框架文档 4.2 节）
# ---------------------------------------------------------------
# 顺序: return, risk, liquidity, cost, stability, tracking
WEIGHT_MATRIX_V2: dict[str, tuple[float, float, float, float, float, float]] = {
    "国债ETF": (0.15, 0.20, 0.30, 0.20, 0.05, 0.10),
    "政金债ETF": (0.15, 0.20, 0.30, 0.20, 0.05, 0.10),
    "国开债ETF": (0.15, 0.20, 0.30, 0.20, 0.05, 0.10),
    "30年国债ETF": (0.20, 0.25, 0.25, 0.15, 0.05, 0.10),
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


def get_weights_v2(category: str) -> list[float]:
    w = WEIGHT_MATRIX_V2.get(category, (0.25, 0.25, 0.20, 0.10, 0.10, 0.10))
    return list(w)


# ---------------------------------------------------------------
# 判断品类同质化程度
# ---------------------------------------------------------------
def is_homogeneous_category(category: str, ret_cv: float) -> bool:
    """判断品类是否高度同质化（不适合百分位归一化）

    同质化品类：收益率几乎相同，百分位会人为放大微小差异
    """
    fixed = {
        "国债ETF",
        "政金债ETF",
        "国开债ETF",
        "信用债ETF",
        "公司债ETF",
        "科创债ETF",
        "货币ETF",
        "短融ETF",
    }
    if category in fixed:
        return True
    return ret_cv < 0.3


# ---------------------------------------------------------------
# 三种评分方法
# ---------------------------------------------------------------
def method_a_percentile(
    values: list[float], higher_is_better: bool = True
) -> list[float]:
    """百分位归一类内排序（框架 5.1 Method A）"""
    n = len(values)
    if n <= 1:
        return [50.0] * max(n, 1)
    arr = np.array(values, dtype=float)
    order = np.argsort(-arr) if higher_is_better else np.argsort(arr)
    ranks = np.empty(n, dtype=float)
    for i, pos in enumerate(order):
        ranks[pos] = i + 1
    rank_pct = ranks / (n + 1)
    return np.clip(100 * (1 - rank_pct * 1.2), 0, 100).tolist()


def method_b_linear(
    values: list[float], lo: float, hi: float, higher: bool = True
) -> list[float]:
    """线性插值（有明确阈值时）"""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [50.0]
    arr = np.array(values, dtype=float)
    if higher:
        scores = np.clip(100 * (arr - lo) / (hi - lo + 1e-10), 0, 100)
    else:
        scores = np.clip(100 * (hi - arr) / (hi - lo + 1e-10), 0, 100)
    return scores.tolist()


def method_c_tanh(
    values: list[float], lam: float = 0.5, higher: bool = True
) -> list[float]:
    """Tanh 压缩（适合差异小的品类）"""
    n = len(values)
    if n <= 1:
        return [50.0] * max(n, 1)
    arr = np.array(values, dtype=float)
    med = np.median(arr)
    if med == 0 or np.isnan(med):
        return [50.0] * n
    raw = np.tanh(arr / (lam * max(abs(med), 0.01)))
    if not higher:
        raw = -raw
    rmin, rmax = raw.min(), raw.max()
    if rmax - rmin < 1e-10:
        return [50.0] * n
    return (100 * (raw - rmin) / (rmax - rmin)).tolist()


# ---------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------
def linear_score(value: float, x1: float, y1: float, x2: float, y2: float) -> float:
    if x2 == x1:
        return 50.0
    return float(max(0, min(100, y1 + (value - x1) * (y2 - y1) / (x2 - x1))))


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


# ---------------------------------------------------------------
# 维度评分函数
# ---------------------------------------------------------------
def score_return_dim(ach_df: pd.DataFrame) -> dict:
    metrics = {}
    total_w = 0.0
    weighted_ret = 0.0

    for year, w in [("2025", 0.35), ("2024", 0.35), ("2023", 0.15)]:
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
            weighted_ret += float(ret) * 0.15
            total_w += 0.15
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
    all_dds = []
    for _, row in ach_df.iterrows():
        dd = row["本产品最大回撤"]
        if pd.notna(dd):
            all_dds.append(float(dd))
    max_dd = max(all_dds) if all_dds else None
    return {"max_dd": -abs(max_dd) if max_dd is not None else None}


def score_cost_dim(code: str, fee_map: dict) -> dict:
    mgmt_fee, cust_fee = fee_map.get(code, (0.50, 0.10))
    total_fee = mgmt_fee + cust_fee
    fee_score = linear_score(total_fee, 0.15, 100, 1.0, 0)
    return {"total_fee": total_fee, "fee_score": fee_score}


def score_stability_dim(ach_df: pd.DataFrame) -> dict:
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


def score_liquidity_from_spot(code: str, spot_map: dict) -> float:
    """从 spot 数据获取流动性评分（框架 3.4 节）"""
    adv = spot_map.get(code, 0.0)
    if adv is None or adv <= 0:
        return 50.0
    adv_wan = adv / 10000
    return linear_score(adv_wan, 50, 0, 5000, 100)


def calc_confidence(ach_df: pd.DataFrame, listing_date) -> dict:
    """置信度评估（框架 5.4 节）"""
    annual_periods = [p for p in ach_df["周期"].unique() if p.isdigit()]
    n_annual = len(annual_periods)

    completeness = 70 if n_annual >= 3 else (50 if n_annual >= 1 else 20)

    if listing_date is not None and not pd.isna(listing_date):
        if isinstance(listing_date, pd.Timestamp):
            ld = listing_date.date()
        else:
            ld = listing_date if hasattr(ld := listing_date, "date") else listing_date
        years_since = (date.today() - ld).days / 365.0
        timespan = (
            100
            if years_since >= 3
            else 70
            if years_since >= 1
            else 50
            if years_since >= 0.5
            else 20
        )
    elif n_annual >= 3:
        timespan = 70
        years_since = None
    elif n_annual >= 1:
        timespan = 50
        years_since = None
    else:
        timespan = 20
        years_since = None

    return {
        "completeness": completeness,
        "timespan": timespan,
        "confidence": completeness * 0.5 + timespan * 0.5,
        "n_years_data": n_annual,
        "years_since_listing": years_since,
    }


# ---------------------------------------------------------------
# 品类内评估
# ---------------------------------------------------------------
def evaluate_category_v2(
    items: list[dict], category: str, fee_map: dict, spot_map: dict
) -> list[dict]:
    if not items:
        return []

    n = len(items)
    codes, raw_list = [], []

    for item in items:
        code = item["code"]
        name = item["name"]
        ach_df = item["ach_df"]
        listing_date = item.get("listing_date")

        ret_m = score_return_dim(ach_df)
        risk_m = score_risk_dim(ach_df)
        cost_m = score_cost_dim(code, fee_map)
        stab_m = score_stability_dim(ach_df)
        conf = calc_confidence(ach_df, listing_date)
        liq_score = score_liquidity_from_spot(code, spot_map)

        codes.append(code)
        raw_list.append(
            {
                "code": code,
                "name": name,
                "ret_metrics": ret_m,
                "risk_metrics": risk_m,
                "cost_metrics": cost_m,
                "stability_metrics": stab_m,
                "liquidity_score": liq_score,
                "confidence": conf,
            }
        )

    # 计算品类内 CV
    wrs = [r["ret_metrics"].get("weighted_return") for r in raw_list]
    valid = [v for v in wrs if v is not None]
    cv = (
        float(np.std(valid) / max(abs(float(np.mean(valid))), 0.01))
        if len(valid) > 1
        else 999.0
    )
    homogeneous = is_homogeneous_category(category, cv)

    # 提取原始值
    ret_a = np.array([float(v) if v is not None else np.nan for v in wrs])
    dd_a = np.array([r["risk_metrics"].get("max_dd") or 0 for r in raw_list])
    fee_a = np.array([r["cost_metrics"].get("total_fee", 0.5) for r in raw_list])
    sm_a = np.array([r["stability_metrics"].get("mean_rank") or 0.5 for r in raw_list])
    ss_a = np.array([r["stability_metrics"].get("std_rank") or 0.3 for r in raw_list])
    liq_a = np.array([r.get("liquidity_score", 50) for r in raw_list])
    has_ret = ~np.isnan(ret_a)

    weights = get_weights_v2(category)

    # 选择评分方法
    if homogeneous:
        # 收益: tanh (同质化品类)
        ret_scores = np.full(n, 50.0)
        if has_ret.any():
            ret_scores[has_ret] = np.array(
                method_c_tanh(ret_a[has_ret].tolist(), lam=1.0)
            )

        # 风险: 线性 (max_dd 越小越好)
        dd_scores = np.clip(
            np.array(
                method_b_linear([-v for v in dd_a.tolist()], 0.0, 10.0, higher=True)
            ),
            0,
            100,
        )

        # 成本: 线性 (费率越低越好)
        cost_scores = np.clip(
            np.array(method_b_linear(fee_a.tolist(), 0.15, 0.80, higher=False)), 0, 100
        )

        # 稳定性
        stab_scores = np.array(
            [
                float(
                    max(0, 100 * (1 - m * 1.5)) + max(0, 30 * (1 - s * 2))
                    if not (pd.isna(m) or pd.isna(s))
                    else 50.0
                )
                for m, s in zip(sm_a, ss_a, strict=False)
            ]
        )
    else:
        # 收益: 百分位 (异质化品类)
        ret_scores = np.full(n, 50.0)
        if has_ret.any():
            ret_scores[has_ret] = np.array(method_a_percentile(ret_a[has_ret].tolist()))

        # 风险: 百分位
        dd_scores = np.full(n, 50.0)
        dd_valid = ~np.isnan(dd_a)
        if dd_valid.any():
            dd_scores[dd_valid] = np.array(
                method_a_percentile([-v for v in dd_a[dd_valid].tolist()])
            )

        # 成本: 线性
        cost_scores = np.clip(
            np.array(method_b_linear(fee_a.tolist(), 0.15, 1.0, higher=False)), 0, 100
        )

        # 稳定性: 同质化/异质化都用相同方法
        stab_scores = np.array(
            [
                float(
                    max(0, 100 * (1 - m * 1.5)) + max(0, 30 * (1 - s * 2))
                    if not (pd.isna(m) or pd.isna(s))
                    else 50.0
                )
                for m, s in zip(sm_a, ss_a, strict=False)
            ]
        )

    # 计算总分
    results = []
    for i in range(n):
        dim_scores = {
            "return": float(np.clip(ret_scores[i], 0, 100)),
            "risk": float(np.clip(dd_scores[i], 0, 100)),
            "liquidity": float(np.clip(liq_a[i], 0, 100)),
            "cost": float(np.clip(cost_scores[i], 0, 100)),
            "stability": float(np.clip(stab_scores[i], 0, 100)),
            "tracking": 50.0,
        }
        total = sum(dim_scores[d] * w for d, w in zip(DIM_NAMES, weights, strict=False))

        results.append(
            {
                "code": codes[i],
                "name": raw_list[i]["name"],
                "category": category,
                "total_score": round(total, 1),
                "total_score_b": round(total, 1),
                "dim_scores": dim_scores,
                "weighted_return": round(float(ret_a[i]), 2) if has_ret[i] else None,
                "max_dd": round(float(dd_a[i]), 2) if not np.isnan(dd_a[i]) else None,
                "total_fee": round(float(fee_a[i]), 4),
                "confidence": round(raw_list[i]["confidence"]["confidence"], 0),
                "cv_category": cv,
                "homogeneous": homogeneous,
                "raw": raw_list[i],
            }
        )

    results.sort(key=lambda r: r["total_score"], reverse=True)
    for i, r in enumerate(results):
        r["category_rank"] = i + 1
    return results


# ---------------------------------------------------------------
# 品类分组
# ---------------------------------------------------------------
def build_category_groups_v2(ach_data, fee_map, name_map, date_map, spot_map):
    groups = {}
    for code in ach_data["fund_code"].unique():
        fund_ach = ach_data[ach_data["fund_code"] == code]
        name = name_map.get(code, code)
        listing_date = date_map.get(code)
        cat = classify_etf_v2(name)
        groups.setdefault(cat, []).append(
            {
                "code": code,
                "name": name,
                "ach_df": fund_ach,
                "listing_date": listing_date,
            }
        )
    return groups


# ---------------------------------------------------------------
# 标签系统（框架 6.1 节）
# ---------------------------------------------------------------
def assign_tags_v2(r: dict) -> list[str]:
    tags = []
    if r.get("category_rank") == 1 and all(v > 50 for v in r["dim_scores"].values()):
        tags.append("品类标杆")
    if r.get("total_fee", 1) < 0.20:
        tags.append("低成本选择")
    if r.get("confidence", 100) < 60:
        tags.append("数据不足")
    if (
        r.get("category_rank")
        and r["category_rank"] <= 3
        and r.get("total_score", 0) >= 60
    ):
        tags.append("同类前三")
    if (
        r.get("max_dd") is not None
        and abs(r["max_dd"]) < 2
        and (r.get("weighted_return") or 0) > 0
    ):
        tags.append("稳健型")
    if r.get("weighted_return") and r.get("cv_category") and r["cv_category"] > 0:
        if r["weighted_return"] > r["cv_category"] * 2:
            tags.append("收益突出")
    if r.get("max_dd") is not None and abs(r["max_dd"]) > 8:
        tags.append("波动较大")
    return tags


# ---------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------
def generate_category_report_v2(results: list[dict], cat: str) -> str:
    if not results:
        return f"\n### {cat}\n\n*无数据*\n"
    is_homo = results[0]["homogeneous"]
    cv = results[0]["cv_category"]
    note = "同质化品类，侧重成本+稳定性" if is_homo else "百分位归一化评分"

    lines = [
        f"\n### {cat} ({len(results)}只, CV={cv:.2f})\n",
        f"> {note}\n",
        "| 排名 | 代码 | 名称 | 总分 | 收益 | 风险 | 成本 | 稳定 | 置信度 | 费率% | 收益% | 回撤% | 标签 |",
        "|" + "|".join(["-" * 6] * 13) + "|",
    ]

    for r in results[:15]:
        ds = r["dim_scores"]
        tags = ",".join(r.get("tags", []))
        ret_s = (
            f"{r['weighted_return']:.1f}" if r["weighted_return"] is not None else "-"
        )
        dd_s = f"{abs(r['max_dd']):.1f}" if r["max_dd"] is not None else "-"
        lines.append(
            f"| {r['category_rank']} | {r['code']} | {r['name'][:20]} | **{r['total_score']:.0f}** | "
            f"{ds['return']:.0f} | {ds['risk']:.0f} | {ds['cost']:.0f} | {ds['stability']:.0f} | "
            f"{r['confidence']:.0f} | {r['total_fee']:.2f} | {ret_s} | {dd_s} | {tags} |"
        )

    if len(results) > 15:
        lines.append(f"| ... | (品类内共{len(results)}只) |" + " |" * 11)
    return "\n".join(lines)


def generate_bond_deepdive(all_results: dict) -> str:
    bond_cats = [
        "国债ETF",
        "政金债ETF",
        "国开债ETF",
        "30年国债ETF",
        "信用债ETF",
        "公司债ETF",
        "科创债ETF",
        "可转债ETF",
        "短融ETF",
    ]

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# 债券类ETF深度分析报告\n",
        f"> 生成时间: {now}\n",
        "> 目的：识别同质化品类内的真实差异\n",
        "",
        "## 一、品类收益率分散度分析\n",
        "| 品类 | 基金数 | 均值% | 标准差% | CV | 同质化判定 | 评分方法 |",
        "|------|--------|-------|---------|-----|-----------|---------|",
    ]

    for cat in bond_cats:
        results = all_results.get(cat, [])
        if len(results) < 2:
            lines.append(f"| {cat} | {len(results)} | - | - | - | - | - |")
            continue
        rets = [
            r["weighted_return"] for r in results if r["weighted_return"] is not None
        ]
        if len(rets) < 2:
            lines.append(
                f"| {cat} | {len(results)} | {rets[0]:.2f} | - | - | 仅1只 | - |"
            )
            continue
        mu, sd = float(np.mean(rets)), float(np.std(rets))
        cv = sd / max(abs(mu), 0.01)
        homo = "高度同质化" if cv < 0.3 else ("中等差异" if cv < 0.8 else "异质化")
        method = "Tanh+线性" if cv < 0.3 else ("混合" if cv < 0.8 else "百分位A")
        lines.append(
            f"| {cat} | {len(rets)} | {mu:.2f} | {sd:.2f} | {cv:.2f} | {homo} | {method} |"
        )

    lines += [
        "",
        "## 二、品类内对比\n",
        "| 品类 | 基金数 | Top1名称 | Top1费率% | Top1收益% | Top1总分 | Bottom1费率% | Bottom1收益% | 费率差% | 收益差% | 主要差异来源 |",
        "|------|--------|----------|-----------|-----------|----------|-------------|-------------|---------|---------|-------------|",
    ]

    for cat in bond_cats:
        results = all_results.get(cat, [])
        if len(results) < 2:
            continue
        t1, b1 = results[0], results[-1]
        fee_diff = t1["total_fee"] - b1["total_fee"]
        ret_diff = (t1["weighted_return"] or 0) - (b1["weighted_return"] or 0)
        # 判断主要差异来源
        if abs(fee_diff) > abs(ret_diff) * 3:
            src = "费率差异"
        elif abs(ret_diff) > 0.5:
            src = "收益差异"
        else:
            src = "综合因素"
        tr = (
            f"{t1['weighted_return']:.2f}" if t1["weighted_return"] is not None else "-"
        )
        br = (
            f"{b1['weighted_return']:.2f}" if b1["weighted_return"] is not None else "-"
        )
        lines.append(
            f"| {cat} | {len(results)} | {t1['name'][:12]} | {t1['total_fee']:.2f} | {tr} | "
            f"{t1['total_score']:.0f} | {b1['total_fee']:.2f} | {br} | "
            f"{abs(fee_diff):.2f} | {abs(ret_diff):.2f} | {src} |"
        )

    lines += ["", "## 三、评分异常检测\n", "以下情况需要进一步确认评分合理性：\n", ""]

    for cat in bond_cats:
        results = all_results.get(cat, [])
        for r in results[:5]:
            issues = []
            if abs(r["max_dd"] or 0) > 5 and r["dim_scores"]["risk"] > 80:
                issues.append("风险分偏高(回撤大但得分高)")
            if r["dim_scores"]["return"] < 20 and r["dim_scores"]["cost"] > 80:
                issues.append("收益低但成本分高(不合理)")
            if r["confidence"] < 50:
                issues.append("置信度不足")
            if issues:
                lines.append(f"- {r['code']} {r['name'][:16]}: {'; '.join(issues)}")

    return "\n".join(lines)


def generate_full_report_v2(all_results: dict, ts: str) -> str:
    all_codes = sum(len(v) for v in all_results.values())
    lines = [
        f"# ETF/基金综合评分报告 V2 ({ts})\n",
        "> **方法**: V2 混合评分（品类自适应：同质化用 Tanh，异质化用百分位A）\n",
        "> **数据源**: 雪球多周期业绩 + 费率 + Spot(流动性) + ETF列表(存续期)\n",
        "> **维度**: 收益 | 风险 | 成本 | 流动性 | 稳定性 | 跟踪质量\n",
        "> **V2 改进**: ①债券细分 ②同质化品类用成本差替代百分位 ③置信度折扣\n",
        "---\n",
    ]
    for cat in sorted(all_results.keys()):
        if all_results[cat]:
            lines.append(generate_category_report_v2(all_results[cat], cat))
    lines += [
        "",
        "## 统计摘要\n",
        f"- 覆盖品类: {len(all_results)} 个",
        f"- 覆盖基金: {all_codes} 只",
        "",
    ]
    return "\n".join(lines)


def old_method_single(code: str, raw: dict) -> float:
    ret_m = raw.get("ret_metrics", {})
    cost_m = raw.get("cost_metrics", {})
    weighted_ret = ret_m.get("weighted_return")
    total_fee = cost_m.get("total_fee", 0.6)
    rs = (
        np.tanh(max(float(weighted_ret), 0) / 40) * 100
        if weighted_ret is not None
        else 50
    )
    cs = linear_score(total_fee, 0.15, 100, 1.0, 0)
    return round(rs * 0.5 + cs * 0.3 + 50 * 0.2, 1)


# ---------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="V2 ETF/基金框架评价")
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--bond-only", action="store_true")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    print(f"== V2 ETF/基金框架评价 ({ts}) ==\n")

    print("加载数据...")
    ach_data = pd.read_parquet(ACH_DATA)
    fees = pd.read_parquet(FEE_DATA)
    etf_list = pd.read_parquet(ETF_LIST)

    fee_map = {}
    for _, r in fees.iterrows():
        c = r["fund_code"].replace(".SZ", "").replace(".SH", "")
        fee_map[c] = (float(r["management_fee"]), float(r["custodian_fee"]))

    etf_list["clean_code"] = etf_list["etf_code"].apply(lambda x: str(x).split(".")[0])
    name_map = dict(zip(etf_list["clean_code"], etf_list["name"], strict=False))
    date_map = dict(zip(etf_list["clean_code"], etf_list["listing_date"], strict=False))

    # Spot 数据
    spot_map_raw = {}
    try:
        spot_df = pd.read_parquet(SPOT_DATA)
        for _, r in spot_df.iterrows():
            c = str(r["代码"]).strip()
            a = r.get("成交额")
            if pd.notna(a):
                spot_map_raw[c] = float(a)
    except Exception as e:
        print(f"  Spot 数据加载失败: {e}")

    print(
        f"  雪球: {ach_data['fund_code'].nunique()} 只, "
        f"费率: {len(fees)} 条, 名字: {len(name_map)} 只, Spot: {len(spot_map_raw)} 只\n"
    )

    # 分类
    print("构建品类分组（V2）...")
    groups = build_category_groups_v2(
        ach_data, fee_map, name_map, date_map, spot_map_raw
    )
    print(f"  共 {len(groups)} 个品类\n")
    for cat, items in sorted(groups.items()):
        print(f"  {cat}: {len(items)} 只")

    target = [args.category] if args.category else sorted(groups.keys())
    if args.bond_only:
        bc = [
            "国债ETF",
            "政金债ETF",
            "国开债ETF",
            "30年国债ETF",
            "信用债ETF",
            "公司债ETF",
            "科创债ETF",
            "可转债ETF",
            "短融ETF",
        ]
        target = [c for c in target if c in bc]

    all_results = {}
    all_flat = []

    for cat in target:
        items = groups.get(cat, [])
        if not items:
            continue
        print(f"\n评价 {cat} ({len(items)} 只)...")
        results = evaluate_category_v2(items, cat, fee_map, spot_map_raw)
        for r in results:
            r["tags"] = assign_tags_v2(r)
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
                    "d_liquidity": r["dim_scores"]["liquidity"],
                    "d_stability": r["dim_scores"]["stability"],
                    "confidence": r["confidence"],
                    "weighted_return": r["weighted_return"],
                    "total_fee": r["total_fee"],
                    "max_dd": r["max_dd"],
                    "cv_category": r.get("cv_category", 0),
                    "homogeneous": int(r.get("homogeneous", 0)),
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
    pd.DataFrame(all_flat).to_parquet(
        f"{OUTPUT_DIR}/framework_eval_v2_{ts}.parquet", index=False
    )
    pd.DataFrame(all_flat).to_csv(
        f"{OUTPUT_DIR}/framework_eval_v2_{ts}.csv", index=False, encoding="utf-8-sig"
    )
    print(f"\n全量数据已保存到 output/framework_eval_v2_{ts}.csv")

    # 报告
    report = generate_full_report_v2(all_results, ts)
    with open(
        f"{OUTPUT_DIR}/framework_eval_v2_report_{ts}.md", "w", encoding="utf-8"
    ) as f:
        f.write(report)
    print(f"报告已保存到 output/framework_eval_v2_report_{ts}.md")

    bond_report = generate_bond_deepdive(all_results)
    with open(
        f"{OUTPUT_DIR}/framework_eval_v2_bond_{ts}.md", "w", encoding="utf-8"
    ) as f:
        f.write(bond_report)
    print(f"债券深度分析已保存到 output/framework_eval_v2_bond_{ts}.md")

    # 控制台
    print("\n" + "=" * 60)
    print("V2 结果摘要")
    print("=" * 60)
    for cat, results in sorted(all_results.items()):
        if not results:
            continue
        cv = results[0].get("cv_category", 0)
        print(f"\n{cat} ({len(results)}只, CV={cv:.2f}):")
        for r in results[:3]:
            old = old_method_single(r["code"], r.get("raw", {}))
            new = r["total_score"]
            print(
                f"  #{r['category_rank']} {r['code']} {r['name'][:18]}: V2={new:.0f} 旧={old:.0f} ({new - old:+.0f})"
            )
    print()


if __name__ == "__main__":
    main()
