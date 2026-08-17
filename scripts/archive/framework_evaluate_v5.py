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

# -*- coding: utf-8 -*-
"""债券基金/ETF 综合评估 V5 — 基于 V4 框架改进，专注债券品类.

V5 改进 (相对 V4):
  1. ⭐ 添加排名百分位惩罚: 如果基金在各周期持续排名 > 50% 则扣分
  2. ⭐ 新基金调整: 上市 < 2 年或日行情 < 20 天, sqrt 下调
  3. ⭐ 风险惩罚加强: 最大回撤直接扣减 (re: akshare trade_score)
  4. ✅ 修正基准: 可转债→中证可转债, 主动纯债→国债指数, etc.
  5. ✅ 债券专属权重: 同质化债券成本权重更高, 收益权重更低
  6. ✅ 补充缺失债券 ETF (via akshare backfill)

用法:
  uv run python3 scripts/framework_evaluate_v5.py
  uv run python3 scripts/framework_evaluate_v5.py --min-score 60

输出:
  output/framework_eval_v5_{ts}.csv
  output/framework_eval_v5_bond_report_{ts}.md
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
from datetime import date, datetime

import numpy as np
import pandas as pd

# ── 导入 V4 基础框架 ──
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import framework_evaluate_v4 as v4

ROOT = v4.ROOT
OUTPUT_DIR = v4.OUTPUT_DIR

# =============================================================================
# V5 改进 #1: 修正基准映射 (针对债券品类)
# =============================================================================
V5_BENCHMARK_OVERRIDES: dict[str, tuple[str, str]] = {
    # 可转债应该用可转债指数
    "可转债ETF": ("000832.SH", "中证可转债指数"),
    # 主动纯债基金用国债指数 (V4 错误用了沪深300)
    "主动纯债基金": ("000012.SH", "国债指数"),
    # 30年国债用国债指数 (但波动更大)
    "30年国债ETF": ("000012.SH", "国债指数"),
    # 科创债ETF 没有专属指数, 暂用国债指数
    "科创债ETF": ("000012.SH", "国债指数"),
    # 短融用国债指数 (近似)
    "短融ETF": ("000012.SH", "国债指数"),
    # 政金债用国债指数 (近似)
    "政金债ETF": ("000012.SH", "国债指数"),
    # 国开债用国债指数 (近似)
    "国开债ETF": ("000012.SH", "国债指数"),
}

# =============================================================================
# V5 改进 #2: 债券专属权重矩阵 (同质化债券: 成本+风险权重更高, 收益更低)
# =============================================================================
V5_BOND_WEIGHTS: dict[str, tuple[float, float, float, float, float, float]] = {
    # 利率债 (高度同质化: 成本决定一切)
    "国债ETF": (0.10, 0.20, 0.10, 0.45, 0.10, 0.05),
    "政金债ETF": (0.10, 0.20, 0.10, 0.45, 0.10, 0.05),
    "国开债ETF": (0.10, 0.20, 0.10, 0.45, 0.10, 0.05),
    "30年国债ETF": (0.20, 0.30, 0.10, 0.25, 0.10, 0.05),
    # 信用债 (有一定差异: 久期/信用风险)
    "信用债ETF": (0.15, 0.25, 0.10, 0.35, 0.10, 0.05),
    "公司债ETF": (0.15, 0.25, 0.10, 0.35, 0.10, 0.05),
    "科创债ETF": (0.20, 0.25, 0.15, 0.25, 0.10, 0.05),
    # 可转债 (兼具股性: 收益更重要)
    "可转债ETF": (0.30, 0.30, 0.15, 0.10, 0.10, 0.05),
    # 短融 (超短久期: 成本+流动性最关键)
    "短融ETF": (0.05, 0.10, 0.20, 0.50, 0.10, 0.05),
    # 城投债/地方债 (同质化较高)
    "城投债ETF": (0.15, 0.25, 0.10, 0.35, 0.10, 0.05),
    "地方债ETF": (0.10, 0.20, 0.10, 0.45, 0.10, 0.05),
    # 主动纯债基金 (基金经理能力更重要)
    "主动纯债基金": (0.30, 0.30, 0.00, 0.15, 0.25, 0.00),
    "主动混合债券基金": (0.30, 0.30, 0.00, 0.15, 0.25, 0.00),
}


# =============================================================================
# V5 改进 #3: rank% 惩罚 + 新基金调整 + 风险惩罚
# =============================================================================
def parse_rank_pct(rank_str: str) -> float | None:
    """解析 '周期收益同类排名' 字符串如 '244/558' → 百分位 43.7%"""
    if not isinstance(rank_str, str) or "/" not in rank_str:
        return None
    try:
        num, denom = rank_str.split("/")
        return int(num) / int(denom) * 100
    except (ValueError, ZeroDivisionError):
        return None


def compute_rank_penalty(ach_df: pd.DataFrame) -> tuple[float, float]:
    """计算 rank% 惩罚.

    逻辑: 取近1月/近3月/近6月/今年以来/近1年的平均 rank%
        - avg_rank% > 50%: penalty = (avg_rank% - 50%) * 0.6 (最高 30 分扣减)
        - avg_rank% < 20%: bonus = (20% - avg_rank%) * 0.5 (最高 10 分奖励)

    参考: akshare trade_score → 如果 YTD + 去年皆 > 50% → penalty=-30

    Returns:
        (penalty, avg_rank_pct) — penalty 是负数 (扣分) 或正数 (奖励)
    """
    periods_of_interest = ["近1月", "近3月", "近6月", "今年以来", "近1年"]

    rank_pcts = []
    for _, r in ach_df.iterrows():
        period = str(r.get("周期", ""))
        if period not in periods_of_interest:
            continue
        rank_str = r.get("周期收益同类排名")
        rp = parse_rank_pct(rank_str)
        if rp is not None:
            rank_pcts.append(rp)

    if not rank_pcts:
        return 0.0, 50.0

    avg_rank_pct = float(np.mean(rank_pcts))

    if avg_rank_pct > 50:
        # 持续排名靠后 → 扣分
        penalty = -(avg_rank_pct - 50) * 0.6
        penalty = max(penalty, -30.0)  # 最多扣 30 分
    elif avg_rank_pct < 20:
        # 持续排名靠前 → 奖励
        penalty = (20 - avg_rank_pct) * 0.5
        penalty = min(penalty, 10.0)  # 最多加 10 分
    else:
        penalty = 0.0

    return penalty, avg_rank_pct


def compute_new_fund_adjustment(listing_date: date | None, n_daily: int) -> float:
    """新基金调整: 上市不足 2 年的基金下调评分.

    逻辑:
        - listing_date 存在且 < 2 年: sqrt(age_in_days / 730)
        - listing_date 不存在但 n_daily < 20: sqrt(n_daily / 60)
        - 否则: 1.0 (无调整)

    参考: akshare trade_score → sqrt(1/5) for n_years < 2
    """
    if listing_date is not None:
        days_since_listing = (date.today() - listing_date).days
        if days_since_listing < 730:  # 2年
            ratio = days_since_listing / 730
            return max(math.sqrt(ratio), 0.3)  # 最低不低于 0.3
    elif n_daily < 20:
        ratio = n_daily / 60
        return max(math.sqrt(ratio), 0.2)

    return 1.0


def compute_risk_penalty(ach_df: pd.DataFrame) -> float:
    """风险惩罚: 最大回撤扣减.

    逻辑: 取所有周期的最大回撤的平均值,
          penalty = -0.3 * avg_max_dd

    参考: akshare trade_score → S_raw - 0.3 * max_dd
    """
    dd_col = "本产品最大回撤"
    if dd_col not in ach_df.columns:
        dd_col = "本产品最大回撒"

    dd_vals = []
    for _, r in ach_df.iterrows():
        dd = v4.safe_float(r.get(dd_col), None)
        if dd is not None and not (isinstance(dd, float) and math.isnan(dd)):
            dd_vals.append(abs(dd))

    if not dd_vals:
        return 0.0

    avg_dd = float(np.mean(dd_vals))
    return -0.3 * avg_dd


def compute_v5_weighted_return(
    ach_df: pd.DataFrame,
) -> tuple[float, float, dict[str, float], float, float]:
    """综合收益评分: V4 加权收益 + rank% 惩罚 + 风险惩罚 + 新基金调整.

    Returns:
        (adjusted_return, trend_strength, period_values, avg_rank_pct, fund_score_delta)

        fund_score_delta = rank_penalty + risk_penalty (总分修正, 非加权收益层面的修正)
    """
    # V4 基础: 加权收益
    wr, trend, period_values = v4.compute_weighted_return_v4(ach_df, {})

    # V5 改进: rank% 惩罚
    rank_penalty, avg_rank_pct = compute_rank_penalty(ach_df)

    # V5 改进: 风险惩罚
    risk_penalty = compute_risk_penalty(ach_df)

    # 总分修正量 (这些在 V5 的评价等式层叠加, 不是修改加权收益)
    fund_score_delta = rank_penalty + risk_penalty  # risk_penalty 已经是负值

    return wr, trend, period_values, avg_rank_pct, fund_score_delta


# =============================================================================
# V5 品类内评分 (override V4 evaluate_category_v4)
# =============================================================================
def evaluate_bond_category_v5(
    items: list[dict],
    category: str,
    fee_map: dict[str, float],
    spot_map: dict[str, dict[str, float]],
) -> list[dict]:
    """债券品类内评分 — V5 改进版."""
    n = len(items)
    if n == 0:
        return []

    # ── 1. 提取 V5 综合数据 ──
    ret_list: list[float] = []
    trend_list: list[float] = []
    period_data_list: list[dict[str, float]] = []
    rank_pct_list: list[float] = []
    score_delta_list: list[float] = []
    new_fund_adj_list: list[float] = []

    for item in items:
        wr, trend, pv, avg_rp, score_delta = compute_v5_weighted_return(item["ach_df"])
        ret_list.append(wr)
        trend_list.append(trend)
        period_data_list.append(pv)
        rank_pct_list.append(avg_rp)
        score_delta_list.append(score_delta)

        # 新基金调整
        n_daily = (
            item.get("daily_stats", {}).get("n_daily", 0)
            if item.get("daily_stats")
            else 0
        )
        adj = compute_new_fund_adjustment(item.get("listing_date"), n_daily)
        new_fund_adj_list.append(adj)

    ret_arr = np.array(ret_list)
    trend_arr = np.array(trend_list)
    score_delta_arr = np.array(score_delta_list)
    new_fund_adj_arr = np.array(new_fund_adj_list)

    # ── 2. CV (同质化判断) ──
    ret_cv = (
        float(np.std(ret_arr, ddof=1) / max(abs(np.mean(ret_arr)), 0.001))
        if n > 1
        else 0.5
    )
    is_homo = category in v4.HOMOGENEOUS_FIXED or ret_cv < 0.3

    # ── 3. 费率 ──
    fee_list: list[float] = []
    for item in items:
        f = fee_map.get(item["code"])
        if f is None:
            f = 0.50 if not item["is_etf"] else 0.20
        fee_list.append(f)
    fee_arr = np.array(fee_list)

    # ── 4. 流动性 (成交额) ──
    adv_list: list[float] = []
    for item in items:
        s = spot_map.get(item["code"], {})
        adv_list.append(s.get("adv_wan", 0))
    adv_arr = np.array(adv_list)

    # ── 5. Daily hist 风险 ──
    vol_list: list[float] = []
    mdd_list: list[float] = []
    calmar_list: list[float] = []
    n_daily_list: list[int] = []
    for item in items:
        ds = item.get("daily_stats")
        if ds:
            vol_list.append(ds["vol_ann"])
            mdd_list.append(ds["max_dd"])
            calmar_list.append(ds["calmar"])
            n_daily_list.append(ds["n_daily"])
        else:
            vol_list.append(np.nan)
            mdd_list.append(np.nan)
            calmar_list.append(np.nan)
            n_daily_list.append(0)
    vol_arr = np.array(vol_list)
    mdd_arr = np.array(mdd_list)
    calmar_arr = np.array(calmar_list)
    n_daily_arr = np.array(n_daily_list)

    # ── 6. 稳定性 (雪球周期完整性) ──
    stability_list: list[float] = []
    for pv in period_data_list:
        n_periods = len(pv)
        s = min(100, n_periods * 10)
        stability_list.append(s)
    stability_arr = np.array(stability_list)

    # ══════════════════════════════════════════════════
    # V5 维度评分 (债券优化版)
    # ══════════════════════════════════════════════════

    # ── 收益分 (V4 同质化 z-score / 异质化百分位) ──
    if is_homo and n >= 3:
        mean_ret = np.mean(ret_arr)
        std_ret = np.std(ret_arr, ddof=1) + 1e-6
        z_scores = (ret_arr - mean_ret) / std_ret
        raw_return_scores = 50 + z_scores * 15
        raw_return_scores = np.clip(raw_return_scores, 0, 100)
    else:
        sorted_idx = np.argsort(ret_arr)
        ranks = np.zeros(n)
        for i, si in enumerate(sorted_idx):
            ranks[si] = i + 1
        raw_return_scores = (ranks - 1) / max(n - 1, 1) * 100

    trend_bonus = np.clip(trend_arr * 5, -15, 15)
    return_scores = np.clip(raw_return_scores + trend_bonus, 0, 100)

    # ── 风险分 (债券版: 更敏感, 因为债券波动小) ──
    risk_scores = np.full(n, 50.0)
    has_vol = ~np.isnan(vol_arr) & (n_daily_arr >= 5)
    if has_vol.any():
        for i in range(n):
            if has_vol[i]:
                vol_raw = vol_arr[i]
                mdd_raw = abs(mdd_arr[i])
                # 债券: vol 0~10% → 100~0 (更敏感)
                vol_score = max(0, 100 - vol_raw * 10)
                # 回撤: 0~5% → 100~0
                mdd_score = max(0, 100 - mdd_raw * 20)
                risk_scores[i] = vol_score * 0.4 + mdd_score * 0.6
    else:
        for i, item in enumerate(items):
            ach = item["ach_df"]
            dd_col = "本产品最大回撤"
            if dd_col not in ach.columns:
                dd_col = "本产品最大回撒"
            dd_vals = ach[pd.to_numeric(ach[dd_col], errors="coerce").notna()][dd_col]
            if not dd_vals.empty:
                avg_dd = float(pd.to_numeric(dd_vals, errors="coerce").mean())
                risk_scores[i] = max(0, 100 - abs(avg_dd) * 30)
    risk_scores = np.clip(risk_scores, 0, 100)

    # ── 成本分 (同质化债券: 成本决定一切) ──
    if n >= 3 and np.std(fee_arr, ddof=1) > 0.01:
        mean_fee = np.mean(fee_arr)
        std_fee = np.std(fee_arr, ddof=1) + 1e-6
        z_fee = (mean_fee - fee_arr) / std_fee
        raw_cost_scores = 50 + z_fee * 15
        cost_scores = np.clip(raw_cost_scores, 0, 100)
        if is_homo:
            # 同质化债券: 成本差异放大 (V5: 不压缩, 让成本真正决定排名)
            pass
    else:
        cost_scores = np.clip(100 - (fee_arr - 0.1) / 0.9 * 100, 0, 100)
    cost_scores = np.clip(cost_scores, 0, 100)

    # ── 流动性分 ──
    threshold = v4.get_liquidity_threshold(category)
    liq_scores = np.full(n, 0.0)
    for i in range(n):
        if adv_arr[i] >= threshold:
            liq_scores[i] = min(
                100, 50 + (adv_arr[i] - threshold) / (5000 - threshold) * 50
            )
        else:
            liq_scores[i] = max(0, adv_arr[i] / threshold * 30)
    liq_scores = np.clip(liq_scores, 0, 100)

    # ── 稳定性分 ──
    stability_scores = np.clip(stability_arr, 0, 100)

    # ── 跟踪质量 ──
    tracking_scores = np.full(n, 50.0)
    for i, item in enumerate(items):
        if item["is_etf"]:
            tracking_scores[i] = min(100, n_daily_arr[i] * 2)
        else:
            tracking_scores[i] = 50

    # ══════════════════════════════════════════════════
    # V5 核心: 加权总分 + 惩罚/调整叠加
    # ══════════════════════════════════════════════════
    weights = V5_BOND_WEIGHTS.get(category, v4.get_weights_v4(category))

    total_scores = np.zeros(n)
    v5_score_details: list[dict] = []
    for i in range(n):
        ds = {
            "return": round(return_scores[i], 1),
            "risk": round(risk_scores[i], 1),
            "liquidity": round(liq_scores[i], 1),
            "cost": round(cost_scores[i], 1),
            "stability": round(stability_scores[i], 1),
            "tracking": round(tracking_scores[i], 1),
        }
        # V4 基础分
        base_score = sum(ds[d] * w for d, w in zip(v4.DIM_NAMES, weights, strict=False))

        # V5 改进: rank% 惩罚 + 风险惩罚
        delta = score_delta_arr[i]  # rank_penalty + risk_penalty

        # V5 改进: 新基金调整
        adj = new_fund_adj_arr[i]

        # V5 综合评分 = (基础分 + 惩罚) * 新基金调整
        v5_score = (base_score + delta) * adj
        v5_score = max(0, v5_score)  # 不低于 0

        total_scores[i] = v5_score

        v5_score_details.append(
            {
                "base_score": round(base_score, 1),
                "rank_penalty": round(
                    score_delta_list[i] - compute_risk_penalty(items[i]["ach_df"]), 1
                ),
                "risk_penalty": round(compute_risk_penalty(items[i]["ach_df"]), 1),
                "new_fund_adj": round(adj, 3),
                "v5_delta": round(delta, 1),
                "avg_rank_pct": round(rank_pct_list[i], 1),
            }
        )

    # ── 品类内排名 ──
    sorted_idx = np.argsort(-total_scores)

    # ── 基准超额 ──
    bench_info = V5_BENCHMARK_OVERRIDES.get(
        category, v4.BENCHMARK_MAP.get(category, v4.THEME_DEFAULT_BENCHMARK)
    )
    benchmark_name = bench_info[1]
    bench_ret = np.median(ret_arr) if n >= 3 else 0.0

    # ── 构建结果 ──
    results = []
    for rank, idx in enumerate(sorted_idx, 1):
        item = items[idx]
        wr = ret_arr[idx]
        excess = wr - bench_ret
        ds = {
            "return": round(return_scores[idx], 1),
            "risk": round(risk_scores[idx], 1),
            "liquidity": round(liq_scores[idx], 1),
            "cost": round(cost_scores[idx], 1),
            "stability": round(stability_scores[idx], 1),
            "tracking": round(tracking_scores[idx], 1),
        }
        daily_s = item.get("daily_stats") or {}

        # 置信度
        nd = daily_s.get("n_daily", 0) if daily_s else 0
        if nd > 20:
            conf = 85
        elif nd > 10:
            conf = 70
        elif nd > 5:
            conf = 60
        elif nd > 0:
            conf = 50
        else:
            conf = 40
        if not item["is_etf"] and nd < 5:
            conf = min(70, len(period_data_list[idx]) * 5 + 20)
        if adv_arr[idx] < 1 and item["is_etf"]:
            conf = min(conf, 30)

        sd = v5_score_details[idx]
        results.append(
            {
                "code": item["code"],
                "name": item["name"],
                "category": category,
                "broad_category": v4.get_broad_category(category),
                "is_etf": item["is_etf"],
                "category_rank": rank,
                "total_score": round(float(total_scores[idx]), 1),
                "v4_base_score": sd["base_score"],
                "dim_scores": ds,
                "weighted_return": round(float(wr), 2),
                "excess_return": round(float(excess), 2),
                "benchmark": benchmark_name,
                "trend_strength": round(float(trend_arr[idx]), 2),
                "max_dd": daily_s.get("max_dd") if daily_s else None,
                "vol_ann": daily_s.get("vol_ann") if daily_s else None,
                "calmar": daily_s.get("calmar") if daily_s else None,
                "n_daily": nd,
                "total_fee": round(float(fee_arr[idx]), 2),
                "adv_wan": round(float(adv_arr[idx]), 0),
                "confidence": conf,
                "cv_category": round(float(ret_cv), 2),
                "homogeneous": is_homo,
                "periods": period_data_list[idx],
                # V5 新增字段
                "avg_rank_pct": sd["avg_rank_pct"],
                "rank_penalty": sd["rank_penalty"],
                "risk_penalty": sd["risk_penalty"],
                "new_fund_adj": sd["new_fund_adj"],
                "v5_delta": sd["v5_delta"],
                "listing_date": str(item.get("listing_date", ""))
                if item.get("listing_date")
                else "",
            }
        )
    return results


# =============================================================================
# V5 V4-to-V5 对比报告
# =============================================================================
def generate_v5_comparison_report(
    v5_results: list[dict], v4_results: list[dict] = None
) -> str:
    """生成 V5 债券评估报告 + V4/V5 对比."""
    lines = []
    lines.append("# 债券基金/ETF 综合评估报告 V5")
    lines.append("")
    lines.append(f"> **评估日期**: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("> **评估方法**: V5 排名百分位惩罚 + 新基金调整 + 债券专属权重")
    lines.append(
        "> **数据**: 雪球 13 周期业绩 + daily hist + 费率 + Spot(流动性) + 后补 10 只债券 ETF"
    )
    lines.append("> **改进**:")
    lines.append(">   1. 排名百分位惩罚: 各周期 rank% > 50% → 扣分 (最高扣 30 分)")
    lines.append(">   2. 新基金调整: 上市 < 2 年 → sqrt(上市天数/730) 下调")
    lines.append(">   3. 风险惩罚: 最大回撤 → -0.3*max_dd 扣减")
    lines.append(">   4. 基准修正: 可转债→中证可转债, 主动纯债→国债指数")
    lines.append(">   5. 债券权重: 同质化债券成本权重升至 0.35-0.50")
    lines.append(">   6. 后补缺失: 短融ETF(511360), 可转债ETF(511180/511380) 等 10 只")
    lines.append("")

    # 按品类分组
    by_cat: dict[str, list[dict]] = {}
    for r in v5_results:
        by_cat.setdefault(r["category"], []).append(r)

    # ── 汇总表 ──
    lines.append("## 一、债券品类汇总")
    lines.append("")
    lines.append(
        "| 品类 | 基金数 | V5 平均分 | V5 Top1 | V5得分 | 收益% | rank% | 费率% | 基准 |"
    )
    lines.append(
        "|------|--------|-----------|---------|--------|-------|-------|-------|------|"
    )
    for cat in sorted(by_cat.keys()):
        items = by_cat[cat]
        avg = float(np.mean([r["total_score"] for r in items]))
        top1 = max(items, key=lambda r: r["total_score"])
        bench = top1.get("benchmark", "-")
        ret = top1.get("weighted_return", 0) or 0
        rp = top1.get("avg_rank_pct", "-")
        if isinstance(rp, (int, float)):
            rp_s = f"{rp:.0f}%"
        else:
            rp_s = "-"
        fee = top1.get("total_fee", 0)
        lines.append(
            f"| {cat} | {len(items)} | {avg:.0f} | "
            f"{top1['code']} {top1['name'][:16]} | **{top1['total_score']:.0f}** | "
            f"{ret:.2f} | {rp_s} | {fee:.2f}% | {bench} |"
        )
    lines.append("")

    # ── 品类内详细排名 ──
    lines.append("## 二、品类内详细排名")
    lines.append("")
    for cat in sorted(by_cat.keys()):
        items = by_cat[cat]
        bench = items[0].get("benchmark", "-")
        lines.append(f"### {cat} ({len(items)}只, 基准: {bench})")
        lines.append("")
        lines.append(
            "| # | 代码 | 名称 | 类型 | V5总分 | V4基分 | Δ(惩罚/调整) | 收益% | rank% | 风险罚 | 新基金调整 | 费率% | ADV万 | 排在前原因 |"
        )
        lines.append(
            "|---|------|------|------|--------|--------|-------------|-------|-------|--------|------------|-------|-------|-----------|"
        )
        for r in items[:10]:
            ds = r["dim_scores"]
            ret = r["weighted_return"] or 0
            rp = r.get("avg_rank_pct", "-")
            if isinstance(rp, (int, float)):
                rp_s = f"{rp:.0f}%"
            else:
                rp_s = "-"
            kind = "E" if r["is_etf"] else "F"
            delta = r.get("v5_delta", 0)
            base = r.get("v4_base_score", r["total_score"])
            lines.append(
                f"| {r['category_rank']} | {r['code']} | {r['name'][:18]} | {kind} | "
                f"**{r['total_score']:.0f}** | {base:.0f} | {delta:+.1f} | "
                f"{ret:.2f} | {rp_s} | {r.get('risk_penalty', 0):+.1f} | "
                f"{r.get('new_fund_adj', 1):.2f} | {r['total_fee']:.2f} | "
                f"{r['adv_wan']:.0f} | {v4.generate_reason_str(r)[:40]} |"
            )
        if len(items) > 10:
            lines.append(f"| ... | (还有{len(items) - 10}只) | | | | | | | | | | | |")
        lines.append("")

    return "\n".join(lines)


# =============================================================================
# 主流程
# =============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="V5 债券评估")
    parser.add_argument("--min-score", type=float, default=0, help="最低分数过滤")
    parser.add_argument(
        "--v4-csv", type=str, default=None, help="V4 CSV 路径 (用于对比)"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  V5 债券基金/ETF 评估")
    print("=" * 60)

    # ── 加载 V4 数据 (使用后补的 merged 数据) ──
    print("\n>> 加载数据 (V4 + 后补)...")
    merged_ach_path = os.path.join(
        os.path.dirname(os.path.dirname(v4.ACH_DATA)), "data_merged.parquet"
    )
    if os.path.exists(merged_ach_path):
        print("   使用后补数据 (含 10 只补录债券 ETF)")
        ach_data = pd.read_parquet(merged_ach_path)
        v4.ACH_DATA = merged_ach_path  # Monkeypatch!
    else:
        print("   使用原 V4 数据 (无后补)")
        ach_data = pd.read_parquet(v4.ACH_DATA)

    # 用 V4 的加载
    _, fee_map, name_map, date_map, spot_map, etf_codes = v4.load_data()

    # 修正: 后补数据中包含了一些不在原有 ach_data 中的基金
    # 重新加载 ach_data (确保包含后补的)
    if os.path.exists(merged_ach_path):
        ach_data = pd.read_parquet(merged_ach_path)
    else:
        ach_data = pd.read_parquet(v4.ACH_DATA)

    print(f"   雪球基金: {ach_data['fund_code'].nunique()}, ETF 列表: {len(etf_codes)}")

    # ── 修复流动性数据: 用 daily hist volume*close 替代 spot 中缺失的 adv_wan ──
    print("\n>> 修复流动性数据 (daily hist volume*close)...")
    liq_path = os.path.join(
        v4.ROOT, "data_cache/market_data/daily/etf_hist_liquidity.parquet"
    )
    if os.path.exists(liq_path):
        liq_df = pd.read_parquet(liq_path)
        liq_map = dict(zip(liq_df["etf_code"], liq_df["adv_wan_daily"], strict=False))
        fixed_count = 0
        for code, info in spot_map.items():
            if info.get("adv_wan", 0) < 10:
                for suffix in ["", ".SH", ".SZ"]:
                    key = code[:6].zfill(6) + suffix
                    if key in liq_map and liq_map[key] > info.get("adv_wan", 0):
                        info["adv_wan"] = liq_map[key]
                        fixed_count += 1
                        break
        for liq_code, adv in liq_map.items():
            base = liq_code[:6].zfill(6)
            if base not in spot_map:
                spot_map[base] = {"adv_wan": adv}
                fixed_count += 1
        print(f"   修复了 {fixed_count} 个代码的流动性数据")
        bond_codes = [c for c in spot_map if str(c).startswith("511")]
        bond_advs = [
            (c, spot_map[c]["adv_wan"])
            for c in bond_codes
            if spot_map[c]["adv_wan"] > 0
        ]
        bond_advs.sort(key=lambda x: -x[1])
        print("   债券 ETF 流动性 (修复后):")
        for c, adv in bond_advs[:5]:
            print(f"     {c}: {adv:.0f}万")
    else:
        print(f"   流动性数据未找到: {liq_path}")

    # ── 预计算 daily hist ──
    print("\n>> 预计算 daily hist 风险指标...")
    daily_cache: dict[str, dict] = {}
    daily_files = sorted(glob.glob(os.path.join(v4.DAILY_DIR, "date=*")))
    all_daily_codes: set = set()
    for f in daily_files:
        try:
            df = pd.read_parquet(f, columns=["etf_code"])
            all_daily_codes.update(
                df["etf_code"].astype(str).str[:6].str.zfill(6).tolist()
            )
        except Exception:
            continue
    ach_codes = set(ach_data["fund_code"].astype(str).str.zfill(6).tolist())
    target_codes = ach_codes & (etf_codes | all_daily_codes)
    for i, code in enumerate(sorted(target_codes)):
        if code in etf_codes:
            s = v4.build_daily_stats(code, v4.DAILY_DIR)
            if s:
                daily_cache[code] = s
        if (i + 1) % 200 == 0:
            print(f"   {i + 1}/{len(target_codes)}")
    print(f"   daily hist 命中: {len(daily_cache)} / {len(target_codes)}")

    # ── 分类 (V4 规则) ──
    print("\n>> 分类 (V4 精细规则)...")
    groups: dict[str, list[dict]] = {}
    all_codes = ach_data["fund_code"].unique()
    for code in all_codes:
        fund_ach = ach_data[ach_data["fund_code"] == code]
        c = v4.normalize_code(code)
        name = name_map.get(c, c)
        is_etf = c in etf_codes
        cat = v4.classify_fund_v4(name, is_etf)
        groups.setdefault(cat, []).append(
            {
                "code": c,
                "name": name,
                "ach_df": fund_ach,
                "listing_date": date_map.get(c),
                "is_etf": is_etf,
                "daily_stats": daily_cache.get(c),
            }
        )

    print(f"   分类: {len(groups)} 个细分类别")
    print(f"   覆盖基金总数: {sum(len(v) for v in groups.values())}")

    for cat, items in sorted(groups.items(), key=lambda x: -len(x[1])):
        bc = v4.get_broad_category(cat)
        if bc == "债券":
            print(f"   {bc:>10s} > {cat}: {len(items)}只")

    # ── 只评估债券品类 ──
    print("\n>> 评估债券品类 (V5)...")
    v5_results: list[dict] = []
    for cat, items in groups.items():
        bc = v4.get_broad_category(cat)
        if bc != "债券":
            continue
        results = evaluate_bond_category_v5(items, cat, fee_map, spot_map)
        for r in results:
            r["tags"] = v4.assign_tags_v4(r)
        v5_results.extend(results)

    print(f"   债券基金评估: {len(v5_results)} 只")
    print(f"   债券品类: {len(set(r['category'] for r in v5_results))} 个")

    # ── 输出 CSV/Parquet ──
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    df_out = pd.DataFrame(
        [
            {
                "code": r["code"],
                "name": r["name"],
                "category": r["category"],
                "broad_category": r["broad_category"],
                "is_etf": r["is_etf"],
                "category_rank": r["category_rank"],
                "total_score": r["total_score"],
                "v4_base_score": r.get("v4_base_score", r["total_score"]),
                "v5_delta": r.get("v5_delta", 0),
                "benchmark": r.get("benchmark", ""),
                "dim_return": r["dim_scores"]["return"],
                "dim_risk": r["dim_scores"]["risk"],
                "dim_liquidity": r["dim_scores"]["liquidity"],
                "dim_cost": r["dim_scores"]["cost"],
                "dim_stability": r["dim_scores"]["stability"],
                "dim_tracking": r["dim_scores"]["tracking"],
                "weighted_return": r["weighted_return"],
                "excess_return": r["excess_return"],
                "trend_strength": r.get("trend_strength", 0),
                "max_dd": r["max_dd"],
                "vol_ann": r["vol_ann"],
                "calmar": r["calmar"],
                "n_daily": r["n_daily"],
                "total_fee": r["total_fee"],
                "adv_wan": r["adv_wan"],
                "confidence": r["confidence"],
                "avg_rank_pct": r.get("avg_rank_pct", 50),
                "rank_penalty": r.get("rank_penalty", 0),
                "risk_penalty": r.get("risk_penalty", 0),
                "new_fund_adj": r.get("new_fund_adj", 1.0),
                "listing_date": r.get("listing_date", ""),
                "reason": v4.generate_reason_str(r),
                "tags": ",".join(r.get("tags", [])),
            }
            for r in v5_results
        ]
    )

    csv_path = os.path.join(OUTPUT_DIR, f"framework_eval_v5_{ts}.csv")
    parquet_path = os.path.join(OUTPUT_DIR, f"framework_eval_v5_{ts}.parquet")
    df_out.to_csv(csv_path, index=False)
    df_out.to_parquet(parquet_path, index=False)
    print(f"\n   CSV -> {csv_path} ({len(df_out)} rows)")

    # ── 生成报告 ──
    report = generate_v5_comparison_report(v5_results)
    report_path = os.path.join(OUTPUT_DIR, f"framework_eval_v5_bond_report_{ts}.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"   报告 -> {report_path}")

    print("\n" + "=" * 60)
    print("  评估完成!")
    print(f"  总评估: {len(v5_results)} 只债券基金")
    print(f"  债券品类: {len(set(r['category'] for r in v5_results))} 个")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
