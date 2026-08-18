"""
主动基金 4 维度评分函数

框架对齐: docs/etf_fund_evaluation_framework.md 第3节

提供:
  - score_return(ach_series)           → 收益分
  - score_risk(ach_series)             → 风险分
  - score_cost(name, category, fees)   → 成本分
  - score_stability(ach_series)        → 稳定分
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .categories import ACTIVE_FEE_RANGES, get_risk_profile


def tanh_score(value: float, lam: float = 2.0) -> float:
    """Tanh 压缩评分 → [0, 100]"""
    return float(np.tanh(value / lam) * 100)


def linear_score(value: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """线性插值评分"""
    if value <= x1:
        return y1
    if value >= x2:
        return y2
    return y1 + (value - x1) / (x2 - x1) * (y2 - y1)


# ═══════════════════════════════════════════════
#  1. 收益维度
# ═══════════════════════════════════════════════


def score_return(ach_series: Any) -> dict[str, Any]:
    """
    收益评分 (0-100)

    基于雪球多周期年度业绩 + 今年以来
    框架 3.2.2 方法 (2): 仅有雪球业绩时

    Returns:
        {"score": float, "ret_weighted": float, ...}
    """
    if ach_series is None:
        return {"score": 50.0, "ret_weighted": None, "note": "无雪球数据"}

    # 多周期加权
    raw = 0.0
    w_sum = 0.0
    periods = [
        ("ret_2025", 0.35),
        ("ret_2024", 0.35),
        ("ret_2023", 0.15),
        ("ret_今年以来", 0.15),
    ]

    for field, w in periods:
        val = (
            ach_series.get(field)
            if isinstance(ach_series, dict)
            else (ach_series.get(field) if hasattr(ach_series, "get") else None)
        )
        if val is not None:
            try:
                v = float(val)
                if not np.isnan(v) and not np.isinf(v):
                    raw += v * w
                    w_sum += w
            except (ValueError, TypeError):
                continue

    if w_sum < 0.01:
        return {"score": 50.0, "ret_weighted": None, "note": "雪球数据不足"}

    ret_weighted = raw / w_sum

    # 原始收益分: 偏移50 (假设品类内均值附近为50分)
    score = max(0, min(100, ret_weighted + 50))

    return {
        "score": round(float(score), 1),
        "ret_weighted": round(float(ret_weighted), 2),
        "n_periods": round(w_sum, 2),
    }


# ═══════════════════════════════════════════════
#  2. 风险维度
# ═══════════════════════════════════════════════


def score_risk(ach_series: Any, category: str = "主动股混基金") -> dict[str, Any]:
    """
    风险评分 (0-100)

    框架 3.3.2:
      - 权益类: MDD (35%) + Calmar (25%) + Vol (25%) + VaR (15%)
      - 债券类: MDD (20%) + Vol (40%) + Calmar (30%) + VaR (10%)

    对主动基金, 有雪球数据的用 MDD + Calmar,
    无雪球数据的用默认费率风险预估
    """
    if ach_series is None:
        return {"score": 50.0, "note": "无雪球数据"}

    # 提取最大回撤
    max_dd = None
    if isinstance(ach_series, dict):
        max_dd = ach_series.get("ret_最大回撤")
    elif hasattr(ach_series, "get"):
        max_dd = ach_series.get("ret_最大回撤")
    if max_dd is None:
        # 尝试所有年份的最大回撤
        max_dd_val = 0
        found = False
        for key in (
            k for k in (ach_series.index if hasattr(ach_series, "index") else [])
        ):
            if "最大回撤" in str(key) or "_dd" in str(key).lower():
                try:
                    v = (
                        float(ach_series[key])
                        if hasattr(ach_series, "__getitem__")
                        else 0
                    )
                    if not np.isnan(v):
                        max_dd_val = max(max_dd_val, abs(v))
                        found = True
                except (ValueError, TypeError):
                    continue
        if found:
            max_dd = max_dd_val
        else:
            return {"score": 50.0, "note": "无回撤数据"}

    max_dd = abs(float(max_dd))

    profile = get_risk_profile(category)
    score = 0.0

    if profile == "bond":
        # 债券参数: MDD > 10% 才0分
        mdd_s = linear_score(max_dd, 0.5, 100, 10.0, 0)
        score = mdd_s  # 简化为纯MDD
    else:
        # 权益参数
        mdd_s = linear_score(max_dd, 3.0, 100, 40.0, 0)
        score = mdd_s * 0.6  # 简化为MDD为主

        # 若有年化收益可算 Calmar
        ret_weighted = None
        if isinstance(ach_series, dict):
            ret_weighted = ach_series.get("ret_weighted")
        elif hasattr(ach_series, "get"):
            ret_weighted = ach_series.get("ret_weighted")
        if ret_weighted is not None and max_dd > 0.5:
            calmar = abs(ret_weighted) / max_dd
            calmar_s = tanh_score(calmar, 2.0)
            score = mdd_s * 0.5 + calmar_s * 0.5

    score = max(0, min(100, score))

    return {
        "score": round(float(score), 1),
        "max_dd": round(float(max_dd), 2),
    }


# ═══════════════════════════════════════════════
#  3. 成本维度
# ═══════════════════════════════════════════════


def score_cost(
    name: str,
    category: str = "主动股混基金",
    real_mgmt_fee: float | None = None,
    real_cust_fee: float | None = None,
) -> dict[str, Any]:
    """
    成本评分 (0-100)

    框架 3.5.2:
      费率评分: linear(total_fee, x1=0.15, y1=100, x2=1.0, y2=0)

    主动基金费率比ETF更高, 因此扩展参数
    """
    if real_mgmt_fee is not None:
        mgmt_fee = real_mgmt_fee
    else:
        # 按品类推定
        fee_range = ACTIVE_FEE_RANGES.get(category, {})
        mgmt_fee = fee_range.get("mgmt_typical", 1.50)

    if real_cust_fee is not None:
        cust_fee = real_cust_fee
    else:
        fee_range = ACTIVE_FEE_RANGES.get(category, {})
        cust_fee = fee_range.get("cust_typical", 0.25)

    total_fee = mgmt_fee + cust_fee

    # 主动基金费率更高，使用扩展参数
    fee_s = linear_score(total_fee, 0.30, 100, 2.0, 0)

    return {
        "score": round(float(fee_s), 1),
        "mgmt_fee": mgmt_fee,
        "cust_fee": cust_fee,
        "total_fee": round(total_fee, 3),
    }


# ═══════════════════════════════════════════════
#  4. 稳定性维度
# ═══════════════════════════════════════════════


def score_stability(ach_series: Any) -> dict[str, Any]:
    """
    稳定性评分 (0-100)

    框架 3.6.2:
      排名水平: max(0, 100 * (1 - mean_rank * 1.5))
      稳定奖:   max(0, 30 * (1 - std_rank * 2))
      综合 = rank_level_score + stability_bonus
    """
    if ach_series is None:
        return {"score": 50.0, "note": "无雪球数据"}

    # 提取排名数据
    rank_mean = None
    rank_std = None
    rank_n = 0

    if isinstance(ach_series, dict):
        rank_mean = ach_series.get("rank_mean")
        rank_std = ach_series.get("rank_std")
        rank_n = ach_series.get("rank_n_years", 0)
    elif hasattr(ach_series, "get"):
        rank_mean = (
            ach_series.get("rank_mean")
            if callable(getattr(ach_series, "get", None))
            else None
        )
        rank_std = ach_series.get("rank_std")
        rank_n = ach_series.get("rank_n_years", 0)

    if (
        rank_mean is None
        or (isinstance(rank_mean, float) and np.isnan(rank_mean))
        or rank_n < 1
    ):
        # 尝试从各年份排名计算
        rank_values = []
        for year_field in ["rank_2025", "rank_2024", "rank_2023"]:
            val = None
            if isinstance(ach_series, dict):
                val = ach_series.get(year_field)
            elif hasattr(ach_series, "get"):
                val = (
                    ach_series.get(year_field)
                    if callable(getattr(ach_series, "get", None))
                    else None
                )
            if val is not None:
                try:
                    v = float(val)
                    if not np.isnan(v):
                        rank_values.append(v)
                except (ValueError, TypeError):
                    continue

        if len(rank_values) >= 1:
            rank_mean = float(np.mean(rank_values))
            rank_n = len(rank_values)
            if len(rank_values) >= 2:
                rank_std = float(np.std(rank_values))
        else:
            return {"score": 50.0, "note": "无排名数据"}

    # 排名水平分 (rank_mean 是 0~1, 越小越好)
    rank_level = max(0, min(100, 100 * (1 - float(rank_mean) * 1.5)))

    # 排名稳定奖
    bonus = 0.0
    if (
        rank_std is not None
        and not (isinstance(rank_std, float) and np.isnan(rank_std))
        and rank_n >= 2
    ):
        bonus = max(0, 30 * (1 - float(rank_std) * 2))
        if rank_n < 3:
            bonus *= 0.5  # 历史短, 折扣

    score = min(100, rank_level + bonus)

    return {
        "score": round(float(score), 1),
        "rank_mean": round(float(rank_mean), 3) if rank_mean is not None else None,
        "rank_std": round(float(rank_std), 3) if rank_std is not None else None,
        "rank_n_years": int(rank_n),
    }
