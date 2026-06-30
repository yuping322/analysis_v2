"""
收益维度评分 — 参考 docs/etf_fund_evaluation_framework.md 第3.2节
"""
import math
import numpy as np
import pandas as pd


def score_return_multi_period(row: dict) -> float:
    """多周期加权收益分 (有日行情数据时)

    使用: R_3m * 0.15 + R_6m * 0.25 + R_1y * 0.35 + R_ytd * 0.25
    """
    weights = [
        (row.get("R_3m"), 0.15),
        (row.get("R_6m"), 0.25),
        (row.get("R_1y"), 0.35),
        (row.get("R_ytd"), 0.25),
    ]
    valid = [(v, w) for v, w in weights if v is not None and not math.isnan(v)]
    if not valid:
        return 50.0
    total_w = sum(w for _, w in valid)
    if total_w == 0:
        return 50.0
    return sum(v * w / total_w for v, w in valid)


def score_return_xq(row: dict) -> float:
    """雪球多周期数据加权 (用于主动基金)

    使用: R_2025 * 0.35 + R_2024 * 0.35 + R_2023 * 0.15 + R_ytd * 0.15
    """
    weights = [
        (row.get("R_2025"), 0.35),
        (row.get("R_2024"), 0.35),
        (row.get("R_2023"), 0.15),
        (row.get("R_ytd"), 0.15),
    ]
    valid = [(v, w) for v, w in weights if v is not None and not math.isnan(v)]
    if not valid:
        return 50.0
    total_w = sum(w for _, w in valid)
    if total_w == 0:
        return 50.0
    return sum(v * w / total_w for v, w in valid)


def percentile_score(rank_pct: float) -> float:
    """百分位 → 分数 (品类内归一化)

    rank_pct: 0=最好, 1=最差
    """
    return max(0.0, min(100.0, 100.0 * (1.0 - rank_pct * 1.2)))


def compute_return_score(
    row: dict,
    use_xq: bool = False,
) -> float:
    """计算收益原始分

    Returns:
        0-100 分数
    """
    if use_xq:
        raw = score_return_xq(row)
    else:
        raw = score_return_multi_period(row)
    return raw
