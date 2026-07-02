"""
流动性维度评分 — 参考 docs/etf_fund_evaluation_framework.md 第3.4节
"""
import math
import numpy as np


def linear(value, x1, y1, x2, y2):
    if value <= x1:
        return y1
    if value >= x2:
        return y2
    return y1 + (y2 - y1) * (value - x1) / (x2 - x1)


def compute_liquidity_score(row: dict) -> float:
    """计算流动性分

    Args:
        row: 包含 avg_daily_turnover_wan, turnover_stability 等

    Returns:
        0-100
    """
    adv = row.get("avg_daily_turnover_wan")
    adv_score = linear(adv, 50, 0, 5000, 100) if adv is not None else 50

    stability = row.get("turnover_stability")
    if stability is not None and stability >= 0:
        stab_score = max(0.0, 100.0 * (1.0 - stability))
    else:
        stab_score = 50

    return adv_score * 0.7 + stab_score * 0.3
