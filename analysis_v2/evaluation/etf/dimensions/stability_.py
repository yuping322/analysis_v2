"""
稳定性维度评分 — 参考 docs/etf_fund_evaluation_framework.md 第3.6节
"""
import math
import numpy as np


def compute_stability_score(row: dict) -> float:
    """计算稳定性分

    Args:
        row: 包含 mean_rank, std_rank, manager_tenure, manager_churn 等

    Returns:
        0-130 (含 bonus 最高 130)
    """
    mean_rank = row.get("mean_rank_pct")
    std_rank = row.get("std_rank_pct")

    score = 50.0  # 默认

    if mean_rank is not None and not math.isnan(mean_rank):
        rank_level = max(0.0, 100.0 * (1.0 - mean_rank * 1.5))
        score = rank_level

        # 稳定性加分
        if std_rank is not None and not math.isnan(std_rank):
            bonus = max(0.0, 30.0 * (1.0 - std_rank * 2.0))
            score += bonus

    # 管理人 tenure 加分
    tenure = row.get("manager_tenure")
    if tenure is not None:
        if tenure > 3:
            score += 10
        elif tenure < 1:
            score -= 10

    # churn 扣分
    churn = row.get("manager_churn_3y")
    if churn is not None and churn > 3:
        score -= 10

    return max(0.0, min(130.0, score))
