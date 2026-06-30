"""
成本维度评分 — 参考 docs/etf_fund_evaluation_framework.md 第3.5节
"""
import math
from ..categories import is_any_bond_category, is_pure_bond_category


def linear(value, x1, y1, x2, y2):
    if value <= x1:
        return y1
    if value >= x2:
        return y2
    return y1 + (y2 - y1) * (value - x1) / (x2 - x1)


def compute_cost_score(row: dict, is_cross_border: bool = False,
                       cat_grp: str = "") -> float:
    """计算成本分

    Args:
        row: 包含 total_fee_pct, avg_premium_pct 等
        is_cross_border: 是否为跨境ETF (需要溢价评分)
        cat_grp: 品类分组名，用于感知品类的费率阈值

    Returns:
        0-100
    """
    fee = row.get("total_fee_pct")
    fee_score = 50.0
    if fee is not None:
        if is_pure_bond_category(cat_grp):
            # 纯债：费率集中在 0%~0.15%，用更精细的刻度
            # 0%→100, 0.30%→0
            fee_score = linear(fee, 0.0, 100, 0.30, 0)
        elif is_any_bond_category(cat_grp):
            # 含权债：费率范围稍宽，0%→100, 0.50%→0
            fee_score = linear(fee, 0.0, 100, 0.50, 0)
        elif is_cross_border:
            # 跨境：费率较高，0.15%→100, 1.0%→0
            fee_score = linear(fee, 0.15, 100, 1.0, 0)
        else:
            # 默认（权益/宽基）：0.15%→100, 1.50%→0
            fee_score = linear(fee, 0.15, 100, 1.50, 0)
    else:
        fee_score = 50.0

    if is_cross_border:
        premium = row.get("avg_premium_pct")
        prem_score = linear(premium, 0, 100, 3, 0) if premium is not None else 50
        return fee_score * 0.5 + prem_score * 0.5

    return fee_score
