"""
风险维度评分 — 参考 docs/etf_fund_evaluation_framework.md 第3.3节
"""
import math
import numpy as np


def linear(value, x1, y1, x2, y2):
    """线性插值"""
    if value <= x1:
        return y1
    if value >= x2:
        return y2
    return y1 + (y2 - y1) * (value - x1) / (x2 - x1)


def mdd_score(mdd_pct: float) -> float:
    """最大回撤评分:
    MDD < 5% -> 100分, > 40% -> 0分
    """
    return linear(abs(mdd_pct), 5, 100, 40, 0)


def vol_score(ann_vol_pct: float) -> float:
    """年化波动评分:
    波动 < 10% -> 100分, > 50% -> 0分
    """
    return linear(ann_vol_pct, 10, 100, 50, 0)


def calmar_score(calmar: float) -> float:
    """Calmar 评分，tanh 映射到 [0, 100]"""
    if calmar is None or math.isnan(calmar) or calmar < 0.2:
        return 0.0
    return min(100.0, math.tanh(calmar / 2.0) * 100.0)


def var_score(var_pct: float) -> float:
    """VaR 95% 评分:
    VaR < 5% -> 100分, > 30% -> 0分
    """
    return linear(abs(var_pct), 5, 100, 30, 0)


def compute_risk_score(
    row: dict,
    is_bond: bool = False,
    is_pure_bond: bool = False,
) -> float:
    """计算风险综合分

    Args:
        row: 包含 mdd_pct, ann_vol_pct, calmar, var_pct 等字段
        is_bond: 是否为债券类（粗略标识）
        is_pure_bond: 是否为纯债类（使用更严格的阈值，
                       因为纯债的波动和回撤天然极小）

    Returns:
        0-100 分数
    """
    mdd = row.get("mdd_pct")
    vol = row.get("ann_vol_pct")
    cal = row.get("calmar")
    var = row.get("var_pct")

    if is_pure_bond:
        # 纯债阈值：0.5% MDD → 100分，10% → 0分
        md = mdd_score(mdd) if mdd is not None else 50
        # 但如果使用 equity 阈值（5-40），所有纯债都得100分无区分，
        # 改为纯债专用：0.5%→100, 10%→0
        if mdd is not None:
            md = linear(abs(mdd), 0.5, 100, 10, 0)
        else:
            md = 50
        vs = vol_score(vol) if vol is not None else 50
        if vol is not None:
            vs = linear(vol, 0.5, 100, 8, 0)
        cs = calmar_score(cal) if cal is not None else 50
        vr = var_score(var) if var is not None else 50
        return md * 0.40 + vs * 0.30 + cs * 0.20 + vr * 0.10

    md = mdd_score(mdd) if mdd is not None else 50
    vs = vol_score(vol) if vol is not None else 50
    cs = calmar_score(cal) if cal is not None else 50
    vr = var_score(var) if var is not None else 50

    if is_bond:
        return md * 0.20 + vs * 0.40 + cs * 0.30 + vr * 0.10
    else:
        return md * 0.35 + cs * 0.25 + vs * 0.25 + vr * 0.15
    """计算风险综合分

    Args:
        row: 包含 mdd_pct, ann_vol_pct, calmar, var_pct 等字段
        is_bond: 是否为债券类

    Returns:
        0-100 分数
    """
    mdd = row.get("mdd_pct")
    vol = row.get("ann_vol_pct")
    cal = row.get("calmar")
    var = row.get("var_pct")

    md = mdd_score(mdd) if mdd is not None else 50
    vs = vol_score(vol) if vol is not None else 50
    cs = calmar_score(cal) if cal is not None else 50
    vr = var_score(var) if var is not None else 50

    if is_bond:
        return md * 0.20 + vs * 0.40 + cs * 0.30 + vr * 0.10
    else:
        return md * 0.35 + cs * 0.25 + vs * 0.25 + vr * 0.15
