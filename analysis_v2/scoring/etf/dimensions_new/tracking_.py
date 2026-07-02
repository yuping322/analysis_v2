"""
跟踪质量维度评分 — 参考 docs/etf_fund_evaluation_framework.md 第3.7节
(仅 ETF 用)
"""
import math


def linear(value, x1, y1, x2, y2):
    if value <= x1:
        return y1
    if value >= x2:
        return y2
    return y1 + (y2 - y1) * (value - x1) / (x2 - x1)


def compute_tracking_score(row: dict) -> float:
    """计算跟踪质量分
    Args:
        row: 包含 tracking_diff_pct, tracking_error_pct, premium_vol 等
    Returns:
        0-100
    """
    td = row.get("tracking_diff_pct")
    te = row.get("tracking_error_pct")
    pv = row.get("premium_vol_pct")

    # 默认值50（数据不可用）
    td_s = 50.0
    te_s = 50.0
    pv_s = 50.0

    # 仅当有真实数据时才使用，否则使用品类内平均
    if td is not None:
        td_s = linear(abs(td), 0.01, 100, 0.5, 0)
    if te is not None:
        te_s = linear(te, 0.1, 100, 3, 0)
    if pv is not None:
        pv_s = linear(pv, 0.1, 100, 2, 0)

    return td_s * 0.4 + te_s * 0.4 + pv_s * 0.2
