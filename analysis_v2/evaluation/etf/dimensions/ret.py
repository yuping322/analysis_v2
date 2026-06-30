"""
收益维度评分
参考: docs/etf_fund_evaluation_framework.md 3.2
"""

import numpy as np
from typing import Optional, Dict, Any
from ..config import RETURN_PARAMS


def score_return(
    xq_data: Optional[Dict[str, float]] = None,
    daily_returns: Optional[Dict[str, float]] = None,
    peer_rank_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """
    收益评分

    优先方法A: 同类Rank%转换 (有同类排名时)
    方法B: 绝对收益百分位 (无排名)
    方法C: Tanh压缩 (极端值)

    返回: {"score": float, "details": dict}
    """
    # 方法A: 同类排名
    if peer_rank_pct is not None:
        raw = max(0, 100 * (1 - peer_rank_pct * 1.2))
        return {"score": round(min(raw, 100), 1), "method": "rank", "rank_pct": peer_rank_pct}

    # 方法B-C: 多周期加权
    periods = RETURN_PARAMS["weights_xq"]
    if xq_data:
        weighted = 0.0
        total_w = 0.0
        used_periods = {}
        for period, weight in periods.items():
            val = xq_data.get(period)
            if val is not None and np.isfinite(val):
                weighted += val * weight
                total_w += weight
                used_periods[period] = val

        if total_w >= RETURN_PARAMS["min_periods"] * 0.2:
            weighted /= total_w
            # Tanh压缩到0-100
            raw = np.tanh(max(weighted, 0) / 40) * 100
            return {
                "score": round(min(raw, 100), 1),
                "method": "tanh_xq",
                "weighted_return": round(weighted, 2),
                "used_periods": used_periods,
            }

    # 日行情数据
    if daily_returns:
        weights_daily = RETURN_PARAMS["weights_multi"]
        weighted = 0.0
        total_w = 0.0
        used = {}
        for period, weight in weights_daily.items():
            val = daily_returns.get(period)
            if val is not None and np.isfinite(val):
                weighted += val * weight
                total_w += weight
                used[period] = val

        if total_w > 0:
            weighted /= total_w
            raw = np.tanh(max(weighted, 0) / 40) * 100
            return {
                "score": round(min(raw, 100), 1),
                "method": "tanh_daily",
                "weighted_return": round(weighted, 2),
                "used_periods": used,
            }

    return {"score": 0, "method": "none", "reason": "无收益数据"}


__all__ = ["score_return"]
