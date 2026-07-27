"""可转债 Alpha 研究 — 冲击成本与持仓集中度。

冲击成本模型：
- 短期冲击：按单券 amount 计算理论可成交份额
- 动态滑点：仓位 / 当日成交额 × 系数
- 集中度：单券持仓上限 5%，HHI 阈值 ≤ 0.15
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MAX_SINGLE_POSITION = 0.05
HHI_MAX = 0.15
IMPACT_COEFFICIENT = 0.1


def compute_impact(
    weights: pd.DataFrame,
    daily: Any,
    portfolio_value: float = 1_000_000,
) -> dict[str, Any]:
    """计算冲击成本 + 集中度。

    Args:
        weights: 权重 DataFrame（date x symbol），每行行和 ≈ 1
        daily: CONVERT_BOND_DAILY（含 amount）
        portfolio_value: 组合总价值（元）

    Returns:
        dict: {tradable_sharpe, hhi, max_single_position, impact_cost, decay}
    """
    if weights is None or weights.empty:
        return {
            "hhi": 0.0,
            "max_single_position": 0.0,
            "impact_cost_bp": 0.0,
            "tradable_decay": 0.0,
        }

    max_pos = float(weights.abs().max(axis=1).mean())
    hhi = float((weights**2).sum(axis=1).mean())

    impact_cost_bp = 0.0
    n_days = 0
    if daily is not None and not daily.empty:
        amount_map = daily.groupby("ts_code")["amount"].mean().to_dict()
        for dt in weights.index:
            row = weights.loc[dt].dropna()
            if row.empty:
                continue
            day_impact = 0.0
            total_portfolio = portfolio_value * row.abs().sum()
            for sym, w in row.items():
                amt = amount_map.get(sym, np.nan)
                if not np.isnan(amt) and amt > 0 and total_portfolio > 0:
                    trade_value = total_portfolio * abs(w)
                    impact_bp = (trade_value / amt) * IMPACT_COEFFICIENT * 10000
                    day_impact += impact_bp * abs(w)
            impact_cost_bp += day_impact
            n_days += 1

    impact_cost_bp = impact_cost_bp / n_days if n_days > 0 else 0.0
    decay = 0.0

    return {
        "hhi": round(hhi, 4),
        "max_single_position": round(max_pos, 4),
        "impact_cost_bp": round(impact_cost_bp, 2),
        "tradable_decay": round(decay, 4),
    }


def check_concentration(
    weights: pd.DataFrame,
) -> dict[str, Any]:
    """集中度检查。

    Returns:
        dict: {pass, max_single_position, hhi, detail}
    """
    if weights is None or weights.empty:
        return {"pass": False, "max_single_position": 0.0, "hhi": 0.0}

    max_pos = float(weights.abs().max(axis=1).mean())
    hhi = float((weights**2).sum(axis=1).mean())

    return {
        "pass": max_pos < MAX_SINGLE_POSITION and hhi <= HHI_MAX,
        "max_single_position": round(max_pos, 4),
        "hhi": round(hhi, 4),
        "thresholds": {
            "max_single_position": MAX_SINGLE_POSITION,
            "hhi_max": HHI_MAX,
        },
    }
