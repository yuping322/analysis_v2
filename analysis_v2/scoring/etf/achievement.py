"""
雪球多周期业绩数据 — 评分函数层

IO 函数（fetch_batch/load_cached/parse_rank/extract_yearly_data/build_achievement_map）
移至 _achievement_io.py，此处重导出。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._achievement_io import (  # noqa: F401
    build_achievement_map,
    extract_yearly_data,
    fetch_batch,
    load_cached,
    parse_rank,
)


def score_return_from_achievement(ach_series: pd.Series | None) -> dict[str, Any]:
    """基于雪球年度业绩的收益分 (框架 3.2.2)"""
    if ach_series is None or ach_series.empty:
        return {"score": 50.0}

    raw = 0.0
    w_sum = 0.0
    for field, w in [
        ("ret_2025", 0.35),
        ("ret_2024", 0.35),
        ("ret_2023", 0.15),
        ("ret_今年以来", 0.15),
    ]:
        val = ach_series.get(field)
        if val is not None and not (isinstance(val, float) and np.isnan(val)):
            raw += float(val) * w
            w_sum += w

    if w_sum < 0.01:
        return {"score": 50.0}

    score = max(0, min(100, (raw / w_sum) + 50))
    return {"score": round(float(score), 1), "ach_n_years": round(w_sum, 2)}


def score_stability_from_achievement(ach_series: pd.Series | None) -> dict[str, Any]:
    """基于雪球年度排名的稳定性分 (框架 3.6.2)"""
    if ach_series is None or ach_series.empty:
        return {"score": 50.0}

    rank_mean = ach_series.get("rank_mean")
    rank_std = ach_series.get("rank_std")
    rank_n = ach_series.get("rank_n_years", 0)

    if rank_mean is None or np.isnan(rank_mean) or rank_n < 1:
        return {"score": 50.0}

    rank_level = max(0, min(100, 100 * (1 - float(rank_mean) * 1.5)))
    bonus = 0.0
    if rank_std is not None and not np.isnan(rank_std) and rank_n >= 2:
        bonus = max(0, 30 * (1 - float(rank_std) * 2))
        if rank_n < 3:
            bonus *= 0.5

    score = min(100, rank_level + bonus)
    return {
        "score": round(float(score), 1),
        "ach_rank_mean": round(float(rank_mean), 3),
        "ach_rank_std": round(float(rank_std), 3)
        if rank_std is not None and not np.isnan(rank_std)
        else None,
        "ach_rank_n_years": int(rank_n),
    }


def confidence_score(ach_series: pd.Series | None, n_hist_days: int) -> dict[str, Any]:
    """置信度评估 (框架 5.4节)"""
    if n_hist_days >= 120:
        completeness = 100
    elif n_hist_days >= 60:
        completeness = 80
    elif ach_series is not None and not ach_series.empty:
        n_years = ach_series.get("rank_n_years", 0)
        completeness = 70 if n_years >= 3 else (50 if n_years >= 1 else 20)
    else:
        completeness = 20

    if ach_series is not None and not ach_series.empty:
        n_years = ach_series.get("rank_n_years", 0)
        if n_years >= 3:
            timespan = 100
        elif n_years >= 1:
            timespan = 70
        elif n_hist_days >= 120:
            timespan = 50
        else:
            timespan = 20
    else:
        timespan = 50 if n_hist_days >= 120 else 20

    return {
        "confidence": round((completeness + timespan) / 2, 1),
        "completeness": completeness,
        "timespan": timespan,
    }
