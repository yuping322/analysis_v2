"""dedup — IC-based candidate deduplication (Layer 1 pure function).

Supports complexity-penalized dedup and optional auto-complexity computation.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from analysis_v2.ml.platform.primitives.expression_utils import (
    count_expression_complexity,
)

logger = logging.getLogger(__name__)


def _prefer_lower_complexity(
    selected: list[dict[str, Any]],
    cur_candidate: dict[str, Any],
    cur_ic: pd.Series,
    selected_ics: list[pd.Series],
    threshold: float,
) -> bool:
    """Check if cur_candidate should be kept given the already-selected set.

    When `selected` already contains a candidate with IC series correlated
    above `threshold`, return False (skip). Otherwise True (keep).
    """
    for prev in selected_ics:
        common = cur_ic.index.intersection(prev.index)
        if len(common) < 20:
            continue
        try:
            corr = float(cur_ic.loc[common].corr(prev.loc[common]))
        except Exception:
            continue
        if abs(corr) > threshold:
            return False
    return True


def dedup_by_ic(
    candidates: list[dict[str, Any]],
    ic_series_dict: dict[str, pd.Series],
    threshold: float = 0.7,
    *,
    compute_complexity: bool = False,
    complexity_penalty: float = 0.0,
) -> list[dict[str, Any]]:
    """按 IC 序列相关性去重，优先保留 fitness 高的（可加 complexity 惩罚）。

    纯函数，不依赖 Context/Component。

    Args:
        candidates: 候选因子列表，每项含 expression 和 fitness 等字段。
        ic_series_dict: {expression: IC_series} 映射。
        threshold: 相关性阈值，超过此值的候选视为重复。
        compute_complexity: 若为 True，自动为返回的候选补充 complexity 字段
            （用 count_expression_complexity 计算）。
        complexity_penalty: 如果 > 0，对 fitness 施加减法惩罚
            = complexity_penalty * complexity，然后按调整后的分数排序。
            这样当两个候选因子高度相关时，简单因子优先保留。
            纯 fitness 排序用 penalty=0，推荐用 0.05-0.1 段。

    Returns:
        去重后的候选列表。
    """
    if not candidates or len(candidates) <= 1:
        return list(candidates)

    def _sort_key(x: dict[str, Any]) -> float:
        base = float(x.get("fitness", 0.0))
        if complexity_penalty > 0:
            cx = x.get("complexity", 0)
            if not cx and compute_complexity:
                try:
                    cx = count_expression_complexity(x.get("expression", ""))
                except Exception:
                    cx = 0
            base -= complexity_penalty * float(cx)
        return -base

    sorted_f = sorted(candidates, key=_sort_key)

    if compute_complexity:
        for c in sorted_f:
            if "complexity" not in c:
                try:
                    c["complexity"] = count_expression_complexity(
                        c.get("expression", "")
                    )
                except Exception:
                    c["complexity"] = 0

    selected: list[dict[str, Any]] = []
    selected_ics: list[pd.Series] = []

    for f in sorted_f:
        expr = f.get("expression", "")
        if not expr or expr not in ic_series_dict:
            if expr:
                selected.append(f)
            continue
        cur_ic = ic_series_dict[expr]
        if _prefer_lower_complexity(
            selected, f, cur_ic, selected_ics, threshold,
        ):
            selected.append(f)
            selected_ics.append(cur_ic)
    return selected


__all__ = ["dedup_by_ic"]
