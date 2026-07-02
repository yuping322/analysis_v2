"""grade_thresholds — A+ 阈值与兼容的 grade 函数。"""

from __future__ import annotations

from analysis_v2.evaluation.statistics.scoring import get_grade as _get_grade

A_PLUS_THRESHOLD = 85.0  # 对齐 balanced preset 默认 min_total_score


def get_grade(score: float) -> str:
    """获取评级字符串(A+ 来自 GRADE_THRESHOLDS 顶部)。"""
    return _get_grade(score)


__all__ = ["A_PLUS_THRESHOLD", "get_grade"]
