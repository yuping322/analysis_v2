"""anti_overfit_wrap — 包装 evaluation.AntiOverfitDetector 适配 wide 面板。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from analysis_v2.evaluation.statistics.anti_overfit import AntiOverfitDetector
from analysis_v2.evaluation.statistics import AntiOverfitStatsResult

logger = logging.getLogger(__name__)


@dataclass
class AntiOverfitSummary:
    """alpha_lab 精简版 anti-overfit 结果。"""

    score: float
    recommendation: str
    passed_count: int
    test_results: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    @property
    def is_strong(self) -> bool:
        return self.score >= 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "recommendation": self.recommendation,
            "passed_count": self.passed_count,
            "test_results": self.test_results,
            "error": self.error,
        }


def run_anti_overfit(
    factor_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    ic_half_life_periods: list[int] | None = None,
    random_state: int = 42,
) -> AntiOverfitSummary:
    """在宽面板上跑 AntiOverfitDetector。

    Args:
        factor_wide: (date × symbol) 因子宽面板
        returns_wide: (date × symbol) 收益宽面板
        ic_half_life_periods: 半衰期测试的期数列表（None=默认）
        random_state: 随机种子

    Returns:
        AntiOverfitSummary 包装
    """
    try:
        kwargs: dict[str, Any] = {"random_state": random_state}
        detector = AntiOverfitDetector(
            factor_panel=factor_wide,
            returns_panel=returns_wide,
            **kwargs,
        )
        if ic_half_life_periods is not None:
            detector.HALF_LIFE_PERIODS = ic_half_life_periods
        result: AntiOverfitStatsResult = detector.run_all()

        test_results = []
        for t in result.tests:
            test_results.append(
                {
                    "name": t.name,
                    "passed": t.passed,
                    "details": t.details,
                }
            )

        return AntiOverfitSummary(
            score=float(result.score),
            recommendation=str(result.recommendation),
            passed_count=int(result.passed_count),
            test_results=test_results,
        )
    except Exception as e:
        logger.warning("AntiOverfitDetector failed: %s", e)
        return AntiOverfitSummary(
            score=0.0,
            recommendation="error",
            passed_count=0,
            test_results=[],
            error=str(e),
        )


__all__ = ["AntiOverfitSummary", "run_anti_overfit"]
