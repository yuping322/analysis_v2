"""回归测试(P2-13)：因子评分 IC 维度重校，确保 A-/A 等级现实可达。

修复前 IC 维度分 = min(100, |IC|*200)：即使 IR/spread/stability/capacity
全部满分，总分也只能到约75分（B+），要拿到 A-(80) 需要 |IC|>=0.10，
A(90) 需要 |IC|>=0.30——现实中 A 股日频截面因子几乎不可能达到，导致
A/A+ 等级形同虚设。重校后用分段线性映射：|IC| 0.02->40, 0.05->70,
0.08->90, 0.10+->100。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.evaluation.statistics._types import (
    CapacityResult,
    GroupReturnResult,
    ICResult,
    QualityGateResult,
    StabilityResult,
)
from analysis_v2.evaluation.statistics.scoring.scoring import (
    DEFAULT_WEIGHTS,
    FactorScorer,
    _ic_dimension_score,
    get_grade,
)


def _make_qg_result(
    ic_mean: float,
    ic_ir: float,
    annualized_spread: float,
    rolling_ic_std: float,
    coverage_ratio: float,
) -> QualityGateResult:
    return QualityGateResult(
        status="ok",
        ic_analysis=ICResult(
            ic_mean=ic_mean,
            ic_std=0.1,
            ic_ir=ic_ir,
            ic_positive_ratio=0.55,
            ic_significance=0.01,
            rolling_ic=pd.Series(dtype=float),
            ic_decay=0.0,
        ),
        group_analysis=GroupReturnResult(
            q1_return=0.0,
            q5_return=0.0,
            spread_return=0.0,
            spread_t_stat=0.0,
            annualized_spread=annualized_spread,
            max_drawdown=0.0,
        ),
        stability_analysis=StabilityResult(
            rolling_ic_mean=ic_mean,
            rolling_ic_std=rolling_ic_std,
            seasonality_score=0.0,
            turnover_ratio=0.0,
        ),
        capacity_analysis=CapacityResult(
            adv_based_capacity=0.0,
            dollar_capacity=0.0,
            position_limit=0.0,
            turnover_capacity=0.0,
            coverage_ratio=coverage_ratio,
        ),
    )


class TestICDimensionScore:
    @pytest.mark.parametrize(
        ("abs_ic", "expected"),
        [
            (0.0, 0.0),
            (0.02, 40.0),
            (0.05, 70.0),
            (0.08, 90.0),
            (0.10, 100.0),
            (0.30, 100.0),  # 钳位在100，不再需要 |IC|=0.30 才满分
        ],
    )
    def test_breakpoints(self, abs_ic, expected):
        assert _ic_dimension_score(abs_ic) == pytest.approx(expected)
        assert _ic_dimension_score(-abs_ic) == pytest.approx(expected)  # 取绝对值

    def test_interpolates_between_breakpoints(self):
        # 0.02 -> 40, 0.05 -> 70：中点附近应严格单调递增
        assert 40.0 < _ic_dimension_score(0.035) < 70.0


class TestGradeAttainability:
    """现实中的优秀因子（|IC|~0.08，其余维度接近满分）应能拿到 A- 及以上。"""

    def test_realistic_excellent_factor_reaches_a_minus(self):
        scorer = FactorScorer()
        # |IC|=0.08（顶级 A 股日频截面因子水平）+ 其余维度接近满分
        qg = _make_qg_result(
            ic_mean=0.08,
            ic_ir=1.0,  # 达到 period=5 阈值 wh["ir"]=1.0 -> ic_ir_score=100
            annualized_spread=0.12,  # 达到 period=5 阈值 wh["ret"]=0.12 -> spread_score=100
            rolling_ic_std=0.0,  # stability_score=100
            coverage_ratio=1.0,  # capacity_score=100
        )
        result = scorer.score(qg, period=5, factor_name="excellent_factor")
        assert result.grade in ("A-", "A", "A+"), (
            f"expected A- or better, got {result.grade} (score={result.total_score})"
        )

    def test_old_formula_could_not_reach_a_minus(self):
        """回归防护：确认旧公式 min(100, |IC|*200) 在同样条件下拿不到 A-，
        证明本次重校确实改变了可达性（而不是巧合地本来就能过）。"""
        ic_mean = 0.08
        old_ic_score = min(100, abs(ic_mean) * 200)  # = 16.0
        weights = DEFAULT_WEIGHTS
        old_total = (
            weights["ic"] * old_ic_score
            + weights["ir"] * 100
            + weights["spread"] * 100
            + weights["stability"] * 100
            + weights["capacity"] * 100
        )
        assert get_grade(old_total) not in ("A-", "A", "A+")
