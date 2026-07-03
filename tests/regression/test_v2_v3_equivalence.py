"""Regression equivalence test: platform evaluate_factor vs numerically-correct IC.

Does NOT call actual v2/v3 code (would need DuckDB, market data, model files).
Instead uses synthetic data with KNOWN IC properties and verifies that the
platform evaluators produce the correct numerical values.

This is the closest thing to a v2/v3 cross-version regression test we can
run without real market data or model artifacts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from analysis_v2.ml.platform.evaluators.dedup import dedup_by_ic
from analysis_v2.ml.platform.evaluators.full_evaluator import (
    FactorEvalResult,
    evaluate_factor,
)
from analysis_v2.ml.platform.primitives.expression_utils import (
    count_expression_complexity,
)

from tests.ml_platform.conftest import PanelFactory


# =========================================================================
# Test Group A: IC numerical correctness
# =========================================================================


class TestICNumericalCorrectness:
    """Verify evaluate_factor IC values match known-correct direct calculation."""

    @pytest.fixture
    def pf(self) -> PanelFactory:
        return PanelFactory(n_symbols=30, n_days=120, seed=42)

    def _direct_ic(self, factor_wide: pd.DataFrame, returns_wide: pd.DataFrame) -> pd.Series:
        """Manually compute daily cross-sectional Spearman IC."""
        common_d = factor_wide.index.intersection(returns_wide.index)
        common_s = factor_wide.columns.intersection(returns_wide.columns)
        fw = factor_wide.loc[common_d, common_s]
        rw = returns_wide.loc[common_d, common_s]
        ic_list = []
        dates = []
        for dt in fw.index:
            f_cross = fw.loc[dt].dropna()
            r_cross = rw.loc[dt].dropna()
            common = f_cross.index.intersection(r_cross.index)
            if len(common) < 5:
                continue
            ic_val, _ = spearmanr(f_cross[common], r_cross[common])
            ic_list.append(ic_val)
            dates.append(dt)
        return pd.Series(ic_list, index=pd.DatetimeIndex(dates))

    def test_ic_mean_matches_direct_rank_correlation(
        self, known_ic_panel: pd.DataFrame
    ) -> None:
        """evaluate_factor 的 ic_mean 与手动 rank IC 均值一致（误差 < 0.03）。"""
        f_wide = known_ic_panel["factor_col_0"].unstack(level=1)
        r_wide = known_ic_panel["future_return_1d"].unstack(level=1)

        direct_ic = self._direct_ic(f_wide, r_wide)

        result = evaluate_factor(
            name="regression_ic",
            expression="factor_col_0",
            factor_panel=known_ic_panel,
            returns_panel=known_ic_panel[["future_return_1d"]],
        )

        direct_mean = float(direct_ic.mean())
        # Allow 0.03 tolerance for Spearman approximation vs internal method
        assert abs(result.ic_mean - direct_mean) < 0.03, (
            f"evaluate_factor ic_mean ({result.ic_mean:.4f}) differs from "
            f"direct Rank IC mean ({direct_mean:.4f}) by > 0.03"
        )

    def test_noise_factor_ic_near_zero(self, pf: PanelFactory) -> None:
        """白噪声因子的 IC 接近 0（|ic_mean| < 0.15）。"""
        panel = pf.make_panel()
        result = evaluate_factor(
            name="noise",
            expression="factor_col_3",
            factor_panel=panel,
            returns_panel=panel[["future_return_1d"]],
        )
        assert result.ic_mean is not None
        assert abs(result.ic_mean) < 0.15, (
            f"Noise factor ic_mean ({result.ic_mean:.4f}) not near zero"
        )

    def test_negative_factor_ic_negative(self, pf: PanelFactory) -> None:
        """factor_col_2（设计为负相关）的 ic_mean 为负。"""
        panel = pf.make_panel()
        result = evaluate_factor(
            name="neg",
            expression="factor_col_2",
            factor_panel=panel,
            returns_panel=panel[["future_return_1d"]],
        )
        assert result.ic_mean is not None
        assert result.ic_mean < 0, (
            f"Expected negative IC for factor_col_2, got {result.ic_mean:.4f}"
        )

    def test_signal_factor_outperforms_noise(self, pf: PanelFactory) -> None:
        """信号因子（factor_col_0）的 IC 绝对值 > 噪声因子（factor_col_3）。"""
        panel = pf.make_panel()
        rp = panel[["future_return_1d"]]
        sig = evaluate_factor(name="sig", expression="factor_col_0",
                              factor_panel=panel, returns_panel=rp)
        noise = evaluate_factor(name="noise", expression="factor_col_3",
                                factor_panel=panel, returns_panel=rp)
        assert sig.ic_mean is not None and noise.ic_mean is not None
        assert abs(sig.ic_mean) > abs(noise.ic_mean), (
            f"Signal IC ({sig.ic_mean:.4f}) should exceed noise IC ({noise.ic_mean:.4f})"
        )


# =========================================================================
# Test Group B: FactorEvalResult field completeness
# =========================================================================


class TestFactorEvalResultFields:
    """验证 FactorEvalResult 输出包含所有预期字段。"""

    def test_field_completeness(self, mock_factor_panel: pd.DataFrame) -> None:
        """evaluate_factor 返回的 FactorEvalResult 包含全部关键指标字段。"""
        result = evaluate_factor(
            name="field_test",
            expression="factor_col_0",
            factor_panel=mock_factor_panel,
            returns_panel=mock_factor_panel[["future_return_1d"]],
        )

        expected_fields = {
            "name", "expression", "n_dates",
            "ic_mean", "ic_std", "ic_ir", "ic_pos_ratio", "ic_half_life",
            "complexity", "total_score", "grade",
            "yearly_means", "n_yearly_reversals",
            "regime_spread", "annualized_spread",
            "max_drawdown", "monotonicity", "coverage",
            "anti_overfit_score", "anti_overfit_recommendation",
        }

        d = result.to_dict()
        missing = expected_fields - set(d.keys())
        assert not missing, (
            f"FactorEvalResult missing fields: {missing}"
        )

    def test_all_fields_have_correct_types(self, mock_factor_panel: pd.DataFrame) -> None:
        """FactorEvalResult 各字段类型正确。"""
        result = evaluate_factor(
            name="type_test",
            expression="factor_col_0",
            factor_panel=mock_factor_panel,
            returns_panel=mock_factor_panel[["future_return_1d"]],
        )

        assert isinstance(result.name, str)
        assert isinstance(result.expression, str)
        assert isinstance(result.n_dates, int)
        assert isinstance(result.ic_mean, float)
        assert isinstance(result.complexity, int)
        assert isinstance(result.ic_pos_ratio, float)
        assert isinstance(result.grade, str)
        assert isinstance(result.to_dict(), dict)

    def test_error_expression_sets_error_field(self, pf: PanelFactory) -> None:
        """非法表达式导致 FactorEvalResult.error 非空。"""
        panel = pf.make_panel()
        result = evaluate_factor(
            name="error_test",
            expression="nonexistent_col_xyz",
            factor_panel=panel,
            returns_panel=panel[["future_return_1d"]],
        )
        assert result.error is not None or result.error == "", (
            f"Expected error for invalid expression, got {result.error}"
        )


# =========================================================================
# Test Group C: Dedup consistency
# =========================================================================


class TestDedupRegression:
    """验证 dedup_by_ic 在不同场景下的行为一致性。"""

    @staticmethod
    def _ic_series(rng: np.random.RandomState, n: int = 100) -> pd.Series:
        return pd.Series(
            rng.randn(n) * 0.1,
            index=pd.bdate_range("2024-01-01", periods=n, freq="B"),
        )

    def test_dedup_preserves_uncorrelated_factors(self) -> None:
        """不相关因子全保留。"""
        rng = np.random.RandomState(42)
        candidates = [
            {"expression": "expr_a", "fitness": 0.8},
            {"expression": "expr_b", "fitness": 0.7},
        ]
        ic_dict = {
            "expr_a": self._ic_series(np.random.RandomState(100)),
            "expr_b": self._ic_series(np.random.RandomState(200)),
        }
        result = dedup_by_ic(candidates, ic_dict, threshold=0.5)
        assert len(result) == 2

    def test_dedup_removes_correlated_at_default_threshold(self) -> None:
        """高相关（>0.7）因子去重。"""
        rng = np.random.RandomState(42)
        base = self._ic_series(rng)
        candidates = [
            {"expression": "base", "fitness": 0.9},
            {"expression": "clone", "fitness": 0.85},
        ]
        ic_dict = {
            "base": base,
            "clone": base + 0.001 * pd.Series(rng.randn(100), index=base.index),
        }
        result = dedup_by_ic(candidates, ic_dict, threshold=0.5)
        assert len(result) <= 1, "High-correlation should drop at 0.5 threshold"

    def test_dedup_complexity_auto_compute(self) -> None:
        """compute_complexity=True 自动填充 complexity 字段。"""
        candidates = [
            {"expression": "close + 1", "fitness": 0.8},
            {"expression": "pct_change(close, 5) * rolling_mean(close, 10)",
             "fitness": 0.7},
        ]
        # Use random IC series to satisfy the function
        rng = np.random.RandomState(42)
        raw = rng.randn(100)
        idx = pd.bdate_range("2024-01-01", periods=100, freq="B")
        ic_dict = {
            "close + 1": pd.Series(raw, index=idx),
            "pct_change(close, 5) * rolling_mean(close, 10)":
                pd.Series(rng.randn(100), index=idx),
        }
        result = dedup_by_ic(candidates, ic_dict, threshold=0.9,
                             compute_complexity=True)
        assert len(result) >= 1
        for c in result:
            assert "complexity" in c
            assert isinstance(c["complexity"], int)
            assert c["complexity"] > 0

    def test_complexity_consistent_with_count(self, pf: PanelFactory) -> None:
        """dedup 中 compute_complexity 产生的值与 count_expression_complexity 一致。"""
        expr = "rolling_mean(pct_change(close, 5), 10)"
        panel = pf.make_panel()
        f_wide = panel["factor_col_0"].unstack(level=1)
        r_wide = panel["future_return_1d"].unstack(level=1)
        f_wide = f_wide.iloc[:50]
        r_wide = r_wide.iloc[:50]

        candidates = [{"expression": expr, "fitness": 0.9}]
        from scipy.stats import spearmanr
        ic_list: list[float] = []
        dates = f_wide.index.intersection(r_wide.index)
        for dt in dates:
            f_c = f_wide.loc[dt].dropna()
            r_c = r_wide.loc[dt].dropna()
            common = f_c.index.intersection(r_c.index)
            if len(common) >= 5:
                ic_val, _ = spearmanr(f_c[common], r_c[common])
                ic_list.append(ic_val)
        ic_series = pd.Series(ic_list, index=dates[:len(ic_list)])

        deduped = dedup_by_ic(candidates, {expr: ic_series},
                              threshold=0.9, compute_complexity=True)
        expected = count_expression_complexity(expr)
        assert deduped[0]["complexity"] == expected, (
            f"dedup complexity ({deduped[0]['complexity']}) != "
            f"count_expression_complexity ({expected})"
        )


# =========================================================================
# Test Group D: Cross-path consistency (evaluator vs component)
# =========================================================================


class TestCrossPathConsistency:
    """同一数据走不同评估路径结果一致。"""

    def test_grade_a_plus_scores_match_evaluate_factor(
        self, pf: PanelFactory
    ) -> None:
        """grade_a_plus 的 IC 均值与 evaluate_factor 的 ic_mean 符号一致。"""
        from analysis_v2.ml.platform.evaluators.a_plus_grader import grade_a_plus
        from analysis_v2.ml.platform.evaluators.config import APlusCriteria

        panel = pf.make_panel()
        rp = panel[["future_return_1d"]]

        ef_result = evaluate_factor(
            name="cross_check",
            expression="factor_col_0",
            factor_panel=panel,
            returns_panel=rp,
        )

        ga_result = grade_a_plus(
            name="cross_check_ga",
            expression="factor_col_0",
            factor_panel=panel,
            returns_panel=rp,
            complexity=3,
            years=(2024,),
            pools=["HS300"],
            criteria=APlusCriteria(min_total_score=0.0),
        )

        # Both should have the same source IC → same sign
        ef_ic = ef_result.ic_mean
        ga_ic = getattr(ga_result.period_stats.get("2024", None), "ic_mean", None)

        if ef_ic is not None and ga_ic is not None and ef_ic != 0 and ga_ic != 0:
            assert ef_ic * ga_ic > 0, (
                f"IC sign mismatch: evaluate_factor ic_mean={ef_ic:.4f}, "
                f"grade_a_plus 2024 ic_mean={ga_ic:.4f}"
            )

    def test_evaluator_component_output_contains_expected_fields(self) -> None:
        """FactorEvaluatorComponent 输出列包含 evaluate_factor 的关键字段。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )

        pf = PanelFactory(n_symbols=10, n_days=60, seed=123)
        panel = pf.make_panel()
        rp = panel[["future_return_1d"]]
        f_wide = panel["factor_col_0"].unstack(level=1)
        r_wide = panel["future_return_1d"].unstack(level=1)

        candidates = pd.DataFrame([
            {"expression": "factor_col_0", "fitness": 0.8, "rank": 1},
        ])
        candidates.attrs["ga_summary"] = {}

        ctx = Context(run_id="cross_path")
        ctx = ctx.with_panel("ga_candidates", candidates)
        ctx = ctx.with_panel("factor_panel", panel)
        ctx = ctx.with_panel("returns_panel", rp)

        comp = FactorEvaluatorComponent(corr_threshold=0.95)
        result = comp(ctx)

        assert isinstance(result, pd.DataFrame)
        required = {"ic_mean", "ic_ir", "ic_pos_ratio", "ic_half_life",
                    "total_score", "grade", "name", "expression"}
        missing = required - set(result.columns)
        assert not missing, f"Component output missing: {missing}"

        # Verify ic_mean sign matches evaluate_factor direct call
        ef = evaluate_factor(name="direct", expression="factor_col_0",
                             factor_panel=panel, returns_panel=rp)
        if ef.ic_mean is not None and "ic_mean" in result.columns:
            row = result.iloc[0]
            comp_ic = float(row["ic_mean"])
            assert ef.ic_mean * comp_ic > 0 or (abs(ef.ic_mean) < 0.01 and abs(comp_ic) < 0.01), (
                f"IC sign mismatch: direct={ef.ic_mean:.4f}, component={comp_ic:.4f}"
            )
