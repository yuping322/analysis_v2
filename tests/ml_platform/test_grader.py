"""Tests for A+ grader — APlusCriteria presets and grade_a_plus function.

Uses conftest mock panel fixtures with 6 symbols × 120 days.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from analysis_v2.ml.platform.evaluators.a_plus_grader import APlusScore, grade_a_plus
from analysis_v2.ml.platform.evaluators.config import APlusCriteria


# ---------------------------------------------------------------------------
# APlusCriteria presets
# ---------------------------------------------------------------------------


class TestAPlusCriteriaPresets:
    def test_from_preset_strict(self) -> None:
        c = APlusCriteria.from_preset("strict")
        assert c.min_total_score == 90.0
        assert c.min_ir_per_year == 0.5
        assert c.min_anti_overfit_score == 75.0
        assert c.min_ic_half_life == 3.0
        assert c.min_pools_passed == 3
        assert c.max_complexity == 20
        assert c.min_pool_ir == 0.3
        assert c.min_nw_p_value == 0.01
        assert c.require_sign_consistency is True
        assert c.require_yearly_no_reversal is True

    def test_from_preset_balanced(self) -> None:
        c = APlusCriteria.from_preset("balanced")
        assert c.min_total_score == 85.0
        assert c.min_ir_per_year == 0.3
        assert c.min_anti_overfit_score == 75.0
        assert c.min_ic_half_life == 0.0
        assert c.min_pools_passed == 2
        assert c.max_complexity == 25

    def test_from_preset_relaxed(self) -> None:
        c = APlusCriteria.from_preset("relaxed")
        assert c.min_total_score == 75.0
        assert c.min_ir_per_year == 0.2
        assert c.min_anti_overfit_score == 50.0
        assert c.min_ic_half_life == 1.0
        assert c.min_pools_passed == 1
        assert c.max_complexity == 30
        assert c.require_sign_consistency is False
        assert c.require_yearly_no_reversal is False

    def test_from_preset_unknown_falls_back_to_balanced(self) -> None:
        c = APlusCriteria.from_preset("nonexistent")
        assert c.min_total_score == 85.0  # same as balanced (default)

    def test_default_constructor(self) -> None:
        c = APlusCriteria()
        assert c.min_total_score == 85.0
        assert c.min_pools_passed == 2

    # ------------------------------------------------------------------
    # Preset boundary tests — score just above / below thresholds
    # ------------------------------------------------------------------

    def test_total_score_boundary_strict(self) -> None:
        """Min total_score = 90 for strict: scores 89 and 90."""
        default = APlusCriteria.from_preset("balanced")
        strict = APlusCriteria.from_preset("strict")
        assert strict.min_total_score == 90.0
        assert default.min_total_score == 85.0

    def test_ir_boundary_relaxed(self) -> None:
        """Min IR per year = 0.2 for relaxed."""
        c = APlusCriteria.from_preset("relaxed")
        assert c.min_ir_per_year == 0.2

    def test_ao_boundary_strict(self) -> None:
        """Min anti-overfit score = 75 for strict and balanced, 50 for relaxed."""
        strict = APlusCriteria.from_preset("strict")
        relaxed = APlusCriteria.from_preset("relaxed")
        balanced = APlusCriteria.from_preset("balanced")
        assert strict.min_anti_overfit_score == 75.0
        assert balanced.min_anti_overfit_score == 75.0
        assert relaxed.min_anti_overfit_score == 50.0


# ---------------------------------------------------------------------------
# grade_a_plus
# ---------------------------------------------------------------------------


class TestGradeAPlus:
    """Tests grade_a_plus with mock panel data.

    Note: with only 6 symbols, pool evaluation will be skipped (needs ≥30),
    so no pools will pass. The score will still capture IC/IR/AO signals.
    """

    def test_good_factor_scores_higher_than_bad(
        self,
        mock_factor_panel: pd.DataFrame,
        mock_returns_panel: pd.DataFrame,
        mock_close_panel: pd.DataFrame,
    ) -> None:
        """factor_col_1 (strong signal) should score > factor_col_3 (noise)."""
        score_good = grade_a_plus(
            name="test_good",
            expression="factor_col_1",
            factor_panel=mock_factor_panel,
            returns_panel=mock_returns_panel,
            complexity=2,
            years=(2024,),
            pools=["ALL"],
            criteria=APlusCriteria(min_total_score=0.0),  # very relaxed
            extra_panel=mock_close_panel,
        )
        score_bad = grade_a_plus(
            name="test_bad",
            expression="factor_col_3",
            factor_panel=mock_factor_panel,
            returns_panel=mock_returns_panel,
            complexity=3,
            years=(2024,),
            pools=["ALL"],
            criteria=APlusCriteria(min_total_score=0.0),
            extra_panel=mock_close_panel,
        )
        assert score_good.total_score > score_bad.total_score, (
            f"Expected good > bad, got good={score_good.total_score:.2f} "
            f"bad={score_bad.total_score:.2f}"
        )

    def test_returns_ap_lus_score_structure(
        self,
        mock_factor_panel: pd.DataFrame,
        mock_returns_panel: pd.DataFrame,
        mock_close_panel: pd.DataFrame,
    ) -> None:
        """grade_a_plus returns APlusScore with expected fields."""
        score = grade_a_plus(
            name="test_struct",
            expression="factor_col_1",
            factor_panel=mock_factor_panel,
            returns_panel=mock_returns_panel,
            complexity=2,
            years=(2024,),
            pools=["ALL"],
            criteria=APlusCriteria(min_total_score=0.0),
            extra_panel=mock_close_panel,
        )
        assert isinstance(score, APlusScore)
        assert score.name == "test_struct"
        assert score.expression == "factor_col_1"
        assert score.complexity == 2
        assert isinstance(score.total_score, float)
        assert isinstance(score.grade, str)
        assert isinstance(score.is_a_plus, bool)
        assert isinstance(score.reasons_pass, list)
        assert isinstance(score.reasons_fail, list)

    def test_has_period_stats(
        self,
        mock_factor_panel: pd.DataFrame,
        mock_returns_panel: pd.DataFrame,
    ) -> None:
        """period_stats contains the 2024 period."""
        score = grade_a_plus(
            name="test_stats",
            expression="factor_col_1",
            factor_panel=mock_factor_panel,
            returns_panel=mock_returns_panel,
            complexity=2,
            years=(2024,),
            pools=["ALL"],
            criteria=APlusCriteria(min_total_score=0.0),
        )
        assert "2024" in score.period_stats
        ps = score.period_stats["2024"]
        assert ps.n_dates >= 5
        assert ps.ic_mean != 0.0

    def test_anti_overfit_present(
        self,
        mock_factor_panel: pd.DataFrame,
        mock_returns_panel: pd.DataFrame,
    ) -> None:
        """anti_overfit field is populated (not None)."""
        score = grade_a_plus(
            name="test_ao",
            expression="factor_col_1",
            factor_panel=mock_factor_panel,
            returns_panel=mock_returns_panel,
            complexity=2,
            years=(2024,),
            pools=["ALL"],
            criteria=APlusCriteria(min_total_score=0.0),
        )
        assert score.anti_overfit is not None
        assert hasattr(score.anti_overfit, "score")
        assert hasattr(score.anti_overfit, "recommendation")

    def test_to_dict_includes_all_keys(
        self,
        mock_factor_panel: pd.DataFrame,
        mock_returns_panel: pd.DataFrame,
    ) -> None:
        """APlusScore.to_dict() returns a dict with all important fields."""
        score = grade_a_plus(
            name="test_dict",
            expression="factor_col_1",
            factor_panel=mock_factor_panel,
            returns_panel=mock_returns_panel,
            complexity=2,
            years=(2024,),
            pools=["ALL"],
            criteria=APlusCriteria(min_total_score=0.0),
        )
        d = score.to_dict()
        for key in (
            "name",
            "expression",
            "total_score",
            "grade",
            "is_a_plus",
            "ic_half_life",
            "nw_t_stat",
            "nw_p_value",
        ):
            assert key in d, f"Missing key in to_dict: {key}"
        assert "anti_overfit" in d
        assert d["anti_overfit"] is None or isinstance(d["anti_overfit"], dict)

    def test_expression_col_resolved_correctly(
        self,
        mock_factor_panel: pd.DataFrame,
        mock_returns_panel: pd.DataFrame,
    ) -> None:
        """When name is not a column, expression must resolve properly."""
        score = grade_a_plus(
            name="custom_name",
            expression="factor_col_1",
            factor_panel=mock_factor_panel,
            returns_panel=mock_returns_panel,
            complexity=2,
            years=(2024,),
            pools=["ALL"],
            criteria=APlusCriteria(min_total_score=0.0),
        )
        assert score.total_score > 0.0, "Expression-based factor should have non-zero score"
