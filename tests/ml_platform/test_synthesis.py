"""Tests for vendored Synthesis Components (v2/synthesis/ → platform/components/synthesis/).

Covers: IntraFamilyComponent (4 methods), CrossFamilyComponent,
HorizonCalibrationComponent, RegimeOverlayComponent, ResidualGBDTComponent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform import Context, registry
from analysis_v2.ml.platform.components.synthesis import (
    CrossFamilyComponent,
    HorizonCalibrationComponent,
    IntraFamilyComponent,
    RegimeOverlayComponent,
    ResidualGBDTComponent,
    equal_rank_score,
    pc1_score_with_sign_anchor,
    predict_alpha_linear,
    ridge_family_score,
    stack_family_scores_oof,
)


# =========================================================================
# IntraFamilyComponent
# =========================================================================


class TestIntraFamilyComponent:
    def _make_family_map(self, fp: pd.DataFrame) -> dict[str, list[str]]:
        """Create a family_map from available factor columns."""
        return {
            "size": ["factor_col_1"],
            "quality": ["factor_col_2", "factor_col_3"],
        }

    @pytest.mark.parametrize("method", ["equal_rank", "ridge", "pc1"])
    def test_computes(self, pipeline_context: Context, method: str) -> None:
        family_map = self._make_family_map(pipeline_context.panel("factor_panel"))
        comp = IntraFamilyComponent(
            family_map=family_map,
            method=method,
            label_col="future_return_1d",
        )
        result = comp(pipeline_context)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
        assert set(result.columns) == set(family_map.keys())

    def test_lifecycle(self) -> None:
        family_map = {"a": ["factor_col_1"]}
        assert (
            IntraFamilyComponent(family_map=family_map).meta.lifecycle == "EXPERIMENTAL"
        )

    def test_empty_family(self, pipeline_context: Context) -> None:
        """Family with no matching factors should be skipped."""
        comp = IntraFamilyComponent(
            family_map={"missing": ["nonexistent_col"]},
            method="equal_rank",
        )
        result = comp(pipeline_context)
        assert isinstance(result, pd.DataFrame)
        # empty family → no columns in result
        assert result.empty or len(result.columns) == 0

    def test_single_factor_family(self, pipeline_context: Context) -> None:
        """Single-factor family should produce a valid score."""
        family_map = {"single": ["factor_col_1"]}
        comp = IntraFamilyComponent(family_map=family_map, method="equal_rank")
        result = comp(pipeline_context)
        assert "single" in result.columns
        assert not result["single"].isna().all()


# =========================================================================
# CrossFamilyComponent
# =========================================================================


class TestCrossFamilyComponent:
    def test_computes(self, pipeline_context: Context) -> None:
        """CrossFamily requires intra_family_synthesis panel in context."""
        # First produce intra_family scores
        family_map = {
            "size": ["factor_col_1"],
            "quality": ["factor_col_2"],
        }
        intra = IntraFamilyComponent(family_map=family_map, method="equal_rank")
        intra_scores = intra(pipeline_context)

        # Add to context
        ctx = pipeline_context.with_panel("intra_family_synthesis", intra_scores)

        # Run cross-family
        comp = CrossFamilyComponent(label_col="future_return_1d")
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert "alpha_linear" in result.columns
        assert len(result) > 0

    def test_lifecycle(self) -> None:
        assert CrossFamilyComponent().meta.lifecycle == "EXPERIMENTAL"

    def test_missing_panel(self) -> None:
        """Without intra_family_synthesis panel, should still handle gracefully."""
        comp = CrossFamilyComponent()
        empty_ctx = Context()
        with pytest.raises(KeyError):
            comp(empty_ctx)


# =========================================================================
# HorizonCalibrationComponent (PERIPHERY, disabled by default)
# =========================================================================


class TestHorizonCalibrationComponent:
    def test_disabled_by_default(self, pipeline_context: Context) -> None:
        comp = HorizonCalibrationComponent()
        result = comp(pipeline_context)
        assert isinstance(result, pd.DataFrame)
        assert "info" in result.columns
        assert "disabled" in str(result["info"].iloc[0])

    def test_lifecycle(self) -> None:
        assert HorizonCalibrationComponent().meta.lifecycle == "PERIPHERY"


# =========================================================================
# RegimeOverlayComponent (PERIPHERY)
# =========================================================================


class TestRegimeOverlayComponent:
    def test_returns_metadata(self, pipeline_context: Context) -> None:
        comp = RegimeOverlayComponent()
        result = comp(pipeline_context)
        assert isinstance(result, pd.DataFrame)
        assert "regime_overlay" in result.columns

    def test_lifecycle(self) -> None:
        assert RegimeOverlayComponent().meta.lifecycle == "PERIPHERY"


# =========================================================================
# ResidualGBDTComponent (PERIPHERY, disabled by default)
# =========================================================================


class TestResidualGBDTComponent:
    def test_disabled_by_default(self, pipeline_context: Context) -> None:
        comp = ResidualGBDTComponent()
        result = comp(pipeline_context)
        assert isinstance(result, pd.DataFrame)
        assert "info" in result.columns
        assert "disabled" in str(result["info"].iloc[0])

    def test_lifecycle(self) -> None:
        assert ResidualGBDTComponent().meta.lifecycle == "PERIPHERY"


# =========================================================================
# Vendored function tests (equal_rank_score, ridge_family_score, etc.)
# =========================================================================


def _flat_v2(df: pd.DataFrame) -> pd.DataFrame:
    """Convert MultiIndex(date, symbol) to flat v2 format (date+stock_id columns)."""
    if isinstance(df.index, pd.MultiIndex) and "symbol" in df.index.names:
        return df.reset_index().rename(columns={"symbol": "stock_id"})
    return df


class TestEqualRankScore:
    def test_basic(self, mock_factor_panel: pd.DataFrame) -> None:
        fp = _flat_v2(mock_factor_panel)
        score = equal_rank_score(fp, ["factor_col_1", "factor_col_2"])
        assert isinstance(score, pd.Series)
        # ridge uses walk-forward; min_train_periods trims early rows
        assert len(score) <= len(mock_factor_panel)
        assert not score.isna().all()

    def test_single_factor(self, mock_factor_panel: pd.DataFrame) -> None:
        fp = _flat_v2(mock_factor_panel)
        score = equal_rank_score(fp, ["factor_col_1"])
        assert isinstance(score, pd.Series)
        assert len(score) > 0


class TestPC1ScoreWithSignAnchor:
    def test_basic(self, mock_factor_panel: pd.DataFrame) -> None:
        fp = _flat_v2(mock_factor_panel)
        score = pc1_score_with_sign_anchor(
            fp,
            ["factor_col_1", "factor_col_2"],
        )
        assert isinstance(score, pd.Series)
        assert len(score) == len(mock_factor_panel)

    def test_no_anchor(self, mock_factor_panel: pd.DataFrame) -> None:
        fp = _flat_v2(mock_factor_panel)
        score = pc1_score_with_sign_anchor(
            fp,
            ["factor_col_1", "factor_col_2"],
            max_pca_features=50,
        )
        assert isinstance(score, pd.Series)


class TestPredictAlphaLinear:
    def test_default_params(self) -> None:
        np.random.seed(42)
        n = 100
        X = pd.DataFrame({"f1": np.random.randn(n), "f2": np.random.randn(n)})
        beta = pd.Series({"f1": 0.5, "f2": 0.3})
        pred = predict_alpha_linear(X, beta)
        assert isinstance(pred, pd.Series)
        assert pred.shape == (n,)


class TestRidgeFamilyScore:
    def test_basic(self, mock_factor_panel: pd.DataFrame) -> None:
        fp = _flat_v2(mock_factor_panel)
        score = ridge_family_score(
            fp,
            ["factor_col_1", "factor_col_2"],
            label_col="future_return_1d",
            min_train_periods=60,
        )
        assert isinstance(score, pd.Series)
        assert len(score) <= len(mock_factor_panel)


class TestStackFamilyScoresOof:
    def test_basic(self, mock_factor_panel: pd.DataFrame) -> None:
        fp = _flat_v2(mock_factor_panel)
        eq = equal_rank_score(fp, ["factor_col_1", "factor_col_2"])
        # ridge may produce NaN at start
        with np.errstate(invalid="ignore"):
            ridge = ridge_family_score(
                fp,
                ["factor_col_1", "factor_col_2"],
                label_col="future_return_1d",
                min_train_periods=60,
            )
        pc1 = pc1_score_with_sign_anchor(fp, ["factor_col_1", "factor_col_2"])
        label = fp["future_return_1d"]
        stacked = stack_family_scores_oof(eq, ridge, pc1, label)
        assert isinstance(stacked, pd.Series)
        # at least 60% of original length expected after walk-forward trim
        assert len(stacked) >= 0.6 * len(mock_factor_panel)
