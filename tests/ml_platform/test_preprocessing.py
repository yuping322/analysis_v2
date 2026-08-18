"""Tests for vendored Preprocessing Components (v2/preprocessing/ → platform/ml/preprocessing/).

Covers: WinsorizeComponent, ImputeComponent, StandardizeComponent,
NeutralizeComponent, PreprocessorComponent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform import Context, registry
from analysis_v2.ml.platform.ml.preprocessing import (
    ImputeComponent,
    NeutralizeComponent,
    PreprocessorComponent,
    StandardizeComponent,
    WinsorizeComponent,
    add_temporal_features,
    impute_factors,
    neutralize_factors,
    standardize_factors,
    winsorize_cross_section,
)


# =========================================================================
# WinsorizeComponent
# =========================================================================


class TestWinsorizeComponent:
    def test_computes(self, pipeline_context: Context) -> None:
        comp = WinsorizeComponent()
        result = comp(pipeline_context)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(pipeline_context.panel("factor_panel"))
        # Values should be within expected bounds
        fp = pipeline_context.panel("factor_panel")
        factor_cols = ["factor_col_1", "factor_col_2", "factor_col_3"]
        for col in factor_cols:
            if col in result.columns:
                orig_series = fp[col]
                result_series = result[col]
                # Winsorized values should be within original min/max
                assert result_series.max() <= orig_series.max() + 1e-10
                assert result_series.min() >= orig_series.min() - 1e-10

    def test_lifecycle(self) -> None:
        assert WinsorizeComponent().meta.lifecycle == "CORE"

    def test_empty_factor_cols(self, pipeline_context: Context) -> None:
        """With no factor columns specified, auto-detect should work."""
        comp = WinsorizeComponent(factor_cols=[])
        result = comp(pipeline_context)
        assert isinstance(result, pd.DataFrame)


# =========================================================================
# ImputeComponent
# =========================================================================


class TestImputeComponent:
    def test_computes(self, pipeline_context: Context) -> None:
        """ImputeComponent reads winsorized_factors panel."""
        # First create winsorized data
        fp = pipeline_context.panel("factor_panel")
        winsor_comp = WinsorizeComponent()
        winsorized = winsor_comp(pipeline_context)

        # Add to context as winsorized_factors
        ctx = pipeline_context.with_panel("winsorized_factors", winsorized)

        comp = ImputeComponent()
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_lifecycle(self) -> None:
        assert ImputeComponent().meta.lifecycle == "CORE"

    def test_missing_panel(self) -> None:
        """Without winsorized_factors, should raise KeyError."""
        comp = ImputeComponent()
        with pytest.raises(KeyError):
            comp(Context())


# =========================================================================
# StandardizeComponent
# =========================================================================


class TestStandardizeComponent:
    def test_computes(self, pipeline_context: Context) -> None:
        """StandardizeComponent reads imputed_factors panel."""
        # Build chain: winsorize → impute
        fp = pipeline_context.panel("factor_panel")
        winsor = winsorize_cross_section(
            fp.reset_index().rename(columns={"symbol": "stock_id"}),
            ["factor_col_1", "factor_col_2", "factor_col_3"],
        )
        imputed, _ = impute_factors(
            winsor,
            ["factor_col_1", "factor_col_2", "factor_col_3"],
        )

        ctx = pipeline_context.with_panel("imputed_factors", imputed)

        comp = StandardizeComponent()
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
        # Standardized values should be in [-0.5, 0.5] for rank method
        for col in ["factor_col_1", "factor_col_2", "factor_col_3"]:
            if col in result.columns:
                vals = result[col].dropna()
                if len(vals) > 0:
                    assert vals.between(-0.5, 0.5).all()

    def test_lifecycle(self) -> None:
        assert StandardizeComponent().meta.lifecycle == "CORE"


# =========================================================================
# NeutralizeComponent
# =========================================================================


class TestNeutralizeComponent:
    def test_computes(self, pipeline_context: Context) -> None:
        """NeutralizeComponent reads standardized_factors panel."""
        # Build chain: winsorize → impute → standardize
        fp = pipeline_context.panel("factor_panel")
        df = fp.reset_index().rename(columns={"symbol": "stock_id"})
        winsor = winsorize_cross_section(
            df,
            ["factor_col_1", "factor_col_2", "factor_col_3"],
        )
        imputed, _ = impute_factors(
            winsor,
            ["factor_col_1", "factor_col_2", "factor_col_3"],
        )
        std_rank, _ = standardize_factors(
            imputed,
            ["factor_col_1", "factor_col_2", "factor_col_3"],
        )

        ctx = pipeline_context.with_panel("standardized_factors", std_rank)

        comp = NeutralizeComponent()
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_lifecycle(self) -> None:
        assert NeutralizeComponent().meta.lifecycle == "EXPERIMENTAL"


# =========================================================================
# PreprocessorComponent (full chain)
# =========================================================================


class TestPreprocessorComponent:
    def test_computes(self, pipeline_context: Context) -> None:
        comp = PreprocessorComponent()
        result = comp(pipeline_context)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(pipeline_context.panel("factor_panel"))
        # Should have preprocessing config in attrs
        assert hasattr(result, "attrs")
        assert "preprocessing_config" in result.attrs

    def test_lifecycle(self) -> None:
        assert PreprocessorComponent().meta.lifecycle == "EXPERIMENTAL"

    def test_with_neutralization(self, pipeline_context: Context) -> None:
        """Neutralization enabled should still produce valid output."""
        comp = PreprocessorComponent(enable_neutralization=True)
        result = comp(pipeline_context)
        assert isinstance(result, pd.DataFrame)

    def test_all_nan_columns(self, pipeline_context: Context) -> None:
        """Columns that are entirely NaN should be handled."""
        fp = pipeline_context.panel("factor_panel").copy()
        fp["all_nan"] = np.nan
        ctx = pipeline_context.with_panel("factor_panel", fp)
        comp = PreprocessorComponent(factor_cols=["all_nan"])
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)


# =========================================================================
# Vendored functions
# =========================================================================


class TestWinsorizeCrossSection:
    def test_basic(self, flat_factor_panel: pd.DataFrame) -> None:
        df = flat_factor_panel
        result = winsorize_cross_section(
            df,
            ["factor_col_1", "factor_col_2", "factor_col_3"],
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(df)

    def test_missing_column_raises(self) -> None:
        df = pd.DataFrame({"date": ["2024-01-01"], "stock_id": ["A"]})
        with pytest.raises(ValueError, match="指定的因子列不存在"):
            winsorize_cross_section(df, ["nonexistent"])

    def test_single_date(self) -> None:
        df = pd.DataFrame(
            {
                "date": ["2024-01-01"] * 5,
                "stock_id": list("ABCDE"),
                "factor1": [1.0, 2.0, 3.0, 4.0, 100.0],  # outlier
            }
        )
        result = winsorize_cross_section(df, ["factor1"], mad_multiplier=3.0)
        # outlier should be clipped
        assert result["factor1"].max() < 100.0


class TestImputeFactors:
    def test_basic(self, flat_factor_panel: pd.DataFrame) -> None:
        df = flat_factor_panel
        result, weights = impute_factors(
            df,
            ["factor_col_1", "factor_col_2", "factor_col_3"],
        )
        assert isinstance(result, pd.DataFrame)
        assert isinstance(weights, dict)
        assert all(w in (0.5, 1.0) for w in weights.values())

    def test_no_nan(self) -> None:
        df = pd.DataFrame(
            {
                "date": ["2024-01-01"] * 3,
                "stock_id": list("ABC"),
                "factor1": [1.0, 2.0, 3.0],
            }
        )
        result, _weights = impute_factors(df, ["factor1"])
        assert result["factor1"].isna().sum() == 0


class TestStandardizeFactors:
    def test_basic(self, flat_factor_panel: pd.DataFrame) -> None:
        df = flat_factor_panel
        df_rank, df_zscore = standardize_factors(
            df,
            ["factor_col_1", "factor_col_2", "factor_col_3"],
        )
        assert isinstance(df_rank, pd.DataFrame)
        assert isinstance(df_zscore, pd.DataFrame)
        # Rank representation should be in [-0.5, 0.5]
        for col in ["factor_col_1", "factor_col_2", "factor_col_3"]:
            if col in df_rank.columns:
                vals = df_rank[col].dropna()
                if len(vals) > 0:
                    assert vals.between(-0.5, 0.5).all()


class TestNeutralizeFactors:
    def test_basic(self, flat_factor_panel: pd.DataFrame) -> None:
        df = flat_factor_panel
        # First standardize
        df_rank, _ = standardize_factors(
            df,
            ["factor_col_1", "factor_col_2", "factor_col_3"],
        )
        result = neutralize_factors(df_rank, ["factor_col_1"])
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(df)


class TestAddTemporalFeatures:
    def test_basic(self, flat_factor_panel: pd.DataFrame) -> None:
        df = flat_factor_panel
        result, new_cols = add_temporal_features(
            df,
            ["factor_col_1", "factor_col_2"],
        )
        assert isinstance(result, pd.DataFrame)
        assert isinstance(new_cols, list)
        assert len(new_cols) > 0
        # Should have ma4, ma13, slope4, slope13, zscore per factor
        expected_prefixes = ["factor_col_1_", "factor_col_2_"]
        for prefix in expected_prefixes:
            assert any(c.startswith(prefix) for c in new_cols)
