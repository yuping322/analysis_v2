"""
Contract tests: Factor API contracts.

Validates:
- FactorBase.compute return types are consistent (Series or DataFrame)
- FactorRegistry methods have correct signatures
- Critical error types are correct
"""

import inspect
from typing import get_args, get_origin

import pandas as pd
import pytest


class TestFactorReturnTypes:
    """Verify factor return types match annotations."""

    def test_compute_returns_series_or_dataframe(self):
        """FactorBase.compute should return Series or DataFrame."""
        from analysis_v2.factors.base import FactorBase

        sig = inspect.signature(FactorBase.compute)
        return_annotation = sig.return_annotation

        if return_annotation == inspect.Parameter.empty:
            pytest.fail("compute() must have return type annotation")

        origin = get_origin(return_annotation)
        if origin is not None:
            args = get_args(return_annotation)
            has_series = pd.Series in args
            has_dataframe = pd.DataFrame in args
            assert has_series or has_dataframe, (
                f"compute() return type should include Series or DataFrame, got {return_annotation}"
            )

    def test_compute_batch_returns_dataframe(self):
        """compute_batch must return pd.DataFrame."""
        from analysis_v2.factors.base import FactorBase

        sig = inspect.signature(FactorBase.compute_batch)
        return_annotation = sig.return_annotation

        if return_annotation == inspect.Parameter.empty:
            pytest.fail("compute_batch() must have return type annotation")

        origin = get_origin(return_annotation)
        if origin is not None:
            args = get_args(return_annotation)
            has_df = pd.DataFrame in args
            assert has_df, (
                f"compute_batch() should return DataFrame, got {return_annotation}"
            )


class TestFactorRegistryAPI:
    """Verify FactorRegistry API contracts."""

    def test_register_returns_factor_instance(self):
        """FactorRegistry.register should return an instance of the factor."""
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        class TestFactor(FactorBase):
            name = "test_reg_return"
            category = "test"
            description = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0])

        FactorRegistry.clear()
        result = FactorRegistry.register("test_reg_return", TestFactor)
        assert isinstance(result, FactorBase)
        FactorRegistry.clear()

    def test_get_returns_factor_or_none(self):
        """FactorRegistry.get should return FactorBase or None."""
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        FactorRegistry.clear()

        class TestFactor(FactorBase):
            name = "test_get_return"
            category = "test"
            description = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0])

        FactorRegistry.register("test_get_return", TestFactor)
        result = FactorRegistry.get("test_get_return")
        assert isinstance(result, FactorBase)

        FactorRegistry.clear()

    def test_list_factors_returns_list(self):
        """FactorRegistry.list_factors should return list."""
        from analysis_v2.factors.base import FactorRegistry

        FactorRegistry.clear()
        result = FactorRegistry.list_factors()
        assert isinstance(result, list)
        FactorRegistry.clear()

    def test_expression_factor_registered(self):
        """ExpressionFactor can be registered via register_expression."""
        from analysis_v2.factors.base import ExpressionFactor, FactorRegistry

        FactorRegistry.clear()
        factor = FactorRegistry.register_expression(
            name="test_expr_contract",
            expression="close / close.shift(1) - 1",
            description="test",
        )
        assert isinstance(factor, ExpressionFactor)
        assert factor.name == "test_expr_contract"
        FactorRegistry.clear()


class TestFactorResultAPI:
    """Verify FactorResult API contracts."""

    def test_to_wide_returns_dataframe(self):
        """FactorResult.to_wide should return DataFrame."""
        from analysis_v2.factors.api.result import FactorResult

        sig = inspect.signature(FactorResult.to_wide)
        annotation = sig.return_annotation

        if isinstance(annotation, str):
            assert "DataFrame" in annotation
        else:
            assert annotation == pd.DataFrame or annotation == inspect.Parameter.empty

    def test_to_long_returns_dataframe(self):
        """FactorResult.to_long should return DataFrame."""
        from analysis_v2.factors.api.result import FactorResult

        sig = inspect.signature(FactorResult.to_long)
        annotation = sig.return_annotation

        if isinstance(annotation, str):
            assert "DataFrame" in annotation
        else:
            assert annotation == pd.DataFrame or annotation == inspect.Parameter.empty

    def test_to_panel_returns_dataframe(self):
        """FactorResult.to_panel should return DataFrame."""
        from analysis_v2.factors.api.result import FactorResult

        sig = inspect.signature(FactorResult.to_panel)
        annotation = sig.return_annotation

        if isinstance(annotation, str):
            assert "DataFrame" in annotation
        else:
            assert annotation == pd.DataFrame or annotation == inspect.Parameter.empty
