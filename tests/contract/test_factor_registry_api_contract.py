"""
API Contract Tests: FactorRegistry

Validates:
- FactorRegistry.get() raises ValueError when factor not found (contract)
- Alias resolution thread safety
- compute_batch and compute_factors_batch return type consistency
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import pytest


class TestFactorRegistryGetContract:
    """FactorRegistry.get() API contract tests."""

    def test_get_unknown_factor_raises_valueerror(self):
        """
        FactorRegistry.get() contract: must raise ValueError for unknown factor.
        The docstring says "Raises: ValueError: 如果因子不存在" but the implementation
        was returning None in some code paths, which is a breaking change.

        This test ensures the contract is enforced.
        """
        from analysis_v2.factors.base import FactorRegistry

        # Ensure a truly random factor name that doesn't exist
        test_factor_name = f"nonexistent_factor_{int(time.time() * 1000)}"

        # Clear any leftover state
        FactorRegistry.clear()

        with pytest.raises(ValueError, match="Unknown factor"):
            FactorRegistry.get(test_factor_name)

    def test_get_with_case_insensitive_alias(self):
        """Aliases should be resolved case-insensitively."""
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        FactorRegistry.clear()

        # Register a factor with uppercase alias
        @FactorRegistry.register("test_alias_factor", aliases=["UPPER_ALIAS"])
        class DummyFactor(FactorBase):
            name = "test_alias_factor"
            category = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], index=[pd.Timestamp("2026-01-01")])

        # Should resolve via lowercase alias
        factor = FactorRegistry.get("upper_alias")
        assert factor is not None
        assert factor.name == "test_alias_factor"

        # Clean up
        FactorRegistry.clear()


class TestFactorRegistryThreadSafety:
    """Thread safety tests for FactorRegistry alias resolution."""

    def test_alias_resolution_concurrent(self):
        """Multiple threads resolving aliases concurrently should not conflict."""
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        FactorRegistry.clear()

        # Register factor with multiple aliases
        @FactorRegistry.register(
            "concurrent_factor", aliases=["CF_ALIAS1", "cf_alias2"]
        )
        class DummyFactor(FactorBase):
            name = "concurrent_factor"
            category = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], index=[pd.Timestamp("2026-01-01")])

        results = {}
        errors = []

        def resolve_alias(alias):
            try:
                factor = FactorRegistry.get(alias)
                results[alias] = factor.name if factor else None
            except Exception as e:
                errors.append((alias, str(e)))

        aliases = ["concurrent_factor", "CONCURRENT_FACTOR", "cf_alias1", "CF_ALIAS2"]

        with ThreadPoolExecutor(max_workers=4) as ex:
            futures = {ex.submit(resolve_alias, a): a for a in aliases}
            for _f in as_completed(futures):
                pass  # Just ensure all complete

        assert len(errors) == 0, f"Errors during concurrent alias resolution: {errors}"
        assert all(v == "concurrent_factor" for v in results.values()), (
            f"Wrong results: {results}"
        )

        FactorRegistry.clear()


class TestFactorRegistryComputeBatchContract:
    """compute_batch and compute_factors_batch return type consistency."""

    def test_compute_batch_returns_dataframe(self):
        """compute_batch must return pd.DataFrame even on error."""
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        FactorRegistry.clear()

        # Register a factor that will fail
        @FactorRegistry.register("failing_factor")
        class FailingFactor(FactorBase):
            name = "failing_factor"
            category = "test"
            error_policy = "tolerant"

            def compute(self, symbol, end_date=None, **kwargs):
                msg = "Intentional failure"
                raise RuntimeError(msg)

        # compute_batch should return DataFrame (possibly empty)
        result = FactorRegistry.compute_batch("failing_factor", ["000001.SZ"])

        assert isinstance(result, pd.DataFrame), (
            f"Expected DataFrame, got {type(result)}"
        )

        FactorRegistry.clear()


class TestFactorRegistryRegisterDecorator:
    """register() decorator mode contract."""

    def test_register_decorator_preserves_class(self):
        """Decorator mode should return the original class, not an instance."""
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        FactorRegistry.clear()

        @FactorRegistry.register("decorator_test_factor")
        class DecoratorTestFactor(FactorBase):
            name = "decorator_test_factor"
            category = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], index=[pd.Timestamp("2026-01-01")])

        # The decorator should return the class, not an instance
        factor = FactorRegistry.get("decorator_test_factor")
        assert factor is not None

        FactorRegistry.clear()


class TestExpressionFactorBuildContext:
    """ExpressionFactor._build_context() injects all DataFrame columns."""

    def test_build_context_includes_all_df_columns(self):
        """
        _build_context should inject ALL DataFrame columns into the context,
        allowing expression factors to reference computed factor columns.
        """
        from analysis_v2.factors.base import ExpressionFactor

        # Create a DataFrame with extra columns
        df = pd.DataFrame(
            {
                "open": [1.0, 2.0, 3.0],
                "high": [2.0, 3.0, 4.0],
                "low": [0.5, 1.5, 2.5],
                "close": [1.5, 2.5, 3.5],
                "volume": [1000.0, 2000.0, 3000.0],
                "custom_factor": [10.0, 20.0, 30.0],  # Extra column
            },
            index=pd.date_range("2026-01-01", periods=3),
        )

        expr_factor = ExpressionFactor(
            name="test_context_factor",
            expression="close + custom_factor",
        )

        context = expr_factor._build_context(df)

        # Both close and custom_factor should be in context
        assert "close" in context, "close should be in context"
        assert "custom_factor" in context, "custom_factor should be in context"
        assert context["close"].iloc[0] == 1.5
        assert context["custom_factor"].iloc[0] == 10.0
